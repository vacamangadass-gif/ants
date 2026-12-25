# 行为克隆（Behaviour Cloning）：将指定规格等级的网络拟合到教师策略动作上。
# 损失函数支持单蚁/棋盘均衡交叉熵、按对局分组合并留出集、D4 二面体环面增强、Step 级 Warmup-Cosine 调度、EMA、多进程预取与 ONNX 原生 wavefront 因果记忆。

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import contextlib
import gzip
import json
import math
import multiprocessing as mp
import os
import random
import re
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .. import nets
from ..export import budget, classes, command
from ..planes import MEMORY, MOVES, encode, encode_memory

MOVE_INDEX = {m: i for i, m in enumerate(MOVES)}

# D4 二面体群 8 个对称元素定义：(名称, 空间变换, 坐标映射(r, c, h, w), MOVES=("N","E","S","W","-") 标签置换)
D4_LABEL_MAPS: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4),  # e: 恒等
    (3, 0, 1, 2, 4),  # r90 (逆时针 90°): N->W, E->N, S->E, W->S
    (2, 3, 0, 1, 4),  # r180: N->S, E->W, S->N, W->E
    (1, 2, 3, 0, 4),  # r270 (顺时针 90°): N->E, E->S, S->W, W->N
    (0, 3, 2, 1, 4),  # fh (水平翻转): E<->W
    (2, 1, 0, 3, 4),  # fv (垂直翻转): N<->S
    (3, 2, 1, 0, 4),  # fd (主对角转置): N<->W, E<->S
    (1, 0, 3, 2, 4),  # fa (反对角转置): N<->E, S<->W
)


def apply_d4_batch(
    boards: torch.Tensor,
    mem: torch.Tensor | None,
    r: torch.Tensor,
    c: torch.Tensor,
    y: torch.Tensor,
    op_idx: int,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor]:
    """对同尺寸批次 `(boards, mem, r, c, y)` 施加第 `op_idx` 个 D4 二面体群变换。"""
    if op_idx == 0:
        return boards, mem, r, c, y
    _, _, h, w = boards.shape
    if op_idx == 1:
        boards = torch.rot90(boards, 1, dims=(-2, -1))
        if mem is not None:
            mem = torch.rot90(mem, 1, dims=(-2, -1))
        r_new, c_new = (w - 1) - c, r
    elif op_idx == 2:
        boards = torch.rot90(boards, 2, dims=(-2, -1))
        if mem is not None:
            mem = torch.rot90(mem, 2, dims=(-2, -1))
        r_new, c_new = (h - 1) - r, (w - 1) - c
    elif op_idx == 3:
        boards = torch.rot90(boards, 3, dims=(-2, -1))
        if mem is not None:
            mem = torch.rot90(mem, 3, dims=(-2, -1))
        r_new, c_new = c, (h - 1) - r
    elif op_idx == 4:
        boards = torch.flip(boards, dims=(-1,))
        if mem is not None:
            mem = torch.flip(mem, dims=(-1,))
        r_new, c_new = r, (w - 1) - c
    elif op_idx == 5:
        boards = torch.flip(boards, dims=(-2,))
        if mem is not None:
            mem = torch.flip(mem, dims=(-2,))
        r_new, c_new = (h - 1) - r, c
    elif op_idx == 6:
        boards = boards.transpose(-2, -1).contiguous()
        if mem is not None:
            mem = mem.transpose(-2, -1).contiguous()
        r_new, c_new = c, r
    elif op_idx == 7:
        boards = torch.flip(boards, dims=(-2, -1)).transpose(-2, -1).contiguous()
        if mem is not None:
            mem = torch.flip(mem, dims=(-2, -1)).transpose(-2, -1).contiguous()
        r_new, c_new = (w - 1) - c, (h - 1) - r
    else:
        raise ValueError(f"非法的 D4 变换编号: {op_idx}")

    perm = torch.tensor(D4_LABEL_MAPS[op_idx], dtype=torch.long, device=y.device)
    return boards, mem, r_new, c_new, perm[y]


def device() -> torch.device:
    """Apple 芯片上使用 MPS，这也是本仓库的开发环境。"""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


SIZE_RE = re.compile(rb'"size":\[(\d+),(\d+)\]')
KEY_RE = re.compile(rb'"k"\s*:\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]')


class Rows:
    """将原始文本行作为数据集，按批次解析。

    以原始字节（bytes）而非解析后的字典形式持有，这不是微观优化：250,000 条观测数据
    约为 150 MB 文本行，但若全部作为 Python 对象加载，在 16GB 内存的机器上将占用约 1GB 内存。
    在加载时通过正则表达式提取棋盘尺寸，以便在不解析完整 JSON 的情况下按尺寸分组，
    一个大小为 32 的批次只需执行 32 次 `json.loads` —— 相比后续的卷积计算，开销微不足道。
    """

    def __init__(self, path: Path):
        self.lines: list[bytes] = []
        self.sizes: list[tuple[int, int]] = []
        self.keys: list[tuple[int, int, int] | None] = []
        self.sample_weights: np.ndarray | None = None
        self.wavefront_mem_zlib: list[bytes] | None = None
        self.wavefront_planes: int = 0
        with gzip.open(path, "rb") as f:
            self.header = json.loads(f.readline())
            try:
                for line in f:
                    m = SIZE_RE.search(line)
                    if not m or not line.endswith(b"\n"):
                        continue
                    self.lines.append(line)
                    self.sizes.append((int(m.group(1)), int(m.group(2))))
                    km = KEY_RE.search(line)
                    if km:
                        self.keys.append((int(km.group(1)), int(km.group(2)), int(km.group(3))))
                    else:
                        self.keys.append(None)
            except EOFError:
                # 采集中途停止会导致 gzip 流末尾不完整：已完整写入的部分是合法数据集，
                # 而破损的最后一行直接丢弃。
                pass

    def __len__(self) -> int:
        return len(self.lines)

    def parse(self, i: int) -> dict:
        return json.loads(self.lines[i])


def episode_split_indices(rows: Rows, holdout: float, rng: random.Random) -> tuple[list[int], list[int]]:
    """按对局编号 `ep` 分组划分训练集与留出验证集，杜绝同一局相邻回合跨集泄漏。"""
    groups: dict[int, list[int]] = {}
    for idx in range(len(rows)):
        k = rows.keys[idx] if idx < len(rows.keys) else None
        # 若合成单测数据缺少 `k`，退化为单行独立分组并确保与真实对局不冲突
        gkey = int(k[0]) if k is not None else -(idx + 1)
        groups.setdefault(gkey, []).append(idx)

    group_ids = list(groups.keys())
    rng.shuffle(group_ids)
    if holdout <= 0.0 or len(group_ids) <= 1:
        train_idx = [i for g in group_ids for i in groups[g]]
        return train_idx, []

    n_val = max(1, min(len(group_ids) - 1, int(round(len(group_ids) * holdout))))
    val_groups = group_ids[-n_val:]
    train_groups = group_ids[:-n_val]
    train_idx = [i for g in train_groups for i in groups[g]]
    val_idx = [i for g in val_groups for i in groups[g]]
    return train_idx, val_idx


def precompute_wavefront_memory(rows: Rows, step_fn, mem_planes: int) -> list[bytes]:
    """按 `(ep, seat)` 时序从 t=0 全零起点因果推演 exact `int8` wavefront 记忆状态，并 zlib 压缩存储。"""
    if len(rows) == 0:
        return []
    by_seat: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for idx, k in enumerate(rows.keys):
        if k is None:
            raise SystemExit("wavefront 记忆预计算要求数据行携带 k=[ep, seat, turn]")
        by_seat.setdefault((int(k[0]), int(k[1])), []).append((int(k[2]), idx))

    # 按棋盘尺寸与连续序列分段聚合，以批次形式推演减少 Python/PyTorch 调度开销
    seqs_by_size: dict[tuple[int, int], list[list[int]]] = {}
    for items in by_seat.values():
        items.sort()
        run = [items[0][1]]
        for (t0, _), (t1, j) in zip(items, items[1:]):
            if t1 == t0 + 1:
                run.append(j)
            else:
                seqs_by_size.setdefault(rows.sizes[run[0]], []).append(run)
                run = [j]
        seqs_by_size.setdefault(rows.sizes[run[0]], []).append(run)

    out_zlib: list[bytes | None] = [None] * len(rows)
    with torch.no_grad():
        for (h, w), seq_list in seqs_by_size.items():
            seq_list.sort(key=len, reverse=True)
            # 分块批量推进，限制峰值张量显存/内存占用
            chunk_cap = 128
            for start in range(0, len(seq_list), chunk_cap):
                seqs = seq_list[start : start + chunk_cap]
                max_len = len(seqs[0])
                mem = torch.zeros((len(seqs), mem_planes, h, w), dtype=torch.int8)
                for t in range(max_len):
                    live = [s[t] for s in seqs if t < len(s)]
                    if len(live) < mem.shape[0]:
                        mem = mem[: len(live)]
                    mem_np = mem.numpy()
                    for j, ridx in enumerate(live):
                        out_zlib[ridx] = zlib.compress(mem_np[j].tobytes(), level=1)
                    if t + 1 < max_len:
                        boards_np = np.concatenate([encode(rows.parse(ridx)["o"]) for ridx in live], axis=0)
                        boards_t = torch.from_numpy(boards_np)
                        mem = step_fn(boards_t, mem).to(torch.int8).cpu()

    if any(x is None for x in out_zlib):
        raise RuntimeError("precompute_wavefront_memory 未覆盖全部数据行")
    return [x for x in out_zlib if x is not None]


def load_sample_weights(rows: Rows, sample_weight_key: str | None) -> np.ndarray | None:
    if sample_weight_key is None or len(rows) == 0:
        return None
    weights = np.empty(len(rows), dtype=np.float32)
    for idx in range(len(rows)):
        w_f = float(rows.parse(idx).get(sample_weight_key, 1.0))
        if not math.isfinite(w_f) or w_f <= 0.0:
            raise ValueError(f"第 {idx} 行的样本权重无效: {w_f!r}")
        weights[idx] = np.float32(w_f)
    return weights


def batches(rows: Rows, indices: list[int], size: int, rng: random.Random, shuffle: bool = True):
    """按棋盘尺寸分组的批次生成器。

    按尺寸分组并非图省事：棋盘有多种尺寸，单个张量无法同时容纳两种尺寸。
    打乱操作在每个尺寸组内部进行，因此每个批次始终保持规整，同时每个 epoch 仍能交错遍历不同尺寸组。
    """
    by_size: dict[tuple[int, int], list[int]] = {}
    for i in indices:
        by_size.setdefault(rows.sizes[i], []).append(i)

    chunks = []
    for group in by_size.values():
        if shuffle:
            rng.shuffle(group)
        chunks += [group[i : i + size] for i in range(0, len(group), size)]
    if shuffle:
        rng.shuffle(chunks)
    return chunks


_FORK_CTX: tuple | None = None


def _prepare_batch_np(
    rows: Rows,
    batch: list[int],
    memory: bool | str = False,
    board_balance: str = "none",
    return_weights: bool = False,
):
    parsed = [rows.parse(i) for i in batch]
    boards = np.concatenate([encode(r["o"]) for r in parsed], axis=0)
    if not memory:
        mem_np = None
    elif memory == "wavefront" or rows.wavefront_mem_zlib is not None:
        if rows.wavefront_mem_zlib is None:
            raise RuntimeError("启用 wavefront 记忆时必须先调用 precompute_wavefront_memory")
        mem_list = []
        c_mem = int(rows.wavefront_planes)
        for idx, r in zip(batch, parsed):
            h, w = int(r["o"]["size"][0]), int(r["o"]["size"][1])
            raw = zlib.decompress(rows.wavefront_mem_zlib[idx])
            arr = np.frombuffer(raw, dtype=np.int8).reshape(1, c_mem, h, w).copy()
            mem_list.append(arr)
        mem_np = np.concatenate(mem_list, axis=0)
    else:
        mem_np = np.concatenate([encode_memory(r.get("m"), r["o"]["size"]) for r in parsed], axis=0)

    need_weights = bool(return_weights) or (rows.sample_weights is not None) or (board_balance != "none")
    b_idx, rr, cc, yy = [], [], [], []
    ww = [] if need_weights else None
    for i, (idx, r) in enumerate(zip(batch, parsed)):
        n_ants = len(r["o"]["mine"])
        row_w = float(rows.sample_weights[idx]) if rows.sample_weights is not None else 1.0
        if board_balance == "sqrt" and n_ants > 0:
            ant_w = row_w / math.sqrt(float(n_ants))
        elif board_balance == "inv" and n_ants > 0:
            ant_w = row_w / float(n_ants)
        else:
            ant_w = row_w
        for (row, col), ch in zip(r["o"]["mine"], r["a"]):
            b_idx.append(i)
            rr.append(row)
            cc.append(col)
            yy.append(MOVE_INDEX.get(ch, MOVE_INDEX["-"]))
            if ww is not None:
                ww.append(ant_w)
    base = (
        boards,
        mem_np,
        np.asarray(b_idx, dtype=np.int64),
        np.asarray(rr, dtype=np.int64),
        np.asarray(cc, dtype=np.int64),
        np.asarray(yy, dtype=np.int64),
    )
    if ww is not None:
        return base + (np.asarray(ww, dtype=np.float32),)
    return base


def _prepare_fork_batch_np(batch: list[int]):
    if _FORK_CTX is None:
        raise RuntimeError("_FORK_CTX 未初始化")
    rows = _FORK_CTX[0]
    memory = _FORK_CTX[1]
    board_balance = _FORK_CTX[2] if len(_FORK_CTX) >= 3 else "none"
    return_weights = bool(_FORK_CTX[3]) if len(_FORK_CTX) >= 4 else False
    return _prepare_batch_np(rows, batch, memory=memory, board_balance=board_balance, return_weights=return_weights)


def _prepare_cpu_batch(
    rows: Rows,
    batch: list[int],
    memory: bool | str = False,
    board_balance: str = "none",
    return_weights: bool = False,
):
    out = _prepare_batch_np(rows, batch, memory=memory, board_balance=board_balance, return_weights=return_weights)
    boards, mem_np, b_np, r_np, c_np, y_np = out[:6]
    res = (
        torch.from_numpy(boards),
        torch.from_numpy(mem_np) if mem_np is not None else None,
        torch.from_numpy(b_np),
        torch.from_numpy(r_np),
        torch.from_numpy(c_np),
        torch.from_numpy(y_np),
    )
    if len(out) == 7:
        return res + (torch.from_numpy(out[6]),)
    return res


def tensors(rows: Rows, batch: list[int], dev: torch.device, memory: bool | str = False):
    """将一个批次转换为 `(boards, memory, sample, row, col, label)`，在其中所有蚂蚁上展开展平。
    除非显式要求，否则 `memory` 为 None：各行对应座位记录的记忆状态，作为计算图的 `memory_in`。"""
    boards_t, mem_t, b_t, r_t, c_t, y_t = _prepare_cpu_batch(rows, batch, memory)
    return (
        boards_t.to(dev),
        mem_t.to(dev) if mem_t is not None else None,
        b_t.to(dev),
        r_t.to(dev),
        c_t.to(dev),
        y_t.to(dev),
    )


def ant_logits(policy: torch.Tensor, b, r, c) -> torch.Tensor:
    """将 `[batch, moves, rows, cols]` 在有蚂蚁的单元格处下投影为 `[ants, moves]`。

    这与适配器的 `out` 程序通过 `tb.gather` 执行的投影完全相同，这也正是重点所在：
    此处训练的优化目标，正是实际对局中决定移动意图的物理量。
    """
    return policy[b, :, r, c]


def _prefetched_batches(
    rows: Rows,
    chunks: list[list[int]],
    memory: bool | str,
    workers: int = 6,
    prefetch: int = 12,
    board_balance: str = "none",
    return_weights: bool = False,
):
    if not chunks:
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        q = deque()
        it = iter(chunks)
        for _ in range(min(prefetch, len(chunks))):
            b = next(it, None)
            if b is not None:
                q.append(
                    pool.submit(
                        _prepare_cpu_batch,
                        rows,
                        b,
                        memory,
                        board_balance=board_balance,
                        return_weights=return_weights,
                    )
                )
        while q:
            fut = q.popleft()
            nxt = next(it, None)
            if nxt is not None:
                q.append(
                    pool.submit(
                        _prepare_cpu_batch,
                        rows,
                        nxt,
                        memory,
                        board_balance=board_balance,
                        return_weights=return_weights,
                    )
                )
            yield fut.result()


def _bounded_mp_batches(mp_pool, chunks: list[list[int]], max_in_flight: int = 12):
    """通过有界滑窗提交 fork 进程池批次任务，防止生产者超前堆积撑爆宿主机内存。"""
    if not chunks:
        return
    q: deque = deque()
    it = iter(chunks)
    cap = max(1, int(max_in_flight))
    for _ in range(min(cap, len(chunks))):
        b = next(it, None)
        if b is not None:
            q.append(mp_pool.apply_async(_prepare_fork_batch_np, (b,)))
    while q:
        fut = q.popleft()
        item = fut.get()
        nxt = next(it, None)
        if nxt is not None:
            q.append(mp_pool.apply_async(_prepare_fork_batch_np, (nxt,)))
        yield tuple(torch.from_numpy(arr) if arr is not None else None for arr in item)


class ModelEMA:
    """参数指数移动平均器（EMA），用于平滑验证与最终导出权重。"""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().clone().float() for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            if v.is_floating_point():
                s.mul_(d).add_(v.detach().float(), alpha=1.0 - d)
            else:
                s.copy_(v.detach())

    @contextlib.contextmanager
    def average_scope(self, model: torch.nn.Module):
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict({k: v.to(backup[k].dtype) for k, v in self.shadow.items()})
        try:
            yield
        finally:
            model.load_state_dict(backup)


def run_epoch(
    model,
    rows,
    chunks,
    dev,
    opt=None,
    memory: bool | str = False,
    sched=None,
    ema: ModelEMA | None = None,
    augment_d4: bool = False,
    aug_rng: random.Random | None = None,
    board_balance: str = "none",
    mp_pool=None,
    amp: bool = False,
    val_cache: list | None = None,
) -> tuple[float, float, int]:
    train = opt is not None
    model.train(train)
    use_weights = (rows.sample_weights is not None) or (board_balance != "none")
    total_loss_t = torch.zeros((), device=dev, dtype=torch.float64)
    total_weight_t = torch.zeros((), device=dev, dtype=torch.float64)
    correct_t = torch.zeros((), device=dev, dtype=torch.int64)
    seen = 0
    # 默认全程使用 fp32 训练与验证，避免 bfloat16 7 位尾数引起的势能/量化漂移
    use_amp = bool(amp) and dev.type == "cuda" and torch.cuda.is_bf16_supported()
    has_forward_raw = hasattr(model, "forward_raw")

    if not train and val_cache is not None and len(val_cache) > 0:
        batch_iter = iter(val_cache)
    elif mp_pool is not None:
        batch_iter = _bounded_mp_batches(mp_pool, chunks, max_in_flight=12)
    else:
        batch_iter = _prefetched_batches(
            rows,
            chunks,
            memory,
            board_balance=board_balance,
            return_weights=use_weights,
        )

    fill_cache = (not train) and (val_cache is not None) and (len(val_cache) == 0)

    for batch_tuple in batch_iter:
        if fill_cache:
            val_cache.append(batch_tuple)
        if len(batch_tuple) == 7:
            boards_cpu, mem_cpu, b_cpu, r_cpu, c_cpu, y_cpu, w_cpu = batch_tuple
        else:
            boards_cpu, mem_cpu, b_cpu, r_cpu, c_cpu, y_cpu = batch_tuple
            w_cpu = None
        if y_cpu.numel() == 0:
            continue
        boards = boards_cpu.to(dev, non_blocking=True)
        mem = mem_cpu.to(dev, non_blocking=True) if mem_cpu is not None else None
        b = b_cpu.to(dev, non_blocking=True)
        r = r_cpu.to(dev, non_blocking=True)
        c = c_cpu.to(dev, non_blocking=True)
        y = y_cpu.to(dev, non_blocking=True)
        w = w_cpu.to(dev, non_blocking=True) if w_cpu is not None else None

        if train and augment_d4:
            op_idx = aug_rng.randrange(len(D4_LABEL_MAPS)) if aug_rng is not None else random.randrange(len(D4_LABEL_MAPS))
            boards, mem, r, c, y = apply_d4_batch(boards, mem, r, c, y, op_idx)

        with torch.set_grad_enabled(train):
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                if has_forward_raw:
                    policy = model.forward_raw(boards, mem)[0]
                elif memory:
                    policy = model(boards, mem)[0]
                else:
                    policy = model(boards)
                logits = ant_logits(policy, b, r, c).float()
                if w is not None:
                    per_ant = F.cross_entropy(logits, y, reduction="none")
                    w_f = w.float()
                    loss = (per_ant * w_f).sum() / w_f.sum().clamp(min=1e-12)
                else:
                    per_ant = None
                    w_f = None
                    loss = F.cross_entropy(logits, y)
            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                # 存活蚂蚁数在 1 到 180 之间浮动，因此批次的梯度尺度也随之大幅波动。
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if sched is not None:
                    sched.step()
                if ema is not None:
                    ema.update(model)
        n = y.numel()
        if per_ant is not None and w_f is not None:
            total_loss_t += (per_ant.detach().double() * w_f.double()).sum()
            total_weight_t += w_f.double().sum()
        else:
            total_loss_t += loss.detach().double() * n
            total_weight_t += n
        correct_t += (logits.argmax(1) == y).sum()
        seen += n
    if seen == 0:
        return 0.0, 0.0, 0
    return float(total_loss_t.item()) / max(float(total_weight_t.item()), 1e-12), int(correct_t.item()) / seen, seen


def override(spec: dict, args) -> dict:
    """获取规格条目，并用命令行指定的任何参数进行覆盖。"""
    spec = dict(spec)
    for key in ("arch", "channels", "blocks"):
        value = getattr(args, key, None)
        if value is not None:
            spec[key] = value
    # `percell`、`trunk` 和 `res_trunk` 不接受 stride 参数；若残留该参数，会在构造函数中报错。
    if spec.get("arch") in ("trunk", "percell", "res_trunk"):
        spec.pop("stride", None)
    return spec


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="将指定规格等级的网络拟合到教师策略动作的行为克隆训练器。")
    ap.add_argument("--class", dest="cls", required=True,
                    help="规格等级名称，如 nano, micro 等（见 classes.toml）")
    # 变体是命令行参数，而非第二张静态表：运行的 history.json 与模型卡片都会记录实际构建的内容，这才是关键记录。
    ap.add_argument("--arch", default=None, help="覆盖该规格的默认网络架构（trunk/encdec/percell/res_trunk）")
    ap.add_argument("--channels", type=int, default=None)
    ap.add_argument("--blocks", type=int, default=None)
    ap.add_argument("--memory", nargs="?", const="where", default=False,
                    help="携带记忆模式：where（默认标志值）、max、learned 或 wavefront")
    ap.add_argument("--data", type=Path, default=Path("data/teacher.jsonl.gz"))
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--holdout", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--init-weights", type=Path, default=None, help="可选初始检查点权重路径，用于 DAgger 迭代间热启动")
    ap.add_argument("--augment-d4", action="store_true", help="启用 D4 二面体环面 8 重对称增强")
    ap.add_argument("--ema-decay", type=float, default=0.999, help="模型参数 EMA 衰减率（0 表示关闭）")
    ap.add_argument("--warmup-frac", type=float, default=0.05, help="Step 级线性预热占比（默认 0.05）")
    ap.add_argument("--board-balance", choices=["none", "sqrt", "inv"], default="none",
                    help="棋盘蚁数均衡加权方式：none（逐蚁均等）、sqrt 或 inv")
    ap.add_argument("--sample-weight-key", default=None, help="可选样本权重字段名")
    ap.add_argument("--workers", type=int, default=6, help="fork 进程池数据预处理工作进程数（0 表示退回线程池）")
    ap.add_argument("--amp", action="store_true", help="可选开启 CUDA bfloat16 混合精度（默认关闭以保持 fp32 精度）")
    return ap


def main(argv: list[str] | None = None) -> None:
    global _FORK_CTX
    ap = build_parser()
    argv = sys.argv[1:] if argv is None else argv
    a = ap.parse_args(argv)

    memory_arg = a.memory if a.memory else False
    if isinstance(memory_arg, str) and memory_arg.lower() in ("none", "false", "0"):
        memory_arg = False

    rows = Rows(a.data)
    header = rows.header
    if memory_arg:
        hdr_mem = header.get("memory") or []
        if memory_arg in ("where", "max", "learned"):
            if hdr_mem != [m.name for m in MEMORY] and not all(m.name in hdr_mem for m in MEMORY):
                raise SystemExit(
                    f"{a.data} carries {hdr_mem or 'no'} remembered state and --memory needs "
                    f"{[m.name for m in MEMORY]}: collect it again (`python -m tb_baselines.collect`)"
                )
        elif memory_arg == "wavefront":
            if not all(k in hdr_mem for k in ("food_seen", "hill_foe_seen")):
                raise SystemExit(
                    f"{a.data} carries {hdr_mem or 'no'} remembered state and --memory wavefront needs "
                    f"['food_seen', 'hill_foe_seen']: collect it again"
                )
        else:
            raise ValueError(f"未知 memory 模式: {memory_arg!r}")
        if not header.get("teacher_remembers"):
            raise SystemExit(
                f"{a.data} was collected from a teacher that does not remember, so --memory would train "
                f"on labels that never read the memory: collect it again with "
                f"`python -m tb_baselines.collect --remember`"
            )

    rows.sample_weights = load_sample_weights(rows, a.sample_weight_key)
    spec = override(classes()[a.cls], a)

    # 若启用 ONNX 原生 wavefront 记忆，在 fork 之前于 CPU 因果预计算精确 int8 记忆轨迹
    if memory_arg == "wavefront":
        cpu_wf_model = nets.build(spec, memory="wavefront").eval()
        wf_planes = int(getattr(cpu_wf_model, "memory_planes", 6))
        rows.wavefront_planes = wf_planes
        rows.wavefront_mem_zlib = precompute_wavefront_memory(rows, cpu_wf_model.step_memory_i8, wf_planes)
        del cpu_wf_model

    mp_pool = None
    use_weights = (rows.sample_weights is not None) or (a.board_balance != "none")
    if a.workers > 0 and os.name == "posix" and len(rows) >= 1000 and not torch.cuda.is_initialized():
        _FORK_CTX = (rows, memory_arg, a.board_balance, use_weights)
        mp_pool = mp.get_context("fork").Pool(processes=a.workers)

    try:
        torch.manual_seed(a.seed)
        rng = random.Random(a.seed)
        aug_rng = random.Random(a.seed + 1337)
        dev = device()

        train_idx, val_idx = episode_split_indices(rows, a.holdout, rng)

        model = nets.build(spec, memory=memory_arg).to(dev)
        if a.init_weights is not None:
            if not a.init_weights.exists():
                raise FileNotFoundError(f"指定的初始检查点权重文件不存在: {a.init_weights}")
            ckpt = torch.load(a.init_weights, map_location=dev, weights_only=True)
            state_dict = ckpt["trunk"] if (isinstance(ckpt, dict) and "trunk" in ckpt) else ckpt
            model.load_state_dict(state_dict)

        b = budget(a.cls)
        print(f"{a.cls}: {nets.policy_params(model):,} parameters "
            f"(budget about {b['params_at_target']:,}), {dev.type}")
        print(f"data: {len(train_idx):,} train / {len(val_idx):,} held out (episode-grouped), "
            f"engine {header['engine_digest'][:20]}")

        decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
        nodecay_params = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
        opt = torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": 1e-4},
                {"params": nodecay_params, "weight_decay": 0.0},
            ],
            lr=a.lr,
        )
        steps_per_epoch = max(1, len(batches(rows, train_idx, a.batch, random.Random(a.seed), shuffle=False)))
        total_steps = max(1, steps_per_epoch * max(a.epochs, 1))
        warmup_steps = max(1, int(round(float(a.warmup_frac) * total_steps))) if (a.warmup_frac > 0.0 and total_steps >= 10) else 0

        def _lr_lambda(step_idx: int) -> float:
            if warmup_steps > 0 and step_idx < warmup_steps:
                return 0.05 + 0.95 * float(step_idx + 1) / float(warmup_steps)
            progress = min(1.0, float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps)))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
        ema = ModelEMA(model, decay=a.ema_decay) if (a.ema_decay is not None and float(a.ema_decay) > 0.0) else None
        val_chunks = batches(rows, val_idx, a.batch, rng, shuffle=False)
        # 仅在小型验证集上常驻缓存，避免数十万行训练时占用数 GB 宿主机内存
        val_cache: list | None = [] if len(val_idx) <= 2048 else None

        saved_mem = True if memory_arg == "where" else memory_arg
        suffix = f"-bc-{memory_arg}" if memory_arg else "-bc"
        out = a.out or Path("runs") / f"{a.cls}{suffix}"
        out.mkdir(parents=True, exist_ok=True)
        best = float("inf")
        history = []

        for epoch in range(1, a.epochs + 1):
            t0 = time.time()
            chunks = batches(rows, train_idx, a.batch, rng)
            tl, ta, n = run_epoch(
                model,
                rows,
                chunks,
                dev,
                opt=opt,
                memory=memory_arg,
                sched=sched,
                ema=ema,
                augment_d4=bool(a.augment_d4),
                aug_rng=aug_rng,
                board_balance=a.board_balance,
                mp_pool=mp_pool,
                amp=bool(a.amp),
            )
            if ema is not None:
                with ema.average_scope(model):
                    vl, va, vn = run_epoch(
                        model,
                        rows,
                        val_chunks,
                        dev,
                        memory=memory_arg,
                        board_balance=a.board_balance,
                        mp_pool=mp_pool,
                        amp=bool(a.amp),
                        val_cache=val_cache,
                    )
            else:
                vl, va, vn = run_epoch(
                    model,
                    rows,
                    val_chunks,
                    dev,
                    memory=memory_arg,
                    board_balance=a.board_balance,
                    mp_pool=mp_pool,
                    amp=bool(a.amp),
                    val_cache=val_cache,
                )
            took = time.time() - t0
            print(f"  epoch {epoch}/{a.epochs}  train {tl:.4f} / {ta:.1%}   "
                f"held out {vl:.4f} / {va:.1%}   {n:,} ants  {took:.0f}s")
            history.append({"epoch": epoch, "train_loss": tl, "train_acc": ta,
                            "val_loss": vl, "val_acc": va, "seconds": round(took, 1)})
            select_metric = vl if vn > 0 else tl
            if select_metric < best:
                best = select_metric
                if ema is not None:
                    with ema.average_scope(model):
                        ckpt_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                else:
                    ckpt_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                torch.save({
                    "trunk": ckpt_state,
                    "class": a.cls,
                    "arch": spec["arch"],
                    "spec": spec,
                    "memory": saved_mem,
                    "augment_d4": bool(a.augment_d4),
                    "board_balance": a.board_balance,
                    "ema_decay": float(a.ema_decay),
                    "engine_digest": header["engine_digest"],
                }, out / "best.pt")

        (out / "history.json").write_text(json.dumps(
            {"class": a.cls, "method": "bc", "arch": spec["arch"], "spec": spec, "memory": saved_mem,
            "augment_d4": bool(a.augment_d4), "board_balance": a.board_balance,
            "ema_decay": float(a.ema_decay), "warmup_frac": float(a.warmup_frac),
            "data": str(a.data), "seed": a.seed, "command": command("tb_baselines.train.bc", argv),
            "epochs": history,
            "engine_digest": header["engine_digest"], "device": dev.type}, indent=2) + "\n")
        print(f"  -> {out / 'best.pt'}  (best held-out loss {best:.4f})")
        print("  accuracy against the teacher is not strength. Play it: `python -m tb_baselines.eval`")
    finally:
        if mp_pool is not None:
            mp_pool.close()
            mp_pool.join()
        _FORK_CTX = None


if __name__ == "__main__":
    main()
