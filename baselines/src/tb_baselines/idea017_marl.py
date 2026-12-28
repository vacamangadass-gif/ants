# IDEA-017 仲裁感知多智能体强化学习核心模块：
# 1) EXP-170 四因子冻结权重执行差距分解 (M72) 与 trigger_exp173 裁决；
# 2) EXP-171 训练检查点选优审计 (final / best_train_return / best_val_match, M76)；
# 3) EXP-172 冲突与交战定向 DAgger 重标注与严格等步数/等棋盘随机对照；
# 4) EXP-173 Plackett-Luce Gumbel-Top-K 排序空间精确比率仲裁感知 PPO；
# 5) EXP-174 千回合多随机种子缩放、验证对局选优、10,000-Bootstrap CI 与 Holm-Bonferroni 检验。

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import gzip
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import threading
import zlib
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import nets
from .collect import update_explored_from_obs
from .dagger import InformationAlignmentGate, build_teacher_by_name
from .env import Env, Group, Seat, Step, orders_from_indices
from .export import budget, classes, export as export_onnx_bundle
from .planes import (
    MEMORY,
    MOVES,
    N_MOVES,
    N_PLANES,
    WAVEFRONT_N_MEMORY,
    Board,
    encode,
    encode_batch,
    remember,
)
from .train.bc import (
    ModelEMA,
    Rows,
    apply_d4_batch,
    batches as bc_batches,
    device as select_device,
    episode_split_indices,
    override as override_spec,
    run_epoch as bc_run_epoch,
)
from .train.mappo import (
    ActorCriticWithSeparateCritic,
    MAPPOTrajectory,
    RewardConfig,
    _AntIndex,
    _bucket,
    _expand_map_specs,
    _save_mappo_checkpoint,
    _step_optimizer,
    build_opponent_drivers,
    extract_privileged_vector_v2,
    gae,
    rank_quantile_outcome,
)

EXPECTED_DIGEST = "sha256:819166e7918117a1cbbd67dc042e7368a076a2dd45cea5122683983912d591e1"
MISSING = "缺失"
LIVE_SEAT_WEIGHTS: dict[int, float] = {2: 0.522, 4: 0.370, 6: 0.108}
MOVE_INDEX: dict[str, int] = {m: i for i, m in enumerate(MOVES)}
DIR_DELTAS: tuple[tuple[int, int], ...] = ((-1, 0), (0, 1), (1, 0), (0, -1), (0, 0))
COMBAT_RADIUS2 = 20
ANT_CHECKPOINTS: tuple[int, ...] = (25, 50, 100, 150, 200, 300, 500, 750, 1000)


@dataclass(frozen=True)
class BoardEntry:
    map_id: str
    path: Path
    players: int
    rows: int
    cols: int
    hills_per_seat: int
    terrain: str
    topo_hash: str


def infer_terrain_family(map_id: str, explicit_terrain: str | None = None) -> str:
    raw = (explicit_terrain or "").strip().lower()
    if not raw:
        parts = map_id.lower().split("-")
        raw = parts[1] if len(parts) >= 4 else (parts[0] if parts else "unknown")
    for fam in ("maze", "cave", "rooms", "open", "islands", "fortress", "boulders"):
        if raw.startswith(fam):
            return fam
    return raw or "unknown"


def decode_rle_mask(rle: list[int], rows: int, cols: int) -> np.ndarray:
    flat = np.zeros(rows * cols, dtype=bool)
    at = 0
    for i in range(0, len(rle) - 1, 2):
        val = int(rle[i])
        cnt = int(rle[i + 1])
        if val:
            flat[at : at + cnt] = True
        at += cnt
    return flat.reshape(rows, cols)


def _extract_water_rle(water_field: dict[str, Any] | list[int]) -> list[int]:
    return list(water_field["rle"]) if isinstance(water_field, dict) else list(water_field)


def board_topology_fingerprint(board_obj: dict[str, Any]) -> str:
    # 构造对二维环面平移与 D4 二面体变换严格不变的拓扑指纹，用于阻断同构棋盘跨集泄漏
    rows = int(board_obj["rows"])
    cols = int(board_obj["cols"])
    players = int(board_obj["players"])
    hills = board_obj["hills"]
    hills_per_seat = max(1, len(hills) // max(1, players))
    water = decode_rle_mask(_extract_water_rle(board_obj["water"]), rows, cols)
    land = ~water
    deg = (
        np.roll(land, 1, 0).astype(np.int32)
        + np.roll(land, -1, 0).astype(np.int32)
        + np.roll(land, 1, 1).astype(np.int32)
        + np.roll(land, -1, 1).astype(np.int32)
    )
    land_deg_hist = [int(np.sum(land & (deg == d))) for d in range(5)]
    water_deg_hist = [int(np.sum(water & (deg == d))) for d in range(5)]

    hill_sig: list[tuple[int, int]] = []
    for idx1, h in enumerate(hills):
        hr, hc = int(h[0]), int(h[1])
        min_other_d2 = rows * rows + cols * cols
        for idx2, h2 in enumerate(hills):
            if idx1 == idx2:
                continue
            if len(h) >= 3 and len(h2) >= 3 and int(h2[2]) == int(h[2]):
                continue
            dr = abs(hr - int(h2[0]))
            dc = abs(hc - int(h2[1]))
            dr = min(dr, rows - dr)
            dc = min(dc, cols - dc)
            d2 = dr * dr + dc * dc
            if d2 < min_other_d2:
                min_other_d2 = d2
        hill_sig.append((int(deg[hr, hc]), int(min_other_d2)))
    hill_sig.sort()

    payload = {
        "dims": sorted((rows, cols)),
        "players": players,
        "hills_per_seat": hills_per_seat,
        "water_sum": int(water.sum()),
        "land_deg_hist": land_deg_hist,
        "water_deg_hist": water_deg_hist,
        "hill_sig": hill_sig,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def load_board_entries(board_dir: Path) -> list[BoardEntry]:
    entries: list[BoardEntry] = []
    for p in sorted(board_dir.glob("*.json")):
        if p.name.startswith("_") or p.name == "manifest.json":
            continue
        obj = json.loads(p.read_text(encoding="utf-8"))
        if "players" not in obj or "hills" not in obj or "water" not in obj:
            continue
        mid = str(obj.get("id") or p.stem)
        players = int(obj["players"])
        rows = int(obj["rows"])
        cols = int(obj["cols"])
        hills_per_seat = max(1, len(obj["hills"]) // max(1, players))
        entries.append(
            BoardEntry(
                map_id=mid,
                path=p.resolve(),
                players=players,
                rows=rows,
                cols=cols,
                hills_per_seat=hills_per_seat,
                terrain=infer_terrain_family(mid),
                topo_hash=board_topology_fingerprint(obj),
            )
        )
    entries.sort(key=lambda b: (b.players, b.hills_per_seat, b.rows * b.cols, b.map_id))
    return entries


def split_heldout_val_and_blind(
    live_dir: Path,
    proc_dir: Path | None = None,
    ood_dir: Path | None = None,
    val_ratio: float = 0.5,
) -> dict[str, list[BoardEntry]]:
    # 严格按拓扑指纹去重并分组划分验证集与盲测集，保证训练集、验证集、盲测集三者互不相交
    train_hashes: set[str] = set()
    if proc_dir is not None and proc_dir.exists():
        train_hashes = {b.topo_hash for b in load_board_entries(proc_dir)}

    live_entries = [b for b in load_board_entries(live_dir) if b.topo_hash not in train_hashes]
    by_topo: dict[str, list[BoardEntry]] = defaultdict(list)
    for b in live_entries:
        by_topo[b.topo_hash].append(b)

    topo_groups = sorted(
        by_topo.values(),
        key=lambda g: (g[0].players, g[0].hills_per_seat, g[0].terrain, g[0].rows * g[0].cols, g[0].map_id),
    )

    by_stratum: dict[tuple[int, int, str], list[list[BoardEntry]]] = defaultdict(list)
    for grp in topo_groups:
        rep = grp[0]
        by_stratum[(rep.players, rep.hills_per_seat, rep.terrain)].append(grp)

    val_boards: list[BoardEntry] = []
    blind_boards: list[BoardEntry] = []
    for key in sorted(by_stratum.keys()):
        grp_list = by_stratum[key]
        for idx, grp in enumerate(grp_list):
            if len(grp_list) >= 2:
                to_val = (idx % 2 == 0)
            else:
                cur_total = len(val_boards) + len(blind_boards)
                to_val = (len(val_boards) / max(1, cur_total)) < val_ratio if cur_total > 0 else True
            if to_val:
                val_boards.extend(grp)
            else:
                blind_boards.extend(grp)

    used_hashes = train_hashes | {b.topo_hash for b in val_boards} | {b.topo_hash for b in blind_boards}
    if ood_dir is not None and ood_dir.exists():
        for b in load_board_entries(ood_dir):
            if b.topo_hash not in used_hashes and b.players in (2, 4, 6):
                blind_boards.append(b)
                used_hashes.add(b.topo_hash)

    val_hashes = {b.topo_hash for b in val_boards}
    blind_hashes = {b.topo_hash for b in blind_boards}
    assert train_hashes.isdisjoint(val_hashes), "训练集与验证集存在拓扑指纹冲突"
    assert train_hashes.isdisjoint(blind_hashes), "训练集与盲测集存在拓扑指纹冲突"
    assert val_hashes.isdisjoint(blind_hashes), "验证集与盲测集存在拓扑指纹冲突"

    val_boards.sort(key=lambda b: (b.players, b.hills_per_seat, b.rows * b.cols, b.map_id))
    blind_boards.sort(key=lambda b: (b.players, b.hills_per_seat, b.rows * b.cols, b.map_id))
    return {"val": val_boards, "blind": blind_boards}


def bootstrap_paired_ci(
    values: list[float],
    n_boot: int = 10000,
    seed: int = 20261227,
) -> dict[str, Any]:
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": MISSING, "ci95": [MISSING, MISSING], "p_two_sided": MISSING, "n_boot": n_boot}
    arr = np.asarray(values, dtype=np.float64)
    mean_v = float(arr.mean())
    if n == 1:
        return {"n": 1, "mean": mean_v, "ci95": [mean_v, mean_v], "p_two_sided": 1.0, "n_boot": n_boot}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, 2.5))
    hi = float(np.percentile(boot_means, 97.5))
    p_le0 = float(np.mean(boot_means <= 0.0))
    p_ge0 = float(np.mean(boot_means >= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_le0, p_ge0)))
    return {
        "n": n,
        "mean": round(mean_v, 6),
        "ci95": [round(lo, 6), round(hi, 6)],
        "p_two_sided": round(p_two, 6),
        "n_boot": n_boot,
    }


def holm_bonferroni(p_values: list[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank_idx, (orig_idx, p_val) in enumerate(indexed):
        scaled = min(1.0, float(p_val) * float(m - rank_idx))
        running_max = max(running_max, scaled)
        adj[orig_idx] = round(running_max, 6)
    return adj


def leave_one_family_out(board_deltas: list[tuple[str, float]]) -> dict[str, Any]:
    by_fam: dict[str, list[float]] = defaultdict(list)
    for fam, d in board_deltas:
        by_fam[fam].append(float(d))
    if not by_fam:
        return {"families": {}, "min_mean": MISSING, "max_mean": MISSING}
    all_vals = [d for _, d in board_deltas]
    total_sum = sum(all_vals)
    total_n = len(all_vals)
    lofo: dict[str, float] = {}
    for fam in sorted(by_fam.keys()):
        fam_vals = by_fam[fam]
        rem_n = total_n - len(fam_vals)
        if rem_n > 0:
            lofo[fam] = round((total_sum - sum(fam_vals)) / float(rem_n), 6)
    return {
        "families": lofo,
        "min_mean": min(lofo.values()) if lofo else MISSING,
        "max_mean": max(lofo.values()) if lofo else MISSING,
    }


def load_wavefront_actor(
    weights_path: Path,
    dev: torch.device,
    stay_logit_bias: float = 0.0,
    arbitrate_rounds: int = 3,
    stay_detour_bias: float = 6.0,
) -> tuple[nn.Module, dict[str, Any]]:
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
    spec = dict(ckpt["spec"]) if isinstance(ckpt, dict) and "spec" in ckpt else dict(classes()["micro"])
    if spec.get("arch") in ("trunk", "percell", "res_trunk"):
        spec.pop("stride", None)
    mem_mode = ckpt.get("memory", "wavefront") if isinstance(ckpt, dict) else "wavefront"
    if mem_mode is True:
        mem_mode = "where"
    elif mem_mode is False:
        mem_mode = "none"
    model = nets.build(spec, memory=mem_mode).to(dev)
    state_dict = ckpt["trunk"] if (isinstance(ckpt, dict) and "trunk" in ckpt) else ckpt
    model.load_state_dict(state_dict)
    if hasattr(model, "arbitrate_rounds"):
        model.arbitrate_rounds = int(arbitrate_rounds)
    if hasattr(model, "stay_detour_bias"):
        model.stay_detour_bias = float(stay_detour_bias)
    if stay_logit_bias != 0.0:
        base_head = getattr(getattr(model, "trunk", model), "head", None)
        if base_head is None or getattr(base_head, "bias", None) is None or base_head.bias.shape[0] <= 4:
            raise ValueError("当前模型主干不包含可校准的 head.bias[4]")
        with torch.no_grad():
            base_head.bias[4] += float(stay_logit_bias)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    meta = {
        "spec": spec,
        "memory_mode": mem_mode,
        "ckpt_metrics": ckpt.get("metrics") if isinstance(ckpt, dict) else None,
    }
    return model, meta


def compute_legal_action_mask(board: torch.Tensor) -> torch.Tensor:
    # 与 nets.apply_board_action_masks 严格一致地构造 [B, 5, H, W] 合法动作布尔掩码
    water_or_food = (board[:, 3:4] != 0) | (board[:, 2:3] != 0)
    b_n, b_e, b_s, b_w = nets._shift_4nbr_outgoing(water_or_food.float())
    blocked_dirs = torch.cat([b_n > 0.5, b_e > 0.5, b_s > 0.5, b_w > 0.5], dim=1)
    stay_ok = torch.ones_like(water_or_food, dtype=torch.bool)
    return torch.cat([~blocked_dirs, stay_ok], dim=1)


def _sample_categorical(probs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = probs.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    cdf = np.cumsum(probs, axis=1)
    u = rng.random(n) * cdf[:, -1]
    return np.minimum((cdf <= u[:, None]).sum(axis=1), N_MOVES - 1)


def _raw_head_logits(actor: nn.Module, board: torch.Tensor, mem_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # 返回 (unmasked_head_logits, masked_raw_logits, mem_next)
    if hasattr(actor, "step_memory_i8"):
        mem_next = actor.step_memory_i8(board, mem_in)
        mem_in_trunk = torch.cat([mem_next[:, 0:2].float(), mem_next[:, 2:6].float() / 127.0], dim=1)
        feat = actor.trunk.features(torch.cat([board.float(), mem_in_trunk], dim=1))
        unmasked = actor.trunk.head(feat)
        masked = nets.apply_board_action_masks(unmasked, board)
        return unmasked, masked, mem_next
    out = actor(board, mem_in)
    logits, mem_next = (out[0], out[1]) if isinstance(out, tuple) else (out, mem_in)
    return logits, logits, mem_next


def _count_same_target_friendly_collisions(
    pts: np.ndarray,
    picks: np.ndarray,
    water_mask: np.ndarray,
    food_mask: np.ndarray,
    rows: int,
    cols: int,
) -> tuple[int, int]:
    # 依据 engine/src/turn.rs:94-126 精确计算因己方多蚁移入同一非水/非食物格引起的碰撞蚂蚁数与碰撞格数
    if len(pts) < 2:
        return 0, 0
    occ: dict[int, int] = defaultdict(int)
    for idx in range(len(pts)):
        r = int(pts[idx, 0])
        c = int(pts[idx, 1])
        dr, dc = DIR_DELTAS[int(picks[idx])]
        nr = (r + dr) % rows
        nc = (c + dc) % cols
        if water_mask[nr, nc] or food_mask[nr, nc]:
            key = r * cols + c
        else:
            key = nr * cols + nc
        occ[key] += 1
    coll_ants = sum(cnt for cnt in occ.values() if cnt > 1)
    coll_cells = sum(1 for cnt in occ.values() if cnt > 1)
    return coll_ants, coll_cells


class _TargetFilteredEnv(Env):
    """仅对目标对局集合 (`ep < n_target` 且尚未完结) 执行特征编码，跳过波次补位对局的无效开销。"""

    def __init__(self, target_count: int, **kwargs):
        self.target_eps: set[int] = set(range(target_count))
        self._raw_seat_count: int = 0
        self._active_raw_pos: list[int] = []
        super().__init__(**kwargs)

    def _pack(self, reply: dict) -> Step:
        raw_seats = reply["seats"]
        self._raw_seat_count = len(raw_seats)
        active_pos: list[int] = []
        seats: list[Seat] = []
        for raw_i, s in enumerate(raw_seats):
            if int(s["ep"]) in self.target_eps:
                active_pos.append(raw_i)
                seats.append(Seat(ep=s["ep"], seat=s["seat"], wave=s["w"], match=s["m"], turn=s["turn"], obs=s["obs"]))
        self._active_raw_pos = active_pos

        obs = [s.obs for s in seats]
        by_size: dict[tuple[int, int], list[int]] = {}
        for i, o in enumerate(obs):
            by_size.setdefault(tuple(o["size"]), []).append(i)
        groups = [
            Group(size=size, indices=idx, boards=encode_batch([obs[i] for i in idx]))
            for size, idx in sorted(by_size.items())
        ]
        ended = [
            type("EndedItem", (), {
                "ep": e["ep"],
                "seat_count": len(e["scores"]),
                "ranks": e["ranks"],
                "scores": e["scores"],
                "reason": e["reason"],
                "turns": e["turns"],
                "map": e["map"],
                "map_id": e["map_id"],
                "seed": e["seed"],
            })()
            for e in reply["ended"]
        ]
        for e in ended:
            self.target_eps.discard(int(e.ep))
        return Step(
            seats=seats,
            groups=groups,
            scores={r["ep"]: r["scores"] for r in reply["scores"]},
            ended=ended,
            turn=reply["turn"],
            observations=obs,
        )

    def step_active(self, active_actions: list[str]) -> Step:
        full_actions = [""] * self._raw_seat_count
        for local_i, raw_i in enumerate(self._active_raw_pos):
            full_actions[raw_i] = active_actions[local_i]
        return super().step(full_actions)


@dataclass(frozen=True)
class Exp170FactorConfig:
    checkpoint_name: str
    weights_path: Path
    sampling: str
    arbitration: bool
    stay_bias_mode: str
    stay_logit_bias: float
    max_turns: int
    arbitrate_rounds: int = 3
    stay_detour_bias: float = 6.0

    @property
    def tag(self) -> str:
        arb_s = "arb_on" if self.arbitration else "arb_off"
        return f"{self.checkpoint_name}__{self.sampling}__{arb_s}__{self.stay_bias_mode}__t{self.max_turns}"


def build_exp170_factorial_grid(
    checkpoints: dict[str, tuple[Path, float]],
) -> list[Exp170FactorConfig]:
    grid: list[Exp170FactorConfig] = []
    for ckpt_name, (pt_path, cal_bias) in checkpoints.items():
        for sampling in ("softmax", "argmax"):
            for arbitration in (False, True):
                for bias_mode in ("uncal", "cal"):
                    stay_bias = 0.0 if bias_mode == "uncal" else float(cal_bias)
                    for max_turns in (500, 1000):
                        grid.append(
                            Exp170FactorConfig(
                                checkpoint_name=ckpt_name,
                                weights_path=pt_path,
                                sampling=sampling,
                                arbitration=arbitration,
                                stay_bias_mode=bias_mode,
                                stay_logit_bias=stay_bias,
                                max_turns=max_turns,
                            )
                        )
    return grid


@torch.no_grad()
def evaluate_policy_vs_opponent_env(
    focal_actor: nn.Module,
    opponent_actor: nn.Module,
    boards: list[BoardEntry],
    dev: torch.device,
    *,
    max_turns: int,
    seed_base: int,
    sampling: str = "argmax",
    arbitration: bool = True,
    arbitrate_rounds: int = 3,
    stay_detour_bias: float = 6.0,
    flips_2p: tuple[int, ...] = (0, 1),
    rotations_ms: tuple[int, ...] = (0, 1),
    collect_turn_split: bool = False,
) -> dict[str, Any]:
    # 使用 tinybrains env 对特定棋盘集执行严格同种子配对评估，返回棋盘级与总体统计
    if not boards:
        raise ValueError("evaluate_policy_vs_opponent_env 收到空棋盘列表")

    rng_seed_base = seed_base + 999
    # 按 players 分组并在 max_workers<=2 线程池内并发运行 (players, rot) 推演，GPU 前向加锁保护
    by_players: dict[int, list[BoardEntry]] = defaultdict(list)
    for b in boards:
        by_players[b.players].append(b)

    focal_mem_planes = int(getattr(focal_actor, "memory_planes", WAVEFRONT_N_MEMORY))
    opp_mem_planes = int(getattr(opponent_actor, "memory_planes", WAVEFRONT_N_MEMORY))
    gpu_lock = threading.Lock()

    tasks: list[tuple[int, list[BoardEntry], int]] = []
    for players, p_boards in sorted(by_players.items()):
        rot_list = flips_2p if players == 2 else rotations_ms
        for rot in rot_list:
            tasks.append((players, p_boards, rot))

    def _run_one_task(task: tuple[int, list[BoardEntry], int]) -> list[dict[str, Any]]:
        players, p_boards, rot = task
        rng = np.random.default_rng(rng_seed_base + players * 100 + rot)
        map_paths = [str(b.path) for b in p_boards]
        board_by_id = {b.map_id: b for b in p_boards}
        n_target = len(p_boards)
        local_records: list[dict[str, Any]] = []

        with _TargetFilteredEnv(
            target_count=n_target,
            waves=n_target,
            matches_per_wave=1,
            max_turns=max_turns,
            maps=map_paths,
            seed=seed_base,
        ) as env:
            step = env.reset()
            ended_map: dict[int, Any] = {}
            memories: dict[tuple[int, int], np.ndarray] = {}
            pos_hist: dict[tuple[int, int, int], list[tuple[int, int]]] = {}
            prev_state: dict[int, dict[str, Any]] = {}
            accum: dict[int, dict[str, Any]] = {
                ep: {
                    "all_orders": 0,
                    "hold_orders": 0,
                    "move_orders": 0,
                    "blocked_orders": 0,
                    "on_own_hill_steps": 0,
                    "on_own_hill_hold": 0,
                    "raw_illegal_orders": 0,
                    "prop_vs_arb_flips": 0,
                    "detour_flips": 0,
                    "yield_stay_flips": 0,
                    "exec_vs_prop_flips": 0,
                    "friendly_coll_ants": 0,
                    "friendly_coll_cells": 0,
                    "osc2_steps": 0,
                    "osc2_elig": 0,
                    "idle3_steps": 0,
                    "idle3_elig": 0,
                    "active_hill_razes": 0,
                    "late_hold_orders": 0,
                    "late_all_orders": 0,
                    "late_coll_ants": 0,
                    "late_osc2_steps": 0,
                    "late_osc2_elig": 0,
                    "score_at_500": MISSING,
                    "leader_at_500": MISSING,
                }
                for ep in range(n_target)
            }

            while len(ended_map) < n_target and step.seats:
                actions = [""] * len(step.seats)

                for g in step.groups:
                    h, w = g.size
                    focal_pos_list: list[int] = []
                    opp_pos_list: list[int] = []
                    for k, idx in enumerate(g.indices):
                        s = step.seats[idx]
                        if s.ep >= n_target or s.ep in ended_map:
                            continue
                        f_seat = rot % players
                        if s.seat == f_seat:
                            focal_pos_list.append(k)
                        else:
                            opp_pos_list.append(k)

                    if focal_pos_list:
                        fb_np = g.boards[focal_pos_list]
                        fm_list = []
                        for k in focal_pos_list:
                            s = step.seats[g.indices[k]]
                            key = (s.ep, s.seat)
                            m_arr = memories.get(key)
                            if m_arr is None or m_arr.shape[2:] != (h, w):
                                m_arr = np.zeros((1, focal_mem_planes, h, w), dtype=np.int8)
                            fm_list.append(m_arr)
                        fm_np = np.concatenate(fm_list, axis=0)
                        with gpu_lock:
                            fb = torch.from_numpy(fb_np).to(dev)
                            fm = torch.from_numpy(fm_np).to(dev)
                            unmasked_l, raw_l, mem_nxt = _raw_head_logits(focal_actor, fb, fm)
                            arb_l = nets.arbitrate_policy_logits(
                                raw_l,
                                fb,
                                rounds=arbitrate_rounds,
                                stay_detour_bias=stay_detour_bias,
                            )
                            exec_l = arb_l if arbitration else raw_l
                            unmasked_np = unmasked_l.detach().cpu().float().numpy()
                            raw_np = raw_l.detach().cpu().float().numpy()
                            arb_np = arb_l.detach().cpu().float().numpy()
                            exec_np = exec_l.detach().cpu().float().numpy()
                            mem_nxt_np = mem_nxt.detach().cpu().to(torch.int8).numpy()

                        for local_i, k in enumerate(focal_pos_list):
                            idx = g.indices[k]
                            s = step.seats[idx]
                            ep = s.ep
                            memories[(ep, s.seat)] = mem_nxt_np[local_i : local_i + 1].copy()
                            mine = s.obs.get("mine", [])
                            st = accum[ep]
                            if s.turn == 500 and st["score_at_500"] == MISSING:
                                sc_now = step.scores.get(ep)
                                if sc_now:
                                    st["score_at_500"] = int(sc_now[s.seat])
                                    st["leader_at_500"] = int(sc_now[s.seat] == max(sc_now))

                            prev = prev_state.get(ep)
                            if prev is not None:
                                cur_by_id = {int(aid): (int(pos[0]), int(pos[1])) for aid, pos in zip(s.obs["ids"], mine)}
                                for aid, (pr, pc, p_act) in prev["ants"].items():
                                    nxt_pos = cur_by_id.get(aid)
                                    if nxt_pos is not None and p_act in (0, 1, 2, 3) and nxt_pos == (pr, pc):
                                        st["blocked_orders"] += 1
                                if prev["prev_score"] is not None:
                                    cur_sc = (step.scores.get(ep) or [0] * players)[s.seat]
                                    ds = cur_sc - prev["prev_score"]
                                    if ds > 0:
                                        st["active_hill_razes"] += (ds + (ds % 2)) // 2

                            if not mine:
                                prev_state[ep] = {
                                    "ants": {},
                                    "prev_score": (step.scores.get(ep) or [0] * players)[s.seat],
                                }
                                continue

                            pts = np.asarray(mine, dtype=np.int64).reshape(-1, 2)
                            rr_np = pts[:, 0]
                            cc_np = pts[:, 1]
                            ant_unmasked = unmasked_np[local_i][:, rr_np, cc_np].T
                            ant_raw = raw_np[local_i][:, rr_np, cc_np].T
                            ant_arb = arb_np[local_i][:, rr_np, cc_np].T
                            ant_exec = exec_np[local_i][:, rr_np, cc_np].T

                            unmasked_arg = ant_unmasked.argmax(axis=-1)
                            raw_arg = ant_raw.argmax(axis=-1)
                            arb_arg = ant_arb.argmax(axis=-1)
                            if sampling == "argmax":
                                picks = ant_exec.argmax(axis=-1)
                            else:
                                shifted = ant_exec - ant_exec.max(axis=-1, keepdims=True)
                                exp_e = np.exp(shifted)
                                probs = exp_e / np.sum(exp_e, axis=-1, keepdims=True)
                                picks = _sample_categorical(probs, rng)

                            actions[idx] = orders_from_indices(picks, [len(mine)])[0]

                            water_mask = fb_np[local_i, 3] != 0
                            food_mask = fb_np[local_i, 2] != 0
                            own_hill_mask = fb_np[local_i, 4] != 0

                            n_ants = len(mine)
                            st["all_orders"] += n_ants
                            st["raw_illegal_orders"] += int(np.sum(unmasked_arg != raw_arg))
                            flips_arb = raw_arg != arb_arg
                            st["prop_vs_arb_flips"] += int(np.sum(flips_arb))
                            st["detour_flips"] += int(np.sum(flips_arb & (arb_arg != 4)))
                            st["yield_stay_flips"] += int(np.sum(flips_arb & (arb_arg == 4)))
                            st["exec_vs_prop_flips"] += int(np.sum(picks != raw_arg))

                            c_ants, c_cells = _count_same_target_friendly_collisions(
                                pts, picks, water_mask, food_mask, h, w
                            )
                            st["friendly_coll_ants"] += c_ants
                            st["friendly_coll_cells"] += c_cells

                            holds = picks == 4
                            st["hold_orders"] += int(np.sum(holds))
                            st["move_orders"] += int(np.sum(~holds))
                            if collect_turn_split and s.turn >= 500:
                                st["late_all_orders"] += n_ants
                                st["late_hold_orders"] += int(np.sum(holds))
                                st["late_coll_ants"] += c_ants

                            on_own = own_hill_mask[rr_np, cc_np]
                            st["on_own_hill_steps"] += int(np.sum(on_own))
                            st["on_own_hill_hold"] += int(np.sum(on_own & holds))
                            for (ar, ac), aid in zip(mine, s.obs["ids"]):
                                hk = (ep, s.seat, int(aid))
                                hist = pos_hist.setdefault(hk, [])
                                hist.append((int(ar), int(ac)))
                                if len(hist) > 3:
                                    hist.pop(0)
                                if len(hist) == 3:
                                    st["osc2_elig"] += 1
                                    st["idle3_elig"] += 1
                                    if collect_turn_split and s.turn >= 500:
                                        st["late_osc2_elig"] += 1
                                    if hist[2] == hist[0] and hist[1] != hist[0]:
                                        st["osc2_steps"] += 1
                                        if collect_turn_split and s.turn >= 500:
                                            st["late_osc2_steps"] += 1
                                    elif hist[2] == hist[1] == hist[0]:
                                        st["idle3_steps"] += 1

                            prev_state[ep] = {
                                "ants": {
                                    int(aid): (int(pos[0]), int(pos[1]), int(act))
                                    for aid, pos, act in zip(s.obs["ids"], mine, picks)
                                },
                                "prev_score": (step.scores.get(ep) or [0] * players)[s.seat],
                            }

                    if opp_pos_list:
                        ob_np = g.boards[opp_pos_list]
                        om_list = []
                        for k in opp_pos_list:
                            s = step.seats[g.indices[k]]
                            key = (s.ep, s.seat)
                            m_arr = memories.get(key)
                            if m_arr is None or m_arr.shape[2:] != (h, w):
                                m_arr = np.zeros((1, opp_mem_planes, h, w), dtype=np.int8)
                            om_list.append(m_arr)
                        om_np = np.concatenate(om_list, axis=0)
                        with gpu_lock:
                            ob = torch.from_numpy(ob_np).to(dev)
                            om = torch.from_numpy(om_np).to(dev)
                            opp_out = opponent_actor(ob, om)
                            opp_logits, opp_mem_nxt = (opp_out[0], opp_out[1]) if isinstance(opp_out, tuple) else (opp_out, om)
                            opp_l_np = opp_logits.detach().cpu().numpy()
                            opp_mem_np = opp_mem_nxt.detach().cpu().to(torch.int8).numpy()

                        for local_i, k in enumerate(opp_pos_list):
                            idx = g.indices[k]
                            s = step.seats[idx]
                            memories[(s.ep, s.seat)] = opp_mem_np[local_i : local_i + 1].copy()
                            mine = s.obs.get("mine", [])
                            if not mine:
                                continue
                            pts = np.asarray(mine, dtype=np.int64).reshape(-1, 2)
                            ant_opp = opp_l_np[local_i][:, pts[:, 0], pts[:, 1]].T
                            picks = ant_opp.argmax(axis=-1)
                            actions[idx] = orders_from_indices(picks, [len(mine)])[0]

                step = env.step_active(actions)
                for e in step.ended:
                    if e.ep < n_target and e.ep not in ended_map:
                        ended_map[e.ep] = e
                        f_seat = rot % e.seat_count
                        st = accum[e.ep]
                        for seat_i in range(e.seat_count):
                            memories.pop((e.ep, seat_i), None)
                        for hk in [k for k in pos_hist if k[0] == e.ep]:
                            pos_hist.pop(hk, None)

                        my_rank = int(e.ranks[f_seat])
                        better = sum(1 for r in e.ranks if int(r) > my_rank)
                        tied = max(0, sum(1 for r in e.ranks if int(r) == my_rank) - 1)
                        rank_pct = (better + 0.5 * tied) / max(1, e.seat_count - 1)
                        best_r = min(int(r) for r in e.ranks)
                        winners = sum(1 for r in e.ranks if int(r) == best_r)
                        bm = board_by_id.get(e.map_id)

                        prev = prev_state.pop(e.ep, None)
                        lone_credits = 0
                        if prev is not None and prev["prev_score"] is not None:
                            ds_end = int(e.scores[f_seat]) - int(prev["prev_score"])
                            if ds_end > 0:
                                n_hills = (ds_end + (ds_end % 2)) // 2
                                if e.reason == "lone_survivor":
                                    lone_credits += n_hills
                                else:
                                    st["active_hill_razes"] += n_hills

                        local_records.append({
                            "map_id": e.map_id,
                            "players": e.seat_count,
                            "hills_per_seat": bm.hills_per_seat if bm is not None else MISSING,
                            "terrain": bm.terrain if bm is not None else infer_terrain_family(e.map_id),
                            "seed": int(e.seed),
                            "focal_seat": f_seat,
                            "rot": rot,
                            "turns": int(e.turns),
                            "max_turns": max_turns,
                            "reason": e.reason,
                            "rank": my_rank,
                            "rank_pct": round(rank_pct, 6),
                            "win": bool(my_rank == best_r and winners == 1),
                            "draw": bool(my_rank == best_r and winners > 1),
                            "loss": bool(my_rank > best_r),
                            "score": int(e.scores[f_seat]),
                            "opp_mean_score": round(
                                sum(float(sc) for i, sc in enumerate(e.scores) if i != f_seat) / max(1, e.seat_count - 1),
                                4,
                            ),
                            "active_hill_razes": st["active_hill_razes"],
                            "lone_survivor_credits": lone_credits,
                            "combat_kills": MISSING,
                            "combat_deaths": MISSING,
                            "all_orders": st["all_orders"],
                            "hold_orders": st["hold_orders"],
                            "blocked_orders": st["blocked_orders"],
                            "on_own_hill_steps": st["on_own_hill_steps"],
                            "on_own_hill_hold": st["on_own_hill_hold"],
                            "raw_illegal_orders": st["raw_illegal_orders"],
                            "prop_vs_arb_flips": st["prop_vs_arb_flips"],
                            "detour_flips": st["detour_flips"],
                            "yield_stay_flips": st["yield_stay_flips"],
                            "exec_vs_prop_flips": st["exec_vs_prop_flips"],
                            "friendly_coll_ants": st["friendly_coll_ants"],
                            "friendly_coll_cells": st["friendly_coll_cells"],
                            "osc2_steps": st["osc2_steps"],
                            "osc2_elig": st["osc2_elig"],
                            "idle3_steps": st["idle3_steps"],
                            "idle3_elig": st["idle3_elig"],
                            "score_at_500": st["score_at_500"],
                            "leader_at_500": st["leader_at_500"],
                            "late_all_orders": st["late_all_orders"] if collect_turn_split else MISSING,
                            "late_hold_orders": st["late_hold_orders"] if collect_turn_split else MISSING,
                            "late_coll_ants": st["late_coll_ants"] if collect_turn_split else MISSING,
                            "late_osc2_steps": st["late_osc2_steps"] if collect_turn_split else MISSING,
                            "late_osc2_elig": st["late_osc2_elig"] if collect_turn_split else MISSING,
                        })
        return local_records

    match_records: list[dict[str, Any]] = []
    if len(tasks) <= 1:
        for t in tasks:
            match_records.extend(_run_one_task(t))
    else:
        with ThreadPoolExecutor(max_workers=2) as pool:
            for res_list in pool.map(_run_one_task, tasks):
                match_records.extend(res_list)

    return summarize_env_match_records(match_records, collect_turn_split=collect_turn_split)


def _aggregate_subset_metrics(recs: list[dict[str, Any]], collect_turn_split: bool = False) -> dict[str, Any]:
    n = len(recs)
    if n == 0:
        return {}
    all_orders = sum(int(r["all_orders"]) for r in recs)
    hold_orders = sum(int(r["hold_orders"]) for r in recs)
    own_steps = sum(int(r["on_own_hill_steps"]) for r in recs)
    own_hold = sum(int(r["on_own_hill_hold"]) for r in recs)
    coll_ants = sum(int(r["friendly_coll_ants"]) for r in recs)
    coll_cells = sum(int(r["friendly_coll_cells"]) for r in recs)
    osc2_s = sum(int(r["osc2_steps"]) for r in recs)
    osc2_e = sum(int(r["osc2_elig"]) for r in recs)
    idle3_s = sum(int(r["idle3_steps"]) for r in recs)
    idle3_e = sum(int(r["idle3_elig"]) for r in recs)
    flips_arb_vals = [int(r["prop_vs_arb_flips"]) for r in recs if r["prop_vs_arb_flips"] != MISSING]
    detour_vals = [int(r["detour_flips"]) for r in recs if r["detour_flips"] != MISSING]
    yield_vals = [int(r["yield_stay_flips"]) for r in recs if r["yield_stay_flips"] != MISSING]
    flips_exec_vals = [int(r["exec_vs_prop_flips"]) for r in recs if r["exec_vs_prop_flips"] != MISSING]
    raw_illegal_vals = [int(r["raw_illegal_orders"]) for r in recs if r["raw_illegal_orders"] != MISSING]
    blocked = sum(int(r["blocked_orders"]) for r in recs)

    out: dict[str, Any] = {
        "matches": n,
        "wins": sum(1 for r in recs if r["win"]),
        "draws": sum(1 for r in recs if r["draw"]),
        "losses": sum(1 for r in recs if r["loss"]),
        "rank_pct": round(100.0 * sum(float(r["rank_pct"]) for r in recs) / n, 4),
        "mean_score": round(sum(float(r["score"]) for r in recs) / n, 4),
        "opp_mean_score": round(sum(float(r["opp_mean_score"]) for r in recs) / n, 4),
        "mean_turns": round(sum(float(r["turns"]) for r in recs) / n, 2),
        "active_hill_razes": sum(int(r["active_hill_razes"]) for r in recs),
        "lone_survivor_credits": sum(int(r["lone_survivor_credits"]) for r in recs),
        "hold_rate": round(hold_orders / max(1, all_orders), 6),
        "on_own_hill_hold_rate": round(own_hold / max(1, own_steps), 6) if own_steps > 0 else 0.0,
        "friendly_collision_rate": round(coll_ants / max(1, all_orders), 6),
        "friendly_collisions_per_match": round(coll_ants / n, 4),
        "friendly_collision_cells": coll_cells,
        "blocked_rate": round(blocked / max(1, all_orders), 6),
        "raw_illegal_rate": round(sum(raw_illegal_vals) / max(1, all_orders), 6) if raw_illegal_vals else MISSING,
        "prop_vs_arb_flip_rate": round(sum(flips_arb_vals) / max(1, all_orders), 6) if flips_arb_vals else MISSING,
        "detour_flip_rate": round(sum(detour_vals) / max(1, all_orders), 6) if detour_vals else MISSING,
        "yield_stay_flip_rate": round(sum(yield_vals) / max(1, all_orders), 6) if yield_vals else MISSING,
        "exec_vs_prop_flip_rate": round(sum(flips_exec_vals) / max(1, all_orders), 6) if flips_exec_vals else MISSING,
        "osc2_rate": round(osc2_s / max(1, osc2_e), 6) if osc2_e > 0 else 0.0,
        "idle3_rate": round(idle3_s / max(1, idle3_e), 6) if idle3_e > 0 else 0.0,
        "over_500_turn_rate": round(sum(1 for r in recs if int(r["turns"]) > 500) / n, 4),
        "combat_kills": MISSING,
        "combat_deaths": MISSING,
    }
    if collect_turn_split:
        late_orders = sum(int(r["late_all_orders"]) for r in recs if r["late_all_orders"] != MISSING)
        late_holds = sum(int(r["late_hold_orders"]) for r in recs if r["late_hold_orders"] != MISSING)
        late_coll = sum(int(r["late_coll_ants"]) for r in recs if r["late_coll_ants"] != MISSING)
        late_osc2_s = sum(int(r["late_osc2_steps"]) for r in recs if r["late_osc2_steps"] != MISSING)
        late_osc2_e = sum(int(r["late_osc2_elig"]) for r in recs if r["late_osc2_elig"] != MISSING)
        out["late_501_1000"] = {
            "all_orders": late_orders,
            "hold_rate": round(late_holds / max(1, late_orders), 6) if late_orders > 0 else MISSING,
            "friendly_collision_rate": round(late_coll / max(1, late_orders), 6) if late_orders > 0 else MISSING,
            "osc2_rate": round(late_osc2_s / max(1, late_osc2_e), 6) if late_osc2_e > 0 else MISSING,
        }
    return out


def summarize_env_match_records(
    match_records: list[dict[str, Any]],
    collect_turn_split: bool = False,
) -> dict[str, Any]:
    overall = _aggregate_subset_metrics(match_records, collect_turn_split=collect_turn_split)
    by_seat: dict[str, Any] = {}
    by_seat_recs: dict[int, list[dict[str, Any]]] = defaultdict(list)
    by_board_rank: dict[str, list[float]] = defaultdict(list)
    by_board_fam: dict[str, str] = {}
    for r in match_records:
        p = int(r["players"])
        by_seat_recs[p].append(r)
        by_board_rank[str(r["map_id"])].append(float(r["rank_pct"]) * 100.0)
        by_board_fam[str(r["map_id"])] = str(r["terrain"])

    for p, sub in sorted(by_seat_recs.items()):
        by_seat[f"{p}p"] = _aggregate_subset_metrics(sub, collect_turn_split=collect_turn_split)

    present = sorted(by_seat_recs.keys())
    active_w = {p: LIVE_SEAT_WEIGHTS[p] for p in present if p in LIVE_SEAT_WEIGHTS}
    if active_w:
        w_sum = sum(active_w.values())
        norm_w = {p: w / w_sum for p, w in active_w.items()}
        weighted_rp = sum(by_seat[f"{p}p"]["rank_pct"] * w for p, w in norm_w.items())
    else:
        norm_w = {p: 1.0 / max(1, len(present)) for p in present}
        weighted_rp = sum(by_seat[f"{p}p"]["rank_pct"] * w for p, w in norm_w.items())

    board_means = {mid: float(np.mean(vals)) for mid, vals in sorted(by_board_rank.items())}
    return {
        "overall": overall,
        "weighted_rank_pct": round(weighted_rp, 4),
        "seat_weights": {f"{p}p": round(w, 4) for p, w in sorted(norm_w.items())},
        "by_seat": by_seat,
        "board_rank_pct": board_means,
        "board_families": by_board_fam,
        "matches": match_records,
    }


def _paired_board_delta_summary(
    res_pos: dict[str, Any],
    res_neg: dict[str, Any],
    seed: int = 20261227,
) -> dict[str, Any]:
    shared = sorted(set(res_pos["board_rank_pct"].keys()) & set(res_neg["board_rank_pct"].keys()))
    deltas = [res_pos["board_rank_pct"][mid] - res_neg["board_rank_pct"][mid] for mid in shared]
    boot = bootstrap_paired_ci(deltas, n_boot=10000, seed=seed)
    lofo = leave_one_family_out([(res_pos["board_families"][mid], d) for mid, d in zip(shared, deltas)])
    return {"bootstrap": boot, "leave_one_family_out": lofo}


def decompose_exp170_m72(
    runs_by_key: dict[tuple[str, str, bool, str, int], dict[str, Any]],
    checkpoints: list[str],
    seed: int = 20261227,
) -> dict[str, Any]:
    # 对 2^4 全因子实验提取 M72 单因子主效应、二阶交互项、棋盘簇 Bootstrap CI 及 trigger_exp173 裁决
    per_ckpt: dict[str, Any] = {}
    trigger_votes: list[bool] = []
    trigger_reasons: list[str] = []

    for ckpt in checkpoints:
        # 提取 16 个格点
        cells: dict[tuple[str, bool, str, int], dict[str, Any]] = {}
        for samp in ("softmax", "argmax"):
            for arb in (False, True):
                for bmode in ("uncal", "cal"):
                    for hz in (500, 1000):
                        cells[(samp, arb, bmode, hz)] = runs_by_key[(ckpt, samp, arb, bmode, hz)]

        def _contrast_boards(pos_keys: list[tuple[str, bool, str, int]], neg_keys: list[tuple[str, bool, str, int]], s_off: int) -> dict[str, Any]:
            shared = sorted(set.intersection(*(set(cells[k]["board_rank_pct"].keys()) for k in pos_keys + neg_keys)))
            deltas: list[float] = []
            fam_deltas: list[tuple[str, float]] = []
            for mid in shared:
                p_mean = float(np.mean([cells[k]["board_rank_pct"][mid] for k in pos_keys]))
                n_mean = float(np.mean([cells[k]["board_rank_pct"][mid] for k in neg_keys]))
                d = p_mean - n_mean
                deltas.append(d)
                fam_deltas.append((cells[pos_keys[0]]["board_families"][mid], d))
            boot = bootstrap_paired_ci(deltas, n_boot=10000, seed=seed + s_off)
            lofo = leave_one_family_out(fam_deltas)
            w_delta = float(np.mean([cells[k]["weighted_rank_pct"] for k in pos_keys])) - float(
                np.mean([cells[k]["weighted_rank_pct"] for k in neg_keys])
            )
            coll_delta = float(
                np.mean([cells[k]["overall"]["friendly_collision_rate"] for k in pos_keys])
                - np.mean([cells[k]["overall"]["friendly_collision_rate"] for k in neg_keys])
            )
            hold_delta = float(
                np.mean([cells[k]["overall"]["hold_rate"] for k in pos_keys])
                - np.mean([cells[k]["overall"]["hold_rate"] for k in neg_keys])
            )
            return {
                "weighted_rank_delta_pp": round(w_delta, 4),
                "friendly_collision_rate_delta": round(coll_delta, 6),
                "hold_rate_delta": round(hold_delta, 6),
                "bootstrap_board_unweighted_pp": boot,
                "leave_one_family_out_pp": lofo,
            }

        all_keys = list(cells.keys())
        main_effects = {
            "sampling_argmax_minus_softmax": _contrast_boards(
                [k for k in all_keys if k[0] == "argmax"],
                [k for k in all_keys if k[0] == "softmax"],
                1,
            ),
            "arbitration_on_minus_off": _contrast_boards(
                [k for k in all_keys if k[1] is True],
                [k for k in all_keys if k[1] is False],
                2,
            ),
            "stay_bias_cal_minus_uncal": _contrast_boards(
                [k for k in all_keys if k[2] == "cal"],
                [k for k in all_keys if k[2] == "uncal"],
                3,
            ),
            "horizon_1000_minus_500": _contrast_boards(
                [k for k in all_keys if k[3] == 1000],
                [k for k in all_keys if k[3] == 500],
                4,
            ),
        }

        focused_contrasts = {
            # 控制 stay_bias=cal, horizon=1000 下的纯仲裁效应（greedy argmax）
            "arb_on_vs_off_under_argmax_cal_1000": _contrast_boards(
                [("argmax", True, "cal", 1000)],
                [("argmax", False, "cal", 1000)],
                10,
            ),
            # 控制 stay_bias=uncal, horizon=500 下的训练态对比（softmax+raw vs argmax+arb）
            "deploy_argmax_arb_vs_train_softmax_raw_uncal_500": _contrast_boards(
                [("argmax", True, "uncal", 500)],
                [("softmax", False, "uncal", 500)],
                11,
            ),
            # 控制 stay_bias=cal, horizon=1000 下的 softmax+raw vs argmax+arb
            "deploy_argmax_arb_vs_softmax_raw_cal_1000": _contrast_boards(
                [("argmax", True, "cal", 1000)],
                [("softmax", False, "cal", 1000)],
                12,
            ),
            # 控制 sampling=softmax, stay_bias=uncal, horizon=500 下的仲裁效应
            "arb_on_vs_off_under_softmax_uncal_500": _contrast_boards(
                [("softmax", True, "uncal", 500)],
                [("softmax", False, "uncal", 500)],
                13,
            ),
        }

        # 交互项：(Arb=True - Arb=False) 在 softmax 与 argmax 下的差值
        shared_all = sorted(set.intersection(*(set(cells[k]["board_rank_pct"].keys()) for k in all_keys)))
        inter_arb_samp = []
        for mid in shared_all:
            d_argmax = float(np.mean([cells[("argmax", True, b, h)]["board_rank_pct"][mid] - cells[("argmax", False, b, h)]["board_rank_pct"][mid] for b in ("uncal", "cal") for h in (500, 1000)]))
            d_softmax = float(np.mean([cells[("softmax", True, b, h)]["board_rank_pct"][mid] - cells[("softmax", False, b, h)]["board_rank_pct"][mid] for b in ("uncal", "cal") for h in (500, 1000)]))
            inter_arb_samp.append(d_softmax - d_argmax)

        arb_main_boot = main_effects["arbitration_on_minus_off"]["bootstrap_board_unweighted_pp"]
        arb_ci_lo = float(arb_main_boot["ci95"][0])
        arb_mean_pp = float(arb_main_boot["mean"])
        arb_argmax_boot = focused_contrasts["arb_on_vs_off_under_argmax_cal_1000"]["bootstrap_board_unweighted_pp"]
        arb_argmax_lo = float(arb_argmax_boot["ci95"][0])
        coll_spike = -float(main_effects["arbitration_on_minus_off"]["friendly_collision_rate_delta"])
        mean_flip = float(np.mean([cells[k]["overall"]["prop_vs_arb_flip_rate"] for k in all_keys if k[1] is True]))

        # 触发判据：仲裁开启 vs 关闭在受控棋盘簇 95% CI 下界 > 1.0 pp 或造成 >=0.1% 友方碰撞飙升且仲裁翻转率 >= 0.5%
        ckpt_triggers = bool(
            (arb_ci_lo > 1.0)
            or (arb_argmax_lo > 1.0)
            or (coll_spike >= 0.001 and mean_flip >= 0.005 and arb_mean_pp > 0.5)
        )
        trigger_votes.append(ckpt_triggers)
        trigger_reasons.append(
            f"{ckpt}: arb_main={arb_mean_pp:+.2f} pp (95%CI={arb_main_boot['ci95']}), "
            f"arb_argmax_cal_1000={arb_argmax_boot['mean']:+.2f} pp (95%CI={arb_argmax_boot['ci95']}), "
            f"coll_spike_without_arb={coll_spike:+.4%}, mean_arb_flip={mean_flip:.3%}, "
            f"trigger={ckpt_triggers}"
        )

        per_ckpt[ckpt] = {
            "main_effects": main_effects,
            "focused_contrasts": focused_contrasts,
            "interaction_arb_x_sampling": bootstrap_paired_ci(inter_arb_samp, n_boot=10000, seed=seed + 20),
            "mean_prop_vs_arb_flip_rate_when_arb_on": round(mean_flip, 6),
            "cells": {
                f"{s}__{'arb_on' if a else 'arb_off'}__{bm}__t{hz}": {
                    "weighted_rank_pct": cells[(s, a, bm, hz)]["weighted_rank_pct"],
                    "by_seat": cells[(s, a, bm, hz)]["by_seat"],
                    "overall": cells[(s, a, bm, hz)]["overall"],
                }
                for (s, a, bm, hz) in sorted(all_keys)
            },
        }

    overall_trigger = any(trigger_votes)
    return {
        "m72_decomposition": per_ckpt,
        "trigger_exp173": overall_trigger,
        "trigger_exp173_verdict": (
            "TRIGGER_EXP173: 空间碰撞仲裁缺失与采样失配造成了统计显著的执行损失与碰撞上升，解锁 EXP-173 排序空间精确比率 PPO。"
            if overall_trigger
            else "NO_TRIGGER_EXP173: 仲裁缺失并未造成超过设定阈值的统计显著主损失，主要差距源自采样/视界/停留偏置因子。"
        ),
        "trigger_details": trigger_reasons,
    }


def audit_exp101_history(history_path: Path) -> dict[str, Any]:
    hist = json.loads(history_path.read_text(encoding="utf-8"))
    ppo = [h for h in hist if not h.get("warmup", False)]
    eps = [int(h.get("episodes", 0)) for h in ppo]
    nonzero_rets = [float(h["mean_return"]) for h in ppo if int(h.get("episodes", 0)) > 0]
    best_iter_rec = max(
        (h for h in ppo if int(h.get("episodes", 0)) > 0),
        key=lambda h: (float(h["mean_return"]), int(h["iter"])),
    )
    final_rec = hist[-1]
    return {
        "total_iters": len(hist),
        "warmup_iters": sum(1 for h in hist if h.get("warmup", False)),
        "ppo_iters": len(ppo),
        "total_ppo_episodes": sum(eps),
        "zero_episode_ppo_iters": sum(1 for e in eps if e == 0),
        "episodes_per_ppo_iter_min": min(eps) if eps else 0,
        "episodes_per_ppo_iter_median": float(np.median(eps)) if eps else 0.0,
        "episodes_per_ppo_iter_max": max(eps) if eps else 0,
        "ppo_mean_return_min": round(min(nonzero_rets), 4) if nonzero_rets else MISSING,
        "ppo_mean_return_max": round(max(nonzero_rets), 4) if nonzero_rets else MISSING,
        "ppo_mean_return_std": round(float(np.std(nonzero_rets)), 4) if nonzero_rets else MISSING,
        "best_train_return_iter": int(best_iter_rec["iter"]),
        "best_train_return_value": float(best_iter_rec["mean_return"]),
        "best_train_return_episodes": int(best_iter_rec["episodes"]),
        "best_train_return_anchor_kl": float(best_iter_rec.get("anchor_kl", 0.0)),
        "final_iter": int(final_rec["iter"]),
        "final_train_return_value": float(final_rec["mean_return"]),
        "final_train_return_episodes": int(final_rec["episodes"]),
        "final_anchor_kl": float(final_rec.get("anchor_kl", 0.0)),
    }


def _spearman_rank_corr(xs: list[float], ys: list[float]) -> float | str:
    if len(xs) < 2:
        return MISSING
    rx = np.argsort(np.argsort(np.asarray(xs, dtype=np.float64))).astype(np.float64)
    ry = np.argsort(np.argsort(np.asarray(ys, dtype=np.float64))).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    if denom <= 1e-12:
        return 0.0
    return round(float((rx * ry).sum() / denom), 6)


def select_best_val_checkpoint(
    candidates: list[dict[str, Any]],
    max_hold_rate: float = 0.08,
    max_own_hill_hold_rate: float = 0.05,
) -> dict[str, Any]:
    # 先筛选满足 HOLD 护栏的检查点，再按验证集加权名次得分率 -> 场均净得分 -> 低碰撞排序
    healthy = [
        c
        for c in candidates
        if float(c["val_eval"]["overall"]["hold_rate"]) <= max_hold_rate
        and float(c["val_eval"]["overall"]["on_own_hill_hold_rate"]) <= max_own_hill_hold_rate
    ]
    pool = healthy if healthy else candidates
    return max(
        pool,
        key=lambda c: (
            float(c["val_eval"]["weighted_rank_pct"]),
            float(c["val_eval"]["overall"]["mean_score"]),
            -float(c["val_eval"]["overall"]["friendly_collision_rate"]),
            int(c["iter"]),
        ),
    )


def _resolve_cli_and_dist() -> tuple[str, Path]:
    repo_root = Path(__file__).resolve().parents[3]
    main_root = Path(os.environ["ANTS_MAIN_ROOT"]) if os.environ.get("ANTS_MAIN_ROOT") else Path("/home/host/project/ants")
    cli = os.environ.get("TINYBRAINS") or shutil.which("tinybrains")
    if not cli:
        for cand_cli in (repo_root / "bin" / "tinybrains", main_root / "bin" / "tinybrains", Path("/home/linuxbrew/.linuxbrew/bin/tinybrains")):
            if cand_cli.exists():
                cli = str(cand_cli)
                break
        else:
            cli = "/home/linuxbrew/.linuxbrew/bin/tinybrains"
    if not Path(cli).exists():
        raise FileNotFoundError(f"未找到 tinybrains 可执行文件: {cli}")
    reg = os.environ.get("TINYBRAINS_REGISTRY")
    if reg and Path(reg).exists():
        dist_dir = (Path(reg).resolve().parent.parent / "dist").resolve()
        if (dist_dir / "viz" / "engine.js").exists():
            return cli, dist_dir
    for cand in (
        repo_root / "dist",
        main_root / "dist",
    ):
        if (cand / "viz" / "engine.js").exists():
            return cli, cand.resolve()
    raise FileNotFoundError("未找到包含 viz/engine.js 的 dist 目录")


def evaluate_onnx_vs_opponent_cli(
    focal_model_dir: Path,
    opponent_model_dirs: list[Path],
    boards: list[BoardEntry],
    work_dir: Path,
    *,
    max_turns: int = 1000,
    seed_base: int = 20262100,
    flips_2p: tuple[int, ...] = (0, 1),
    rotations_ms: tuple[int, ...] = (0, 1),
    workers: int = 2,
) -> dict[str, Any]:
    # 使用真实 tinybrains <match> (Rust tract + datalogic) 执行确定性部署态同种子对局评测
    cli, dist_dir = _resolve_cli_and_dist()
    repo_root = Path(__file__).resolve().parents[3]
    main_root = Path(os.environ["ANTS_MAIN_ROOT"]) if os.environ.get("ANTS_MAIN_ROOT") else Path("/home/host/project/ants")
    extractor = repo_root / "benchmarks" / "extract_frames.mjs"
    if not extractor.exists():
        extractor = main_root / "benchmarks" / "extract_frames.mjs"
    reg_ws = repo_root / "baselines" / "games.toml"
    registry = os.environ.get("TINYBRAINS_REGISTRY") or (str(reg_ws) if reg_ws.exists() else str(main_root / "baselines" / "games.toml"))

    focal_w = str((focal_model_dir / "model.onnx").resolve())
    focal_m = str((focal_model_dir / "manifest.json").resolve())
    opp_specs = [
        (od.name, str((od / "model.onnx").resolve()), str((od / "manifest.json").resolve()))
        for od in opponent_model_dirs
    ]

    replays_dir = work_dir / "replays"
    if replays_dir.exists():
        shutil.rmtree(replays_dir)
    replays_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    meta_by_id: dict[str, dict[str, Any]] = {}
    board_by_id = {b.map_id: b for b in boards}
    for opp_idx, (opp_name, opp_w, opp_m) in enumerate(opp_specs):
        for b_idx, b in enumerate(boards):
            match_seed = seed_base + opp_idx * 10000 + b_idx
            rots = flips_2p if b.players == 2 else rotations_ms
            for rot in rots:
                f_seat = rot % b.players
                seats = []
                for s_i in range(b.players):
                    if s_i == f_seat:
                        seats.append({"seat": s_i, "label": focal_model_dir.name, "weights": focal_w, "manifest": focal_m})
                    else:
                        seats.append({"seat": s_i, "label": opp_name, "weights": opp_w, "manifest": opp_m})
                mid = f"m_{opp_idx}_{b.map_id}_r{rot}"
                rows.append({"id": mid, "seed": match_seed, "map": str(b.path), "seat_count": b.players, "seats": seats})
                meta_by_id[mid] = {"focal_seat": f_seat, "rot": rot, "opp_name": opp_name}

    by_sc: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_sc[int(r["seat_count"])].append(r)

    tasks: list[tuple[str, list[dict[str, Any]]]] = []
    capped_workers = max(1, min(2, workers))
    for sc, sc_rows in sorted(by_sc.items()):
        n_split = min(capped_workers, len(sc_rows))
        sub_buckets: list[list[dict[str, Any]]] = [[] for _ in range(n_split)]
        for i, r in enumerate(sc_rows):
            sub_buckets[i % n_split].append(r)
        for bi, b_rows in enumerate(sub_buckets):
            if b_rows:
                tasks.append((f"{sc}p_{bi}", b_rows))

    def _run_cli_batch(tag_b: str, batch_rows: list[dict[str, Any]]) -> None:
        batch_file = replays_dir / f"_batch_{tag_b}.json"
        batch_file.write_text(json.dumps({"game": "ants", "vars": {"max_turns": max_turns}, "rows": batch_rows}), encoding="utf-8")
        env = os.environ.copy()
        env["TINYBRAINS_REGISTRY"] = registry
        res = subprocess.run([cli, str(batch_file), "--out", str(replays_dir)], capture_output=True, text=True, env=env)
        batch_file.unlink(missing_ok=True)
        if res.returncode != 0:
            raise RuntimeError(f"tinybrains 批次运行失败 ({tag_b}):\n{res.stderr or res.stdout}")

    if capped_workers == 1 or len(tasks) <= 1:
        for tag_b, b_rows in tasks:
            _run_cli_batch(tag_b, b_rows)
    else:
        with ThreadPoolExecutor(max_workers=capped_workers) as pool:
            futs = [pool.submit(_run_cli_batch, tag_b, b_rows) for tag_b, b_rows in tasks]
            for f in futs:
                f.result()

    ext_env = os.environ.copy()
    ext_env["ANTS_DIST_DIR"] = str(dist_dir)
    ext = subprocess.run(
        ["node", str(extractor.resolve()), str(replays_dir.resolve())],
        capture_output=True,
        text=True,
        env=ext_env,
    )
    if ext.returncode != 0:
        raise RuntimeError(f"extract_frames.mjs 失败:\n{ext.stderr or ext.stdout}")
    extracted = json.loads(ext.stdout)

    match_records: list[dict[str, Any]] = []
    for item in extracted:
        mid = item["match_id"]
        mt = meta_by_id[mid]
        f_seat = int(mt["focal_seat"])
        seat_rec = next(s for s in item["seats"] if int(s["seat"]) == f_seat)
        bm = board_by_id.get(item["map_id"])
        players = int(item["players"])
        ranks = item["ranks"]
        best_r = min(int(r) for r in ranks)
        winners = sum(1 for r in ranks if int(r) == best_r)
        my_rank = int(seat_rec["rank"])
        # T04 分离：reason=="lone_survivor" 且发生在终局回合的 razed 属于唯一幸存者接收尾账
        razed_list = [rz for rz in item.get("razed_hills", []) if int(rz["razer"]) == f_seat and int(rz["owner"]) != f_seat]
        lone_credits = sum(1 for rz in razed_list if item["reason"] == "lone_survivor" and int(rz["turn"]) >= int(item["turns"]))
        active_razes = len(razed_list) - lone_credits

        match_records.append({
            "map_id": item["map_id"],
            "players": players,
            "hills_per_seat": bm.hills_per_seat if bm is not None else MISSING,
            "terrain": bm.terrain if bm is not None else infer_terrain_family(item["map_id"]),
            "seed": int(item["seed"]),
            "focal_seat": f_seat,
            "rot": int(mt["rot"]),
            "turns": int(item["turns"]),
            "max_turns": max_turns,
            "reason": item["reason"],
            "rank": my_rank,
            "rank_pct": float(seat_rec["rank_pct"]),
            "win": bool(my_rank == best_r and winners == 1),
            "draw": bool(my_rank == best_r and winners > 1),
            "loss": bool(my_rank > best_r),
            "score": int(seat_rec["score"]),
            "opp_mean_score": round(
                sum(float(sc) for i, sc in enumerate(item["scores"]) if i != f_seat) / max(1, players - 1),
                4,
            ),
            "active_hill_razes": active_razes,
            "lone_survivor_credits": lone_credits,
            "combat_kills": float(seat_rec["combat_kills"]),
            "combat_deaths": int(seat_rec["combat_deaths"]),
            "all_orders": int(seat_rec["all_orders"]),
            "hold_orders": int(seat_rec["hold_orders"]),
            "blocked_orders": int(seat_rec["blocked_orders"]),
            "on_own_hill_steps": int(seat_rec["on_own_hill_steps"]),
            "on_own_hill_hold": int(seat_rec["on_own_hill_hold_orders"]),
            "raw_illegal_orders": MISSING,
            "prop_vs_arb_flips": MISSING,
            "detour_flips": MISSING,
            "yield_stay_flips": MISSING,
            "exec_vs_prop_flips": MISSING,
            "friendly_coll_ants": int(seat_rec["friendly_collisions"]),
            "friendly_coll_cells": int(seat_rec["friendly_collisions"]),
            "osc2_steps": int(seat_rec["osc2_steps"]),
            "osc2_elig": int(seat_rec["osc2_eligible"]),
            "idle3_steps": int(seat_rec["idle3_steps"]),
            "idle3_elig": int(seat_rec["idle3_eligible"]),
            "score_at_500": MISSING,
            "leader_at_500": MISSING,
            "late_all_orders": MISSING,
            "late_hold_orders": MISSING,
            "late_coll_ants": MISSING,
            "late_osc2_steps": MISSING,
            "late_osc2_elig": MISSING,
            "infer_us_max": int(seat_rec.get("infer_us_max", 0)),
        })

    summary = summarize_env_match_records(match_records, collect_turn_split=False)
    kills = sum(float(r["combat_kills"]) for r in match_records)
    deaths = sum(int(r["combat_deaths"]) for r in match_records)
    summary["overall"]["combat_kills"] = round(kills, 4)
    summary["overall"]["combat_deaths"] = deaths
    summary["overall"]["kd_ratio"] = round(kills / max(1, deaths), 4)
    summary["overall"]["max_infer_ms"] = round(max((r["infer_us_max"] / 1000.0 for r in match_records), default=0.0), 2)
    return summary


def audit_checkpoint_selection(
    checkpoint_specs: list[dict[str, Any]],
    val_boards: list[BoardEntry],
    blind_boards: list[BoardEntry],
    opponent_weights_path: Path,
    dev: torch.device,
    *,
    opponent_stay_logit_bias: float = -0.75,
    max_turns: int = 1000,
    seed_val: int = 20262100,
    seed_blind: int = 20263100,
    history_audit: dict[str, Any] | None = None,
    backend: str = "env",
    onnx_work_dir: Path | None = None,
    opponent_model_dirs: list[Path] | None = None,
) -> dict[str, Any]:
    # 对候选检查点集合在严格隔离的验证棋盘与盲测棋盘执行部署态对局审计，输出 M76 选优偏差
    opp_actor = None
    if backend == "env":
        opp_actor, _ = load_wavefront_actor(
            opponent_weights_path,
            dev,
            stay_logit_bias=opponent_stay_logit_bias,
            arbitrate_rounds=3,
            stay_detour_bias=6.0,
        )

    evaluated: list[dict[str, Any]] = []
    for item in checkpoint_specs:
        if backend == "onnx":
            if onnx_work_dir is None or not opponent_model_dirs:
                raise ValueError("backend='onnx' 时必须提供 onnx_work_dir 与 opponent_model_dirs")
            mdir = onnx_work_dir / "models" / str(item["label"])
            export_metrics = export_idea017_model(
                Path(item["weights_path"]),
                mdir,
                stay_logit_bias=float(item.get("stay_logit_bias", 0.0)),
                arbitrate_rounds=3,
                stay_detour_bias=6.0,
                method=f"exp171 audit: {item['label']}",
            )
            val_res = evaluate_onnx_vs_opponent_cli(
                mdir,
                opponent_model_dirs,
                val_boards,
                onnx_work_dir / f"{item['label']}_val",
                max_turns=max_turns,
                seed_base=seed_val,
            )
            blind_res = evaluate_onnx_vs_opponent_cli(
                mdir,
                opponent_model_dirs,
                blind_boards,
                onnx_work_dir / f"{item['label']}_blind",
                max_turns=max_turns,
                seed_base=seed_blind,
            )
        else:
            export_metrics = MISSING
            actor, _ = load_wavefront_actor(
                Path(item["weights_path"]),
                dev,
                stay_logit_bias=float(item.get("stay_logit_bias", 0.0)),
                arbitrate_rounds=3,
                stay_detour_bias=6.0,
            )
            val_res = evaluate_policy_vs_opponent_env(
                actor,
                opp_actor,
                val_boards,
                dev,
                max_turns=max_turns,
                seed_base=seed_val,
                sampling="argmax",
                arbitration=True,
                flips_2p=(0, 1),
                rotations_ms=(0, 1),
            )
            blind_res = evaluate_policy_vs_opponent_env(
                actor,
                opp_actor,
                blind_boards,
                dev,
                max_turns=max_turns,
                seed_base=seed_blind,
                sampling="argmax",
                arbitration=True,
                flips_2p=(0, 1),
                rotations_ms=(0, 1),
            )
        evaluated.append({
            "label": str(item["label"]),
            "iter": int(item["iter"]),
            "weights_path": str(item["weights_path"]),
            "stay_logit_bias": float(item.get("stay_logit_bias", 0.0)),
            "train_episodes": item.get("train_episodes", MISSING),
            "train_mean_return": item.get("train_mean_return", MISSING),
            "is_final": bool(item.get("is_final", False)),
            "is_best_train_return": bool(item.get("is_best_train_return", False)),
            "onnx_metrics": export_metrics,
            "val_eval": val_res,
            "blind_eval": blind_res,
        })

    final_pick = next((c for c in evaluated if c["is_final"]), max(evaluated, key=lambda c: c["iter"]))
    train_ret_pick = next(
        (c for c in evaluated if c["is_best_train_return"]),
        max(
            (c for c in evaluated if c["train_mean_return"] != MISSING),
            key=lambda c: float(c["train_mean_return"]),
            default=final_pick,
        ),
    )
    val_match_pick = select_best_val_checkpoint(evaluated)
    oracle_blind_pick = max(
        evaluated,
        key=lambda c: (float(c["blind_eval"]["weighted_rank_pct"]), float(c["blind_eval"]["overall"]["mean_score"])),
    )

    m76 = {
        "best_val_match_minus_best_train_return_pp": round(
            float(val_match_pick["blind_eval"]["weighted_rank_pct"])
            - float(train_ret_pick["blind_eval"]["weighted_rank_pct"]),
            4,
        ),
        "best_val_match_minus_final_pp": round(
            float(val_match_pick["blind_eval"]["weighted_rank_pct"])
            - float(final_pick["blind_eval"]["weighted_rank_pct"]),
            4,
        ),
        "best_train_return_minus_final_pp": round(
            float(train_ret_pick["blind_eval"]["weighted_rank_pct"])
            - float(final_pick["blind_eval"]["weighted_rank_pct"]),
            4,
        ),
        "paired_val_vs_train_return_blind": _paired_board_delta_summary(
            val_match_pick["blind_eval"], train_ret_pick["blind_eval"], seed=seed_blind + 1
        ),
        "paired_val_vs_final_blind": _paired_board_delta_summary(
            val_match_pick["blind_eval"], final_pick["blind_eval"], seed=seed_blind + 2
        ),
        "paired_train_return_vs_final_blind": _paired_board_delta_summary(
            train_ret_pick["blind_eval"], final_pick["blind_eval"], seed=seed_blind + 3
        ),
        "regret_final_pp": round(
            float(oracle_blind_pick["blind_eval"]["weighted_rank_pct"])
            - float(final_pick["blind_eval"]["weighted_rank_pct"]),
            4,
        ),
        "regret_best_train_return_pp": round(
            float(oracle_blind_pick["blind_eval"]["weighted_rank_pct"])
            - float(train_ret_pick["blind_eval"]["weighted_rank_pct"]),
            4,
        ),
        "regret_best_val_match_pp": round(
            float(oracle_blind_pick["blind_eval"]["weighted_rank_pct"])
            - float(val_match_pick["blind_eval"]["weighted_rank_pct"]),
            4,
        ),
        "val_blind_spearman_rank_corr": _spearman_rank_corr(
            [float(c["val_eval"]["weighted_rank_pct"]) for c in evaluated],
            [float(c["blind_eval"]["weighted_rank_pct"]) for c in evaluated],
        ),
    }

    return {
        "history_audit": history_audit if history_audit is not None else MISSING,
        "val_board_count": len(val_boards),
        "blind_board_count": len(blind_boards),
        "selections": {
            "final": {"label": final_pick["label"], "iter": final_pick["iter"], "blind_weighted_rank_pct": final_pick["blind_eval"]["weighted_rank_pct"]},
            "best_train_return": {"label": train_ret_pick["label"], "iter": train_ret_pick["iter"], "blind_weighted_rank_pct": train_ret_pick["blind_eval"]["weighted_rank_pct"]},
            "best_val_match": {"label": val_match_pick["label"], "iter": val_match_pick["iter"], "val_weighted_rank_pct": val_match_pick["val_eval"]["weighted_rank_pct"], "blind_weighted_rank_pct": val_match_pick["blind_eval"]["weighted_rank_pct"]},
            "oracle_blind": {"label": oracle_blind_pick["label"], "iter": oracle_blind_pick["iter"], "blind_weighted_rank_pct": oracle_blind_pick["blind_eval"]["weighted_rank_pct"]},
        },
        "m76": m76,
        "checkpoints": [
            {
                "label": c["label"],
                "iter": c["iter"],
                "stay_logit_bias": c["stay_logit_bias"],
                "train_episodes": c["train_episodes"],
                "train_mean_return": c["train_mean_return"],
                "onnx_metrics": c["onnx_metrics"],
                "val_weighted_rank_pct": c["val_eval"]["weighted_rank_pct"],
                "val_overall": c["val_eval"]["overall"],
                "blind_weighted_rank_pct": c["blind_eval"]["weighted_rank_pct"],
                "blind_overall": c["blind_eval"]["overall"],
            }
            for c in evaluated
        ],
    }


def _detect_combat_frame(obs: dict[str, Any], radius2: int = COMBAT_RADIUS2) -> bool:
    mine = obs.get("mine", [])
    if not mine:
        return False
    rows, cols = int(obs["size"][0]), int(obs["size"][1])
    targets: list[tuple[int, int]] = [(int(f[0]), int(f[1])) for f in obs.get("foes", [])]
    targets.extend((int(h[0]), int(h[1])) for h in obs.get("hills", []) if int(h[2]) != 0)
    if not targets:
        return False
    m_arr = np.asarray(mine, dtype=np.int32).reshape(-1, 2)
    t_arr = np.asarray(targets, dtype=np.int32).reshape(-1, 2)
    dr = np.abs(m_arr[:, None, 0] - t_arr[None, :, 0])
    dc = np.abs(m_arr[:, None, 1] - t_arr[None, :, 1])
    dr = np.minimum(dr, rows - dr)
    dc = np.minimum(dc, cols - dc)
    d2 = dr * dr + dc * dc
    return bool(np.any(d2 <= radius2))


def _write_exp172_dataset(
    out_path: Path,
    selected_records: list[dict[str, Any]],
    wf_mem_bytes_list: list[bytes],
    engine_digest: str,
    evaluator: str,
    extra_meta: dict[str, Any],
) -> Path:
    # 将筛选样本写为 bc.Rows 兼容的 jsonl.gz，同时附带无 pickle 精确因果 wavefront int8 记忆侧载文件
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = {
        "kind": "teacher-rollout",
        "engine_digest": engine_digest,
        "evaluator": evaluator,
        "teacher_remembers": True,
        "teacher": "tactical_v2 (EXP-172)",
        "memory": [m.name for m in MEMORY],
        "memory_mode": "where",
        **extra_meta,
    }
    with gzip.open(out_path, "wt", encoding="utf-8", compresslevel=1) as f:
        f.write(json.dumps(header) + "\n")
        for rec in selected_records:
            f.write(json.dumps(rec["row"], separators=(",", ":")) + "\n")

    bin_path = out_path.with_suffix("").with_suffix(".wf_mem.bin")
    idx_path = out_path.with_suffix("").with_suffix(".wf_mem.idx.npy")
    offsets = np.zeros((len(wf_mem_bytes_list), 2), dtype=np.int64)
    cursor = 0
    with open(bin_path, "wb") as bf:
        for i, blob in enumerate(wf_mem_bytes_list):
            bf.write(blob)
            offsets[i, 0] = cursor
            offsets[i, 1] = len(blob)
            cursor += len(blob)
    np.save(idx_path, offsets, allow_pickle=False)
    stats = {
        "rows": len(selected_records),
        "ant_labels": sum(len(r["row"]["a"]) for r in selected_records),
        "conflict_rows": sum(1 for r in selected_records if r["is_conflict"]),
        "combat_rows": sum(1 for r in selected_records if r["is_combat"]),
        "targeted_rows": sum(1 for r in selected_records if r["is_targeted"]),
        "by_map": dict(sorted({mid: sum(1 for r in selected_records if r["map_id"] == mid) for mid in {r["map_id"] for r in selected_records}}.items())),
        "sidecar_bin": str(bin_path),
        "sidecar_idx": str(idx_path),
        "planes": WAVEFRONT_N_MEMORY,
        **extra_meta,
    }
    out_path.with_suffix("").with_suffix(".stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return bin_path


@torch.no_grad()
def collect_exp172_paired_datasets(
    student_weights_path: Path,
    maps: list[str],
    out_dir: Path,
    dev: torch.device,
    *,
    stay_logit_bias: float = -0.75,
    max_turns: int = 500,
    target_rows: int = 20000,
    waves: int = 4,
    matches_per_wave: int = 4,
    seed: int = 20261227,
    hill_lead: int = 8,
    opponent_weights_path: Path | None = None,
) -> dict[str, Any]:
    # 由部署态学生策略推演生成轨迹，按同一批对局与同棋盘配额构造定向重标池（冲突或 d2<=20 交战）与随机对照池
    student_actor, _ = load_wavefront_actor(
        student_weights_path,
        dev,
        stay_logit_bias=stay_logit_bias,
        arbitrate_rounds=3,
        stay_detour_bias=6.0,
    )
    if opponent_weights_path is not None:
        opp_actor, _ = load_wavefront_actor(
            opponent_weights_path,
            dev,
            stay_logit_bias=stay_logit_bias,
            arbitrate_rounds=3,
            stay_detour_bias=6.0,
        )
    else:
        opp_actor = student_actor

    teacher = build_teacher_by_name("tactical_v2", hill_lead=hill_lead)
    gate = InformationAlignmentGate(teacher=teacher, hill_lead=hill_lead)
    wf_planes = int(getattr(student_actor, "memory_planes", WAVEFRONT_N_MEMORY))

    pool_records: list[dict[str, Any]] = []
    wf_mem_zlib_pool: list[bytes] = []
    ep_row_indices: dict[int, list[int]] = defaultdict(list)
    rng = random.Random(seed)

    with Env(waves=waves, matches_per_wave=matches_per_wave, max_turns=max_turns, maps=maps, seed=seed) as env:
        engine_digest = env.engine_digest
        evaluator = env.evaluator
        ep_map_id: dict[int, str] = {}
        ep_where_mem: dict[tuple[int, int], dict[str, Any] | None] = {}
        ep_explored: dict[tuple[int, int], np.ndarray] = {}
        wf_memories: dict[tuple[int, int], torch.Tensor] = {}

        step = env.reset()
        raw_cap = max(target_rows * 4, target_rows + 500)
        targeted_seen = 0
        steps_run = 0
        max_steps = max(200, max_turns * 6)

        while (targeted_seen < target_rows or len(pool_records) < target_rows) and steps_run < max_steps and step.seats:
            steps_run += 1
            actions = [""] * len(step.seats)

            for g in step.groups:
                h, w = g.size
                learner_pos: list[int] = []
                opp_pos: list[int] = []
                for k, idx in enumerate(g.indices):
                    s = step.seats[idx]
                    if s.seat == (s.ep % 2):
                        learner_pos.append(k)
                    else:
                        opp_pos.append(k)

                if learner_pos:
                    lb = torch.from_numpy(g.boards[learner_pos]).to(dev)
                    lm_list = []
                    for k in learner_pos:
                        s = step.seats[g.indices[k]]
                        key = (s.ep, s.seat)
                        m_t = wf_memories.get(key)
                        if m_t is None or tuple(m_t.shape[2:]) != (h, w):
                            m_t = torch.zeros((1, wf_planes, h, w), dtype=torch.int8, device=dev)
                        lm_list.append(m_t)
                    lm = torch.cat(lm_list, dim=0)
                    _, raw_l, mem_nxt = _raw_head_logits(student_actor, lb, lm)
                    arb_l = nets.arbitrate_policy_logits(raw_l, lb, rounds=3, stay_detour_bias=6.0)

                    for local_i, k in enumerate(learner_pos):
                        idx = g.indices[k]
                        s = step.seats[idx]
                        key = (s.ep, s.seat)
                        mem_before_np = lm[local_i : local_i + 1].detach().cpu().to(torch.int8).numpy()
                        wf_memories[key] = mem_nxt[local_i : local_i + 1].detach()

                        obs = s.obs
                        mine = obs.get("mine", [])
                        if not mine:
                            continue

                        pts = np.asarray(mine, dtype=np.int64).reshape(-1, 2)
                        rr = torch.from_numpy(pts[:, 0]).to(dev)
                        cc = torch.from_numpy(pts[:, 1]).to(dev)
                        raw_arg = raw_l[local_i, :, rr, cc].argmax(dim=0).cpu().numpy()
                        arb_arg = arb_l[local_i, :, rr, cc].argmax(dim=0).cpu().numpy()
                        exec_str = orders_from_indices(arb_arg, [len(mine)])[0]
                        actions[idx] = exec_str

                        # 严格通过 InformationAlignmentGate 查询教师（禁止未来泄漏）
                        cur_where = ep_where_mem.get(key)
                        cur_explored = update_explored_from_obs(ep_explored.get(key), obs)
                        ep_explored[key] = cur_explored
                        t_moves, t_str = gate.label(obs, cur_where, explored=cur_explored)
                        ep_where_mem[key] = remember(cur_where, obs, mode="where")

                        is_conflict = bool(np.any(raw_arg != arb_arg))
                        is_combat = _detect_combat_frame(obs, radius2=COMBAT_RADIUS2)
                        is_targeted = is_conflict or is_combat
                        if is_targeted:
                            targeted_seen += 1

                        map_id = ep_map_id.get(s.ep, f"size_{h}x{w}")
                        row_dict = {
                            "o": obs,
                            "k": [s.ep, s.seat, s.turn],
                            "m": cur_where or {},
                            "a": t_str,
                        }
                        rec_idx = len(pool_records)
                        ep_row_indices[s.ep].append(rec_idx)
                        pool_records.append({
                            "row": row_dict,
                            "map_id": map_id,
                            "ep": s.ep,
                            "is_conflict": is_conflict,
                            "is_combat": is_combat,
                            "is_targeted": is_targeted,
                            "disagree_exec": int(np.sum(t_moves != arb_arg)),
                            "disagree_prop": int(np.sum(t_moves != raw_arg)),
                            "ants": len(mine),
                        })
                        wf_mem_zlib_pool.append(zlib.compress(mem_before_np.tobytes(), level=1))

                if opp_pos:
                    ob = torch.from_numpy(g.boards[opp_pos]).to(dev)
                    om_list = []
                    for k in opp_pos:
                        s = step.seats[g.indices[k]]
                        key = (s.ep, s.seat)
                        m_t = wf_memories.get(key)
                        if m_t is None or tuple(m_t.shape[2:]) != (h, w):
                            m_t = torch.zeros((1, wf_planes, h, w), dtype=torch.int8, device=dev)
                        om_list.append(m_t)
                    om = torch.cat(om_list, dim=0)
                    opp_l, opp_mem_nxt = opp_actor(ob, om)
                    for local_i, k in enumerate(opp_pos):
                        idx = g.indices[k]
                        s = step.seats[idx]
                        wf_memories[(s.ep, s.seat)] = opp_mem_nxt[local_i : local_i + 1].detach()
                        mine = s.obs.get("mine", [])
                        if not mine:
                            continue
                        pts = np.asarray(mine, dtype=np.int64).reshape(-1, 2)
                        rr = torch.from_numpy(pts[:, 0]).to(dev)
                        cc = torch.from_numpy(pts[:, 1]).to(dev)
                        picks = opp_l[local_i, :, rr, cc].argmax(dim=0).cpu().numpy()
                        actions[idx] = orders_from_indices(picks, [len(mine)])[0]

            step = env.step(actions)
            for e in step.ended:
                ep_map_id[e.ep] = e.map_id
                for r_idx in ep_row_indices.get(e.ep, ()):
                    pool_records[r_idx]["map_id"] = e.map_id
                for seat_i in range(e.seat_count):
                    wf_memories.pop((e.ep, seat_i), None)
                    ep_where_mem.pop((e.ep, seat_i), None)
                    ep_explored.pop((e.ep, seat_i), None)
            if len(pool_records) >= raw_cap and targeted_seen >= target_rows:
                break

    # 优先仅在已获得精确 map_id 的已完结对局池内配对抽样
    finished_indices = [i for i, rec in enumerate(pool_records) if rec["ep"] in ep_map_id]
    finished_tgt = [i for i in finished_indices if pool_records[i]["is_targeted"]]
    active_pool = finished_indices if len(finished_tgt) >= min(target_rows, 1) else list(range(len(pool_records)))

    by_map_tgt: dict[str, list[int]] = defaultdict(list)
    by_map_all: dict[str, list[int]] = defaultdict(list)
    for idx in active_pool:
        rec = pool_records[idx]
        by_map_all[rec["map_id"]].append(idx)
        if rec["is_targeted"]:
            by_map_tgt[rec["map_id"]].append(idx)

    # 按各棋盘定向样本占比配额抽取至目标步数，随机对照组在同一棋盘抽取完全相同数量帧
    total_tgt_avail = sum(len(v) for v in by_map_tgt.values())
    if total_tgt_avail == 0:
        raise RuntimeError("EXP-172 推演中未发现任何冲突或交战帧")

    budget_total = min(target_rows, total_tgt_avail)
    targeted_indices: list[int] = []
    random_indices: list[int] = []
    map_ids = sorted(by_map_tgt.keys())
    quotas: dict[str, int] = {}
    rem = budget_total
    for i, mid in enumerate(map_ids):
        avail = len(by_map_tgt[mid])
        if i + 1 == len(map_ids):
            q = min(avail, rem)
        else:
            q = min(avail, max(1, int(round(budget_total * avail / total_tgt_avail))))
        q = min(q, rem)
        quotas[mid] = q
        rem -= q
    if rem > 0:
        for mid in map_ids:
            extra = min(rem, len(by_map_tgt[mid]) - quotas[mid])
            quotas[mid] += extra
            rem -= extra

    for mid in map_ids:
        q = quotas[mid]
        if q <= 0:
            continue
        tgt_cands = list(by_map_tgt[mid])
        all_cands = list(by_map_all[mid])
        rng.shuffle(tgt_cands)
        rng.shuffle(all_cands)
        targeted_indices.extend(tgt_cands[:q])
        random_indices.extend(all_cands[:q])

    assert len(targeted_indices) == len(random_indices), "定向集与随机对照组步数未严格相等"

    # 按原 (ep, seat, turn) 顺序重排写出，保持确定性可读性
    targeted_indices.sort()
    random_indices.sort()

    tgt_recs = [pool_records[i] for i in targeted_indices]
    rnd_recs = [pool_records[i] for i in random_indices]
    tgt_mem = [wf_mem_zlib_pool[i] for i in targeted_indices]
    rnd_mem = [wf_mem_zlib_pool[i] for i in random_indices]

    out_dir.mkdir(parents=True, exist_ok=True)
    tgt_path = out_dir / "exp172_targeted.jsonl.gz"
    rnd_path = out_dir / "exp172_random.jsonl.gz"
    _write_exp172_dataset(
        tgt_path,
        tgt_recs,
        tgt_mem,
        engine_digest,
        evaluator,
        {"subset": "targeted_conflict_combat", "seed": seed, "matched_steps": len(tgt_recs)},
    )
    _write_exp172_dataset(
        rnd_path,
        rnd_recs,
        rnd_mem,
        engine_digest,
        evaluator,
        {"subset": "matched_random", "seed": seed, "matched_steps": len(rnd_recs)},
    )

    tgt_ants = max(1, sum(r["ants"] for r in tgt_recs))
    rnd_ants = max(1, sum(r["ants"] for r in rnd_recs))
    summary = {
        "pool_total_rows": len(pool_records),
        "pool_targeted_rows": total_tgt_avail,
        "matched_steps": len(tgt_recs),
        "matched_boards": len([m for m, q in quotas.items() if q > 0]),
        "quotas_by_map": {m: q for m, q in quotas.items() if q > 0},
        "targeted_path": str(tgt_path),
        "random_path": str(rnd_path),
        "targeted_conflict_frac": round(sum(1 for r in tgt_recs if r["is_conflict"]) / max(1, len(tgt_recs)), 4),
        "targeted_combat_frac": round(sum(1 for r in tgt_recs if r["is_combat"]) / max(1, len(tgt_recs)), 4),
        "targeted_disagree_rate_exec": round(sum(r["disagree_exec"] for r in tgt_recs) / tgt_ants, 4),
        "random_conflict_frac": round(sum(1 for r in rnd_recs if r["is_conflict"]) / max(1, len(rnd_recs)), 4),
        "random_combat_frac": round(sum(1 for r in rnd_recs if r["is_combat"]) / max(1, len(rnd_recs)), 4),
        "random_disagree_rate_exec": round(sum(r["disagree_exec"] for r in rnd_recs) / rnd_ants, 4),
    }
    (out_dir / "exp172_collect_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def load_rows_with_wf_sidecar(data_path: Path) -> Rows:
    rows = Rows(data_path)
    bin_path = data_path.with_suffix("").with_suffix(".wf_mem.bin")
    idx_path = data_path.with_suffix("").with_suffix(".wf_mem.idx.npy")
    if not bin_path.exists() or not idx_path.exists():
        raise FileNotFoundError(f"未找到精确因果 wavefront 记忆侧载文件: {bin_path} / {idx_path}")
    offsets = np.load(idx_path, allow_pickle=False)
    if len(offsets) != len(rows):
        raise ValueError(f"侧载记忆索引长度 {len(offsets)} 与数据集行数 {len(rows)} 不匹配")
    raw_bytes = bin_path.read_bytes()
    rows.wavefront_mem_zlib = [raw_bytes[int(off) : int(off) + int(length)] for off, length in offsets]
    rows.wavefront_planes = WAVEFRONT_N_MEMORY
    return rows


def train_exp172_finetune_bc(
    data_path: Path,
    init_weights_path: Path,
    out_dir: Path,
    dev: torch.device,
    *,
    epochs: int = 4,
    batch_size: int = 64,
    lr: float = 4e-4,
    seed: int = 20261227,
    holdout: float = 0.05,
    board_balance: str = "sqrt",
    augment_d4: bool = True,
    ema_decay: float = 0.999,
    stay_logit_bias: float = 0.0,
) -> dict[str, Any]:
    # 在相同预算与因果 wavefront 记忆下执行定向 vs 随机对照微调
    torch.manual_seed(seed)
    rng = random.Random(seed)
    aug_rng = random.Random(seed + 1337)
    rows = load_rows_with_wf_sidecar(data_path)
    ckpt = torch.load(init_weights_path, map_location="cpu", weights_only=True)
    spec = dict(ckpt["spec"]) if isinstance(ckpt, dict) and "spec" in ckpt else dict(classes()["micro"])
    if spec.get("arch") in ("trunk", "percell", "res_trunk"):
        spec.pop("stride", None)
    model = nets.build(spec, memory="wavefront").to(dev)
    state_dict = ckpt["trunk"] if (isinstance(ckpt, dict) and "trunk" in ckpt) else ckpt
    model.load_state_dict(state_dict)
    if stay_logit_bias != 0.0:
        with torch.no_grad():
            model.trunk.head.bias[4] += float(stay_logit_bias)

    train_idx, val_idx = episode_split_indices(rows, holdout, rng)
    decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 1e-4},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=lr,
    )
    steps_per_epoch = max(1, len(bc_batches(rows, train_idx, batch_size, random.Random(seed), shuffle=False)))
    total_steps = max(1, steps_per_epoch * max(epochs, 1))
    warmup_steps = max(1, int(round(0.05 * total_steps))) if total_steps >= 10 else 0

    def _lr_lambda(step_idx: int) -> float:
        if warmup_steps > 0 and step_idx < warmup_steps:
            return 0.05 + 0.95 * float(step_idx + 1) / float(warmup_steps)
        prog = min(1.0, float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    ema = ModelEMA(model, decay=ema_decay) if ema_decay > 0.0 else None
    val_chunks = bc_batches(rows, val_idx, batch_size, rng, shuffle=False)

    out_dir.mkdir(parents=True, exist_ok=True)
    best_metric = float("inf")
    history: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        chunks = bc_batches(rows, train_idx, batch_size, rng)
        tl, ta, n = bc_run_epoch(
            model,
            rows,
            chunks,
            dev,
            opt=opt,
            memory="wavefront",
            sched=sched,
            ema=ema,
            augment_d4=augment_d4,
            aug_rng=aug_rng,
            board_balance=board_balance,
        )
        if ema is not None:
            with ema.average_scope(model):
                vl, va, vn = bc_run_epoch(
                    model,
                    rows,
                    val_chunks,
                    dev,
                    memory="wavefront",
                    board_balance=board_balance,
                )
        else:
            vl, va, vn = bc_run_epoch(
                model,
                rows,
                val_chunks,
                dev,
                memory="wavefront",
                board_balance=board_balance,
            )
        rec = {"epoch": epoch, "train_loss": tl, "train_acc": ta, "val_loss": vl, "val_acc": va, "ants": n}
        history.append(rec)
        sel = vl if vn > 0 else tl
        if sel < best_metric:
            best_metric = sel
            if ema is not None:
                with ema.average_scope(model):
                    ckpt_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            else:
                ckpt_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(
                {
                    "trunk": ckpt_state,
                    "class": "micro",
                    "arch": spec["arch"],
                    "spec": spec,
                    "memory": "wavefront",
                    "seed": seed,
                    "engine_digest": rows.header["engine_digest"],
                },
                out_dir / "best.pt",
            )
    (out_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    return {"best_pt": str(out_dir / "best.pt"), "best_val_loss": best_metric, "epochs": history}


# ==============================================================================
# EXP-173: Plackett-Luce Gumbel-Top-K 排序空间精确比率仲裁感知 MAPPO
# ==============================================================================


def plackett_luce_log_prob(
    logits: torch.Tensor,
    rankings: torch.Tensor,
    legal_mask: torch.Tensor,
) -> torch.Tensor:
    """计算完整无放回合法动作排序 `rankings` 在 Plackett-Luce 模型下的精确对数概率。

    - `logits`: `[N, 5]` 原始掩码后策略输出；
    - `rankings`: `[N, 5]` `int64` 排列，所有合法动作均排在非法动作之前；
    - `legal_mask`: `[N, 5]` 布尔掩码，每行至少包含 1 个合法动作（通常为 `STAY`）。
    返回形状 `[N]` 的 `float32` 精确对数概率，对 `logits` 完全可微且无 NaN。
    """
    logits_f = logits.float()
    ordered_logits = logits_f.gather(1, rankings)
    ordered_legal = legal_mask.gather(1, rankings)

    total_lp = torch.zeros(logits_f.shape[0], dtype=torch.float32, device=logits_f.device)
    neg_inf = torch.full_like(ordered_logits, -float("inf"))
    for m in range(N_MOVES):
        has_step = ordered_legal[:, m]
        rem_mask = ordered_legal[:, m:]
        rem_logits = torch.where(rem_mask, ordered_logits[:, m:], neg_inf[:, m:])
        # 对于已超出当前合法动作数 k 的尾步，替换全零避免 logsumexp(-inf) 产生反向 NaN
        safe_rem = torch.where(has_step.unsqueeze(1), rem_logits, torch.zeros_like(rem_logits))
        denom = torch.logsumexp(safe_rem, dim=-1)
        step_lp = ordered_logits[:, m] - denom
        total_lp = total_lp + torch.where(has_step, step_lp, torch.zeros_like(step_lp))
    return total_lp


def sample_plackett_luce_rankings(
    logits: torch.Tensor,
    legal_mask: torch.Tensor,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """借助 Gumbel-Top-K 从合法动作支持集精确无放回采样全排序 `r_i ~ pi_theta(.|s,i)`。"""
    logits_f = logits.float()
    n = logits_f.shape[0]
    if n == 0:
        return (
            torch.zeros((0, N_MOVES), dtype=torch.int64, device=logits_f.device),
            torch.zeros((0,), dtype=torch.float32, device=logits_f.device),
        )
    u = torch.rand(logits_f.shape, dtype=torch.float32, device=logits_f.device, generator=generator)
    u = u.clamp(min=1e-6, max=1.0 - 1e-6)
    gumbel = -torch.log(-torch.log(u))
    # 将非法动作压至合法动作之后，并按索引逆序固定相对次序，确保同一合法集排序结构规整
    idx_bias = torch.arange(N_MOVES, dtype=torch.float32, device=logits_f.device).unsqueeze(0) * 1e-3
    illegal_scores = -1e9 - idx_bias
    noisy_scores = torch.where(legal_mask, logits_f + gumbel, illegal_scores)
    rankings = torch.argsort(noisy_scores, dim=-1, descending=True)
    log_probs = plackett_luce_log_prob(logits_f, rankings, legal_mask)
    return rankings, log_probs


def arbitrate_from_rankings(
    raw_logits: torch.Tensor,
    rankings: torch.Tensor,
    legal_mask: torch.Tensor,
    board: torch.Tensor,
    rows: _AntIndex,
    *,
    rounds: int = 3,
    stay_detour_bias: float = 6.0,
) -> tuple[np.ndarray, np.ndarray]:
    """确定性消费各蚂蚁采样的排序 `r_i`，通过原生 `arbitrate_policy_logits` 输出无碰撞执行动作 `a_exec`。

    返回 `(a_exec, a_prop)`，其中 `a_prop = rankings[:, 0]`，两者均严格为 `int64` 动作索引，
    且训练更新期仅在 `rankings` 上重算精确 `plackett_luce_log_prob` 而不混用 `a_prop`/`a_exec`。
    """
    n = rows.n
    if n == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)

    dev = raw_logits.device
    b_idx = rows.board[:n]
    r_idx = rows.r[:n]
    c_idx = rows.c[:n]

    ant_raw = raw_logits[b_idx, :, r_idx, c_idx].float()
    max_raw = ant_raw.max(dim=-1, keepdim=True).values
    rank_pos = torch.empty((n, N_MOVES), dtype=torch.float32, device=dev)
    pos_vals = torch.arange(N_MOVES, dtype=torch.float32, device=dev).unsqueeze(0).expand(n, N_MOVES)
    rank_pos.scatter_(1, rankings, pos_vals)

    # 保持首选动作与 raw_logits 同量级的跨蚁仲裁优先级，合法次序严格由采样排序 rank_pos 决定
    pref_scores = max_raw - rank_pos * 0.5
    if stay_detour_bias != 0.0:
        top_is_move = rankings[:, 0:1] != 4
        has_legal_move = legal_mask[:, :4].any(dim=-1, keepdim=True)
        detour_pen = (top_is_move & has_legal_move).float() * float(stay_detour_bias)
        pref_scores = torch.cat([pref_scores[:, :4], pref_scores[:, 4:5] - detour_pen], dim=1)
    pref_scores = torch.where(legal_mask, pref_scores, torch.full_like(pref_scores, -1e4))

    grid_pref = torch.full_like(raw_logits, -1e4)
    grid_pref[b_idx, :, r_idx, c_idx] = pref_scores
    arb_grid = nets.arbitrate_policy_logits(
        grid_pref,
        board,
        rounds=rounds,
        stay_detour_bias=0.0,
    )
    a_exec_t = arb_grid[b_idx, :, r_idx, c_idx].argmax(dim=-1)
    a_prop_t = rankings[:, 0]
    return a_exec_t.cpu().numpy().astype(np.int64), a_prop_t.cpu().numpy().astype(np.int64)


@dataclass
class RankingTrajectory:
    obs: list[dict] = field(default_factory=list)
    boards: list[np.ndarray] = field(default_factory=list)
    privileged: list[np.ndarray] = field(default_factory=list)
    rankings: list[np.ndarray] = field(default_factory=list)
    legal_masks: list[np.ndarray] = field(default_factory=list)
    logp: list[np.ndarray] = field(default_factory=list)
    exec_actions: list[np.ndarray] = field(default_factory=list)
    prop_actions: list[np.ndarray] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    memories: list[np.ndarray] = field(default_factory=list)
    last_score: int = 0
    last_ants: int = 0
    primed: bool = False
    finished: bool = False
    bootstrap_value: float | None = None


@dataclass
class _RankingMinibatch:
    boards: torch.Tensor
    privileged: torch.Tensor
    mem_in: torch.Tensor | None
    board_counts: torch.Tensor
    board: torch.Tensor
    r: torch.Tensor
    c: torch.Tensor
    rankings: torch.Tensor
    legal_masks: torch.Tensor
    ret: torch.Tensor
    old_lp: torch.Tensor
    adv: torch.Tensor
    mask: torch.Tensor
    n: int


class _RankingGroup:
    def __init__(self, samples: list[dict[str, Any]], members: list[int], dev: torch.device):
        self.n = len(members)
        mine = [np.asarray(samples[i]["obs"]["mine"], dtype=np.int64).reshape(-1, 2) for i in members]
        self.counts = np.array([len(m) for m in mine], dtype=np.int64)
        self.starts = np.cumsum(self.counts) - self.counts
        rc = np.concatenate(mine)
        self.r, self.c = rc[:, 0], rc[:, 1]
        self.rankings = np.concatenate([samples[i]["rankings"] for i in members], axis=0).astype(np.int64)
        self.legal_masks = np.concatenate([samples[i]["legal_masks"] for i in members], axis=0).astype(np.bool_)
        self.old_lp = np.concatenate([samples[i]["logp"] for i in members]).astype(np.float32)
        self.adv = np.concatenate([samples[i]["adv"] for i in members]).astype(np.float32)
        self.ret = np.array([samples[i]["ret"] for i in members], dtype=np.float32)

        self.boards = torch.from_numpy(np.concatenate([samples[i]["board"] for i in members], 0)).to(dev)
        self.privileged = torch.from_numpy(np.concatenate([samples[i]["privileged"] for i in members], 0)).to(dev)
        self.has_mem = samples[members[0]].get("mem") is not None
        self.mems = (
            torch.from_numpy(np.concatenate([samples[i]["mem"] for i in members], 0)).to(dev)
            if self.has_mem
            else None
        )

    def minibatches(self, order: np.ndarray, size: int, dev: torch.device):
        for start in range(0, len(order), size):
            sel = order[start : start + size]
            cnt = self.counts[sel]
            n = int(cnt.sum())
            m = _bucket(n)
            ant = np.arange(n) + np.repeat(self.starts[sel] - (np.cumsum(cnt) - cnt), cnt)

            b_len = len(sel)
            board_idx = np.zeros(m, dtype=np.int64)
            r_idx = np.zeros(m, dtype=np.int64)
            c_idx = np.zeros(m, dtype=np.int64)
            # 填充位仅 STAY(4) 合法，首动作必须设为 STAY 以免聚集非法方向产生 -inf 对数概率
            rank_buf = np.tile(np.array([4, 0, 1, 2, 3], dtype=np.int64), (m, 1))
            legal_buf = np.zeros((m, N_MOVES), dtype=bool)
            legal_buf[:, 4] = True
            old_lp_buf = np.zeros(m, dtype=np.float32)
            adv_buf = np.zeros(m, dtype=np.float32)
            mask_buf = np.zeros(m, dtype=np.float32)

            if n > 0:
                board_idx[:n] = np.repeat(np.arange(b_len), cnt)
                r_idx[:n] = self.r[ant]
                c_idx[:n] = self.c[ant]
                rank_buf[:n] = self.rankings[ant]
                legal_buf[:n] = self.legal_masks[ant]
                old_lp_buf[:n] = self.old_lp[ant]
                adv_buf[:n] = self.adv[ant]
                mask_buf[:n] = 1.0

            sel_t = torch.from_numpy(sel).to(dev)
            yield _RankingMinibatch(
                boards=self.boards.index_select(0, sel_t),
                privileged=self.privileged.index_select(0, sel_t),
                mem_in=self.mems.index_select(0, sel_t) if self.mems is not None else None,
                board_counts=torch.from_numpy(cnt.astype(np.float32)).to(dev),
                board=torch.from_numpy(board_idx).to(dev),
                r=torch.from_numpy(r_idx).to(dev),
                c=torch.from_numpy(c_idx).to(dev),
                rankings=torch.from_numpy(rank_buf).to(dev),
                legal_masks=torch.from_numpy(legal_buf).to(dev),
                ret=torch.from_numpy(self.ret[sel]).to(dev),
                old_lp=torch.from_numpy(old_lp_buf).to(dev),
                adv=torch.from_numpy(adv_buf).to(dev),
                mask=torch.from_numpy(mask_buf).to(dev),
                n=n,
            )


class Idea017MAPPORunner:
    """支持 `categorical_raw` 与 `plackett_luce_arbitrated` (EXP-173) 两种采样/执行模式的训练推演器。"""

    def __init__(
        self,
        model: ActorCriticWithSeparateCritic,
        env: Env,
        dev: torch.device,
        reward_config: RewardConfig,
        *,
        policy_space: str = "plackett_luce_arbitrated",
        arbitrate_rounds: int = 3,
        stay_detour_bias: float = 6.0,
        seed: int = 0,
        max_turns: int = 1000,
        opponent_drivers: list | None = None,
    ):
        if policy_space not in ("categorical_raw", "plackett_luce_arbitrated"):
            raise ValueError(f"未知 policy_space: {policy_space!r}")
        self.model = model
        self.env = env
        self.dev = dev
        self.reward = reward_config
        self.policy_space = policy_space
        self.arbitrate_rounds = int(arbitrate_rounds)
        self.stay_detour_bias = float(stay_detour_bias)
        self.max_turns = int(max_turns)
        self.rng = np.random.default_rng(seed)
        self.torch_gen = torch.Generator(device=dev)
        self.torch_gen.manual_seed(seed + 17)
        self.opponent_drivers = list(opponent_drivers) if opponent_drivers else []

        self.step = env.reset()
        self.open: dict[tuple[int, int], RankingTrajectory] = {}
        self.memories: dict[tuple[int, int], np.ndarray] = {}
        self.opp_memories: dict[tuple[int, int], object] = {}
        self.opp_explored: dict[tuple[int, int], np.ndarray] = {}
        self.done: list[RankingTrajectory] = []
        self.returns: list[float] = []
        self.total_ant_steps: int = 0
        self.arb_flip_steps: int = 0
        self.memory_planes = int(getattr(model.actor, "memory_planes", WAVEFRONT_N_MEMORY))

    def _is_learner_seat(self, ep: int, seat: int, scores: list[int] | None) -> bool:
        if not self.opponent_drivers:
            return True
        p = len(scores) if scores else 2
        return seat == (ep % max(1, p))

    def _opp_driver_for(self, ep: int, seat: int):
        return self.opponent_drivers[(ep + seat) % len(self.opponent_drivers)]

    def _act_opponent(self, drv, seat, b7: np.ndarray) -> str:
        key = (seat.ep, seat.seat)
        rows_h, cols_w = seat.obs["size"]
        if hasattr(drv, "act_with_state"):
            mem_prev = self.opp_memories.get(key)
            if not isinstance(mem_prev, np.ndarray) or mem_prev.shape[2:] != (rows_h, cols_w):
                mem_prev = None
            order_str, next_mem = drv.act_with_state(seat.obs, b7, mem_prev, self.rng)
            if next_mem is not None:
                self.opp_memories[key] = next_mem
            return order_str

        mem_dict = self.opp_memories.get(key)
        if not isinstance(mem_dict, dict):
            mem_dict = None
        if getattr(drv, "_accepts_explored", False):
            self.opp_explored[key] = update_explored_from_obs(self.opp_explored.get(key), seat.obs)
            order_str, _ = drv.act(seat.obs, mem_dict, explored=self.opp_explored[key])
        else:
            order_str, _ = drv.act(seat.obs, mem_dict)
        opp_mode = getattr(drv, "memory_mode", "where")
        self.opp_memories[key] = remember(mem_dict, seat.obs, mode=("where" if opp_mode == "wavefront" else opp_mode))
        return order_str

    @torch.no_grad()
    def _act_learner_group(
        self,
        boards: np.ndarray,
        mem_in: np.ndarray,
        priv: np.ndarray,
        rows: _AntIndex,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        t_b = torch.from_numpy(boards).to(self.dev)
        t_m = torch.from_numpy(mem_in).to(self.dev)
        t_p = torch.from_numpy(priv).to(self.dev)
        logits, mem_next_t = self.model.step_actor_raw(t_b, t_m)
        values = self.model.forward_critic(t_b, t_m, t_p)
        mem_next_np = mem_next_t.detach().cpu().to(torch.int8).numpy()
        vals_np = values.float().cpu().numpy()

        n = rows.n
        if n == 0:
            return (
                np.zeros((0,), dtype=np.int64),
                np.zeros((0,), dtype=np.int64),
                np.zeros((0, N_MOVES), dtype=np.int64),
                np.zeros((0, N_MOVES), dtype=bool),
                np.zeros((0,), dtype=np.float32),
                vals_np,
                mem_next_np,
            )

        b_idx = rows.board[:n]
        r_idx = rows.r[:n]
        c_idx = rows.c[:n]
        per_ant_logits = logits[b_idx, :, r_idx, c_idx].float()
        legal_grid = compute_legal_action_mask(t_b)
        per_ant_legal = legal_grid[b_idx, :, r_idx, c_idx]

        if self.policy_space == "plackett_luce_arbitrated":
            rankings_t, pl_logp_t = sample_plackett_luce_rankings(per_ant_logits, per_ant_legal, generator=self.torch_gen)
            a_exec, a_prop = arbitrate_from_rankings(
                logits,
                rankings_t,
                per_ant_legal,
                t_b,
                rows,
                rounds=self.arbitrate_rounds,
                stay_detour_bias=self.stay_detour_bias,
            )
            return (
                a_exec,
                a_prop,
                rankings_t.cpu().numpy().astype(np.int64),
                per_ant_legal.cpu().numpy().astype(bool),
                pl_logp_t.cpu().numpy().astype(np.float32),
                vals_np,
                mem_next_np,
            )

        # categorical_raw 模式：在合法支持集上直接 softmax 采样单动作，并以主选为首构造兼容排序字段
        masked_cat = torch.where(per_ant_legal, per_ant_logits, torch.full_like(per_ant_logits, -float("inf")))
        logp_all = torch.log_softmax(masked_cat, dim=-1)
        probs_np = torch.softmax(masked_cat, dim=-1).cpu().numpy()
        picks = _sample_categorical(probs_np, self.rng)
        ant_logp = logp_all.cpu().numpy()[np.arange(n), picks].astype(np.float32)
        rankings_np = np.tile(np.arange(N_MOVES, dtype=np.int64), (n, 1))
        for i in range(n):
            p = int(picks[i])
            if p != 0:
                rankings_np[i, p] = 0
                rankings_np[i, 0] = p
        return (
            picks,
            picks.copy(),
            rankings_np,
            per_ant_legal.cpu().numpy().astype(bool),
            ant_logp,
            vals_np,
            mem_next_np,
        )

    def collect(self, steps: int) -> dict[str, Any]:
        self.done, self.returns = [], []
        self.total_ant_steps = 0
        self.arb_flip_steps = 0
        for _ in range(steps):
            actions: list[str] = [""] * len(self.step.seats)

            for group in self.step.groups:
                learner_pos: list[int] = []
                learner_indices: list[int] = []
                for k, idx in enumerate(group.indices):
                    s = self.step.seats[idx]
                    scores = self.step.scores.get(s.ep)
                    if self._is_learner_seat(s.ep, s.seat, scores):
                        learner_pos.append(k)
                        learner_indices.append(idx)
                    else:
                        drv = self._opp_driver_for(s.ep, s.seat)
                        actions[idx] = self._act_opponent(drv, s, group.boards[k : k + 1])

                if not learner_indices:
                    continue

                h, w = group.size
                priv_list = []
                board_list = []
                mem_list = []
                for k, idx in zip(learner_pos, learner_indices):
                    s = self.step.seats[idx]
                    scores = self.step.scores.get(s.ep)
                    seat_count = len(scores) if scores else 2
                    priv_list.append(
                        extract_privileged_vector_v2(
                            s.obs, scores, s.seat, s.turn, max_turns=self.max_turns, seat_count=seat_count
                        )
                    )
                    key = (s.ep, s.seat)
                    m_arr = self.memories.get(key)
                    if m_arr is None or m_arr.shape[2:] != (h, w):
                        m_arr = np.zeros((1, self.memory_planes, h, w), dtype=np.int8)
                        self.memories[key] = m_arr
                    board_list.append(group.boards[k : k + 1])
                    mem_list.append(m_arr.copy())

                g_boards = np.concatenate(board_list, axis=0)
                g_mem = np.concatenate(mem_list, axis=0)
                g_priv = np.stack(priv_list, axis=0)
                rows = _AntIndex(self.step.seats, learner_indices).to(self.dev)

                a_exec, a_prop, rankings, legal_masks, ant_lp, vals, mem_next_np = self._act_learner_group(
                    g_boards, g_mem, g_priv, rows
                )
                self.total_ant_steps += int(rows.n)
                self.arb_flip_steps += int(np.sum(a_exec != a_prop))
                orders = orders_from_indices(a_exec, rows.counts)

                at = 0
                for g_i, i in enumerate(learner_indices):
                    cnt = rows.counts[g_i]
                    actions[i] = orders[g_i]
                    s = self.step.seats[i]
                    key = (s.ep, s.seat)
                    self.memories[key] = mem_next_np[g_i : g_i + 1].copy()

                    traj = self.open.setdefault(key, RankingTrajectory())
                    if not traj.obs:
                        traj.last_ants = len(s.obs["mine"])
                    traj.obs.append(s.obs)
                    traj.boards.append(g_boards[g_i : g_i + 1])
                    traj.privileged.append(g_priv[g_i : g_i + 1])
                    traj.exec_actions.append(a_exec[at : at + cnt].copy())
                    traj.prop_actions.append(a_prop[at : at + cnt].copy())
                    traj.rankings.append(rankings[at : at + cnt].copy())
                    traj.legal_masks.append(legal_masks[at : at + cnt].copy())
                    traj.logp.append(ant_lp[at : at + cnt].copy())
                    traj.values.append(float(vals[g_i]))
                    traj.memories.append(g_mem[g_i : g_i + 1].copy())
                    at += cnt

            prev = self.step
            self.step = self.env.step(actions)
            self._reward(prev)
            self._close(self.step.ended)

        if self.open and self.step.groups:
            self._compute_open_bootstraps()

        return {
            "episodes": len(self.returns),
            "mean_return": float(np.mean(self.returns)) if self.returns else 0.0,
            "arb_flip_rate": float(self.arb_flip_steps / max(1, self.total_ant_steps)),
            "ant_steps": self.total_ant_steps,
        }

    def _reward(self, prev) -> None:
        r = self.reward
        next_seats = {(s.ep, s.seat): s for s in self.step.seats}
        ended_scores = {e.ep: e.scores for e in self.step.ended}
        ended_eps = set(ended_scores)
        for s in prev.seats:
            key = (s.ep, s.seat)
            if key not in next_seats and s.ep not in ended_eps:
                self.opp_memories.pop(key, None)
                self.opp_explored.pop(key, None)
            traj = self.open.get(key)
            if traj is None or len(traj.rewards) >= len(traj.obs):
                continue
            scores = self.step.scores.get(s.ep) or ended_scores.get(s.ep)
            if scores is None:
                traj.rewards.append(0.0)
                continue
            mine_sc = scores[s.seat]
            ants = len(next_seats[key].obs["mine"]) if key in next_seats else 0
            if not traj.primed:
                traj.last_score = mine_sc
                traj.last_ants = len(s.obs["mine"])
                traj.primed = True
            ds = mine_sc - traj.last_score
            env_r = r.score * ds + r.ants * (ants - traj.last_ants)
            traj.last_score, traj.last_ants = mine_sc, ants
            traj.rewards.append(float(env_r))

            if key not in next_seats and s.ep not in ended_eps:
                self.memories.pop(key, None)
                tr = self.open.pop(key, None)
                if tr is not None and tr.obs:
                    tr.rewards[-1] += self.reward.win * (-1.0)
                    tr.finished = True
                    tr.bootstrap_value = 0.0
                    self.done.append(tr)
                    self.returns.append(float(sum(tr.rewards)))

    def _close(self, ended) -> None:
        for e in ended:
            for seat in range(e.seat_count):
                key = (e.ep, seat)
                self.opp_memories.pop(key, None)
                self.opp_explored.pop(key, None)
                self.memories.pop(key, None)
                traj = self.open.pop(key, None)
                if traj is None or not traj.obs:
                    continue
                outcome = rank_quantile_outcome(e.ranks, seat)
                while len(traj.rewards) < len(traj.obs):
                    traj.rewards.append(0.0)
                traj.rewards[-1] += self.reward.win * outcome
                traj.finished = True
                traj.bootstrap_value = 0.0
                self.done.append(traj)
                self.returns.append(float(sum(traj.rewards)))

    @torch.no_grad()
    def _compute_open_bootstraps(self) -> None:
        for group in self.step.groups:
            keys = []
            b_list, m_list, p_list = [], [], []
            h, w = group.size
            for k, idx in enumerate(group.indices):
                s = self.step.seats[idx]
                key = (s.ep, s.seat)
                if key not in self.open or not self.open[key].obs:
                    continue
                keys.append(key)
                scores = self.step.scores.get(s.ep)
                seat_count = len(scores) if scores else 2
                p_list.append(
                    extract_privileged_vector_v2(
                        s.obs, scores, s.seat, s.turn, max_turns=self.max_turns, seat_count=seat_count
                    )
                )
                m_arr = self.memories.get(key)
                if m_arr is None or m_arr.shape[2:] != (h, w):
                    m_arr = np.zeros((1, self.memory_planes, h, w), dtype=np.int8)
                b_list.append(group.boards[k : k + 1])
                m_list.append(m_arr)
            if not keys:
                continue
            v_next = self.model.forward_critic(
                torch.from_numpy(np.concatenate(b_list, axis=0)).to(self.dev),
                torch.from_numpy(np.concatenate(m_list, axis=0)).to(self.dev),
                torch.from_numpy(np.stack(p_list, axis=0)).to(self.dev),
            )
            v_np = v_next.float().cpu().numpy()
            for j, key in enumerate(keys):
                self.open[key].bootstrap_value = float(v_np[j])

    def harvest(self) -> list[RankingTrajectory]:
        batch = list(self.done)
        for key, traj in list(self.open.items()):
            if len(traj.rewards) >= len(traj.obs) and traj.obs:
                batch.append(traj)
                self.open[key] = RankingTrajectory(
                    last_score=traj.last_score,
                    last_ants=traj.last_ants,
                    primed=True,
                )
        return batch


def update_ranking_mappo(
    model: ActorCriticWithSeparateCritic,
    actor_opt: torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer,
    batch: list[RankingTrajectory],
    reward_cfg: RewardConfig,
    dev: torch.device,
    *,
    policy_space: str = "plackett_luce_arbitrated",
    epochs: int = 4,
    clip: float = 0.2,
    entropy_coef: float = 0.005,
    minibatch: int = 32,
    anchor_model: nn.Module | None = None,
    kl_coef: float = 0.05,
    target_kl: float = 0.25,
    critic_only: bool = False,
    board_balance: str = "sqrt",
) -> dict[str, Any]:
    # 在同一排序样本 r_i 上重算精确 log pi_theta(r_i) 与比率 exp(new_lp - old_lp)，禁止混用 a_prop/a_exec
    samples: list[dict[str, Any]] = []
    for traj in batch:
        if not traj.obs:
            continue
        if traj.finished:
            bootstrap = 0.0
        elif traj.bootstrap_value is not None:
            bootstrap = traj.bootstrap_value
        else:
            bootstrap = traj.values[-1]
        team_advs, rets = gae(traj.rewards, traj.values, bootstrap, reward_cfg.gamma, reward_cfg.lam)
        for t in range(len(traj.obs)):
            n_ants = len(traj.rankings[t])
            if n_ants == 0:
                continue
            samples.append({
                "obs": traj.obs[t],
                "board": traj.boards[t],
                "privileged": traj.privileged[t],
                "mem": traj.memories[t],
                "rankings": traj.rankings[t],
                "legal_masks": traj.legal_masks[t],
                "logp": traj.logp[t],
                "adv": np.full(n_ants, float(team_advs[t]), dtype=np.float32),
                "ret": rets[t],
            })

    if not samples:
        return {"samples": 0}

    all_adv = np.concatenate([s["adv"] for s in samples])
    adv_mean = float(all_adv.mean())
    adv_std = float(all_adv.std())
    if adv_std > 1e-8:
        for s in samples:
            s["adv"] = (s["adv"] - adv_mean) / (adv_std + 1e-8)

    by_size: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i, s in enumerate(samples):
        by_size[tuple(s["obs"]["size"])].append(i)
    groups = [_RankingGroup(samples, members, dev) for members in by_size.values()]

    rows_log = []
    early_stopped = False
    for _ in range(epochs):
        if early_stopped:
            break
        for grp in groups:
            if early_stopped:
                break
            for mb in grp.minibatches(np.random.permutation(grp.n), minibatch, dev):
                if critic_only:
                    values = model.forward_critic(mb.boards, mb.mem_in, mb.privileged)
                    v_loss = F.mse_loss(values.float(), mb.ret)
                    assert torch.isfinite(v_loss), f"critic_only 非有限损失: v_loss={v_loss.item()}"
                    critic_opt.zero_grad(set_to_none=True)
                    v_loss.backward()
                    _step_optimizer(critic_opt, list(model.critic_parameters()), None)
                    zero_t = torch.zeros((), device=dev, dtype=torch.float32)
                    rows_log.append(torch.stack([zero_t, v_loss.detach(), zero_t, zero_t, zero_t, zero_t, zero_t]))
                    continue

                logits = model.forward_actor_raw(mb.boards, mb.mem_in)
                values = model.forward_critic(mb.boards, mb.mem_in, mb.privileged)
                per_ant = logits[mb.board, :, mb.r, mb.c].float()

                if policy_space == "plackett_luce_arbitrated":
                    new_lp = plackett_luce_log_prob(per_ant, mb.rankings, mb.legal_masks)
                else:
                    masked_cat = torch.where(mb.legal_masks, per_ant, torch.full_like(per_ant, -float("inf")))
                    cat_logp = torch.log_softmax(masked_cat, dim=-1)
                    safe_act = torch.where(mb.mask > 0, mb.rankings[:, 0], torch.full_like(mb.rankings[:, 0], 4))
                    raw_new_lp = cat_logp.gather(1, safe_act.unsqueeze(1)).squeeze(1)
                    new_lp = torch.where(mb.mask > 0, raw_new_lp, torch.zeros_like(raw_new_lp))

                log_ratio = torch.where(mb.mask > 0, new_lp - mb.old_lp, torch.zeros_like(new_lp))
                ratio = torch.exp(log_ratio)
                approx_ant = ((ratio - 1.0) - log_ratio) * mb.mask
                mean_approx_kl = approx_ant.sum() / max(1, mb.n)
                board_kl = torch.zeros(mb.boards.shape[0], dtype=torch.float32, device=dev)
                if mb.n > 0:
                    board_kl.index_add_(0, mb.board[: mb.n], approx_ant[: mb.n].float())
                mean_joint_kl = board_kl.mean()

                if target_kl > 0.0 and float(mean_joint_kl.detach().item()) > target_kl:
                    early_stopped = True
                    break

                if board_balance == "sqrt":
                    ant_w = (1.0 / mb.board_counts.clamp(min=1.0).sqrt())[mb.board] * mb.mask
                elif board_balance == "inv":
                    ant_w = (1.0 / mb.board_counts.clamp(min=1.0))[mb.board] * mb.mask
                else:
                    ant_w = mb.mask
                ant_w_sum = ant_w.sum().clamp(min=1e-8)

                surr1 = ratio * mb.adv
                surr2 = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * mb.adv
                policy_loss = -(torch.min(surr1, surr2) * ant_w).sum() / ant_w_sum
                value_loss = F.mse_loss(values.float(), mb.ret)

                # 在合法动作支持集计算精确条件熵与锚点 KL，确保非法方向零梯度
                masked_l = torch.where(mb.legal_masks, per_ant, torch.full_like(per_ant, -1e4))
                logp_cat = torch.log_softmax(masked_l, dim=-1)
                probs_cat = logp_cat.exp()
                p_log_p = torch.where(mb.legal_masks & (probs_cat > 1e-12), probs_cat * logp_cat, torch.zeros_like(logp_cat))
                ent = (-p_log_p.sum(-1) * ant_w).sum() / ant_w_sum

                if anchor_model is not None and kl_coef > 0.0:
                    with torch.no_grad():
                        anchor_logits, _ = anchor_model.forward_raw(mb.boards, mb.mem_in)
                        a_per = anchor_logits[mb.board, :, mb.r, mb.c].float()
                        a_masked = torch.where(mb.legal_masks, a_per, torch.full_like(a_per, -1e4))
                        a_probs = torch.softmax(a_masked, dim=-1)
                        a_logp = torch.log_softmax(a_masked, dim=-1)
                    valid = mb.legal_masks & (a_probs > 1e-12)
                    safe_a_lp = torch.where(valid, a_logp, torch.zeros_like(a_logp))
                    safe_lp = torch.where(valid, logp_cat.clamp(min=-50.0), torch.zeros_like(logp_cat))
                    kl_ant = torch.where(valid, a_probs * (safe_a_lp - safe_lp), torch.zeros_like(a_probs)).sum(dim=-1)
                    anchor_kl = (kl_ant * ant_w).sum() / ant_w_sum
                else:
                    anchor_kl = torch.zeros((), device=dev, dtype=torch.float32)

                loss = policy_loss + 0.5 * value_loss - entropy_coef * ent + kl_coef * anchor_kl
                assert (
                    torch.isfinite(policy_loss)
                    & torch.isfinite(value_loss)
                    & torch.isfinite(ent)
                    & torch.isfinite(anchor_kl)
                    & torch.isfinite(loss)
                ), (
                    f"PPO 更新出现非有限损失: policy={policy_loss.item()}, "
                    f"value={value_loss.item()}, ent={ent.item()}, anchor_kl={anchor_kl.item()}"
                )
                actor_opt.zero_grad(set_to_none=True)
                critic_opt.zero_grad(set_to_none=True)
                loss.backward()
                _step_optimizer(actor_opt, list(model.actor_parameters()), None)
                _step_optimizer(critic_opt, list(model.critic_parameters()), None)

                clipped = (((ratio - 1.0).abs() > clip).float() * mb.mask).sum() / max(1, mb.n)
                rows_log.append(
                    torch.stack([policy_loss, value_loss, ent, clipped, anchor_kl, mean_approx_kl, mean_joint_kl]).detach()
                )

    if not rows_log:
        return {"samples": len(samples), "early_stopped": early_stopped}
    means = torch.stack(rows_log).cpu().numpy().astype(np.float64).mean(axis=0)
    return dict(
        zip(("policy", "value", "entropy", "clipped", "anchor_kl", "approx_kl", "joint_kl"), map(float, means))
    ) | {
        "samples": len(samples),
        "adv_mean": adv_mean,
        "adv_std": adv_std,
        "early_stopped": early_stopped,
    }


def train_idea017_rl(
    init_weights: Path,
    maps_spec: str,
    val_boards: list[BoardEntry],
    out_dir: Path,
    dev: torch.device,
    *,
    policy_space: str = "plackett_luce_arbitrated",
    anchor_weights: Path | None = None,
    opponent_specs: list[str] | None = None,
    models_dir: Path | None = None,
    val_opponent_weights: Path | None = None,
    train_stay_logit_bias: float = 0.0,
    eval_stay_logit_bias: float = -0.75,
    critic_warmup_iters: int = 3,
    iters: int = 40,
    rollout: int = 64,
    waves: int = 4,
    matches_per_wave: int = 4,
    max_turns: int = 1000,
    epochs: int = 4,
    minibatch: int = 32,
    clip: float = 0.2,
    entropy_coef: float = 0.005,
    lr: float = 3e-5,
    critic_lr: float = 3e-4,
    kl_coef: float = 0.05,
    target_kl: float = 0.25,
    board_balance: str = "sqrt",
    val_interval: int = 5,
    seed: int = 20261224,
) -> dict[str, Any]:
    # EXP-173 / EXP-174 统一 RL 训练环路：支持排序空间精确比率 PPO、千回合视界与验证集部署态选优
    torch.manual_seed(seed)
    np.random.seed(seed)

    actor, actor_meta = load_wavefront_actor(
        init_weights,
        dev,
        stay_logit_bias=train_stay_logit_bias,
        arbitrate_rounds=3,
        stay_detour_bias=6.0,
    )
    for p in actor.parameters():
        p.requires_grad_(True)
    actor.train()
    spec = dict(actor_meta["spec"])

    anchor_path = anchor_weights or init_weights
    anchor_model, _ = load_wavefront_actor(
        anchor_path,
        dev,
        stay_logit_bias=train_stay_logit_bias,
        arbitrate_rounds=3,
        stay_detour_bias=6.0,
    )

    model = ActorCriticWithSeparateCritic(actor, privileged_dim=11, critic_channels=40).to(dev)
    actor_opt = torch.optim.AdamW(list(model.actor_parameters()), lr=lr, weight_decay=0.0)
    critic_opt = torch.optim.AdamW(list(model.critic_parameters()), lr=critic_lr, weight_decay=1e-4)

    opp_list = opponent_specs or ["anchor", "exp100_arb", "exp085_fix", "tactical_v2"]
    opp_drivers = build_opponent_drivers(opp_list, dev=dev, anchor_model=anchor_model, models_dir=models_dir)
    map_arg = _expand_map_specs(maps_spec)

    val_opp_path = val_opponent_weights or anchor_path
    val_opp_actor, _ = load_wavefront_actor(
        val_opp_path,
        dev,
        stay_logit_bias=-0.75,
        arbitrate_rounds=3,
        stay_detour_bias=6.0,
    )

    reward_cfg = RewardConfig(score=1.0, rival=0.0, ants=0.02, win=2.0, board_balance=board_balance)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, Any]] = []
    best_train_ret = -float("inf")
    best_val_score = (-1.0, -float("inf"))
    best_val_ckpt: Path | None = None
    total_iters = critic_warmup_iters + iters
    rel_eval_bias = float(eval_stay_logit_bias) - float(train_stay_logit_bias)

    with Env(waves=waves, matches_per_wave=matches_per_wave, max_turns=max_turns, maps=map_arg, seed=seed) as env:
        runner = Idea017MAPPORunner(
            model,
            env,
            dev,
            reward_cfg,
            policy_space=policy_space,
            arbitrate_rounds=3,
            stay_detour_bias=6.0,
            seed=seed,
            max_turns=max_turns,
            opponent_drivers=opp_drivers,
        )
        for it in range(1, total_iters + 1):
            is_warmup = it <= critic_warmup_iters
            stats = runner.collect(rollout)
            batch = runner.harvest()
            upd = update_ranking_mappo(
                model,
                actor_opt,
                critic_opt,
                batch,
                reward_cfg,
                dev,
                policy_space=policy_space,
                epochs=epochs,
                clip=clip,
                entropy_coef=entropy_coef,
                minibatch=minibatch,
                anchor_model=anchor_model,
                kl_coef=kl_coef,
                target_kl=target_kl,
                critic_only=is_warmup,
                board_balance=board_balance,
            )
            rec: dict[str, Any] = {"iter": it, "warmup": is_warmup, **stats, **upd}

            _save_mappo_checkpoint(out_dir, "latest.pt", model, spec, "wavefront", rec)
            if not is_warmup and stats["episodes"] > 0 and stats["mean_return"] >= best_train_ret:
                best_train_ret = float(stats["mean_return"])
                _save_mappo_checkpoint(out_dir, "best_train_return.pt", model, spec, "wavefront", rec)

            if not is_warmup and val_boards and (it == total_iters or (val_interval > 0 and (it - critic_warmup_iters) % val_interval == 0)):
                snap_path = ckpt_dir / f"iter_{it:03d}.pt"
                _save_mappo_checkpoint(ckpt_dir, f"iter_{it:03d}.pt", model, spec, "wavefront", rec)
                eval_actor, _ = load_wavefront_actor(
                    snap_path,
                    dev,
                    stay_logit_bias=rel_eval_bias,
                    arbitrate_rounds=3,
                    stay_detour_bias=6.0,
                )
                val_res = evaluate_policy_vs_opponent_env(
                    eval_actor,
                    val_opp_actor,
                    val_boards,
                    dev,
                    max_turns=max_turns,
                    seed_base=seed + 50000,
                    sampling="argmax",
                    arbitration=True,
                    flips_2p=(0, 1),
                    rotations_ms=(0, 1),
                )
                rec["val_weighted_rank_pct"] = val_res["weighted_rank_pct"]
                rec["val_hold_rate"] = val_res["overall"]["hold_rate"]
                rec["val_own_hill_hold_rate"] = val_res["overall"]["on_own_hill_hold_rate"]
                healthy = (
                    val_res["overall"]["hold_rate"] <= 0.08
                    and val_res["overall"]["on_own_hill_hold_rate"] <= 0.05
                )
                key_score = (
                    (1 if healthy else 0),
                    float(val_res["weighted_rank_pct"]),
                    float(val_res["overall"]["mean_score"]),
                )
                if key_score > best_val_score:
                    best_val_score = key_score
                    best_val_ckpt = _save_mappo_checkpoint(out_dir, "best_val_match.pt", model, spec, "wavefront", rec)
                actor.train()

            history.append(rec)

    if best_val_ckpt is None:
        best_val_ckpt = _save_mappo_checkpoint(out_dir, "best_val_match.pt", model, spec, "wavefront", history[-1] if history else {})
    if not (out_dir / "best_train_return.pt").exists():
        _save_mappo_checkpoint(out_dir, "best_train_return.pt", model, spec, "wavefront", history[-1] if history else {})

    (out_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    return {
        "best_val_match_pt": str(best_val_ckpt),
        "best_train_return_pt": str(out_dir / "best_train_return.pt"),
        "latest_pt": str(out_dir / "latest.pt"),
        "history": history,
    }


def export_idea017_model(
    weights_path: Path,
    model_out_dir: Path,
    *,
    stay_logit_bias: float = -0.75,
    train_stay_logit_bias: float = 0.0,
    arbitrate_rounds: int = 3,
    stay_detour_bias: float = 6.0,
    method: str = "idea017: arbitration-aware MARL",
) -> dict[str, Any]:
    # 导出并调用官方 tinybrains check 校验 131,072 B 与 6 B/cell 预算
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
    spec = dict(ckpt["spec"]) if isinstance(ckpt, dict) and "spec" in ckpt else dict(classes()["micro"])
    spec = override_spec(spec, type("Args", (), {"arch": spec.get("arch"), "channels": spec.get("channels"), "blocks": spec.get("blocks")})())
    trunk = nets.build(spec, memory="wavefront")
    trunk.arbitrate_rounds = int(arbitrate_rounds)
    trunk.stay_detour_bias = float(stay_detour_bias)
    trunk.load_state_dict(ckpt["trunk"] if (isinstance(ckpt, dict) and "trunk" in ckpt) else ckpt)
    rel_bias = float(stay_logit_bias) - float(train_stay_logit_bias)
    if rel_bias != 0.0:
        with torch.no_grad():
            trunk.trunk.head.bias[4] += rel_bias
    metrics = export_onnx_bundle(
        trunk,
        "micro",
        model_out_dir,
        method=method,
        repro=f"idea017 export from {weights_path}",
        memory_flat_bytes=102400,
        memory_cell_bytes=1,
    )
    if metrics.get("engine_digest") != EXPECTED_DIGEST:
        raise AssertionError(f"引擎摘要不匹配: {metrics.get('engine_digest')} != {EXPECTED_DIGEST}")
    return metrics


def evaluate_blind_multiseed(
    candidate_runs: list[tuple[int, Path]],
    baseline_weights_path: Path,
    blind_boards: list[BoardEntry],
    dev: torch.device,
    *,
    cand_stay_logit_bias: float = -0.75,
    base_stay_logit_bias: float = -0.75,
    max_turns: int = 1000,
    seed_base: int = 20264100,
) -> dict[str, Any]:
    # 多种子盲测汇总：先在棋盘内聚合种子均值，再以棋盘为单元执行 10,000-Bootstrap 检验与 M77 前后半场分析
    base_actor, _ = load_wavefront_actor(
        baseline_weights_path,
        dev,
        stay_logit_bias=base_stay_logit_bias,
        arbitrate_rounds=3,
        stay_detour_bias=6.0,
    )
    base_eval = evaluate_policy_vs_opponent_env(
        base_actor,
        base_actor,
        blind_boards,
        dev,
        max_turns=max_turns,
        seed_base=seed_base,
        sampling="argmax",
        arbitration=True,
        collect_turn_split=True,
    )

    seed_results: dict[int, dict[str, Any]] = {}
    for train_seed, pt_path in candidate_runs:
        c_actor, _ = load_wavefront_actor(
            pt_path,
            dev,
            stay_logit_bias=cand_stay_logit_bias,
            arbitrate_rounds=3,
            stay_detour_bias=6.0,
        )
        seed_results[int(train_seed)] = evaluate_policy_vs_opponent_env(
            c_actor,
            base_actor,
            blind_boards,
            dev,
            max_turns=max_turns,
            seed_base=seed_base,
            sampling="argmax",
            arbitration=True,
            collect_turn_split=True,
        )

    all_board_ids = sorted(base_eval["board_rank_pct"].keys())
    deltas_rank: list[float] = []
    deltas_hold: list[float] = []
    deltas_own_hold: list[float] = []
    fam_deltas: list[tuple[str, float]] = []

    for mid in all_board_ids:
        c_vals = [seed_results[s]["board_rank_pct"][mid] for s in seed_results]
        b_val = base_eval["board_rank_pct"][mid]
        d = float(np.mean(c_vals)) - float(b_val)
        deltas_rank.append(d)
        fam_deltas.append((base_eval["board_families"][mid], d))

        c_holds = [
            float(np.mean([m["hold_orders"] / max(1, m["all_orders"]) for m in seed_results[s]["matches"] if m["map_id"] == mid]))
            for s in seed_results
        ]
        b_hold = float(np.mean([m["hold_orders"] / max(1, m["all_orders"]) for m in base_eval["matches"] if m["map_id"] == mid]))
        deltas_hold.append((b_hold - float(np.mean(c_holds))) * 100.0)

        c_own = [
            float(np.mean([m["on_own_hill_hold"] / max(1, m["on_own_hill_steps"]) for m in seed_results[s]["matches"] if m["map_id"] == mid and m["on_own_hill_steps"] > 0] or [0.0]))
            for s in seed_results
        ]
        b_own = float(np.mean([m["on_own_hill_hold"] / max(1, m["on_own_hill_steps"]) for m in base_eval["matches"] if m["map_id"] == mid and m["on_own_hill_steps"] > 0] or [0.0]))
        deltas_own_hold.append((b_own - float(np.mean(c_own))) * 100.0)

    seed_weighted = [seed_results[s]["weighted_rank_pct"] for s in sorted(seed_results.keys())]
    seed_holds = [seed_results[s]["overall"]["hold_rate"] for s in sorted(seed_results.keys())]
    seed_own_holds = [seed_results[s]["overall"]["on_own_hill_hold_rate"] for s in sorted(seed_results.keys())]

    boot_rank = bootstrap_paired_ci(deltas_rank, n_boot=10000, seed=seed_base + 11)
    boot_hold = bootstrap_paired_ci(deltas_hold, n_boot=10000, seed=seed_base + 12)
    boot_own_hold = bootstrap_paired_ci(deltas_own_hold, n_boot=10000, seed=seed_base + 13)
    adj_ps = holm_bonferroni([float(boot_rank["p_two_sided"])])

    return {
        "n_seeds": len(seed_results),
        "seeds": sorted(seed_results.keys()),
        "blind_board_count": len(all_board_ids),
        "baseline_weighted_rank_pct": base_eval["weighted_rank_pct"],
        "candidate_weighted_rank_pct_mean": round(float(np.mean(seed_weighted)), 4),
        "candidate_weighted_rank_pct_min": round(float(min(seed_weighted)), 4),
        "candidate_hold_rate_max": round(float(max(seed_holds)), 6),
        "candidate_own_hill_hold_rate_max": round(float(max(seed_own_holds)), 6),
        "primary_rank_delta_pp": boot_rank,
        "holm_adjusted_p": adj_ps[0] if adj_ps else MISSING,
        "guardrail_hold_improvement_pp": boot_hold,
        "guardrail_own_hill_hold_improvement_pp": boot_own_hold,
        "leave_one_family_out_pp": leave_one_family_out(fam_deltas),
        "promotion_pass": bool(
            float(boot_rank["mean"]) >= 2.0
            and float(boot_rank["ci95"][0]) > 0.0
            and float(max(seed_holds)) <= 0.08
            and float(max(seed_own_holds)) <= 0.05
        ),
        "baseline_eval": {k: v for k, v in base_eval.items() if k != "matches"},
        "per_seed": {
            str(s): {k: v for k, v in res.items() if k != "matches"}
            for s, res in sorted(seed_results.items())
        },
    }
