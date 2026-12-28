# IDEA-016 动态空间记忆与势能失效传播核心模块
# 包含：动态波前与 Backward Support Peeling 算子、0/2/6 通道统一仲裁封装、EXP-160 回放反事实取证、EXP-161 多源局部失效校验与 EXP-162 迷雾衰减门禁核验

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

from . import adapters, export, nets, planes
from .env import Env, orders_from_indices
from .planes import MOVES, N_MEMORY, N_MOVES, N_PLANES, WAVEFRONT_N_MEMORY

EXPECTED_ENGINE_DIGEST = "sha256:819166e7918117a1cbbd67dc042e7368a076a2dd45cea5122683983912d591e1"
MISSING = "缺失"
_HOST_ROOT = Path("/home/host/project/ants")
_ASSET_ROOT = _HOST_ROOT if _HOST_ROOT.exists() else Path(__file__).resolve().parents[3]
DEFAULT_RUNS_ROOT = _ASSET_ROOT / "runs" / "idea016"
DEFAULT_TMP_DIR = DEFAULT_RUNS_ROOT / "tmp"
_DIR_DELTAS: tuple[tuple[int, int], ...] = ((-1, 0), (0, 1), (1, 0), (0, -1), (0, 0))


def _torus_manhattan(r1: int, c1: int, r2: int, c2: int, rows: int, cols: int) -> int:
    dr = abs(int(r1) - int(r2))
    if dr > rows - dr:
        dr = rows - dr
    dc = abs(int(c1) - int(c2))
    if dc > cols - dc:
        dc = cols - dc
    return dr + dc


def _step_coord(r: int, c: int, action: int, rows: int, cols: int) -> tuple[int, int]:
    dr, dc = _DIR_DELTAS[action]
    return (r + dr) % rows, (c + dc) % cols


def _build_torus_mask_r8(rows: int, cols: int, cr: int, cc: int, radius: int = 8) -> torch.Tensor:
    rr = torch.arange(rows, dtype=torch.int64)
    cc_arr = torch.arange(cols, dtype=torch.int64)
    dr = torch.abs(rr - int(cr))
    dr = torch.minimum(dr, rows - dr)
    dc = torch.abs(cc_arr - int(cc))
    dc = torch.minimum(dc, cols - dc)
    return (dr[:, None] + dc[None, :]) <= int(radius)


def backward_support_peel(
    phi_3: torch.Tensor,
    src_3: torch.Tensor,
    deltas: torch.Tensor,
    m_peel: int,
) -> torch.Tensor:
    """基于 ONNX 白名单算子执行 m_peel 轮反向支撑核验（Backward Support Peeling）。"""
    if m_peel <= 0:
        return phi_3
    zeros_3 = torch.zeros_like(phi_3)
    not_src_3 = ~src_3
    cur = phi_3
    for _ in range(int(m_peel)):
        m_n, m_e, m_s, m_w = nets._shift_4nbr_outgoing(cur)
        nbr_max = torch.maximum(torch.maximum(m_n, m_s), torch.maximum(m_e, m_w))
        unsupported = not_src_3 & (cur > nbr_max - deltas)
        cur = torch.where(unsupported, zeros_3, cur)
    return cur


def forward_bellman_ford(
    phi_3: torch.Tensor,
    src_3: torch.Tensor,
    pass_3: torch.Tensor,
    deltas: torch.Tensor,
    k_steps: int,
    src_val_3: torch.Tensor | None = None,
) -> torch.Tensor:
    """在已知可通行网格 pass_3 上执行 k_steps 轮正向 4 邻域 Bellman-Ford 波前松弛。"""
    zeros_3 = torch.zeros_like(phi_3)
    vals = torch.full_like(phi_3, 127.0) if src_val_3 is None else src_val_3
    cur = phi_3
    for _ in range(int(k_steps)):
        m_n, m_e, m_s, m_w = nets._shift_4nbr_outgoing(cur)
        nbr_max = torch.maximum(torch.maximum(m_n, m_s), torch.maximum(m_e, m_w))
        cur = torch.where(
            src_3,
            vals,
            torch.where(pass_3, torch.clamp(nbr_max - deltas, min=0.0), zeros_3),
        )
    return cur


def converged_bellman_ford_oracle(
    src_3: torch.Tensor,
    pass_3: torch.Tensor,
    deltas: torch.Tensor,
    src_val_3: torch.Tensor | None = None,
    max_iters: int = 128,
) -> torch.Tensor:
    """从全零初始化运行至不动点收敛的离线 Bellman-Ford 参考诊断场。"""
    zeros_3 = torch.zeros(src_3.shape, dtype=deltas.dtype, device=src_3.device)
    vals = torch.full_like(zeros_3, 127.0) if src_val_3 is None else src_val_3
    cur = zeros_3
    for _ in range(int(max_iters)):
        nxt = forward_bellman_ford(cur, src_3, pass_3, deltas, k_steps=1, src_val_3=vals)
        if torch.equal(nxt, cur):
            return nxt
        cur = nxt
    return cur


class DynamicWavefrontMemory(nn.Module):
    """6 B/cell 动态空间记忆模块：结合 Backward Support Peeling、视野内快速撤销与迷雾不确定性衰减。"""

    memory_ports = True
    memory_kind = "wavefront"
    memory_planes = WAVEFRONT_N_MEMORY

    def __init__(
        self,
        trunk: nn.Module,
        k_steps: int = 8,
        m_peel: int = 6,
        arbitrate_rounds: int = 3,
        stay_detour_bias: float = 0.0,
        fog_mode: str = "combined",
        food_ttl: int = 64,
        hill_ttl: int | None = None,
        hill_grace: int = 48,
    ):
        super().__init__()
        if fog_mode not in ("none", "threshold", "confidence", "combined"):
            raise ValueError(f"不支持的 fog_mode: {fog_mode!r}")
        if food_ttl not in (16, 32, 48, 64, 96, 128):
            raise ValueError(f"food_ttl 必须为精确 fp16 调度档位之一，实际为 {food_ttl}")
        self.trunk = trunk
        self.channels = trunk.channels
        self.k_steps = int(k_steps)
        self.m_peel = int(m_peel)
        self.arbitrate_rounds = int(arbitrate_rounds)
        self.stay_detour_bias = float(stay_detour_bias)
        self.fog_mode = fog_mode
        self.food_ttl = int(food_ttl)
        self.hill_ttl = int(hill_ttl) if hill_ttl is not None else None
        self.hill_grace = int(hill_grace)
        self.register_buffer("deltas", torch.tensor([1.0, 4.0, 2.0], dtype=torch.float32).view(1, 3, 1, 1))

    def _source_values(self, recency: torch.Tensor) -> torch.Tensor:
        full_1 = torch.full_like(recency, 127.0)
        if self.fog_mode not in ("confidence", "combined"):
            return full_1.expand(-1, 3, -1, -1)

        # 使用 fp16 可精确表达的整数斜率与偏置，避免 halve() 量化造成三端差异
        if self.food_ttl == 16:
            food_conf = torch.clamp(recency * 8.0 - 889.0, min=0.0, max=127.0)
        elif self.food_ttl == 32:
            food_conf = torch.clamp(recency * 4.0 - 381.0, min=0.0, max=127.0)
        elif self.food_ttl == 64:
            food_conf = torch.clamp(recency * 2.0 - 127.0, min=0.0, max=127.0)
        else:
            food_conf = torch.clamp(recency * 2.0 - 127.0, min=0.0, max=127.0)

        hill_conf = torch.clamp(recency + float(self.hill_grace), min=0.0, max=127.0)
        return torch.cat([hill_conf, food_conf, full_1], dim=1)

    def step_memory_i8(self, board: torch.Tensor, memory_in: torch.Tensor) -> torch.Tensor:
        """从 `(board, memory_in)` 确定性推进下一回合 `int8 [B, 6, H, W]` 动态记忆状态。"""
        bf = board.float()
        mf = memory_in.float()
        vis = (board[:, 6:7] != 0)
        not_water = (board[:, 3:4] == 0)

        rec_prev = mf[:, 2:3]
        rec_dec = torch.clamp(rec_prev - 1.0, min=1.0)
        recency = torch.where(
            vis,
            torch.full_like(rec_prev, 127.0),
            torch.where(rec_prev > 0.5, rec_dec, torch.zeros_like(rec_prev)),
        )
        explored = recency > 0.5
        passable = explored & not_water

        if self.fog_mode in ("threshold", "combined"):
            food_thresh = 127.0 - float(self.food_ttl) + 0.5
            food_keep = torch.where(recency > food_thresh, mf[:, 0:1], torch.zeros_like(rec_prev))
            food_seen = torch.where(vis, bf[:, 2:3], food_keep)
        else:
            food_seen = torch.where(vis, bf[:, 2:3], mf[:, 0:1])

        if self.hill_ttl is not None and self.fog_mode in ("threshold", "combined"):
            hill_thresh = 127.0 - float(self.hill_ttl) + 0.5
            hill_keep = torch.where(recency > hill_thresh, mf[:, 1:2], torch.zeros_like(rec_prev))
            hill_foe_seen = torch.where(vis, bf[:, 5:6], hill_keep)
        else:
            hill_foe_seen = torch.where(vis, bf[:, 5:6], mf[:, 1:2])

        src_3 = torch.cat([hill_foe_seen > 0.5, food_seen > 0.5, ~explored], dim=1)
        pass_3 = passable.expand(-1, 3, -1, -1)
        deltas = self.deltas.to(dtype=bf.dtype, device=bf.device)
        src_val_3 = self._source_values(recency)

        phi_3 = backward_support_peel(mf[:, 3:6], src_3, deltas, m_peel=self.m_peel)
        phi_3 = forward_bellman_ford(phi_3, src_3, pass_3, deltas, k_steps=self.k_steps, src_val_3=src_val_3)
        return torch.cat([food_seen, hill_foe_seen, recency, phi_3], dim=1).to(torch.int8)

    def forward_raw(self, board: torch.Tensor, memory_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """更新记忆并运行主干与 `(water|food)` 动作屏蔽，供训练期调用。"""
        mem_next = self.step_memory_i8(board, memory_in)
        mem_in_trunk = torch.cat([mem_next[:, 0:2].float(), mem_next[:, 2:6].float() / 127.0], dim=1)
        f = self.trunk.features(torch.cat([board.float(), mem_in_trunk], dim=1))
        logits = nets.apply_board_action_masks(self.trunk.head(f), board)
        return logits, mem_next

    def forward(self, board: torch.Tensor, memory_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, mem_next = self.forward_raw(board, memory_in)
        if not self.training:
            logits = nets.arbitrate_policy_logits(
                logits,
                board,
                rounds=self.arbitrate_rounds,
                stay_detour_bias=self.stay_detour_bias,
            )
        return logits, mem_next


class ZeroMemoryArbitratedPolicy(nn.Module):
    """0 通道记忆统一 3 轮空间碰撞仲裁策略封装（严格无 memory_in/memory 端口）。"""

    memory_ports = False
    memory_kind = None
    memory_planes = 0

    def __init__(self, trunk: nn.Module, arbitrate_rounds: int = 3, stay_detour_bias: float = 6.0):
        super().__init__()
        self.trunk = trunk
        self.channels = trunk.channels
        self.arbitrate_rounds = int(arbitrate_rounds)
        self.stay_detour_bias = float(stay_detour_bias)

    def forward_raw(self, board: torch.Tensor, memory_in: torch.Tensor | None = None) -> tuple[torch.Tensor]:
        logits = self.trunk(board.float())
        return (nets.apply_board_action_masks(logits, board),)

    def forward(self, board: torch.Tensor) -> torch.Tensor:
        logits = self.forward_raw(board)[0]
        if not self.training:
            logits = nets.arbitrate_policy_logits(
                logits,
                board,
                rounds=self.arbitrate_rounds,
                stay_detour_bias=self.stay_detour_bias,
            )
        return logits


class WhereMemoryArbitratedPolicy(nn.Module):
    """2 通道 Where 记忆统一 3 轮空间碰撞仲裁策略封装（供 T18 独立重新训练对照）。"""

    memory_ports = True
    memory_kind = "where"
    memory_planes = N_MEMORY

    def __init__(self, inner_where: nets.WithMemory, arbitrate_rounds: int = 3, stay_detour_bias: float = 6.0):
        super().__init__()
        self.inner = inner_where
        self.trunk = inner_where.trunk
        self.channels = inner_where.channels
        self.arbitrate_rounds = int(arbitrate_rounds)
        self.stay_detour_bias = float(stay_detour_bias)

    def forward_raw(self, board: torch.Tensor, memory_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, mem_out = self.inner(board, memory_in)
        logits = nets.apply_board_action_masks(logits, board)
        return logits, mem_out

    def forward(self, board: torch.Tensor, memory_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, mem_out = self.forward_raw(board, memory_in)
        if not self.training:
            logits = nets.arbitrate_policy_logits(
                logits,
                board,
                rounds=self.arbitrate_rounds,
                stay_detour_bias=self.stay_detour_bias,
            )
        return logits, mem_out


def build_idea016_model(
    arm: str,
    channels: int = 40,
    blocks: int = 3,
    arbitrate_rounds: int = 3,
    stay_detour_bias: float = 6.0,
    m_peel: int = 6,
    fog_mode: str = "combined",
    food_ttl: int = 64,
    hill_ttl: int | None = None,
    hill_grace: int = 48,
) -> nn.Module:
    """按统一 ResTrunk(channels, blocks) 与统一 3 轮仲裁器构建 T18 四档对比模型。"""
    if arm == "0ch":
        trunk = nets.PerBlockResTrunk(channels=channels, blocks=blocks, planes=N_PLANES, dilate=True)
        return ZeroMemoryArbitratedPolicy(trunk, arbitrate_rounds=arbitrate_rounds, stay_detour_bias=stay_detour_bias)
    if arm == "2ch_where":
        trunk = nets.PerBlockResTrunk(channels=channels, blocks=blocks, planes=N_PLANES + N_MEMORY, dilate=True)
        inner = nets.WithMemory(trunk, mode="where")
        return WhereMemoryArbitratedPolicy(inner, arbitrate_rounds=arbitrate_rounds, stay_detour_bias=stay_detour_bias)
    if arm == "6ch_orig":
        trunk = nets.PerBlockResTrunk(channels=channels, blocks=blocks, planes=N_PLANES + WAVEFRONT_N_MEMORY, dilate=True)
        return nets.GeodesicWavefrontMemory(
            trunk,
            k_steps=8,
            arbitrate_rounds=arbitrate_rounds,
            stay_detour_bias=stay_detour_bias,
        )
    if arm == "6ch_dynamic":
        trunk = nets.PerBlockResTrunk(channels=channels, blocks=blocks, planes=N_PLANES + WAVEFRONT_N_MEMORY, dilate=True)
        return DynamicWavefrontMemory(
            trunk,
            k_steps=8,
            m_peel=m_peel,
            arbitrate_rounds=arbitrate_rounds,
            stay_detour_bias=stay_detour_bias,
            fog_mode=fog_mode,
            food_ttl=food_ttl,
            hill_ttl=hill_ttl,
            hill_grace=hill_grace,
        )
    raise ValueError(f"未知的 T18 实验组名称 '{arm}'（可选：0ch, 2ch_where, 6ch_orig, 6ch_dynamic）")


def load_calibrated_wavefront_model(
    weights_path: Path,
    stay_logit_bias: float,
    stay_detour_bias: float = 6.0,
    arbitrate_rounds: int = 3,
    dynamic: bool = False,
    m_peel: int = 6,
    fog_mode: str = "combined",
    food_ttl: int = 64,
    hill_ttl: int | None = None,
    hill_grace: int = 48,
    device: str | torch.device = "cpu",
) -> nn.Module:
    """加载 Wavefront 检查点并应用校准后的 STAY 偏置与仲裁配置。"""
    ckpt = torch.load(weights_path, map_location=device, weights_only=True)
    spec = ckpt.get("spec") if isinstance(ckpt, dict) else None
    channels = int((spec or {}).get("channels", 40))
    blocks = int((spec or {}).get("blocks", 3))
    trunk = nets.PerBlockResTrunk(
        channels=channels,
        blocks=blocks,
        planes=N_PLANES + WAVEFRONT_N_MEMORY,
        dilate=True,
    )
    if dynamic:
        model: nn.Module = DynamicWavefrontMemory(
            trunk,
            k_steps=8,
            m_peel=m_peel,
            arbitrate_rounds=arbitrate_rounds,
            stay_detour_bias=stay_detour_bias,
            fog_mode=fog_mode,
            food_ttl=food_ttl,
            hill_ttl=hill_ttl,
            hill_grace=hill_grace,
        )
    else:
        model = nets.GeodesicWavefrontMemory(
            trunk,
            k_steps=8,
            arbitrate_rounds=arbitrate_rounds,
            stay_detour_bias=stay_detour_bias,
        )
    state_dict = ckpt["trunk"] if (isinstance(ckpt, dict) and "trunk" in ckpt) else ckpt
    model.load_state_dict(state_dict, strict=True)
    if stay_logit_bias != 0.0:
        with torch.no_grad():
            model.trunk.head.bias[4] += float(stay_logit_bias)
    return model.to(device).eval()


# ---- EXP-160 (T08): 确认消失后波前残留回放反事实取证 --------------------------------

@dataclass
class _DisappearanceTrack:
    kind: str
    channel_idx: int
    pos: tuple[int, int]
    t_conf: int
    cleared_turn: int | None = None
    last_residual_turn: int | None = None
    turns_observed: int = 0
    turns_with_residual: int = 0
    turns_with_center_residual: int = 0
    peak_cell_residuals: list[int] = None  # type: ignore[assignment]
    patch_nonzero_counts: list[int] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.peak_cell_residuals is None:
            self.peak_cell_residuals = []
        if self.patch_nonzero_counts is None:
            self.patch_nonzero_counts = []


def _build_board_from_frame(
    frame: dict[str, Any],
    seat_idx: int,
    full_water: np.ndarray,
    known_mask: np.ndarray,
    board_helper: planes.Board,
) -> tuple[np.ndarray, list[list[int]]]:
    rows, cols = board_helper.rows, board_helper.cols
    disc_seats = frame.get("discovered") or []
    if seat_idx < len(disc_seats):
        for r, c in disc_seats[seat_idx]:
            known_mask[int(r), int(c)] = True

    ants_raw = frame.get("ants") or []
    my_ants = sorted(
        [(int(a[0]), int(a[1]), int(a[3])) for a in ants_raw if int(a[2]) == seat_idx],
        key=lambda item: (item[0] * cols + item[1], item[2]),
    )
    mine = [[r, c] for r, c, _ in my_ants]

    b = np.zeros((1, N_PLANES, rows, cols), dtype=np.int8)
    for r, c, _ in my_ants:
        b[0, 0, r, c] = 1
    vis_np = board_helper.dilate(b[0, 0], planes.VIEW_RADIUS2)
    vis_bool = vis_np != 0
    b[0, 6] = vis_np
    b[0, 3] = (full_water & known_mask).astype(np.int8)

    for a in ants_raw:
        if int(a[2]) != seat_idx:
            ar, ac = int(a[0]), int(a[1])
            if vis_bool[ar, ac]:
                b[0, 1, ar, ac] = 1
    for fd in frame.get("food") or []:
        fr, fc = int(fd[0]), int(fd[1])
        if vis_bool[fr, fc]:
            b[0, 2, fr, fc] = 1
    for h in frame.get("hills") or []:
        hr, hc, ho = int(h[0]), int(h[1]), int(h[2])
        if vis_bool[hr, hc]:
            if ho == seat_idx:
                b[0, 4, hr, hc] = 1
            else:
                b[0, 5, hr, hc] = 1
    return b, mine


def _eval_trunk_with_mem(
    model: nets.GeodesicWavefrontMemory,
    board_t: torch.Tensor,
    mem_i8: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    mem_in_trunk = torch.cat([mem_i8[:, 0:2].float(), mem_i8[:, 2:6].float() / 127.0], dim=1)
    f = model.trunk.features(torch.cat([board_t.float(), mem_in_trunk], dim=1))
    raw_logits = nets.apply_board_action_masks(model.trunk.head(f), board_t)
    exec_logits = nets.arbitrate_policy_logits(
        raw_logits,
        board_t,
        rounds=model.arbitrate_rounds,
        stay_detour_bias=model.stay_detour_bias,
    )
    return raw_logits, exec_logits


def _p95(vals: list[float | int]) -> float | str:
    if not vals:
        return MISSING
    return round(float(np.percentile(np.asarray(vals, dtype=np.float64), 95)), 3)


def _audit_exp160_chunk(task: dict[str, Any]) -> dict[str, Any]:
    from metrics_m81 import decode_rle_grid, decode_replays_wasm

    label = str(task["label"])
    cfg = task["model_cfg"]
    entries = [(Path(p), int(seat)) for p, seat in task["entries"]]
    window_turns = int(task["window_turns"])
    tau_residual = int(task["tau_residual"])
    dist_dir = Path(task["dist_dir"]) if task["dist_dir"] else None

    dev = torch.device(task["device"])
    if dev.type == "cpu":
        torch.set_num_threads(1)

    model = load_calibrated_wavefront_model(
        weights_path=Path(cfg["weights_path"]),
        stay_logit_bias=float(cfg["stay_logit_bias"]),
        stay_detour_bias=float(cfg.get("stay_detour_bias", 6.0)),
        arbitrate_rounds=int(cfg.get("arbitrate_rounds", 3)),
        dynamic=False,
        device=dev,
    )
    assert isinstance(model, nets.GeodesicWavefrontMemory)

    unique_paths = sorted({p for p, _ in entries})
    decoded_list = decode_replays_wasm(unique_paths, dist_dir=dist_dir, mode="full", chunk_size=64)
    decoded_by_path = {Path(item["path"]).resolve(): item for item in decoded_list}

    deltas_cpu = torch.tensor([1.0, 4.0, 2.0], dtype=torch.float32, device=dev).view(1, 3, 1, 1)
    mask_cache: dict[tuple[int, int, int, int], torch.Tensor] = {}

    matches_audited = 0
    total_turns_audited = 0
    maps_with_disappearance: set[str] = set()
    matches_with_disappearance = 0
    maps_with_residual: set[str] = set()
    matches_with_residual = 0
    maps_with_flip: set[str] = set()
    matches_with_flip = 0

    case_a_anchor_still_present_target_turns = 0
    case_a_by_kind = {"hill_foe": 0, "food": 0}
    case_b_anchor_cleared_target_turns = 0
    case_b_residual_target_turns = 0
    case_b_by_kind = {"hill_foe": 0, "food": 0}

    confirmed_disappearances = {"hill_foe": 0, "food": 0}
    residual_nonzero_counts_all: list[int] = []
    residual_nonzero_counts_by_kind: dict[str, list[int]] = {"hill_foe": [], "food": []}
    residual_durations_by_kind: dict[str, list[int]] = {"hill_foe": [], "food": []}
    center_durations_by_kind: dict[str, list[int]] = {"hill_foe": [], "food": []}
    residual_peak_mag_by_kind: dict[str, list[int]] = {"hill_foe": [], "food": []}

    ants_on_residual_turns = 0
    ants_in_residual_region = 0
    flips_in_residual_region_exec = 0
    flips_in_residual_region_raw = 0
    flips_all_ants_on_residual_turns_exec = 0
    flips_all_ants_on_residual_turns_raw = 0

    near_empty_target_ant_steps_r6 = 0
    observed_moves_toward_empty_r6 = 0
    cf_backtrack_flips_r6 = 0
    cf_stay_or_away_to_backtrack_r6 = 0
    l6_samples: list[dict[str, Any]] = []

    for fp, seat_idx in entries:
        item = decoded_by_path[fp.resolve()]
        replay = item["replay"]
        frames = item["frames"]
        n_turns = min(int(replay.get("turns", 0)), len(frames))
        if n_turns <= 0:
            continue

        matches_audited += 1
        map_id = str(replay.get("map_id") or (replay.get("map") or {}).get("id") or fp.stem)
        match_id = str(replay.get("match_id") or fp.stem)
        rows_h, cols_w = int(frames[0]["size"][0]), int(frames[0]["size"][1])
        full_water = decode_rle_grid(frames[0]["water"]["rle"], rows_h, cols_w)
        known_mask = np.zeros((rows_h, cols_w), dtype=bool)
        board_helper = planes.Board(rows_h, cols_w)

        mem_prev = torch.zeros((1, 6, rows_h, cols_w), dtype=torch.int8, device=dev)
        active_tracks: dict[tuple[str, tuple[int, int]], _DisappearanceTrack] = {}
        completed_tracks: list[_DisappearanceTrack] = []
        match_had_disapp = False
        match_had_residual = False
        match_had_flip = False

        with torch.no_grad():
            for t in range(n_turns):
                total_turns_audited += 1
                frame = frames[t]
                board_np, mine = _build_board_from_frame(frame, seat_idx, full_water, known_mask, board_helper)
                board_t = torch.from_numpy(board_np).to(dev)
                mem_live = model.step_memory_i8(board_t, mem_prev)

                vis_b = board_t[0, 6] != 0
                food_obs = board_t[0, 2] != 0
                hill_obs = board_t[0, 5] != 0
                not_water = board_t[0, 3] == 0

                prev_food = mem_prev[0, 0] != 0
                prev_hill = mem_prev[0, 1] != 0
                live_food = mem_live[0, 0] != 0
                live_hill = mem_live[0, 1] != 0

                gt_food_set = {(int(fd[0]), int(fd[1])) for fd in (frame.get("food") or [])}
                gt_hill_set = {
                    (int(h[0]), int(h[1]))
                    for h in (frame.get("hills") or [])
                    if int(h[2]) != seat_idx
                }

                for kind, mem_ch, gt_set in (("hill_foe", live_hill, gt_hill_set), ("food", live_food, gt_food_set)):
                    if mem_ch.any():
                        for rr, cc in torch.argwhere(mem_ch).tolist():
                            if (int(rr), int(cc)) not in gt_set:
                                case_a_anchor_still_present_target_turns += 1
                                case_a_by_kind[kind] += 1

                revoked_hill = prev_hill & vis_b & (~hill_obs)
                revoked_food = prev_food & vis_b & (~food_obs)

                for kind, ch_idx, rev_mask in (("hill_foe", 0, revoked_hill), ("food", 1, revoked_food)):
                    if rev_mask.any():
                        for rr, cc in torch.argwhere(rev_mask).tolist():
                            pos = (int(rr), int(cc))
                            key = (kind, pos)
                            if key in active_tracks:
                                completed_tracks.append(active_tracks.pop(key))
                            active_tracks[key] = _DisappearanceTrack(
                                kind=kind,
                                channel_idx=ch_idx,
                                pos=pos,
                                t_conf=t,
                            )
                            confirmed_disappearances[kind] += 1
                            match_had_disapp = True

                to_close: list[tuple[str, tuple[int, int]]] = []
                for key, tr in active_tracks.items():
                    rr, cc = tr.pos
                    reappeared = bool(live_hill[rr, cc].item()) if tr.kind == "hill_foe" else bool(live_food[rr, cc].item())
                    if reappeared or (t - tr.t_conf > window_turns):
                        to_close.append(key)
                for key in to_close:
                    completed_tracks.append(active_tracks.pop(key))

                if not active_tracks:
                    mem_prev = mem_live
                    continue

                explored = mem_live[0, 2:3] > 0
                pass_1 = (explored & not_water.unsqueeze(0)).unsqueeze(0)
                src_hill = mem_live[:, 1:2] > 0
                src_food = mem_live[:, 0:1] > 0
                phi_ref_hill = (
                    converged_bellman_ford_oracle(src_hill, pass_1, deltas_cpu[:, 0:1])
                    if bool(src_hill.any().item())
                    else torch.zeros((1, 1, rows_h, cols_w), dtype=torch.float32, device=dev)
                )
                phi_ref_food = (
                    converged_bellman_ford_oracle(src_food, pass_1, deltas_cpu[:, 1:2])
                    if bool(src_food.any().item())
                    else torch.zeros((1, 1, rows_h, cols_w), dtype=torch.float32, device=dev)
                )
                phi_ref_2 = torch.cat([phi_ref_hill, phi_ref_food], dim=1)
                live_phi_2 = mem_live[:, 3:5].float()
                diff_2 = torch.clamp(live_phi_2 - phi_ref_2, min=0.0)
                diff_targets = diff_2[0] > float(tau_residual)

                for key, tr in active_tracks.items():
                    ch = tr.channel_idx
                    rr, cc = tr.pos
                    tr.turns_observed += 1
                    case_b_anchor_cleared_target_turns += 1
                    mkey = (rows_h, cols_w, rr, cc)
                    if mkey not in mask_cache:
                        mask_cache[mkey] = _build_torus_mask_r8(rows_h, cols_w, rr, cc, radius=8).to(dev)
                    patch_mask = mask_cache[mkey]
                    patch_res = diff_2[0, ch][patch_mask] > float(tau_residual)
                    nz_patch = int(patch_res.sum().item())
                    center_res = int(round(diff_2[0, ch, rr, cc].item()))
                    tr.patch_nonzero_counts.append(nz_patch)
                    tr.peak_cell_residuals.append(center_res)
                    if center_res > tau_residual:
                        tr.turns_with_center_residual += 1
                    if nz_patch > 0 or center_res > tau_residual:
                        tr.turns_with_residual += 1
                        tr.last_residual_turn = t
                        case_b_residual_target_turns += 1
                        case_b_by_kind[tr.kind] += 1
                        match_had_residual = True
                    elif tr.cleared_turn is None:
                        tr.cleared_turn = t

                if mine and bool(diff_targets.any().item()):
                    src_front = (~explored).unsqueeze(0)
                    phi_ref_front = converged_bellman_ford_oracle(src_front, pass_1, deltas_cpu[:, 2:3])
                    ref_mem = mem_live.clone()
                    ref_mem[:, 3:5] = phi_ref_2.to(torch.int8)
                    ref_mem[:, 5:6] = phi_ref_front.to(torch.int8)

                    raw_both, exec_both = _eval_trunk_with_mem(
                        model,
                        torch.cat([board_t, board_t], dim=0),
                        torch.cat([mem_live, ref_mem], dim=0),
                    )
                    raw_live, raw_ref = raw_both[0:1], raw_both[1:2]
                    exec_live, exec_ref = exec_both[0:1], exec_both[1:2]

                    rr_t = torch.tensor([int(p[0]) for p in mine], dtype=torch.long, device=dev)
                    cc_t = torch.tensor([int(p[1]) for p in mine], dtype=torch.long, device=dev)
                    act_live_exec = exec_live[0, :, rr_t, cc_t].argmax(dim=0).cpu().tolist()
                    act_ref_exec = exec_ref[0, :, rr_t, cc_t].argmax(dim=0).cpu().tolist()
                    act_live_raw = raw_live[0, :, rr_t, cc_t].argmax(dim=0).cpu().tolist()
                    act_ref_raw = raw_ref[0, :, rr_t, cc_t].argmax(dim=0).cpu().tolist()

                    res_any_cell = diff_targets.any(dim=0)
                    turn_flips_exec = 0
                    turn_ants_in_res = 0
                    for ar, ac, al_e, ar_e, al_r, ar_r in zip(
                        rr_t.tolist(), cc_t.tolist(), act_live_exec, act_ref_exec, act_live_raw, act_ref_raw
                    ):
                        ants_on_residual_turns += 1
                        if al_e != ar_e:
                            flips_all_ants_on_residual_turns_exec += 1
                        if al_r != ar_r:
                            flips_all_ants_on_residual_turns_raw += 1

                        if bool(res_any_cell[ar, ac].item()):
                            ants_in_residual_region += 1
                            turn_ants_in_res += 1
                            if al_e != ar_e:
                                flips_in_residual_region_exec += 1
                                turn_flips_exec += 1
                                match_had_flip = True
                            if al_r != ar_r:
                                flips_in_residual_region_raw += 1

                        for tr in active_tracks.values():
                            tr_r, tr_c = tr.pos
                            d_now = _torus_manhattan(ar, ac, tr_r, tr_c, rows_h, cols_w)
                            if d_now <= 6 and int(diff_2[0, tr.channel_idx, ar, ac].item()) > tau_residual:
                                near_empty_target_ant_steps_r6 += 1
                                nl_r, nl_c = _step_coord(ar, ac, al_e, rows_h, cols_w)
                                nr_r, nr_c = _step_coord(ar, ac, ar_e, rows_h, cols_w)
                                d_live = _torus_manhattan(nl_r, nl_c, tr_r, tr_c, rows_h, cols_w)
                                d_ref = _torus_manhattan(nr_r, nr_c, tr_r, tr_c, rows_h, cols_w)
                                if d_live < d_now:
                                    observed_moves_toward_empty_r6 += 1
                                if al_e != ar_e:
                                    cf_backtrack_flips_r6 += 1
                                    if d_live < d_now and d_ref >= d_now:
                                        cf_stay_or_away_to_backtrack_r6 += 1
                                break

                    if len(l6_samples) < 24 and turn_flips_exec > 0:
                        l6_samples.append({
                            "match_id": match_id,
                            "branch_turn": t,
                            "probe_tag": f"{label}_t08_phi_ref",
                            "intervention_type": "replace_phi3_with_converged_zero_init_ref",
                            "fork_steps": 1,
                            "action_flip_rate": round(turn_flips_exec / max(turn_ants_in_res, 1), 6),
                            "outcome_delta": MISSING,
                        })

                mem_prev = mem_live

        completed_tracks.extend(active_tracks.values())
        for tr in completed_tracks:
            if tr.turns_observed == 0:
                continue
            nz_vals = [v for v in tr.patch_nonzero_counts if v > 0]
            center_durations_by_kind[tr.kind].append(tr.turns_with_center_residual)
            if nz_vals:
                residual_nonzero_counts_all.extend(nz_vals)
                residual_nonzero_counts_by_kind[tr.kind].extend(nz_vals)
                residual_durations_by_kind[tr.kind].append(tr.turns_with_residual)
                residual_peak_mag_by_kind[tr.kind].append(max(tr.peak_cell_residuals))
            else:
                residual_durations_by_kind[tr.kind].append(0)
                residual_peak_mag_by_kind[tr.kind].append(0)

        if match_had_disapp:
            maps_with_disappearance.add(map_id)
            matches_with_disappearance += 1
        if match_had_residual:
            maps_with_residual.add(map_id)
            matches_with_residual += 1
        if match_had_flip:
            maps_with_flip.add(map_id)
            matches_with_flip += 1

    return {
        "label": label,
        "matches_audited": matches_audited,
        "total_turns_audited": total_turns_audited,
        "maps_with_disappearance": list(maps_with_disappearance),
        "matches_with_disappearance": matches_with_disappearance,
        "maps_with_residual": list(maps_with_residual),
        "matches_with_residual": matches_with_residual,
        "maps_with_flip": list(maps_with_flip),
        "matches_with_flip": matches_with_flip,
        "case_a_anchor_still_present_target_turns": case_a_anchor_still_present_target_turns,
        "case_a_by_kind": case_a_by_kind,
        "case_b_anchor_cleared_target_turns": case_b_anchor_cleared_target_turns,
        "case_b_residual_target_turns": case_b_residual_target_turns,
        "case_b_by_kind": case_b_by_kind,
        "confirmed_disappearances": confirmed_disappearances,
        "residual_nonzero_counts_all": residual_nonzero_counts_all,
        "residual_nonzero_counts_by_kind": residual_nonzero_counts_by_kind,
        "residual_durations_by_kind": residual_durations_by_kind,
        "center_durations_by_kind": center_durations_by_kind,
        "residual_peak_mag_by_kind": residual_peak_mag_by_kind,
        "ants_on_residual_turns": ants_on_residual_turns,
        "ants_in_residual_region": ants_in_residual_region,
        "flips_in_residual_region_exec": flips_in_residual_region_exec,
        "flips_in_residual_region_raw": flips_in_residual_region_raw,
        "flips_all_ants_on_residual_turns_exec": flips_all_ants_on_residual_turns_exec,
        "flips_all_ants_on_residual_turns_raw": flips_all_ants_on_residual_turns_raw,
        "near_empty_target_ant_steps_r6": near_empty_target_ant_steps_r6,
        "observed_moves_toward_empty_r6": observed_moves_toward_empty_r6,
        "cf_backtrack_flips_r6": cf_backtrack_flips_r6,
        "cf_stay_or_away_to_backtrack_r6": cf_stay_or_away_to_backtrack_r6,
        "l6_samples": l6_samples,
    }


def run_exp160_forensics(
    replay_dirs: list[Path],
    models_cfg: dict[str, dict[str, Any]],
    dist_dir: Path | None = None,
    max_matches_per_model: int | None = None,
    window_turns: int = 20,
    tau_residual: int = 0,
    device: str = "cpu",
    workers: int = 2,
) -> dict[str, Any]:
    """执行 EXP-160 (T08) 历史回放取证：拆解锚点仍在场、锚点清零后残峰持续及实际动作翻转与折返（M60–M63）。"""
    effective_workers = max(1, min(int(workers), 2)) if device == "cpu" else 1
    target_labels = sorted(models_cfg.keys())
    entries_by_label: dict[str, list[tuple[str, int]]] = {lbl: [] for lbl in target_labels}

    for rdir in replay_dirs:
        files = sorted(p for p in Path(rdir).glob("*.json") if not p.name.startswith("_batch_"))
        for fp in files:
            meta = json.loads(fp.read_text(encoding="utf-8"))
            for s in meta.get("seats") or []:
                lbl = str(s.get("label", ""))
                if lbl not in entries_by_label:
                    continue
                if max_matches_per_model is not None and len(entries_by_label[lbl]) >= max_matches_per_model:
                    continue
                entries_by_label[lbl].append((str(fp.resolve()), int(s["seat"])))

    tasks: list[dict[str, Any]] = []
    for lbl in target_labels:
        items = entries_by_label[lbl]
        if not items:
            continue
        n_chunks = min(effective_workers, len(items))
        chunks: list[list[tuple[str, int]]] = [[] for _ in range(n_chunks)]
        for i, it in enumerate(items):
            chunks[i % n_chunks].append(it)
        for ch in chunks:
            tasks.append({
                "label": lbl,
                "model_cfg": models_cfg[lbl],
                "entries": ch,
                "window_turns": int(window_turns),
                "tau_residual": int(tau_residual),
                "dist_dir": str(dist_dir) if dist_dir else None,
                "device": device,
            })

    chunk_results: list[dict[str, Any]] = []
    if effective_workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=effective_workers) as pool:
            chunk_results = list(pool.map(_audit_exp160_chunk, tasks))
    else:
        chunk_results = [_audit_exp160_chunk(t) for t in tasks]

    summary_by_model: dict[str, Any] = {}
    l6_samples: list[dict[str, Any]] = []

    for label in target_labels:
        parts = [r for r in chunk_results if r["label"] == label]
        matches_audited = sum(r["matches_audited"] for r in parts)
        total_turns_audited = sum(r["total_turns_audited"] for r in parts)
        maps_with_disapp = set().union(*(r["maps_with_disappearance"] for r in parts)) if parts else set()
        matches_with_disapp = sum(r["matches_with_disappearance"] for r in parts)
        maps_with_res = set().union(*(r["maps_with_residual"] for r in parts)) if parts else set()
        matches_with_res = sum(r["matches_with_residual"] for r in parts)
        maps_with_flip = set().union(*(r["maps_with_flip"] for r in parts)) if parts else set()
        matches_with_flip = sum(r["matches_with_flip"] for r in parts)

        case_a_total = sum(r["case_a_anchor_still_present_target_turns"] for r in parts)
        case_a_kind = {
            k: sum(r["case_a_by_kind"][k] for r in parts) for k in ("hill_foe", "food")
        }
        case_b_cleared = sum(r["case_b_anchor_cleared_target_turns"] for r in parts)
        case_b_res = sum(r["case_b_residual_target_turns"] for r in parts)
        case_b_kind = {
            k: sum(r["case_b_by_kind"][k] for r in parts) for k in ("hill_foe", "food")
        }
        confirmed_disapp = {
            k: sum(r["confirmed_disappearances"][k] for r in parts) for k in ("hill_foe", "food")
        }

        nz_all = [v for r in parts for v in r["residual_nonzero_counts_all"]]
        nz_kind = {
            k: [v for r in parts for v in r["residual_nonzero_counts_by_kind"][k]] for k in ("hill_foe", "food")
        }
        dur_kind = {
            k: [v for r in parts for v in r["residual_durations_by_kind"][k]] for k in ("hill_foe", "food")
        }
        cdur_kind = {
            k: [v for r in parts for v in r["center_durations_by_kind"][k]] for k in ("hill_foe", "food")
        }
        peak_kind = {
            k: [v for r in parts for v in r["residual_peak_mag_by_kind"][k]] for k in ("hill_foe", "food")
        }

        ants_res_turns = sum(r["ants_on_residual_turns"] for r in parts)
        ants_in_res = sum(r["ants_in_residual_region"] for r in parts)
        flips_in_exec = sum(r["flips_in_residual_region_exec"] for r in parts)
        flips_in_raw = sum(r["flips_in_residual_region_raw"] for r in parts)
        flips_all_exec = sum(r["flips_all_ants_on_residual_turns_exec"] for r in parts)
        flips_all_raw = sum(r["flips_all_ants_on_residual_turns_raw"] for r in parts)
        near_r6 = sum(r["near_empty_target_ant_steps_r6"] for r in parts)
        obs_toward_r6 = sum(r["observed_moves_toward_empty_r6"] for r in parts)
        cf_flips_r6 = sum(r["cf_backtrack_flips_r6"] for r in parts)
        cf_backtracks_r6 = sum(r["cf_stay_or_away_to_backtrack_r6"] for r in parts)
        for r in parts:
            if len(l6_samples) < 24:
                l6_samples.extend(r["l6_samples"][: 24 - len(l6_samples)])

        all_durations = dur_kind["hill_foe"] + dur_kind["food"]
        all_cdurations = cdur_kind["hill_foe"] + cdur_kind["food"]
        summary_by_model[label] = {
            "matches_audited": matches_audited,
            "total_turns_audited": total_turns_audited,
            "affected_maps_with_disappearance": len(maps_with_disapp),
            "affected_matches_with_disappearance": matches_with_disapp,
            "affected_maps_with_residual": len(maps_with_res),
            "affected_matches_with_residual": matches_with_res,
            "affected_maps_with_action_flip": len(maps_with_flip),
            "affected_matches_with_action_flip": matches_with_flip,
            "confirmed_disappearances": confirmed_disapp,
            "three_way_breakdown": {
                "case_a_anchor_still_present_in_fog_target_turns": case_a_total,
                "case_a_by_kind": case_a_kind,
                "case_b_anchor_cleared_target_turns_in_window": case_b_cleared,
                "case_b_residual_peak_present_target_turns": case_b_res,
                "case_b_residual_by_kind": case_b_kind,
                "case_c_residual_region_exec_flip_rate": round(
                    flips_in_exec / max(ants_in_res, 1), 6
                ),
                "case_c_residual_region_raw_flip_rate": round(
                    flips_in_raw / max(ants_in_res, 1), 6
                ),
            },
            "M60_residual_nonzero_cells_mean": round(float(np.mean(nz_all)), 3) if nz_all else 0.0,
            "M60_by_kind": {
                k: round(float(np.mean(v)), 3) if v else 0.0
                for k, v in nz_kind.items()
            },
            "M61_residual_duration_turns_mean": round(float(np.mean(all_durations)), 3) if all_durations else 0.0,
            "M61_residual_duration_turns_p95": _p95(all_durations) if all_durations else 0.0,
            "M61_center_duration_turns_mean": round(float(np.mean(all_cdurations)), 3) if all_cdurations else 0.0,
            "M61_center_duration_turns_p95": _p95(all_cdurations) if all_cdurations else 0.0,
            "M61_by_kind": {
                k: {
                    "cases": len(v),
                    "nonzero_cases": len([x for x in v if x > 0]),
                    "mean": round(float(np.mean(v)), 3) if v else 0.0,
                    "p95": _p95(v) if v else 0.0,
                    "center_mean": round(float(np.mean(cdur_kind[k])), 3) if cdur_kind[k] else 0.0,
                    "center_p95": _p95(cdur_kind[k]) if cdur_kind[k] else 0.0,
                    "mean_given_nonzero": round(float(np.mean([x for x in v if x > 0])), 3)
                    if any(x > 0 for x in v)
                    else 0.0,
                    "p95_given_nonzero": _p95([x for x in v if x > 0])
                    if any(x > 0 for x in v)
                    else 0.0,
                    "peak_center_residual_mean": round(float(np.mean(peak_kind[k])), 3)
                    if peak_kind[k]
                    else 0.0,
                }
                for k, v in dur_kind.items()
            },
            "M62_residual_region_ants": ants_in_res,
            "M62_residual_region_exec_flips": flips_in_exec,
            "M62_residual_region_flip_rate": round(flips_in_exec / max(ants_in_res, 1), 6),
            "M62_all_ants_on_residual_turns": ants_res_turns,
            "M62_all_ants_exec_flips": flips_all_exec,
            "M62_all_ants_flip_rate": round(flips_all_exec / max(ants_res_turns, 1), 6),
            "M62_raw_logits_flips_in_region": flips_in_raw,
            "M62_all_ants_raw_flips": flips_all_raw,
            "M63_near_empty_target_ant_steps_r6": near_r6,
            "M63_observed_moves_toward_empty_r6": obs_toward_r6,
            "M63_counterfactual_flips_r6": cf_flips_r6,
            "M63_counterfactual_caused_backtracks_r6": cf_backtracks_r6,
            "active_hill_raze_delta": MISSING,
        }

    return {
        "task": "EXP-160 (T08)",
        "window_turns": int(window_turns),
        "tau_residual": int(tau_residual),
        "workers": effective_workers,
        "models": summary_by_model,
        "l6_fork_samples": l6_samples,
    }


# ---- EXP-161 (T17): 删近留远多源局部失效测试套件 ----------------------------------------

def _run_hill_peel_trajectory(
    phi_both: torch.Tensor,
    src_far: torch.Tensor,
    pass_3: torch.Tensor,
    deltas: torch.Tensor,
    phi_oracle: torch.Tensor,
    s_far_mask: torch.Tensor,
    m_peel: int,
    k_steps: int,
    turns: int = 20,
) -> dict[str, Any]:
    p = phi_both.clone()
    near_over_by_turn: list[float] = []
    m66_by_turn: list[float] = []
    s_far_mono_violations = 0
    converged_turn: int | None = None

    for t in range(1, turns + 1):
        p = backward_support_peel(p, src_far, deltas, m_peel=m_peel)
        p = forward_bellman_ford(p, src_far, pass_3, deltas, k_steps=k_steps)

        over = float(torch.clamp(p - phi_oracle, min=0.0).max().item())
        near_over_by_turn.append(over)

        # M66：在远端存活蚁穴原有有效梯度域 s_far_mask 上，不得出现任何低于参考上界的误删
        under_s_far = float(torch.clamp(phi_oracle - p, min=0.0)[s_far_mask].max().item())
        m66_by_turn.append(under_s_far)

        # 检查远端存活蚁穴梯度单调上升支撑性（每个非源格必须存在比自身高 delta 的邻格）
        m_n, m_e, m_s, m_w = nets._shift_4nbr_outgoing(p[:, 0:1])
        nbr_max = torch.maximum(torch.maximum(m_n, m_s), torch.maximum(m_e, m_w))
        non_src_far = s_far_mask & (~src_far[:, 0:1]) & (phi_oracle[:, 0:1] > 0)
        mono_bad = int((non_src_far & (nbr_max[:, 0:1] < p[:, 0:1] + deltas[0, 0, 0, 0])).sum().item())
        s_far_mono_violations += mono_bad

        if converged_turn is None and torch.equal(p, phi_oracle):
            converged_turn = t

    return {
        "m_peel": int(m_peel),
        "k_steps": int(k_steps),
        "turns_evaluated": int(turns),
        "converged_to_oracle_turn": converged_turn if converged_turn is not None else MISSING,
        "M66_max_collateral_drop": float(max(m66_by_turn)) if m66_by_turn else 0.0,
        "M66_monotonicity_violations": int(s_far_mono_violations),
        "max_residual_over_oracle_t1": float(near_over_by_turn[0]),
        "max_residual_over_oracle_t4": float(near_over_by_turn[3]) if len(near_over_by_turn) >= 4 else MISSING,
        "residual_over_by_turn": near_over_by_turn,
    }


def run_exp161_t17_suite(m_peel: int = 6, k_steps: int = 8) -> dict[str, Any]:
    """构建并执行 EXP-161 (T17) 删近留远受控测试套件，对比原递推、反向支撑剥离与全量重算参考上界。"""
    deltas_hill = torch.tensor([1.0], dtype=torch.float32).view(1, 1, 1, 1)
    deltas_3 = torch.tensor([1.0, 4.0, 2.0], dtype=torch.float32).view(1, 3, 1, 1)

    scenarios = [
        {"name": "open_dist10", "h": 32, "w": 48, "near": (16, 10), "far": (16, 20), "walls": []},
        {"name": "open_dist16", "h": 32, "w": 48, "near": (16, 10), "far": (16, 26), "walls": []},
        {"name": "open_dist24", "h": 32, "w": 64, "near": (16, 12), "far": (16, 36), "walls": []},
        {
            "name": "walled_corridor_dist16",
            "h": 32,
            "w": 48,
            "near": (16, 10),
            "far": (16, 26),
            "walls": [(r, 18) for r in range(10, 22)],
        },
        {
            "name": "torus_wrap_dist14",
            "h": 28,
            "w": 40,
            "near": (2, 4),
            "far": (24, 34),
            "walls": [(14, c) for c in range(10, 30)],
        },
    ]

    case_results: list[dict[str, Any]] = []
    max_m66_peel = 0.0
    max_mono_viol_peel = 0

    for sc in scenarios:
        h, w = int(sc["h"]), int(sc["w"])
        pass_1 = torch.ones((1, 1, h, w), dtype=torch.bool)
        for wr, wc in sc["walls"]:
            pass_1[0, 0, wr, wc] = False

        src_near = torch.zeros((1, 1, h, w), dtype=torch.bool)
        src_near[0, 0, sc["near"][0], sc["near"][1]] = True
        src_far = torch.zeros((1, 1, h, w), dtype=torch.bool)
        src_far[0, 0, sc["far"][0], sc["far"][1]] = True
        src_both = src_near | src_far

        phi_near_only = converged_bellman_ford_oracle(src_near, pass_1, deltas_hill)
        phi_far_only = converged_bellman_ford_oracle(src_far, pass_1, deltas_hill)
        phi_both = converged_bellman_ford_oracle(src_both, pass_1, deltas_hill)
        s_far_mask = pass_1 & (phi_far_only >= phi_near_only) & (phi_far_only > 0)

        orig_res = _run_hill_peel_trajectory(
            phi_both, src_far, pass_1, deltas_hill, phi_far_only, s_far_mask, m_peel=0, k_steps=k_steps, turns=20
        )
        peel_res = _run_hill_peel_trajectory(
            phi_both, src_far, pass_1, deltas_hill, phi_far_only, s_far_mask, m_peel=m_peel, k_steps=k_steps, turns=20
        )
        max_m66_peel = max(max_m66_peel, float(peel_res["M66_max_collateral_drop"]))
        max_mono_viol_peel = max(max_mono_viol_peel, int(peel_res["M66_monotonicity_violations"]))

        case_results.append({
            "name": sc["name"],
            "s_far_cells": int(s_far_mask.sum().item()),
            "original_recursion": orig_res,
            "backward_support_peeling": peel_res,
            "oracle_max_val": float(phi_far_only.max().item()),
        })

    # 单源删除速度对比（64x64 开放格删除唯一敌方蚁穴、食物、前沿，检验原 16/4/8 回合拖尾缩减幅度）
    single_src_results: dict[str, Any] = {}
    pass_64 = torch.ones((1, 3, 64, 64), dtype=torch.bool)
    src_single = torch.zeros((1, 3, 64, 64), dtype=torch.bool)
    src_single[:, :, 32, 32] = True
    phi_single_init = converged_bellman_ford_oracle(src_single, pass_64, deltas_3)
    src_empty = torch.zeros_like(src_single)

    for mode_name, cur_peel in (("original", 0), ("backward_support_peeling", m_peel)):
        p = phi_single_init.clone()
        clear_turn = [None, None, None]
        center_seq = [[], [], []]
        for t in range(1, 21):
            p = backward_support_peel(p, src_empty, deltas_3, m_peel=cur_peel)
            p = forward_bellman_ford(p, src_empty, pass_64, deltas_3, k_steps=k_steps)
            for ch in range(3):
                center_seq[ch].append(int(p[0, ch, 32, 32].item()))
                if clear_turn[ch] is None and float(p[0, ch].max().item()) == 0.0:
                    clear_turn[ch] = t
        single_src_results[mode_name] = {
            "clear_turn_hill_foe": clear_turn[0],
            "clear_turn_food": clear_turn[1],
            "clear_turn_frontier": clear_turn[2],
            "center_seq_hill_foe": center_seq[0][:10],
            "center_seq_food": center_seq[1][:6],
            "center_seq_frontier": center_seq[2][:10],
        }

    # 验证在真实 DynamicWavefrontMemory.step_memory_i8（6 通道完整图）上删近留远同样满足 M66 == 0
    trunk_probe = nets.PerBlockResTrunk(channels=8, blocks=1, planes=13, dilate=True).eval()
    dyn_mod = DynamicWavefrontMemory(
        trunk_probe, k_steps=k_steps, m_peel=m_peel, fog_mode="combined", food_ttl=64, hill_grace=48
    ).eval()
    b_init = torch.zeros((1, 7, 32, 48), dtype=torch.int8)
    b_init[0, 6] = 1
    b_init[0, 5, 16, 10] = 1
    b_init[0, 5, 16, 26] = 1
    m_state = torch.zeros((1, 6, 32, 48), dtype=torch.int8)
    with torch.no_grad():
        for _ in range(10):
            m_state = dyn_mod.step_memory_i8(b_init, m_state)
        # 仅视野覆盖近端已删蚁穴 (16, 10)，远端 (16, 26) 进入迷雾
        b_del = torch.zeros((1, 7, 32, 48), dtype=torch.int8)
        b_del[0, 6, 10:23, 4:17] = 1
        m_after = dyn_mod.step_memory_i8(b_del, m_state)
    # 远端蚁穴 (16, 26) 及其周边迷雾梯度在动态模块中保持无损
    far_peak_after = int(m_after[0, 3, 16, 26].item())
    far_nbr_after = int(m_after[0, 3, 16, 25].item())
    full_module_m66 = max(0, 127 - far_peak_after) + max(0, 126 - far_nbr_after)

    return {
        "task": "EXP-161 (T17)",
        "m_peel": int(m_peel),
        "k_steps": int(k_steps),
        "M66_overall_max_collateral_drop": float(max(max_m66_peel, full_module_m66)),
        "M66_overall_monotonicity_violations": int(max_mono_viol_peel),
        "full_module_far_hill_peak_after_near_delete": far_peak_after,
        "full_module_far_hill_nbr_after_near_delete": far_nbr_after,
        "two_hill_cases": case_results,
        "single_source_64x64_clear_turns": single_src_results,
    }


# ---- EXP-162 (T19): 迷雾不确定性衰减调度与三端校验 ---------------------------------------

def resolve_tinybrains_cli() -> str:
    found = shutil.which("tinybrains")
    if found:
        return found
    brew = Path("/home/linuxbrew/.linuxbrew/bin/tinybrains")
    if brew.exists():
        return str(brew)
    raise FileNotFoundError("未找到 tinybrains 可执行文件")


def verify_three_backend_parity(
    model: nn.Module,
    onnx_path: Path,
    manifest_path: Path,
    work_dir: Path,
    map_paths: list[Path],
    seed: int = 90001,
    max_turns: int = 40,
) -> dict[str, Any]:
    """验证 PyTorch、ONNX Runtime 与真实 tinybrains (tract) 的逐回合动作与 int8 记忆完全一致（M75）。"""
    work_dir.mkdir(parents=True, exist_ok=True)
    cli = resolve_tinybrains_cli()

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    # 首先对比 PyTorch 与 ORT 在随机混合观测（含迷雾衰减与视野消除）下的 int8 记忆一致性
    rng = np.random.default_rng(seed)
    pt_rand_mem = torch.zeros((1, 6, 32, 32), dtype=torch.int8)
    ort_rand_mem = np.zeros((1, 6, 32, 32), dtype=np.int8)
    rand_max_mem_diff = 0
    for _ in range(70):
        b = np.zeros((1, 7, 32, 32), dtype=np.int8)
        b[0, 6] = (rng.random((32, 32)) < 0.20).astype(np.int8)
        b[0, 2] = (rng.random((32, 32)) < 0.05).astype(np.int8) * b[0, 6]
        b[0, 5] = (rng.random((32, 32)) < 0.02).astype(np.int8) * b[0, 6]
        b[0, 0, 5, 5] = 1
        with torch.no_grad():
            _, pt_rand_mem = model(torch.from_numpy(b), pt_rand_mem)
        _, ort_rand_mem = sess.run(None, {"board": b, "memory_in": ort_rand_mem})
        rand_max_mem_diff = max(
            rand_max_mem_diff,
            int(np.max(np.abs(pt_rand_mem.numpy().astype(np.int32) - ort_rand_mem.astype(np.int32)))),
        )

    # 通过 tinybrains <match.json> 运行真实 tract 对局，并在 Env 中逐回合重放比对三端动作与 int8 记忆
    exp092_dir = _ASSET_ROOT / "models" / "exp092"
    match_rows = []
    for idx, mp in enumerate(map_paths):
        match_rows.append({
            "id": f"tract_parity_{idx}_{mp.stem}",
            "seed": seed + idx,
            "map": str(mp.resolve()),
            "seat_count": 2,
            "seats": [
                {"seat": 0, "label": "cand", "weights": str(onnx_path.resolve()), "manifest": str(manifest_path.resolve())},
                {"seat": 1, "label": "exp092", "weights": str((exp092_dir / "model.onnx").resolve()), "manifest": str((exp092_dir / "manifest.json").resolve())},
            ],
        })
    batch_file = work_dir / "tract_batch.json"
    replays_out = work_dir / "tract_replays"
    if replays_out.exists():
        shutil.rmtree(replays_out)
    replays_out.mkdir(parents=True, exist_ok=True)
    batch_file.write_text(json.dumps({"game": "ants", "vars": {"max_turns": max_turns}, "rows": match_rows}))
    proc = subprocess.run([cli, str(batch_file), "--out", str(replays_out)], cwd=str(export.ROOT), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"tinybrains tract 对局运行失败:\n{proc.stderr or proc.stdout}")

    total_ants_checked = 0
    ort_vs_tract_flips = 0
    pt_vs_ort_flips = 0
    pt_vs_tract_flips = 0
    real_max_mem_diff = 0

    for idx, mp in enumerate(map_paths):
        rep = json.loads((replays_out / f"tract_parity_{idx}_{mp.stem}.json").read_text(encoding="utf-8"))
        pt_mem = None
        ort_mem = None
        with Env(waves=1, matches_per_wave=1, max_turns=rep["max_turns"], seed=rep["seed"], maps=str(mp.resolve())) as env:
            step = env.reset()
            t = 0
            while step.seats and t < len(rep["deltas"]):
                s0 = next(s for s in step.seats if s.seat == 0)
                obs = s0.obs
                rows_h, cols_w = int(obs["size"][0]), int(obs["size"][1])
                b_np = planes.encode(obs)
                if pt_mem is None:
                    pt_mem = torch.zeros((1, 6, rows_h, cols_w), dtype=torch.int8)
                    ort_mem = np.zeros((1, 6, rows_h, cols_w), dtype=np.int8)
                with torch.no_grad():
                    pt_pol, pt_mem = model(torch.from_numpy(b_np), pt_mem)
                ort_pol, ort_mem = sess.run(None, {"board": b_np, "memory_in": ort_mem})
                real_max_mem_diff = max(
                    real_max_mem_diff,
                    int(np.max(np.abs(pt_mem.numpy().astype(np.int32) - ort_mem.astype(np.int32)))),
                )
                mine = obs.get("mine") or []
                if mine:
                    rr = [int(p[0]) for p in mine]
                    cc = [int(p[1]) for p in mine]
                    pt_acts = "".join(MOVES[i] for i in pt_pol[0, :, rr, cc].argmax(dim=0).tolist())
                    ort_acts = "".join(MOVES[i] for i in ort_pol[0, :, rr, cc].argmax(axis=1).tolist())
                    tract_acts = rep["deltas"][t]["a"][0]
                    for pa, oa, ta in zip(pt_acts, ort_acts, tract_acts):
                        total_ants_checked += 1
                        if oa != ta:
                            ort_vs_tract_flips += 1
                        if pa != oa:
                            pt_vs_ort_flips += 1
                        if pa != ta:
                            pt_vs_tract_flips += 1
                step = env.step(rep["deltas"][t]["a"])
                t += 1
                if step.ended:
                    break

    return {
        "total_ant_decisions_checked": total_ants_checked,
        "pt_vs_ort_int8_mem_max_diff": int(max(rand_max_mem_diff, real_max_mem_diff)),
        "ort_vs_tract_action_flips": int(ort_vs_tract_flips),
        "pt_vs_ort_action_flips": int(pt_vs_ort_flips),
        "pt_vs_tract_action_flips": int(pt_vs_tract_flips),
    }


def _evaluate_s23_fog_schedule(model: DynamicWavefrontMemory) -> dict[str, Any]:
    """在长期迷雾遮蔽微场景 (S23) 验证食物与敌丘记忆随时间的不确定性衰减曲线。"""
    b_see = torch.zeros((1, 7, 24, 24), dtype=torch.int8)
    b_see[0, 6, 4:16, 4:16] = 1
    b_see[0, 2, 10, 10] = 1  # 可见食物
    b_see[0, 5, 8, 8] = 1    # 可见敌丘
    b_fog = torch.zeros((1, 7, 24, 24), dtype=torch.int8)

    m = torch.zeros((1, 6, 24, 24), dtype=torch.int8)
    with torch.no_grad():
        m = model.step_memory_i8(b_see, m)
        checkpoints = {}
        for age in range(1, 81):
            m = model.step_memory_i8(b_fog, m)
            if age in (1, 10, 16, 20, 32, 48, 64, 80):
                checkpoints[str(age)] = {
                    "food_seen": int(m[0, 0, 10, 10].item()),
                    "hill_foe_seen": int(m[0, 1, 8, 8].item()),
                    "recency": int(m[0, 2, 10, 10].item()),
                    "phi_hill_foe": int(m[0, 3, 8, 8].item()),
                    "phi_food": int(m[0, 4, 10, 10].item()),
                }
    return checkpoints


def run_exp162_t19_probe(
    weights_path: Path,
    out_model_dir: Path,
    work_dir: Path,
    stay_logit_bias: float = -0.75,
    stay_detour_bias: float = 6.0,
) -> dict[str, Any]:
    """执行 EXP-162 (T19)：对比迷雾衰减调度并导出合规动态波前模型，校验 tinybrains check 与三端一致性。"""
    schedule_variants = [
        {"tag": "orig_no_peel_no_fog", "m_peel": 0, "fog_mode": "none", "food_ttl": 64, "hill_grace": 48},
        {"tag": "peel6_no_fog", "m_peel": 6, "fog_mode": "none", "food_ttl": 64, "hill_grace": 48},
        {"tag": "peel6_thresh_ttl32", "m_peel": 6, "fog_mode": "threshold", "food_ttl": 32, "hill_grace": 48},
        {"tag": "peel6_thresh_ttl64", "m_peel": 6, "fog_mode": "threshold", "food_ttl": 64, "hill_grace": 48},
        {"tag": "peel6_combined_ttl32_grace48", "m_peel": 6, "fog_mode": "combined", "food_ttl": 32, "hill_grace": 48},
        {"tag": "peel6_combined_ttl64_grace48", "m_peel": 6, "fog_mode": "combined", "food_ttl": 64, "hill_grace": 48},
    ]

    schedule_table: list[dict[str, Any]] = []
    for var in schedule_variants:
        probe_model = load_calibrated_wavefront_model(
            weights_path=weights_path,
            stay_logit_bias=stay_logit_bias,
            stay_detour_bias=stay_detour_bias,
            dynamic=True,
            m_peel=int(var["m_peel"]),
            fog_mode=str(var["fog_mode"]),
            food_ttl=int(var["food_ttl"]),
            hill_grace=int(var["hill_grace"]),
        )
        assert isinstance(probe_model, DynamicWavefrontMemory)
        s23_curve = _evaluate_s23_fog_schedule(probe_model)
        schedule_table.append({
            "tag": var["tag"],
            "config": var,
            "s23_fog_decay_checkpoints": s23_curve,
        })

    # 导出选定的组合模型 peel6_combined_ttl64_grace48（使用 k4/best.pt 权重执行官方 check）
    chosen = load_calibrated_wavefront_model(
        weights_path=weights_path,
        stay_logit_bias=stay_logit_bias,
        stay_detour_bias=stay_detour_bias,
        dynamic=True,
        m_peel=6,
        fog_mode="combined",
        food_ttl=64,
        hill_grace=48,
    )
    if out_model_dir.exists():
        shutil.rmtree(out_model_dir)
    out_model_dir.mkdir(parents=True, exist_ok=True)
    repro_cmd = (
        f"python tools/run_idea016.py exp162 --weights {weights_path} --out-model {out_model_dir}"
    )
    metrics = export.export(
        chosen,
        "micro",
        out_model_dir,
        method="idea016_probe: PerBlockResTrunk(40,3) + DynamicWavefrontMemory(m_peel=6, k=8, fog=combined, food_ttl=64, hill_grace=48)",
        repro=repro_cmd,
        memory_flat_bytes=102400,
        memory_cell_bytes=1,
    )
    said = export.verdict(
        out_model_dir / "model.onnx",
        out_model_dir / "manifest.json",
        memory_flat_bytes=102400,
        memory_cell_bytes=1,
    )
    (out_model_dir / "check_memory_verdict.json").write_text(json.dumps(said, indent=2) + "\n", encoding="utf-8")

    # 24x24 基础棋盘与 32x32 房间棋盘上的真实三端一致性验证
    map_paths = [
        _ASSET_ROOT / "dist" / "maps" / "basic-tiny-2p.json",
        _ASSET_ROOT / "benchmarks" / "maps_2p" / "small-rooms-2p-1h.json",
    ]
    parity = verify_three_backend_parity(
        chosen,
        out_model_dir / "model.onnx",
        out_model_dir / "manifest.json",
        work_dir=work_dir / "parity_check",
        map_paths=map_paths,
        seed=90011,
        max_turns=40,
    )

    return {
        "task": "EXP-162 (T19)",
        "chosen_model_dir": str(out_model_dir),
        "weights_source": str(weights_path),
        "export_metrics": metrics,
        "tinybrains_check_verdict": said,
        "M75_three_backend_parity": parity,
        "M78_size_metric_bytes": int(said["size_metric_bytes"]),
        "M79_infer_us_max": int(said["infer_us_max"]),
        "M79_probe_median_ms": float((said.get("probe") or {}).get("median_ms", 0.0)),
        "M80_nodes": int((said.get("graph") or {}).get("nodes", 0)),
        "M80_op_not_allowed": (said.get("surface") or {}).get("op_not_allowed", []),
        "M80_adapter_ops_max": int(said["ops_max"]),
        "M81_cell_bytes": int((said.get("memory") or {}).get("cell_bytes", 0)),
        "M81_bytes_at_max": int((said.get("memory") or {}).get("bytes_at_max", 0)),
        "M81_round_trip_checked": int(((said.get("memory") or {}).get("round_trip") or {}).get("checked", 0)),
        "M81_round_trip_failed": int(((said.get("memory") or {}).get("round_trip") or {}).get("failed", 0)),
        "schedule_ablation_s23": schedule_table,
    }
