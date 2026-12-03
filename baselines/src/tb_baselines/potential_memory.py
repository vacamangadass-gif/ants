# 连续测地进攻势能记忆编码模块（EXP-090）：
# 在保持离散 H_foe / food_seen 持久化边界不变的前提下，基于已探索无水网格执行环面多源 BFS，
# 计算线性、对数或反比衰减势能场并编码为通道 8（[1, 2, H, W]）。

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .planes import Board, remember

POTENTIAL_KINDS: tuple[str, ...] = ("linear", "log", "inv")
ALL_POTENTIAL_MODES: tuple[str, ...] = ("none", "linear", "log", "inv")
DEFAULT_KAPPA: float = 0.1


def _board_size(obs: dict[str, Any]) -> tuple[int, int]:
    if "size" not in obs or len(obs["size"]) != 2:
        raise ValueError(f"obs['size'] 缺失或格式无效: {obs.get('size')!r}")
    rows, cols = int(obs["size"][0]), int(obs["size"][1])
    if rows <= 0 or cols <= 0:
        raise ValueError(f"obs['size'] 必须为正整数尺寸: {(rows, cols)!r}")
    return rows, cols


def extract_vis_mask(obs: dict[str, Any]) -> np.ndarray:
    rows, cols = _board_size(obs)
    vis = obs.get("vis")
    if not isinstance(vis, dict) or "rle" not in vis:
        raise ValueError("obs['vis'] 缺失或缺少 'rle' 字段")
    return Board(rows, cols).rle(vis["rle"]).astype(bool)


def extract_water_mask(obs: dict[str, Any]) -> np.ndarray:
    rows, cols = _board_size(obs)
    water = obs.get("water")
    if not isinstance(water, dict) or "rle" not in water:
        raise ValueError("obs['water'] 缺失或缺少 'rle' 字段")
    return Board(rows, cols).rle(water["rle"]).astype(bool)


def update_explored(explored: np.ndarray | None, obs: dict[str, Any]) -> np.ndarray:
    vis = extract_vis_mask(obs)
    if explored is None:
        return vis
    explored_arr = np.asarray(explored, dtype=bool)
    if explored_arr.shape != vis.shape:
        raise ValueError(f"explored 掩码形状 {explored_arr.shape} 与棋盘 {vis.shape} 不一致")
    return explored_arr | vis


def torus_geodesic_distances(
    sources: list[list[int]] | list[tuple[int, int]] | np.ndarray | None,
    known_passable: np.ndarray,
) -> np.ndarray:
    passable = np.asarray(known_passable, dtype=bool)
    if passable.ndim != 2:
        raise ValueError(f"known_passable 必须为二维布尔数组，实际维度 {passable.ndim}")
    rows, cols = passable.shape
    dist = np.full((rows, cols), -1, dtype=np.int32)
    if sources is None or len(sources) == 0:
        return dist

    arr = np.asarray(sources, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"sources 必须为形状 [N, >=2] 的坐标列表，实际形状 {arr.shape}")

    rr = arr[:, 0]
    cc = arr[:, 1]
    keep = (rr >= 0) & (rr < rows) & (cc >= 0) & (cc < cols)
    if not keep.any():
        return dist

    seed_mask = np.zeros((rows, cols), dtype=bool)
    seed_mask[rr[keep], cc[keep]] = True
    # 仅仅允许从已探索且非水域的单元格发散，严格杜绝迷雾泄漏与水域穿越
    wave = seed_mask & passable
    if not wave.any():
        return dist

    dist[wave] = 0
    unvisited = passable.copy()
    unvisited[wave] = False
    step_d = 1
    while wave.any():
        nxt = (
            np.roll(wave, 1, axis=0)
            | np.roll(wave, -1, axis=0)
            | np.roll(wave, 1, axis=1)
            | np.roll(wave, -1, axis=1)
        ) & unvisited
        if not nxt.any():
            break
        dist[nxt] = step_d
        unvisited[nxt] = False
        wave = nxt
        step_d += 1
    return dist


def compute_potential_field(
    dist: np.ndarray,
    kind: str = "linear",
    kappa: float = DEFAULT_KAPPA,
) -> np.ndarray:
    if kind not in POTENTIAL_KINDS:
        raise ValueError(f"未知势能函数类型 {kind!r}，期望值为 {POTENTIAL_KINDS}")
    dist_arr = np.asarray(dist, dtype=np.int32)
    if dist_arr.ndim != 2:
        raise ValueError(f"dist 必须为二维数组，实际维度 {dist_arr.ndim}")
    kappa_f = float(kappa)
    if kind == "inv" and (not math.isfinite(kappa_f) or kappa_f <= 0.0):
        raise ValueError(f"inv 势能要求正的有限 kappa，实际为 {kappa!r}")

    phi = np.zeros(dist_arr.shape, dtype=np.float32)
    reachable = dist_arr >= 0
    if not reachable.any():
        return phi

    d_vals = dist_arr[reachable].astype(np.float32)
    d_max = int(dist_arr[reachable].max())
    # 单个可达源格时 d_max == 0，使用 max(d_max, 1) 避免 0/0 与 0/ln(1)
    denom_max = float(max(d_max, 1))

    if kind == "linear":
        vals = np.maximum(0.0, 1.0 - d_vals / np.float32(denom_max))
    elif kind == "log":
        vals = 1.0 - np.log1p(d_vals) / np.log1p(np.float32(denom_max))
    else:
        vals = 1.0 / (1.0 + np.float32(kappa_f) * d_vals)

    phi[reachable] = np.clip(vals, 0.0, 1.0).astype(np.float32)
    return phi


def quantize_potential_i8(phi: np.ndarray) -> np.ndarray:
    phi_arr = np.asarray(phi, dtype=np.float32)
    return np.clip(np.rint(phi_arr * np.float32(127.0)), 0, 127).astype(np.int8)


def dequantize_potential_i8(q: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(q, dtype=np.float32) / np.float32(127.0), 0.0, 1.0).astype(np.float32)


def dequantize_potential_memory(mem_i8: np.ndarray) -> np.ndarray:
    arr = np.asarray(mem_i8)
    if arr.ndim != 4 or arr.shape[1] != 2:
        raise ValueError(f"mem_i8 必须为形状 [B, 2, H, W]，实际形状 {arr.shape}")
    out = np.empty(arr.shape, dtype=np.float32)
    out[:, 0] = arr[:, 0].astype(np.float32)
    out[:, 1] = dequantize_potential_i8(arr[:, 1])
    return out


def encode_potential_memory(
    state: dict[str, Any] | None,
    obs: dict[str, Any],
    explored: np.ndarray | None,
    kind: str = "linear",
    kappa: float = DEFAULT_KAPPA,
    quantize_i8: bool = False,
) -> np.ndarray:
    if kind not in POTENTIAL_KINDS:
        raise ValueError(f"未知势能函数类型 {kind!r}，期望值为 {POTENTIAL_KINDS}")

    rows, cols = _board_size(obs)
    b = Board(rows, cols)
    vis_mask = extract_vis_mask(obs)
    water_mask = extract_water_mask(obs)

    if explored is None:
        explored_mask = vis_mask
    else:
        exp_arr = np.asarray(explored, dtype=bool)
        if exp_arr.shape != (rows, cols):
            raise ValueError(f"explored 掩码形状 {exp_arr.shape} 与棋盘 {(rows, cols)} 不一致")
        explored_mask = exp_arr | vis_mask

    known_passable = explored_mask & (~water_mask)
    # 调用 remember(..., mode="where")：视野内被摧毁敌丘立即清零，迷雾中敌丘继续保留
    updated = remember(state, obs, mode="where")
    food_plane = b.scatter(updated["food_seen"])
    dist = torus_geodesic_distances(updated["hill_foe_seen"], known_passable)
    phi = compute_potential_field(dist, kind=kind, kappa=kappa)

    if quantize_i8:
        out = np.empty((1, 2, rows, cols), dtype=np.int8)
        out[0, 0] = food_plane
        out[0, 1] = quantize_potential_i8(phi)
        return out

    out = np.empty((1, 2, rows, cols), dtype=np.float32)
    out[0, 0] = food_plane.astype(np.float32)
    out[0, 1] = phi
    return out


def classify_attack_transition(
    obs: dict[str, Any],
    memory: dict[str, Any] | None,
    n_assault: int = 16,
    prev_assault_active: bool = False,
    transition_weight: float = 3.0,
) -> tuple[float, str, bool]:
    weight_val = float(transition_weight)
    if not math.isfinite(weight_val) or weight_val <= 0.0:
        raise ValueError(f"transition_weight 必须为正的有限数值，实际为 {transition_weight!r}")

    rows, cols = _board_size(obs)
    vis_mask = extract_vis_mask(obs)
    water_mask = extract_water_mask(obs)

    # 仅仅采纳当前视野格内可见的敌方蚁丘，严禁读取迷雾格
    vis_foe_hills = {
        (int(h[0]), int(h[1]))
        for h in obs.get("hills", ())
        if len(h) >= 3
        and int(h[2]) != 0
        and 0 <= int(h[0]) < rows
        and 0 <= int(h[1]) < cols
        and vis_mask[int(h[0]), int(h[1])]
    }
    prev_mem_hills = {
        (int(h[0]), int(h[1]))
        for h in (memory or {}).get("hill_foe_seen", ())
        if len(h) >= 2
    }
    # 处于迷雾且非水域的历史敌丘保留为已知敌丘；视野内已不存在的则随 where 语义清除
    fogged_mem_hills = {
        (r, c)
        for (r, c) in prev_mem_hills
        if 0 <= r < rows and 0 <= c < cols and (not vis_mask[r, c]) and (not water_mask[r, c])
    }
    known_foe_hills = vis_foe_hills | fogged_mem_hills

    is_discovery = bool(vis_foe_hills - prev_mem_hills)
    assault_active = bool(known_foe_hills) and len(obs.get("mine", ())) >= int(n_assault)
    _ = bool(prev_assault_active)

    if is_discovery and assault_active:
        reason = "hill_discovery+full_assault"
    elif is_discovery:
        reason = "hill_discovery"
    elif assault_active:
        reason = "full_assault"
    else:
        reason = ""

    is_transition = is_discovery or assault_active
    return (weight_val if is_transition else 1.0), reason, assault_active
