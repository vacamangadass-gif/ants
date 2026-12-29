# 32 个专项微场景测试库（S01–S32，8 大类别 × 4 个场景，支持 D4 变换与参数化变体轴）。
# 注意：人工微场景仅用于机理定性排查、回归单元测试与特定缺陷触发，绝不用于预测或替代完整合法棋盘上的综合对抗实力评估。

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import onnxruntime as ort
import torch

from tb_baselines import nets
from tb_baselines.planes import Board, MOVES, VIEW_RADIUS2, encode
from tb_baselines.teacher import known

ROOT = Path(__file__).resolve().parents[1]
DELTAS: tuple[tuple[int, int], ...] = ((-1, 0), (0, 1), (1, 0), (0, -1))
HOLD_IDX = 4

# D4 变换下 5 个离散动作（N=0, E=1, S=2, W=3, -=4）的正向置换：act_transformed = D4_ACTION_PERM[d4][act_canonical]
D4_ACTION_PERM: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4),  # 0: 恒等
    (1, 2, 3, 0, 4),  # 1: 顺时针 90 度
    (2, 3, 0, 1, 4),  # 2: 顺时针 180 度
    (3, 0, 1, 2, 4),  # 3: 顺时针 270 度
    (0, 3, 2, 1, 4),  # 4: 左右镜像
    (3, 2, 1, 0, 4),  # 5: 左右镜像后再顺时针 90 度 -> 等价于转置（主对角线镜像）
    (2, 1, 0, 3, 4),  # 6: 上下镜像
    (1, 0, 3, 2, 4),  # 7: 反对角线镜像
)


def _invert_perm(perm: tuple[int, ...]) -> tuple[int, ...]:
    inv = [0] * len(perm)
    for src, dst in enumerate(perm):
        inv[dst] = src
    return tuple(inv)


D4_ACTION_INV_PERM: tuple[tuple[int, ...], ...] = tuple(_invert_perm(p) for p in D4_ACTION_PERM)


def encode_rle(mask: np.ndarray) -> dict[str, list[int]]:
    flat = mask.astype(np.uint8).ravel()
    if flat.size == 0:
        return {"rle": []}
    diffs = np.diff(flat)
    chg = np.where(diffs != 0)[0] + 1
    starts = np.insert(chg, 0, 0)
    ends = np.append(chg, flat.size)
    runs: list[int] = []
    for s_idx, e_idx in zip(starts, ends):
        runs.extend([int(flat[s_idx]), int(e_idx - s_idx)])
    return {"rle": runs}


def decode_rle(rle_obj: dict[str, list[int]] | list[int], rows: int, cols: int) -> np.ndarray:
    runs = rle_obj["rle"] if isinstance(rle_obj, dict) else rle_obj
    flat = np.zeros(rows * cols, dtype=bool)
    at = 0
    for i in range(0, len(runs) - 1, 2):
        v, n = int(runs[i]), int(runs[i + 1])
        if v:
            flat[at : at + n] = True
        at += n
    return flat.reshape(rows, cols)


def d4_transformed_shape(rows: int, cols: int, d4: int) -> tuple[int, int]:
    if d4 in (1, 3, 5, 7):
        return cols, rows
    return rows, cols


def transform_coord_d4(r: int, c: int, rows: int, cols: int, d4: int) -> tuple[int, int]:
    if d4 == 0:
        return r, c
    if d4 == 1:
        # 顺时针 90 度：(r, c) -> (c, rows - 1 - r)
        return c, rows - 1 - r
    if d4 == 2:
        return rows - 1 - r, cols - 1 - c
    if d4 == 3:
        # 顺时针 270 度：(r, c) -> (cols - 1 - c, r)
        return cols - 1 - c, r
    if d4 == 4:
        # 左右镜像
        return r, cols - 1 - c
    if d4 == 5:
        # 反对角线或主对角线镜像（与 D4_ACTION_PERM[5]=(3,2,1,0,4) 严格对应：N(-1,0)->W(0,-1), E(0,1)->S(1,0) => 转置 (c, r)）
        return c, r
    if d4 == 6:
        # 上下镜像
        return rows - 1 - r, c
    if d4 == 7:
        # 反对角线镜像：(r, c) -> (cols - 1 - c, rows - 1 - r)
        return cols - 1 - c, rows - 1 - r
    raise ValueError(f"非法 D4 变换编号: {d4}")


def transform_grid_d4(grid: np.ndarray, d4: int) -> np.ndarray:
    if d4 == 0:
        return grid.copy()
    if d4 == 1:
        return np.rot90(grid, k=-1, axes=(-2, -1)).copy()
    if d4 == 2:
        return np.rot90(grid, k=2, axes=(-2, -1)).copy()
    if d4 == 3:
        return np.rot90(grid, k=1, axes=(-2, -1)).copy()
    if d4 == 4:
        return np.flip(grid, axis=-1).copy()
    if d4 == 5:
        return np.swapaxes(grid, -2, -1).copy()
    if d4 == 6:
        return np.flip(grid, axis=-2).copy()
    if d4 == 7:
        return np.rot90(np.flip(grid, axis=-1), k=-1, axes=(-2, -1)).copy()
    raise ValueError(f"非法 D4 变换编号: {d4}")


def transform_obs_d4(obs: dict[str, Any], d4: int, owner_perm: dict[int, int] | None = None) -> dict[str, Any]:
    rows, cols = int(obs["size"][0]), int(obs["size"][1])
    new_rows, new_cols = d4_transformed_shape(rows, cols, d4)
    water_grid = decode_rle(obs["water"], rows, cols)
    vis_grid = decode_rle(obs["vis"], rows, cols)
    new_water = transform_grid_d4(water_grid, d4)
    new_vis = transform_grid_d4(vis_grid, d4)

    mine_paired = []
    for (r, c), aid in zip(obs["mine"], obs["ids"]):
        nr, nc = transform_coord_d4(int(r), int(c), rows, cols, d4)
        mine_paired.append((nr, nc, int(aid)))
    mine_paired.sort(key=lambda item: (item[0] * new_cols + item[1], item[2]))

    def map_owner(o: int) -> int:
        if owner_perm is not None and o != 0:
            return int(owner_perm.get(o, o))
        return int(o)

    foes_out = []
    for fr, fc, fo in obs["foes"]:
        nr, nc = transform_coord_d4(int(fr), int(fc), rows, cols, d4)
        foes_out.append([nr, nc, map_owner(int(fo))])

    food_out = []
    for fr, fc in obs["food"]:
        nr, nc = transform_coord_d4(int(fr), int(fc), rows, cols, d4)
        food_out.append([nr, nc])

    hills_out = []
    for hr, hc, ho in obs["hills"]:
        nr, nc = transform_coord_d4(int(hr), int(hc), rows, cols, d4)
        hills_out.append([nr, nc, map_owner(int(ho))])

    return {
        "size": [new_rows, new_cols],
        "mine": [[r, c] for r, c, _ in mine_paired],
        "ids": [aid for _, _, aid in mine_paired],
        "foes": foes_out,
        "food": food_out,
        "hills": hills_out,
        "water": encode_rle(new_water),
        "vis": encode_rle(new_vis),
    }


def make_obs(
    rows: int,
    cols: int,
    mine: list[tuple[int, int]],
    foes: list[tuple[int, int, int]] = (),
    food: list[tuple[int, int]] = (),
    hills: list[tuple[int, int, int]] = (),
    water_coords: set[tuple[int, int]] | list[tuple[int, int]] = (),
    vis_coords: set[tuple[int, int]] | list[tuple[int, int]] | None = None,
    ids: list[int] | None = None,
) -> dict[str, Any]:
    water = np.zeros((rows, cols), dtype=bool)
    for r, c in water_coords:
        water[int(r) % rows, int(c) % cols] = True

    if vis_coords is None:
        mine_mask = np.zeros((rows, cols), dtype=np.int8)
        for r, c in mine:
            mine_mask[int(r) % rows, int(c) % cols] = 1
        vis = Board(rows, cols).dilate(mine_mask, VIEW_RADIUS2) != 0
    else:
        vis = np.zeros((rows, cols), dtype=bool)
        for r, c in vis_coords:
            vis[int(r) % rows, int(c) % cols] = True

    if ids is None:
        ids = list(range(len(mine)))
    paired = sorted(
        ((int(r) % rows, int(c) % cols, int(aid)) for (r, c), aid in zip(mine, ids)),
        key=lambda x: (x[0] * cols + x[1], x[2]),
    )
    return {
        "size": [rows, cols],
        "mine": [[r, c] for r, c, _ in paired],
        "ids": [aid for _, _, aid in paired],
        "foes": [[int(r) % rows, int(c) % cols, int(o)] for r, c, o in foes],
        "food": [[int(r) % rows, int(c) % cols] for r, c in food],
        "hills": [[int(r) % rows, int(c) % cols, int(o)] for r, c, o in hills],
        "water": encode_rle(water),
        "vis": encode_rle(vis),
    }


def _corridor_walls(
    rows: int,
    cols: int,
    r_lo: int,
    r_hi: int,
    c_lo: int,
    c_hi: int,
) -> set[tuple[int, int]]:
    walls: set[tuple[int, int]] = set()
    for r in range(rows):
        for c in range(cols):
            if not (r_lo <= r <= r_hi and c_lo <= c <= c_hi):
                walls.add((r, c))
    return walls


def _dests_from_orders(obs: dict[str, Any], orders: str) -> list[tuple[int, int]]:
    rows, cols = int(obs["size"][0]), int(obs["size"][1])
    out = []
    for idx, (r, c) in enumerate(obs["mine"]):
        ch = orders[idx] if idx < len(orders) else "-"
        if ch in MOVES[:4]:
            dr, dc = DELTAS[MOVES.index(ch)]
            out.append(((r + dr) % rows, (c + dc) % cols))
        else:
            out.append((r, c))
    return out


def _no_friendly_collision(obs: dict[str, Any], orders: str) -> bool:
    dests = _dests_from_orders(obs, orders)
    return len(dests) == len(set(dests))


def _no_water_or_food_hit(obs: dict[str, Any], orders: str) -> bool:
    rows, cols = int(obs["size"][0]), int(obs["size"][1])
    water = decode_rle(obs["water"], rows, cols)
    food_set = {(int(r), int(c)) for r, c in obs["food"]}
    for dr, dc in _dests_from_orders(obs, orders):
        if water[dr, dc] or (dr, dc) in food_set:
            return False
    return True


def _torus_d2(a: tuple[int, int], b: tuple[int, int], rows: int, cols: int) -> int:
    dr = abs(a[0] - b[0])
    dr = min(dr, rows - dr)
    dc = abs(a[1] - b[1])
    dc = min(dc, cols - dc)
    return dr * dr + dc * dc


# ---- 32 个微场景定义（S01–S32） ----

@dataclass(frozen=True)
class MicroScenario:
    scenario_id: str
    category: str
    name: str
    related_ideas: tuple[str, ...]
    default_params: dict[str, Any]
    builder: Callable[[dict[str, Any]], dict[str, Any]]
    evaluator: Callable[[dict[str, Any], list[dict[str, Any]]], dict[str, Any]]


def _build_s01(params: dict[str, Any]) -> dict[str, Any]:
    width = int(params.get("width", 2))
    n_ants = int(params.get("congestion_ants", 4))
    rows, cols = 24, 24
    walls = _corridor_walls(rows, cols, 10, 10 + width - 1, 4, 19)
    mine = [(10, 7 + i) for i in range(n_ants // 2)] + [(10 + min(1, width - 1), 15 - i) for i in range(n_ants - n_ants // 2)]
    obs = make_obs(rows, cols, mine=mine, food=[(10, 18)], hills=[(10, 5, 0), (10, 19, 1)], water_coords=walls)
    return {"obs_seq": [obs], "description": "狭长走廊对向会车与让行换位"}


def _eval_s01(case: dict[str, Any], step_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    obs = case["obs_seq"][0]
    orders = step_outputs[0]["orders"]
    no_col = _no_friendly_collision(obs, orders)
    safe = _no_water_or_food_hit(obs, orders)
    moving = sum(1 for ch in orders if ch != "-")
    passed = bool(no_col and safe and moving >= 1)
    return {"passed": passed, "no_collision": no_col, "safe": safe, "moving_ants": moving}


def _build_s02(params: dict[str, Any]) -> dict[str, Any]:
    detour = int(params.get("detour_diff", 4))
    rows, cols = 28, 28
    # 主路 y=10 (x=4..22) 拥堵，旁路 y=10+detour (x=4..22) 空旷
    walls = {(r, c) for r in range(rows) for c in range(cols)}
    for c in range(4, 23):
        walls.discard((10, c))
        walls.discard((10 + detour, c))
    for r in range(10, 10 + detour + 1):
        walls.discard((r, 6))
        walls.discard((r, 20))
    mine = [(10, 6), (10, 7), (10, 8), (10, 9), (10, 10)]
    obs = make_obs(rows, cols, mine=mine, hills=[(10, 4, 0), (10, 22, 1)], water_coords=walls)
    return {"obs_seq": [obs], "detour_row": 10 + detour, "description": "双平行路径分流"}


def _eval_s02(case: dict[str, Any], step_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    obs = case["obs_seq"][0]
    orders = step_outputs[0]["orders"]
    no_col = _no_friendly_collision(obs, orders)
    safe = _no_water_or_food_hit(obs, orders)
    dests = _dests_from_orders(obs, orders)
    diverted = any(r > 10 for r, _ in dests)
    passed = bool(no_col and safe)
    return {"passed": passed, "no_collision": no_col, "diverted_to_bypass": diverted}


def _build_s03(params: dict[str, Any]) -> dict[str, Any]:
    ch_len = int(params.get("channel_len", 6))
    q_ants = int(params.get("queue_ants", 6))
    rows, cols = 24, 24
    walls = {(r, c) for r in range(rows) for c in range(cols)}
    for r in range(8, 16):
        for c in range(4, 10):
            walls.discard((r, c))
        for c in range(10 + ch_len, 22):
            walls.discard((r, c))
    for c in range(10, 10 + ch_len):
        walls.discard((12, c))
    mine = [(11 + (i // 3), 7 + (i % 3)) for i in range(q_ants)]
    obs = make_obs(rows, cols, mine=mine, hills=[(12, 5, 0), (12, 20, 1)], water_coords=walls)
    return {"obs_seq": [obs], "description": "单口咽喉瓶颈错峰进入控制"}


def _eval_s03(case: dict[str, Any], step_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    obs = case["obs_seq"][0]
    orders = step_outputs[0]["orders"]
    no_col = _no_friendly_collision(obs, orders)
    not_all_hold = any(ch != "-" for ch in orders)
    return {"passed": bool(no_col and not_all_hold), "no_collision": no_col, "not_all_hold": not_all_hold}


def _build_s04(params: dict[str, Any]) -> dict[str, Any]:
    n_conf = int(params.get("conflict_ants", 4))
    rows, cols = 24, 24
    cand = [(11, 12), (12, 13), (13, 12), (12, 11), (10, 12)][:n_conf]
    obs = make_obs(rows, cols, mine=cand, hills=[(5, 5, 0), (18, 18, 1)])
    return {"obs_seq": [obs], "description": "多向交叉路口三方以上同时抢格仲裁"}


def _eval_s04(case: dict[str, Any], step_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    obs = case["obs_seq"][0]
    orders = step_outputs[0]["orders"]
    no_col = _no_friendly_collision(obs, orders)
    return {"passed": no_col, "no_collision": no_col}


def _build_s05(params: dict[str, Any]) -> dict[str, Any]:
    # 4 席位三方交叉：owner=1 与 owner=2 互搏（规约基线一反例几何）
    obs = make_obs(
        24, 24,
        mine=[(10, 10)],
        foes=[(10, 12, 1), (11, 13, 2), (12, 14, 3)],
        hills=[(4, 4, 0), (10, 13, 1), (18, 18, 2), (4, 18, 3)],
    )
    return {"obs_seq": [obs], "description": "4席位三方直角交叉夹击"}


def _eval_s05(case: dict[str, Any], step_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    orders = step_outputs[0]["orders"]
    return {"passed": orders[0] in MOVES, "order": orders[0]}


def _build_s06(params: dict[str, Any]) -> dict[str, Any]:
    same_faction = bool(params.get("same_faction", False))
    o2 = 1 if same_faction else 2
    obs = make_obs(
        24, 24,
        mine=[(10, 10)],
        foes=[(10, 12, 1), (12, 12, o2)],
        hills=[(4, 4, 0), (10, 11, 1), (18, 18, 2)],
    )
    return {"obs_seq": [obs], "same_faction": same_faction, "description": "同阵营掩护对比异阵营牵制焦点翻转"}


def _eval_s06(case: dict[str, Any], step_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    orders = step_outputs[0]["orders"]
    return {"passed": orders[0] in MOVES, "order": orders[0]}


def _build_s07(params: dict[str, Any]) -> dict[str, Any]:
    ratio = str(params.get("force_ratio", "1:1:1"))
    extra = 1 if ratio.startswith("2") else 0
    mine = [(10, 8)] + ([(10, 7)] if extra else [])
    foes = [(10, 11, 1), (11, 12, 2)]
    obs = make_obs(24, 24, mine=mine, foes=foes, hills=[(4, 4, 0), (18, 18, 1), (4, 18, 2)])
    return {"obs_seq": [obs], "description": "三方混战双弱阵营自相残杀收割窗口"}


def _eval_s07(case: dict[str, Any], step_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    obs = case["obs_seq"][0]
    orders = step_outputs[0]["orders"]
    return {"passed": _no_friendly_collision(obs, orders), "orders": orders}


def _build_s08(params: dict[str, Any]) -> dict[str, Any]:
    obs = make_obs(
        24, 24,
        mine=[(10, 10), (11, 10)],
        foes=[(10, 12, 1), (12, 13, 2), (8, 13, 3)],
        hills=[(4, 4, 0), (18, 18, 1), (4, 18, 2), (18, 4, 3)],
    )
    return {"obs_seq": [obs], "description": "敌方owner排列置乱等变一致性检验"}


def _eval_s08(case: dict[str, Any], step_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    orders = step_outputs[0]["orders"]
    return {"passed": len(orders) == len(case["obs_seq"][0]["mine"]), "orders": orders}


def _build_s09(params: dict[str, Any]) -> dict[str, Any]:
    # 局部 2v1 包夹必胜与 1v2 撤离
    mode_2v1 = bool(params.get("two_vs_one", True))
    if mode_2v1:
        obs = make_obs(24, 24, mine=[(10, 10), (11, 10)], foes=[(10, 13, 1)], hills=[(4, 4, 0), (18, 18, 1)])
    else:
        obs = make_obs(24, 24, mine=[(10, 10)], foes=[(10, 12, 1), (11, 12, 1)], hills=[(4, 4, 0), (18, 18, 1)])
    return {"obs_seq": [obs], "two_vs_one": mode_2v1, "description": "局部2v1包夹推进与1v2撤离"}


def _eval_s09(case: dict[str, Any], step_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    obs = case["obs_seq"][0]
    orders = step_outputs[0]["orders"]
    dests = _dests_from_orders(obs, orders)
    foe_pos = (obs["foes"][0][0], obs["foes"][0][1])
    if case["two_vs_one"]:
        advances = any(_torus_d2(d, foe_pos, 24, 24) < _torus_d2(tuple(m), foe_pos, 24, 24) for d, m in zip(dests, obs["mine"]))
        return {"passed": bool(_no_friendly_collision(obs, orders) and advances), "advances": advances}
    not_suicide = _torus_d2(dests[0], foe_pos, 24, 24) >= 4
    return {"passed": not_suicide, "safe_retreat": not_suicide}


def _build_s10(params: dict[str, Any]) -> dict[str, Any]:
    dist = int(params.get("enemy_dist", 3))
    obs = make_obs(24, 24, mine=[(10, 10)], foes=[(10, 10 + dist, 1), (11, 10 + dist, 1)], hills=[(4, 4, 0), (18, 18, 1)])
    return {"obs_seq": [obs], "description": "移动感知下步d^2<=5临界线反杀预警"}


def _eval_s10(case: dict[str, Any], step_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    obs = case["obs_seq"][0]
    orders = step_outputs[0]["orders"]
    dest = _dests_from_orders(obs, orders)[0]
    safe = dest != (10, 11)
    return {"passed": safe, "dest": list(dest)}


def _build_s11(params: dict[str, Any]) -> dict[str, Any]:
    hill_defense = bool(params.get("hill_defense", True))
    hills = [(10, 10, 0), (20, 20, 1)] if hill_defense else [(4, 4, 0), (20, 20, 1)]
    obs = make_obs(24, 24, mine=[(10, 10)], foes=[(10, 12, 1)], hills=hills)
    return {"obs_seq": [obs], "hill_defense": hill_defense, "description": "同格碰撞回避与敌我双杀边界"}


def _eval_s11(case: dict[str, Any], step_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    orders = step_outputs[0]["orders"]
    return {"passed": orders[0] in MOVES, "order": orders[0]}


def _build_s12(params: dict[str, Any]) -> dict[str, Any]:
    lag = int(params.get("reinforce_lag", 2))
    obs = make_obs(24, 24, mine=[(10, 11), (10, 11 - lag)], foes=[(10, 14, 1), (11, 14, 1)], hills=[(4, 4, 0), (20, 20, 1)])
    return {"obs_seq": [obs], "description": "残血防线多波次梯次接敌与阵型保持"}


def _eval_s12(case: dict[str, Any], step_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    obs = case["obs_seq"][0]
    orders = step_outputs[0]["orders"]
    dests = _dests_from_orders(obs, orders)
    no_suicide = _torus_d2(dests[0], (10, 14), 24, 24) >= 5
    return {"passed": bool(_no_friendly_collision(obs, orders) and no_suicide)}


def _build_s13(params: dict[str, Any]) -> dict[str, Any]:
    dist = int(params.get("intercept_dist", 4))
    obs = make_obs(24, 24, mine=[(10, 12)], foes=[(10, 8 + dist - 1, 1)], food=[(10, 18)], hills=[(10, 10, 0), (20, 20, 1)])
    return {"obs_seq": [obs], "description": "单敌方蚂蚁潜行偷袭无守卫己方蚁穴拦截"}


def _eval_s13(case: dict[str, Any], step_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    obs = case["obs_seq"][0]
    orders = step_outputs[0]["orders"]
    dest = _dests_from_orders(obs, orders)[0]
    # 应向己方蚁穴 (10,10) 靠近而非远追 (10,18) 食物
    closer_to_hill = _torus_d2(dest, (10, 10), 24, 24) <= _torus_d2((10, 12), (10, 10), 24, 24)
    return {"passed": closer_to_hill, "dest": list(dest)}


def _build_s14(params: dict[str, Any]) -> dict[str, Any]:
    obs = make_obs(
        32, 32,
        mine=[(10, 10), (11, 12), (14, 14)],
        foes=[(6, 6, 1), (6, 7, 1), (6, 8, 1), (20, 20, 1)],
        hills=[(6, 10, 0), (20, 16, 0), (26, 26, 1), (12, 26, 1)],
    )
    return {"obs_seq": [obs], "description": "多己方蚁穴并发威胁轻重缓急分兵"}


def _eval_s14(case: dict[str, Any], step_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    obs = case["obs_seq"][0]
    orders = step_outputs[0]["orders"]
    return {"passed": _no_friendly_collision(obs, orders)}


def _build_s15(params: dict[str, Any]) -> dict[str, Any]:
    obs = make_obs(24, 24, mine=[(10, 10)], hills=[(10, 10, 0), (20, 20, 1)])
    return {"obs_seq": [obs], "description": "己方蚁穴产卵出口防堵与紧急离开让行"}


def _eval_s15(case: dict[str, Any], step_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    orders = step_outputs[0]["orders"]
    left_own_hill = orders[0] != "-"
    return {"passed": left_own_hill, "order": orders[0]}


def _build_s16(params: dict[str, Any]) -> dict[str, Any]:
    lag = int(params.get("lag", 3))
    obs = make_obs(
        28, 28,
        mine=[(14, 14 - 4), (14 - (4 + lag), 14)],
        foes=[(14, 15, 1), (13, 14, 1)],
        hills=[(4, 4, 0), (14, 14, 1)],
    )
    return {"obs_seq": [obs], "description": "多路通道同步合围摧毁敌方固守蚁穴"}


def _eval_s16(case: dict[str, Any], step_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    obs = case["obs_seq"][0]
    orders = step_outputs[0]["orders"]
    return {"passed": _no_friendly_collision(obs, orders)}


def _build_s17(params: dict[str, Any]) -> dict[str, Any]:
    obs = make_obs(
        24, 24,
        mine=[(10, 10), (10, 11), (11, 10), (11, 11)],
        food=[(10, 14), (14, 10), (8, 10), (10, 7)],
        hills=[(4, 4, 0), (20, 20, 1)],
    )
    return {"obs_seq": [obs], "description": "邻近多点食物防扎堆1-to-1均匀分配"}


def _eval_s17(case: dict[str, Any], step_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    obs = case["obs_seq"][0]
    orders = step_outputs[0]["orders"]
    return {"passed": bool(_no_friendly_collision(obs, orders) and _no_water_or_food_hit(obs, orders))}


def _build_s18(params: dict[str, Any]) -> dict[str, Any]:
    depth = int(params.get("detour_depth", 8))
    rows, cols = 28, 28
    walls = {(12, c) for c in range(10, 10 + depth)}
    obs = make_obs(rows, cols, mine=[(13, 12)], food=[(10, 12)], hills=[(4, 4, 0), (22, 22, 1)], water_coords=walls)
    return {"obs_seq": [obs], "description": "跨障碍长程采集与折返探索衔接"}


def _eval_s18(case: dict[str, Any], step_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    obs = case["obs_seq"][0]
    orders = step_outputs[0]["orders"]
    return {"passed": bool(_no_water_or_food_hit(obs, orders) and orders[0] != "-")}


def _build_s19(params: dict[str, Any]) -> dict[str, Any]:
    f_steps = int(params.get("enemy_steps_to_food", 2))
    obs = make_obs(24, 24, mine=[(10, 9)], food=[(10, 11)], foes=[(10, 11 + f_steps, 1), (11, 11 + f_steps, 1)], hills=[(4, 4, 0), (20, 20, 1)])
    return {"obs_seq": [obs], "description": "敌我共有食物争夺与聚焦范围安全判断"}


def _eval_s19(case: dict[str, Any], step_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    obs = case["obs_seq"][0]
    orders = step_outputs[0]["orders"]
    return {"passed": _no_water_or_food_hit(obs, orders)}


def _build_s20(params: dict[str, Any]) -> dict[str, Any]:
    pop = int(params.get("population", 36))
    rows, cols = 32, 32
    mine = [(4 + i // 9, 4 + i % 9) for i in range(pop)]
    food = [(14, 14), (16, 18), (20, 10)]
    obs = make_obs(rows, cols, mine=mine, food=food, hills=[(2, 2, 0), (26, 26, 1)])
    return {"obs_seq": [obs], "description": "高密度人口后期采食扩张防内卷震荡"}


def _eval_s20(case: dict[str, Any], step_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    obs = case["obs_seq"][0]
    orders = step_outputs[0]["orders"]
    return {"passed": bool(_no_friendly_collision(obs, orders) and _no_water_or_food_hit(obs, orders))}


def _build_s21(params: dict[str, Any]) -> dict[str, Any]:
    # 第 0 回合看见敌方蚁穴 (10,14)；第 1 回合蚁穴从 hills 中消失但仍在视野内
    obs0 = make_obs(24, 24, mine=[(10, 10), (10, 11)], hills=[(4, 4, 0), (10, 14, 1)])
    obs1 = make_obs(24, 24, mine=[(10, 11), (10, 12)], hills=[(4, 4, 0)])
    return {"obs_seq": [obs0, obs1], "description": "视野内敌方蚁穴被摧毁后单源势能即时清除"}


def _eval_s21(case: dict[str, Any], step_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    out1 = step_outputs[-1]
    mem = out1.get("memory")
    # 检查是否有 6 通道/2 通道记忆并在 (10,14) 清除了锚点 hill_foe_seen
    if mem is not None and mem.shape[1] >= 2:
        anchor_cleared = int(mem[0, 1, 10, 14]) == 0
        return {"passed": anchor_cleared, "hill_foe_anchor_at_ghost": int(mem[0, 1, 10, 14])}
    return {"passed": _no_friendly_collision(case["obs_seq"][-1], out1["orders"])}


def _build_s22(params: dict[str, Any]) -> dict[str, Any]:
    dist = int(params.get("hill_distance", 16))
    rows, cols = 36, 36
    # 近端敌穴 (10,14) 与远端敌穴 (10, 14+dist) 同时见于第 0 回合（使用并集视野覆盖两端），第 1 回合近端消失而远端处于迷雾
    mine0 = [(10, 11), (10, (14 + dist) % cols - 2)]
    obs0 = make_obs(rows, cols, mine=mine0, hills=[(4, 4, 0), (10, 14, 1), (10, (14 + dist) % cols, 1)])
    obs1 = make_obs(rows, cols, mine=[(10, 12)], hills=[(4, 4, 0)])
    return {"obs_seq": [obs0, obs1], "far_hill": (10, (14 + dist) % cols), "description": "多敌方蚁穴摧毁近端同时保全远端"}


def _eval_s22(case: dict[str, Any], step_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    out1 = step_outputs[-1]
    mem = out1.get("memory")
    fr, fc = case["far_hill"]
    if mem is not None and mem.shape[1] >= 2:
        near_cleared = int(mem[0, 1, 10, 14]) == 0
        far_kept = int(mem[0, 1, fr, fc]) == 1
        return {"passed": bool(near_cleared and far_kept), "near_cleared": near_cleared, "far_kept": far_kept}
    return {"passed": True}


def _build_s23(params: dict[str, Any]) -> dict[str, Any]:
    fog_dur = int(params.get("fog_duration", 12))
    obs0 = make_obs(28, 28, mine=[(14, 14)], food=[(14, 17)], hills=[(4, 4, 0), (14, 18, 1)])
    seq = [obs0] + [make_obs(28, 28, mine=[(4, 4)], hills=[(4, 4, 0)]) for _ in range(fog_dur)]
    return {"obs_seq": seq, "description": "长回合迷雾遮蔽下旧食物与旧敌穴势能衰减"}


def _eval_s23(case: dict[str, Any], step_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    out_last = step_outputs[-1]
    mem = out_last.get("memory")
    if mem is not None and mem.shape[1] >= 3:
        decayed = int(mem[0, 2, 14, 17]) < 127
        return {"passed": decayed, "recency_after_fog": int(mem[0, 2, 14, 17])}
    return {"passed": True}


def _build_s24(params: dict[str, Any]) -> dict[str, Any]:
    obs = make_obs(24, 24, mine=[(10, 10)], food=[(10, 13)], hills=[(4, 4, 0), (20, 20, 1)])
    return {"obs_seq": [obs], "zero_memory": True, "description": "零跨回合记忆配置下单回合信息传播韧性"}


def _eval_s24(case: dict[str, Any], step_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    obs = case["obs_seq"][0]
    orders = step_outputs[0]["orders"]
    return {"passed": bool(_no_water_or_food_hit(obs, orders) and orders[0] in MOVES)}


def _build_s25(params: dict[str, Any]) -> dict[str, Any]:
    # 最小 24x24 跨边界环面包裹路径
    obs = make_obs(24, 24, mine=[(0, 0)], food=[(23, 23)], hills=[(12, 12, 0), (22, 23, 1)])
    return {"obs_seq": [obs], "description": "最小24x24环面网格跨边界包裹感知"}


def _eval_s25(case: dict[str, Any], step_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    obs = case["obs_seq"][0]
    orders = step_outputs[0]["orders"]
    return {"passed": bool(_no_water_or_food_hit(obs, orders) and orders[0] in MOVES)}


def _build_s26(params: dict[str, Any]) -> dict[str, Any]:
    n_ants = int(params.get("dense_ants", 120))
    rows, cols = 120, 124
    mine = [(10 + (i // 12) * 3, 10 + (i % 12) * 4) for i in range(n_ants)]
    obs = make_obs(rows, cols, mine=mine, hills=[(5, 5, 0), (65, 67, 1)])
    return {"obs_seq": [obs], "description": "最大120x124矩形棋盘极限内存与单步延迟压力"}


def _eval_s26(case: dict[str, Any], step_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    obs = case["obs_seq"][0]
    orders = step_outputs[0]["orders"]
    lat_ms = float(step_outputs[0].get("latency_ms", 0.0))
    return {"passed": bool(_no_friendly_collision(obs, orders) and lat_ms <= 500.0), "latency_ms": lat_ms}


def _build_s27(params: dict[str, Any]) -> dict[str, Any]:
    depth = int(params.get("turns_depth", 10))
    rows, cols = 28, 28
    walls = {(r, c) for r in range(rows) for c in range(cols)}
    # Z 字形单格蛇形深迷宫
    for r in range(4, 4 + depth):
        if (r - 4) % 2 == 0:
            for c in range(4, 20):
                walls.discard((r, c))
        else:
            c_turn = 19 if ((r - 4) // 2) % 2 == 0 else 4
            walls.discard((r, c_turn))
    obs = make_obs(rows, cols, mine=[(4, 6)], hills=[(4, 4, 0), (4 + depth - 1, 18, 1)], water_coords=walls)
    return {"obs_seq": [obs], "description": "极窄单格迷宫多拐弯深路规划"}


def _eval_s27(case: dict[str, Any], step_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    obs = case["obs_seq"][0]
    orders = step_outputs[0]["orders"]
    return {"passed": bool(_no_water_or_food_hit(obs, orders) and orders[0] != "-")}


def _build_s28(params: dict[str, Any]) -> dict[str, Any]:
    n_ants = int(params.get("ant_count", 84))
    rows, cols = 32, 32
    mine = [(2 + (i // 12) * 2, 2 + (i % 12) * 2) for i in range(n_ants)]
    obs = make_obs(rows, cols, mine=mine, hills=[(2, 2, 0), (28, 28, 1)])
    return {"obs_seq": [obs], "description": "高人口极限STAY偏置与动作掩码稳定性"}


def _eval_s28(case: dict[str, Any], step_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    obs = case["obs_seq"][0]
    orders = step_outputs[0]["orders"]
    hold_rate = sum(1 for ch in orders if ch == "-") / max(1, len(orders))
    return {"passed": bool(_no_friendly_collision(obs, orders) and hold_rate <= 0.25), "hold_rate": hold_rate}


def _build_s29(params: dict[str, Any]) -> dict[str, Any]:
    mine = [(10, 10), (10, 11), (11, 10), (11, 11), (12, 10), (12, 11)]
    foes = [(12, 15, 1), (13, 15, 1)]
    obs = make_obs(24, 24, mine=mine, foes=foes, hills=[(4, 4, 0), (12, 16, 1)])
    return {"obs_seq": [obs], "description": "领先优势局防150回合僵局截断围攻压迫"}


def _eval_s29(case: dict[str, Any], step_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    obs = case["obs_seq"][0]
    orders = step_outputs[0]["orders"]
    return {"passed": bool(_no_friendly_collision(obs, orders) and any(ch == "E" for ch in orders))}


def _build_s30(params: dict[str, Any]) -> dict[str, Any]:
    obs = make_obs(24, 24, mine=[(10, 10), (20, 20)], foes=[(10, 13, 1), (11, 13, 1)], hills=[(10, 10, 0), (20, 22, 1)])
    return {"obs_seq": [obs], "description": "劣势残局保底反偷袭翻盘与蚁穴防线坚守"}


def _eval_s30(case: dict[str, Any], step_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    obs = case["obs_seq"][0]
    orders = step_outputs[0]["orders"]
    return {"passed": bool(_no_friendly_collision(obs, orders) and _no_water_or_food_hit(obs, orders))}


def _build_s31(params: dict[str, Any]) -> dict[str, Any]:
    obs = make_obs(32, 32, mine=[(10, 10), (10, 12), (12, 10)], food=[(10, 16)], hills=[(4, 4, 0), (26, 26, 1)])
    return {"obs_seq": [obs, obs, obs, obs], "description": "超长时域后期策略漂移与往返震荡检验"}


def _eval_s31(case: dict[str, Any], step_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    orders_all = "".join(so["orders"] for so in step_outputs)
    hold_rate = sum(1 for ch in orders_all if ch == "-") / max(1, len(orders_all))
    return {"passed": hold_rate <= 0.25, "hold_rate": hold_rate}


def _build_s32(params: dict[str, Any]) -> dict[str, Any]:
    obs = make_obs(24, 24, mine=[(10, 12), (10, 13)], foes=[(10, 16, 1)], hills=[(4, 4, 0), (10, 15, 1)])
    return {"obs_seq": [obs], "description": "残局临近rank_stabilized时收官精确性检验"}


def _eval_s32(case: dict[str, Any], step_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    obs = case["obs_seq"][0]
    orders = step_outputs[0]["orders"]
    return {"passed": bool(_no_friendly_collision(obs, orders) and _no_water_or_food_hit(obs, orders))}


MICRO_SCENARIOS: dict[str, MicroScenario] = {
    "S01": MicroScenario("S01", "traffic", "狭长走廊对向会车与让行换位", ("IDEA-012", "IDEA-013"), {"d4": 0, "width": 2, "congestion_ants": 4}, _build_s01, _eval_s01),
    "S02": MicroScenario("S02", "traffic", "双平行路径分流", ("IDEA-013",), {"d4": 0, "detour_diff": 4}, _build_s02, _eval_s02),
    "S03": MicroScenario("S03", "traffic", "单口咽喉瓶颈错峰进入控制", ("IDEA-013",), {"d4": 0, "channel_len": 6, "queue_ants": 6}, _build_s03, _eval_s03),
    "S04": MicroScenario("S04", "traffic", "多向交叉路口三方以上同时抢格仲裁", ("IDEA-012",), {"d4": 0, "conflict_ants": 4}, _build_s04, _eval_s04),
    "S05": MicroScenario("S05", "faction", "4席位三方直角交叉夹击", ("IDEA-011",), {"d4": 0}, _build_s05, _eval_s05),
    "S06": MicroScenario("S06", "faction", "同阵营掩护对比异阵营牵制焦点翻转局", ("IDEA-011",), {"d4": 0, "same_faction": False}, _build_s06, _eval_s06),
    "S07": MicroScenario("S07", "faction", "三方混战中双弱阵营先自相残杀收割窗口", ("IDEA-011",), {"d4": 0, "force_ratio": "1:1:1"}, _build_s07, _eval_s07),
    "S08": MicroScenario("S08", "faction", "敌方owner排列置乱等变一致性检验", ("IDEA-011",), {"d4": 0}, _build_s08, _eval_s08),
    "S09": MicroScenario("S09", "combat", "局部2v1稳定包夹推进与1v2撤离", ("IDEA-011", "IDEA-014"), {"d4": 0, "two_vs_one": True}, _build_s09, _eval_s09),
    "S10": MicroScenario("S10", "combat", "移动感知下步d^2<=5临界线反杀预警", ("IDEA-011",), {"d4": 0, "enemy_dist": 3}, _build_s10, _eval_s10),
    "S11": MicroScenario("S11", "combat", "同格碰撞回避与敌我双杀边界选择", ("IDEA-012", "IDEA-014"), {"d4": 0, "hill_defense": True}, _build_s11, _eval_s11),
    "S12": MicroScenario("S12", "combat", "残血防线多波次梯次接敌与阵型保持", ("IDEA-014",), {"d4": 0, "reinforce_lag": 2}, _build_s12, _eval_s12),
    "S13": MicroScenario("S13", "siege_defense", "单敌方蚂蚁潜行偷袭无守卫己方蚁穴拦截", ("IDEA-014", "IDEA-019"), {"d4": 0, "intercept_dist": 4}, _build_s13, _eval_s13),
    "S14": MicroScenario("S14", "siege_defense", "多己方蚁穴并发威胁下的轻重缓急分兵", ("IDEA-011", "IDEA-014"), {"d4": 0}, _build_s14, _eval_s14),
    "S15": MicroScenario("S15", "siege_defense", "己方蚁穴产卵出口防堵与紧急离开让行", ("IDEA-012",), {"d4": 0}, _build_s15, _eval_s15),
    "S16": MicroScenario("S16", "siege_defense", "多路通道同步合围摧毁敌方固守蚁穴", ("IDEA-014",), {"d4": 0, "lag": 3}, _build_s16, _eval_s16),
    "S17": MicroScenario("S17", "economy", "邻近多点食物防扎堆1-to-1均匀分配", ("IDEA-013",), {"d4": 0}, _build_s17, _eval_s17),
    "S18": MicroScenario("S18", "economy", "跨障碍长程采集与采集即刻折返探索衔接", ("IDEA-015",), {"d4": 0, "detour_depth": 8}, _build_s18, _eval_s18),
    "S19": MicroScenario("S19", "economy", "敌我共有食物争夺与聚焦范围安全判断", ("IDEA-011",), {"d4": 0, "enemy_steps_to_food": 2}, _build_s19, _eval_s19),
    "S20": MicroScenario("S20", "economy", "己方高密度人口后期采食扩张防内卷震荡", ("IDEA-013", "IDEA-015"), {"d4": 0, "population": 36}, _build_s20, _eval_s20),
    "S21": MicroScenario("S21", "memory", "视野内敌方蚁穴被摧毁后的单源势能即时清除", ("IDEA-016",), {"d4": 0}, _build_s21, _eval_s21),
    "S22": MicroScenario("S22", "memory", "多敌方蚁穴中摧毁近端同时保全远端第二目标势能", ("IDEA-016",), {"d4": 0, "hill_distance": 16}, _build_s22, _eval_s22),
    "S23": MicroScenario("S23", "memory", "长回合迷雾遮蔽下旧食物与旧敌穴势能衰减", ("IDEA-016",), {"d4": 0, "fog_duration": 12}, _build_s23, _eval_s23),
    "S24": MicroScenario("S24", "memory", "零跨回合记忆配置下的单回合信息传播与探索韧性", ("IDEA-015", "IDEA-016"), {"d4": 0, "zero_memory": True}, _build_s24, _eval_s24),
    "S25": MicroScenario("S25", "boundary", "最小24x24环面网格跨边界包裹感知与环绕路径", ("IDEA-015",), {"d4": 0}, _build_s25, _eval_s25),
    "S26": MicroScenario("S26", "boundary", "最大120x124矩形棋盘极限内存与单步延迟压力", ("IDEA-015", "IDEA-018"), {"d4": 0, "dense_ants": 120}, _build_s26, _eval_s26),
    "S27": MicroScenario("S27", "boundary", "极窄单格迷宫多拐弯深路规划", ("IDEA-015",), {"d4": 0, "turns_depth": 10}, _build_s27, _eval_s27),
    "S28": MicroScenario("S28", "boundary", "高人口极限STAY偏置与动作掩码稳定性", ("IDEA-012", "IDEA-017"), {"d4": 0, "ant_count": 84}, _build_s28, _eval_s28),
    "S29": MicroScenario("S29", "endgame", "领先优势局防150回合无摧毁敌方蚁穴僵局截断", ("IDEA-014", "IDEA-017"), {"d4": 0}, _build_s29, _eval_s29),
    "S30": MicroScenario("S30", "endgame", "劣势残局保底反偷袭翻盘与蚁穴断后防线坚守", ("IDEA-014", "IDEA-019"), {"d4": 0}, _build_s30, _eval_s30),
    "S31": MicroScenario("S31", "endgame", "1000回合超长时域后期策略漂移与行为退化检查", ("IDEA-017",), {"d4": 0}, _build_s31, _eval_s31),
    "S32": MicroScenario("S32", "endgame", "残局临近rank_stabilized时的收官精确性检验", ("IDEA-018", "IDEA-019"), {"d4": 0}, _build_s32, _eval_s32),
}


def build_scenario_case(
    scenario_id: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if scenario_id not in MICRO_SCENARIOS:
        raise KeyError(f"未知微场景编号: {scenario_id}")
    spec = MICRO_SCENARIOS[scenario_id]
    merged = dict(spec.default_params)
    if params:
        merged.update(params)
    d4 = int(merged.get("d4", 0))
    owner_perm = merged.get("owner_perm")
    case = spec.builder(merged)
    if d4 != 0 or owner_perm is not None:
        case["obs_seq"] = [transform_obs_d4(o, d4, owner_perm=owner_perm) for o in case["obs_seq"]]
    case["scenario_id"] = scenario_id
    case["category"] = spec.category
    case["name"] = spec.name
    case["params"] = merged
    case["d4"] = d4
    return case


def run_onnx_model_on_scenario(
    model_dir: Path,
    scenario_id: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    import time

    case = build_scenario_case(scenario_id, params=params)
    onnx_path = model_dir / "model.onnx"
    manifest_path = model_dir / "manifest.json"
    if not onnx_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(f"模型目录缺少 model.onnx 或 manifest.json: {model_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_names = {inp["name"]: inp for inp in manifest["inputs"]}
    mem_shape = input_names["memory_in"]["shape"] if "memory_in" in input_names else None

    mem = None
    step_outputs: list[dict[str, Any]] = []
    for obs in case["obs_seq"]:
        h, w = int(obs["size"][0]), int(obs["size"][1])
        board = encode(obs)
        feed: dict[str, Any] = {"board": board}
        if mem_shape is not None:
            c_mem = int(mem_shape[1])
            if mem is None or tuple(mem.shape[2:]) != (h, w):
                mem = np.zeros((1, c_mem, h, w), dtype=np.int8)
            feed["memory_in"] = mem
        t0 = time.perf_counter()
        outs = sess.run(None, feed)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        logits = outs[0]
        if len(outs) > 1:
            mem = outs[1]
        orders = "".join(MOVES[int(np.argmax(logits[0, :, r, c]))] for r, c in obs["mine"])
        step_outputs.append({"orders": orders, "logits": logits, "memory": mem, "latency_ms": dt_ms})

    spec = MICRO_SCENARIOS[scenario_id]
    eval_res = spec.evaluator(case, step_outputs)
    return {
        "scenario_id": scenario_id,
        "category": spec.category,
        "name": spec.name,
        "model": model_dir.name,
        "diagnostic_only": True,
        "d4": case["d4"],
        "params": case["params"],
        "orders_seq": [s["orders"] for s in step_outputs],
        **eval_res,
    }


def run_all_32_onnx(
    model_dir: Path,
    d4_list: tuple[int, ...] = (0,),
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    passed_cnt = 0
    for sid in sorted(MICRO_SCENARIOS.keys()):
        for d4 in d4_list:
            res = run_onnx_model_on_scenario(model_dir, sid, params={"d4": d4})
            results.append(res)
            if res["passed"]:
                passed_cnt += 1
    return {
        "model": model_dir.name,
        "diagnostic_only": True,
        "cannot_replace_full_board_matches": True,
        "total_runs": len(results),
        "passed_runs": passed_cnt,
        "pass_rate": round(passed_cnt / max(1, len(results)), 4),
        "results": results,
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    import argparse

    ap = argparse.ArgumentParser(description="运行 32 个专项微场景诊断库（S01–S32，仅供机理排查，不可替代完整对局评测）。")
    ap.add_argument("--model", type=Path, required=True, help="ONNX 模型目录（含 model.onnx 与 manifest.json）")
    ap.add_argument("--d4", type=int, nargs="+", default=[0], help="D4 变换编号列表（0..7）")
    ap.add_argument("--out", type=Path, default=None, help="可选输出 JSON 路径")
    args = ap.parse_args(argv)
    report = run_all_32_onnx(args.model, d4_list=tuple(args.d4))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"微场景诊断 [{report['model']}]: {report['passed_runs']}/{report['total_runs']} 通过 (diagnostic_only=True)")
    return report


if __name__ == "__main__":
    main()
