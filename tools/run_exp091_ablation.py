# EXP-091 棋盘协同机制对照评测脚手架：
# 支持 M3 阶段 EXP-091 §4.2.1 原始三角色对照（360 局）与 M4 阶段 §4.2.2 深化单项/组合对照（450 局/变体），
# 严格遵循局部信息边界（真值水域仅仅用于外层评测指标分母与窄口掩码，绝不传入策略驱动）。

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
BASELINES_SRC = ROOT / "baselines" / "src"
if str(BASELINES_SRC) not in sys.path:
    sys.path.insert(0, str(BASELINES_SRC))

from tb_baselines.coordination import DELTAS, HOLD, compute_corridor_width_grid
from tb_baselines.dagger import ONNXOpponentDriver, TeacherOpponentDriver
from tb_baselines.env import Env, orders_from_indices
from tb_baselines.mcmf_teacher import MCMFTeacher
from tb_baselines.planes import Board, remember
from tb_baselines.potential_memory import extract_vis_mask, torus_geodesic_distances, update_explored
from tb_baselines.role_teacher import ThreeRoleTeacher
from tb_baselines.teacher import TacticalLocalTeacher, known

EXPECTED_DIGEST = "sha256:819166e7918117a1cbbd67dc042e7368a076a2dd45cea5122683983912d591e1"
REGISTRY = str((ROOT / "baselines" / "games.toml").resolve())
BENCH_MAPS_DIR = ROOT / "benchmarks" / "maps_2p"

MAP_NAMES: list[str] = [
    "tiny-open-2p-1h.json",
    "tiny-corridor-2p-1h.json",
    "tiny-colonnade-2p-1h.json",
    "small-arena-2p-1h.json",
    "small-rooms-2p-1h.json",
    "small-islands-2p-1h.json",
    "medium-crossroads-2p-1h.json",
    "medium-labyrinth-2p-1h.json",
    "medium-valley-2p-1h.json",
]
DEFAULT_SEEDS: list[int] = [90000, 90001, 90002, 90003, 90004]
DEFAULT_MAX_TURNS = 300
Z_95 = 1.959963984540054

BENCHMARK_OPPONENTS: tuple[str, ...] = ("MCMFTeacher", "TacticalLocalTeacher", "exp085_fix", "exp033")
CONTROL_OPPONENT = "baseline_421"
ALL_OPPONENTS: tuple[str, ...] = (CONTROL_OPPONENT,) + BENCHMARK_OPPONENTS

VARIANT_SPECS: dict[str, dict[str, Any]] = {
    "baseline_421": {
        "hill_lead": 6,
        "n_assault": 16,
        "vanguard_cap": 8,
        "hill_alert_radius": 8,
        "enable_stable_matching": False,
        "enable_sector_partition": False,
        "enable_magnetic_repulsion": False,
        "matched_mcmf_control": False,
        "repulsion_radius": 3,
        "repulsion_cap": 2.0,
        "repulsion_weight": 0.5,
    },
    "EXP-091A": {
        "hill_lead": 6,
        "n_assault": 16,
        "vanguard_cap": 8,
        "hill_alert_radius": 8,
        "enable_stable_matching": True,
        "enable_sector_partition": False,
        "enable_magnetic_repulsion": False,
        "matched_mcmf_control": False,
        "repulsion_radius": 3,
        "repulsion_cap": 2.0,
        "repulsion_weight": 0.5,
    },
    "EXP-091A_mcmf_matched": {
        "hill_lead": 6,
        "n_assault": 16,
        "vanguard_cap": 8,
        "hill_alert_radius": 8,
        "enable_stable_matching": False,
        "enable_sector_partition": False,
        "enable_magnetic_repulsion": False,
        "matched_mcmf_control": True,
        "repulsion_radius": 3,
        "repulsion_cap": 2.0,
        "repulsion_weight": 0.5,
    },
    "EXP-091B": {
        "hill_lead": 6,
        "n_assault": 16,
        "vanguard_cap": 8,
        "hill_alert_radius": 8,
        "enable_stable_matching": False,
        "enable_sector_partition": True,
        "enable_magnetic_repulsion": False,
        "matched_mcmf_control": False,
        "repulsion_radius": 3,
        "repulsion_cap": 2.0,
        "repulsion_weight": 0.5,
    },
    "EXP-091C": {
        "hill_lead": 6,
        "n_assault": 16,
        "vanguard_cap": 8,
        "hill_alert_radius": 8,
        "enable_stable_matching": False,
        "enable_sector_partition": False,
        "enable_magnetic_repulsion": True,
        "matched_mcmf_control": False,
        "repulsion_radius": 3,
        "repulsion_cap": 2.0,
        "repulsion_weight": 0.5,
    },
    "EXP-091D": {
        "hill_lead": 6,
        "n_assault": 16,
        "vanguard_cap": 8,
        "hill_alert_radius": 8,
        "enable_stable_matching": True,
        "enable_sector_partition": True,
        "enable_magnetic_repulsion": True,
        "matched_mcmf_control": False,
        "repulsion_radius": 3,
        "repulsion_cap": 2.0,
        "repulsion_weight": 0.5,
    },
}

_WORKER_CACHE: dict[str, Any] = {}
_MAP_TOPOLOGY_CACHE: dict[str, dict[str, Any]] = {}


def _git_head(repo_dir: Path) -> str:
    res = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_dir, capture_output=True, text=True)
    if res.returncode != 0:
        return "unknown"
    return res.stdout.strip()


def _wilson_ci(successes: int, total: int, z: float = Z_95) -> list[float]:
    if total <= 0:
        return [0.0, 0.0]
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    var_term = p * (1.0 - p) / total + z2 / (4.0 * total * total)
    spread = (z * math.sqrt(max(0.0, var_term))) / denom
    return [round(max(0.0, center - spread), 6), round(min(1.0, center + spread), 6)]


def _sem_ci(points_list: list[float], z: float = Z_95) -> list[float]:
    n = len(points_list)
    if n <= 0:
        return [0.0, 0.0]
    if n == 1:
        val = float(points_list[0])
        return [round(val, 6), round(val, 6)]
    arr = np.asarray(points_list, dtype=np.float64)
    mean_v = float(np.mean(arr))
    sem = float(np.std(arr, ddof=1)) / math.sqrt(n)
    return [round(max(0.0, mean_v - z * sem), 6), round(min(1.0, mean_v + z * sem), 6)]


def compute_score_rate_ci(
    points_list: list[float],
    draws: int,
    wins: int,
    n: int,
) -> tuple[list[float], str, list[float]]:
    sem_ci = _sem_ci(points_list)
    if draws == 0:
        return _wilson_ci(wins, n), "Wilson CI (95%)", sem_ci
    return sem_ci, "95% SEM CI (Wilson CI when draws == 0)", sem_ci


def solve_hill_raze_deltas(dv: int, do: int) -> tuple[int, int]:
    num_v = 2 * int(dv) + int(do)
    num_o = 2 * int(do) + int(dv)
    if num_v % 3 != 0 or num_o % 3 != 0 or num_v < 0 or num_o < 0:
        raise AssertionError(f"非法的蚁丘摧毁得分变化: dv={dv}, do={do}")
    return num_v // 3, num_o // 3


def _torus_chebyshev(a: tuple[int, int], b: tuple[int, int], rows: int, cols: int) -> int:
    dr = abs(a[0] - b[0])
    dr = min(dr, rows - dr)
    dc = abs(a[1] - b[1])
    dc = min(dc, cols - dc)
    return max(dr, dc)


def _torus_dist2(r1: int, c1: int, r2: int, c2: int, rows: int, cols: int) -> int:
    dr = abs(r1 - r2)
    dr = min(dr, rows - dr)
    dc = abs(c1 - c2)
    dc = min(dc, cols - dc)
    return dr * dr + dc * dc


def _load_map_topology(map_path: Path) -> dict[str, Any]:
    key = str(map_path)
    if key in _MAP_TOPOLOGY_CACHE:
        return _MAP_TOPOLOGY_CACHE[key]

    map_data = json.loads(map_path.read_text(encoding="utf-8"))
    rows = int(map_data["rows"])
    cols = int(map_data["cols"])
    water_mask = Board(rows, cols).rle(map_data["water"]).astype(bool)
    passable_true = ~water_mask
    total_passable_cells = int(np.count_nonzero(passable_true))
    corridor_width_grid = compute_corridor_width_grid(water_mask, use_cache=False)
    bottleneck_mask = passable_true & (corridor_width_grid <= 2)

    hills_all = [(int(h[0]), int(h[1])) for h in map_data["hills"]]
    players = int(map_data["players"])
    hills_by_seat: dict[int, list[tuple[int, int]]] = {s: [] for s in range(players)}
    for idx_h, hc in enumerate(hills_all):
        hills_by_seat[idx_h % players].append(hc)

    zone_by_seat: dict[int, np.ndarray] = {}
    for seat_idx, seat_hills in hills_by_seat.items():
        d_seat = torus_geodesic_distances(seat_hills, passable_true)
        zone_by_seat[seat_idx] = (d_seat >= 0) & (d_seat <= 8)

    topo = {
        "rows": rows,
        "cols": cols,
        "water_mask": water_mask,
        "total_passable_cells": total_passable_cells,
        "bottleneck_mask": bottleneck_mask,
        "hills_by_seat": hills_by_seat,
        "zone_by_seat": zone_by_seat,
    }
    _MAP_TOPOLOGY_CACHE[key] = topo
    return topo


def replay_move_and_battle(
    v_seat: int,
    o_seat: int,
    v_obs: dict[str, Any],
    o_obs: dict[str, Any],
    v_orders: list[int],
    o_orders: list[int],
    map_water: np.ndarray,
    enemy_hill_zone_mask: np.ndarray,
) -> tuple[int, int, int, list[tuple[int, int]]]:
    rows, cols = map_water.shape

    def _compute_seat_dests(obs_s: dict[str, Any], act_list: list[int]) -> tuple[list[tuple[int, int]], list[int]]:
        food_set = {(int(f[0]), int(f[1])) for f in obs_s.get("food", [])}
        mine_s = obs_s.get("mine", [])
        ids_s = [int(aid) for aid in obs_s.get("ids", [])]
        dests_s: list[tuple[int, int]] = []
        for idx_a, pos in enumerate(mine_s):
            ar, ac = int(pos[0]), int(pos[1])
            act = int(act_list[idx_a]) if idx_a < len(act_list) else HOLD
            if act == HOLD or act < 0 or act > 3:
                dests_s.append((ar, ac))
            else:
                dr, dc = DELTAS[act]
                nr, nc = (ar + dr) % rows, (ac + dc) % cols
                if map_water[nr, nc] or (nr, nc) in food_set:
                    dests_s.append((ar, ac))
                else:
                    dests_s.append((nr, nc))
        return dests_s, ids_s

    v_dests, v_ids = _compute_seat_dests(v_obs, v_orders)
    o_dests, o_ids = _compute_seat_dests(o_obs, o_orders)

    v_dest_counts = Counter(v_dests)
    friendly_collision_deaths = sum(1 for d in v_dests if v_dest_counts[d] > 1)

    global_occ = Counter(v_dests)
    global_occ.update(o_dests)

    # 与 engine/src/turn.rs:125-179 严格一致：先移除所有碰撞死亡，再在存活蚂蚁间执行聚火交战结算
    survivors: list[tuple[int, tuple[int, int], int]] = []
    for d, aid in zip(v_dests, v_ids):
        if global_occ[d] == 1:
            survivors.append((v_seat, d, aid))
    for d, aid in zip(o_dests, o_ids):
        if global_occ[d] == 1:
            survivors.append((o_seat, d, aid))

    n_surv = len(survivors)
    if n_surv < 2:
        return friendly_collision_deaths, 0, 0, v_dests

    facing: list[list[int]] = [[] for _ in range(n_surv)]
    for i in range(n_surv):
        owner_i, (ri, ci), _ = survivors[i]
        for j in range(i + 1, n_surv):
            owner_j, (rj, cj), _ = survivors[j]
            if owner_i != owner_j and _torus_dist2(ri, ci, rj, cj, rows, cols) <= 5:
                facing[i].append(j)
                facing[j].append(i)

    focus = [len(f) for f in facing]
    zone_deaths = 0
    zone_kills = 0
    for i in range(n_surv):
        owner_i, (ri, ci), _ = survivors[i]
        if not enemy_hill_zone_mask[ri, ci]:
            continue
        killers = [j for j in facing[i] if focus[j] <= focus[i]]
        if not killers:
            continue
        if owner_i == v_seat:
            zone_deaths += 1
        elif owner_i == o_seat and any(survivors[j][0] == v_seat for j in killers):
            zone_kills += 1

    return friendly_collision_deaths, zone_deaths, zone_kills, v_dests


def _init_worker() -> None:
    os.environ["TINYBRAINS_REGISTRY"] = REGISTRY
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def _get_cached_driver(key: str, builder) -> Any:
    if key not in _WORKER_CACHE:
        _WORKER_CACHE[key] = builder()
    return _WORKER_CACHE[key]


def _build_role_teacher(vid: str, spec_override: dict[str, Any] | None = None) -> ThreeRoleTeacher:
    spec = dict(spec_override if spec_override is not None else VARIANT_SPECS[vid])
    spec.pop("combined_mechanisms", None)
    return ThreeRoleTeacher(**spec)


def resolve_combined_spec(mechanisms: list[str] | tuple[str, ...]) -> dict[str, Any]:
    ordered: list[str] = []
    for m in mechanisms:
        tag = str(m).strip().upper()
        if tag not in ("A", "B", "C"):
            raise ValueError(f"非法组合机制标识: {m!r}，仅仅允许 A/B/C")
        if tag not in ordered:
            ordered.append(tag)
    if len(ordered) < 2:
        raise ValueError(f"EXP-091D 至少需要 2 项通过单项门禁的机制，实际仅仅提供: {ordered}")
    spec = dict(VARIANT_SPECS["EXP-091D"])
    spec["enable_stable_matching"] = "A" in ordered
    spec["enable_sector_partition"] = "B" in ordered
    spec["enable_magnetic_repulsion"] = "C" in ordered
    spec["matched_mcmf_control"] = False
    spec["combined_mechanisms"] = ordered
    return spec


def validate_baseline_parity(
    baseline_doc: dict[str, Any],
    expected_digest: str,
    maps: list[str],
    seeds: list[int],
    max_turns: int,
) -> dict[str, Any]:
    meta = baseline_doc.get("metadata")
    if not isinstance(meta, dict):
        raise ValueError("基线结果文件缺少 metadata 字段")
    if meta.get("engine_digest") != expected_digest:
        raise ValueError(
            f"基线 engine_digest 不匹配: 期望 {expected_digest}, 实际 {meta.get('engine_digest')}"
        )
    if list(meta.get("maps", [])) != list(maps):
        raise ValueError("基线 maps 与当前评测矩阵不一致")
    if [int(s) for s in meta.get("seeds", [])] != [int(s) for s in seeds]:
        raise ValueError(
            f"基线 seeds 不匹配: 期望 {[int(s) for s in seeds]}, 实际 {meta.get('seeds')}"
        )
    if int(meta.get("max_turns", -1)) != int(max_turns):
        raise ValueError(
            f"基线 max_turns 不匹配: 期望 {int(max_turns)}, 实际 {meta.get('max_turns')}"
        )
    variants_block = baseline_doc.get("variants")
    if not isinstance(variants_block, dict) or "baseline_421" not in variants_block:
        raise ValueError("基线结果文件缺少 variants['baseline_421']")
    ctrl_bench = variants_block["baseline_421"].get("overall_benchmark")
    if not isinstance(ctrl_bench, dict):
        raise ValueError("基线结果文件缺少 overall_benchmark")
    return ctrl_bench


def _build_opponent(opp_name: str, models_dir: Path) -> tuple[str, Any]:
    if opp_name == "MCMFTeacher":
        return "teacher", TeacherOpponentDriver(
            MCMFTeacher(hill_lead=6, max_depth=16, dynamic_congestion=True),
            name="MCMFTeacher",
            memory_mode="where",
        )
    if opp_name == "TacticalLocalTeacher":
        return "teacher", TeacherOpponentDriver(
            TacticalLocalTeacher(hill_lead=8, max_depth=None, defense_radius=10),
            name="TacticalLocalTeacher",
            memory_mode="where",
        )
    if opp_name == "baseline_421":
        return "role_teacher", _build_role_teacher("baseline_421")
    if opp_name == "exp085_fix":
        return "onnx", _get_cached_driver(
            f"opp:exp085_fix:{models_dir}",
            lambda: ONNXOpponentDriver(models_dir / "exp085_fix", name="exp085_fix", memory_mode="where"),
        )
    if opp_name == "exp033":
        return "onnx", _get_cached_driver(
            f"opp:exp033:{models_dir}",
            lambda: ONNXOpponentDriver(models_dir / "exp033", name="exp033", memory_mode="where"),
        )
    raise ValueError(f"未知对手: {opp_name!r}")


def _run_match(
    task: tuple[str, str, str, int, int, int, str, str | None]
    | tuple[str, str, str, int, int, int, str, str | None, dict[str, Any] | None],
) -> dict[str, Any]:
    if len(task) == 9:
        vid, opp_name, map_name, seed, flip, max_turns, models_dir_str, replays_dir_str, spec_override = task
    else:
        vid, opp_name, map_name, seed, flip, max_turns, models_dir_str, replays_dir_str = task
        spec_override = None
    os.environ["TINYBRAINS_REGISTRY"] = REGISTRY

    models_dir = Path(models_dir_str)
    map_path = BENCH_MAPS_DIR / map_name
    topo = _load_map_topology(map_path)
    map_water = topo["water_mask"]
    bottleneck_mask = topo["bottleneck_mask"]
    total_passable_cells = topo["total_passable_cells"]

    v_teacher = _build_role_teacher(vid, spec_override=spec_override)
    opp_kind, opponent = _build_opponent(opp_name, models_dir)

    v_seat = 0 if flip == 0 else 1
    o_seat = 1 - v_seat
    enemy_hill_zone_mask = topo["zone_by_seat"][o_seat]

    mem_by_seat: dict[int, dict[str, Any] | None] = {0: None, 1: None}
    explored_v: np.ndarray | None = None
    explored_o: np.ndarray | None = None

    prev_v_score: int | None = None
    prev_o_score: int | None = None
    hills_razed = 0
    hills_lost = 0
    first_discovery_turn: int | None = None
    first_raze_turn: int | None = None

    seen_ant_ids: set[int] = set()
    initial_ants: int | None = None
    own_ants_sum = 0
    own_turns = 0

    unmatched_gatherer_turns = 0
    gatherer_turns = 0
    single_turn_duplicate_dispatch_turns = 0
    prev_assigned_food: dict[int, tuple[int, int]] = {}
    cross_turn_switched = 0
    cross_turn_eligible = 0

    duplicate_explore_ants = 0
    explore_ants_total = 0

    striker_rally_entered = 0
    striker_rally_eligible = 0
    striker_massing_supported = 0
    striker_massing_eligible = 0

    friendly_collisions_total = 0
    pre_arbitration_colliding_proposals = 0
    pre_arbitration_excess_contentions = 0
    bottleneck_blocked_turns = 0
    bottleneck_blocked_ant_turns = 0

    zone_deaths_total = 0
    zone_kills_total = 0

    replay_deltas: list[list[str]] = []
    ended_info = None

    with Env(
        waves=1,
        matches_per_wave=1,
        max_turns=max_turns,
        seed=seed,
        maps=str(map_path),
    ) as env:
        if env.engine_digest != EXPECTED_DIGEST:
            raise RuntimeError(
                f"引擎摘要不匹配: 期望 {EXPECTED_DIGEST}, 实际 {env.engine_digest}"
            )

        step = env.reset()
        while step.seats:
            cur_turn = int(step.seats[0].turn)
            if 0 in step.scores:
                cur_v_score = int(step.scores[0][v_seat])
                cur_o_score = int(step.scores[0][o_seat])
                if prev_v_score is not None and prev_o_score is not None:
                    dv = cur_v_score - prev_v_score
                    do = cur_o_score - prev_o_score
                    if dv != 0 or do != 0:
                        razed_now, lost_now = solve_hill_raze_deltas(dv, do)
                        if razed_now > 0:
                            hills_razed += razed_now
                            if first_raze_turn is None:
                                first_raze_turn = cur_turn
                        if lost_now > 0:
                            hills_lost += lost_now
                prev_v_score = cur_v_score
                prev_o_score = cur_o_score

            orders = [""] * len(step.seats)
            seat_obs: dict[int, dict[str, Any]] = {}
            seat_acts: dict[int, list[int]] = {}
            v_tel: dict[str, Any] | None = None
            v_visible_food_set: set[tuple[int, int]] = set()

            for idx, s in enumerate(step.seats):
                seat = s.seat
                obs = s.obs
                seat_obs[seat] = obs
                M_t = mem_by_seat[seat]
                if seat == v_seat:
                    rows, cols = int(obs["size"][0]), int(obs["size"][1])
                    vis_mask = extract_vis_mask(obs)
                    explored_v = update_explored(explored_v, obs)
                    updated_mem = remember(M_t, obs, mode="where")

                    if initial_ants is None:
                        initial_ants = len(obs.get("mine", []))
                    for aid in obs.get("ids", []):
                        seen_ant_ids.add(int(aid))

                    if first_discovery_turn is None and any(h[2] != 0 for h in obs.get("hills", [])):
                        first_discovery_turn = int(s.turn)

                    if M_t and M_t.get("hill_foe_seen"):
                        cur_foe_hills = {(int(h[0]), int(h[1])) for h in obs.get("hills", []) if h[2] != 0}
                        for hr, hc in M_t["hill_foe_seen"]:
                            if (
                                0 <= hr < rows
                                and 0 <= hc < cols
                                and vis_mask[hr, hc]
                                and (hr, hc) not in cur_foe_hills
                            ):
                                if first_raze_turn is None:
                                    first_raze_turn = int(s.turn)

                    water_s, seen_s = known(obs)
                    mv = v_teacher.orders(obs, water_s, seen_s, memory=M_t, explored=explored_v)
                    acts = [int(a) for a in mv]
                    mine_len = len(obs.get("mine", []))
                    orders[idx] = orders_from_indices(mv, [mine_len])[0] if mine_len > 0 else ""
                    seat_acts[seat] = acts
                    v_tel = v_teacher.export_exp091_telemetry()

                    own_ants_sum += mine_len
                    own_turns += 1

                    # 采集、探索与集结遥测
                    g_targets = v_tel["gatherer_targets"]
                    gatherer_turns += len(g_targets)
                    unmatched_gatherer_turns += sum(1 for tgt in g_targets.values() if tgt is None)
                    single_turn_duplicate_dispatch_turns += int(v_tel["single_turn_duplicate_dispatch_count"])

                    v_visible_food_set = {(int(f[0]), int(f[1])) for f in obs.get("food", [])}
                    mem_food_set: set[tuple[int, int]] = set()
                    if M_t:
                        for fr, fc in M_t.get("food_seen", ()):
                            if 0 <= int(fr) < rows and 0 <= int(fc) < cols and not vis_mask[int(fr), int(fc)]:
                                mem_food_set.add((int(fr), int(fc)))

                    cur_assigned_food = v_tel["assigned_food_by_ant_id"]
                    cur_live_ids = {int(aid) for aid in obs.get("ids", [])}
                    if prev_assigned_food:
                        for prev_aid, prev_food in prev_assigned_food.items():
                            if prev_aid not in cur_live_ids:
                                continue
                            still_present = (prev_food in v_visible_food_set) or (
                                not vis_mask[prev_food[0], prev_food[1]] and prev_food in mem_food_set
                            )
                            if still_present:
                                cross_turn_eligible += 1
                                if cur_assigned_food.get(prev_aid) != prev_food:
                                    cross_turn_switched += 1
                    prev_assigned_food = dict(cur_assigned_food)

                    ex_targets = v_tel["explore_targets"]
                    explore_ants_total += len(ex_targets)
                    if len(ex_targets) > 1:
                        for idx_a, tgt_a in enumerate(ex_targets):
                            if any(
                                idx_b != idx_a and _torus_chebyshev(tgt_a, tgt_b, rows, cols) <= 2
                                for idx_b, tgt_b in enumerate(ex_targets)
                            ):
                                duplicate_explore_ants += 1

                    striker_rally_eligible += int(v_tel["striker_rally_eligible"])
                    striker_rally_entered += int(v_tel["striker_rally_entered"])
                    striker_massing_eligible += int(v_tel["striker_massing_eligible"])
                    striker_massing_supported += int(v_tel["striker_massing_supported"])
                    pre_arbitration_colliding_proposals += int(v_tel["pre_arbitration_contention_count"])
                    pre_arbitration_excess_contentions += int(v_tel["pre_arbitration_excess_contentions"])

                    mem_by_seat[seat] = updated_mem
                else:
                    if opp_kind == "role_teacher":
                        explored_o = update_explored(explored_o, obs)
                        water_o, seen_o = known(obs)
                        mv_o = opponent.orders(obs, water_o, seen_o, memory=M_t, explored=explored_o)
                        mine_len_o = len(obs.get("mine", []))
                        order_str = orders_from_indices(mv_o, [mine_len_o])[0] if mine_len_o > 0 else ""
                        acts_o = [int(a) for a in mv_o]
                    else:
                        order_str, acts_o = opponent.act(obs, M_t)
                    orders[idx] = order_str
                    seat_acts[seat] = acts_o
                    mem_by_seat[seat] = remember(M_t, obs, mode=getattr(opponent, "memory_mode", "where"))

            if v_seat in seat_obs and o_seat in seat_obs:
                f_col, z_deaths, z_kills, v_dests = replay_move_and_battle(
                    v_seat=v_seat,
                    o_seat=o_seat,
                    v_obs=seat_obs[v_seat],
                    o_obs=seat_obs[o_seat],
                    v_orders=seat_acts[v_seat],
                    o_orders=seat_acts[o_seat],
                    map_water=map_water,
                    enemy_hill_zone_mask=enemy_hill_zone_mask,
                )
                friendly_collisions_total += f_col
                zone_deaths_total += z_deaths
                zone_kills_total += z_kills

                if v_tel is not None:
                    v_mine = seat_obs[v_seat].get("mine", [])
                    v_roles = v_tel["roles"]
                    rows_v, cols_v = map_water.shape
                    turn_bn_blocks = 0
                    for idx_a, pos_a in enumerate(v_mine):
                        ar, ac = int(pos_a[0]), int(pos_a[1])
                        act_a = seat_acts[v_seat][idx_a]
                        dest_a = v_dests[idx_a]
                        role_a = v_roles[idx_a] if idx_a < len(v_roles) else "explore"
                        if bottleneck_mask[ar, ac] and (act_a == HOLD or dest_a == (ar, ac)) and role_a != "defender":
                            adj_food = any(
                                ((ar + dr) % rows_v, (ac + dc) % cols_v) in v_visible_food_set
                                for dr, dc in DELTAS
                            )
                            if not adj_food:
                                turn_bn_blocks += 1
                    bottleneck_blocked_ant_turns += turn_bn_blocks
                    if turn_bn_blocks > 0:
                        bottleneck_blocked_turns += 1

            if replays_dir_str is not None:
                ordered_pair = [""] * 2
                for idx, s in enumerate(step.seats):
                    ordered_pair[s.seat] = orders[idx]
                replay_deltas.append(ordered_pair)

            step = env.step(orders)
            if step.ended:
                ended_info = step.ended[0]
                break

    if ended_info is None:
        raise RuntimeError(f"对局未正常结束: {vid} vs {opp_name} on {map_name} seed={seed} flip={flip}")

    final_v_score = int(ended_info.scores[v_seat])
    final_o_score = int(ended_info.scores[o_seat])
    if prev_v_score is not None and prev_o_score is not None:
        dv = final_v_score - prev_v_score
        do = final_o_score - prev_o_score
        if dv != 0 or do != 0:
            razed_now, lost_now = solve_hill_raze_deltas(dv, do)
            if razed_now > 0:
                hills_razed += razed_now
                if first_raze_turn is None:
                    first_raze_turn = int(ended_info.turns)
            if lost_now > 0:
                hills_lost += lost_now

    turns_played = int(ended_info.turns)
    ranks = ended_info.ranks
    won = 1 if ranks[v_seat] < ranks[o_seat] else 0
    drawn = 1 if ranks[v_seat] == ranks[o_seat] else 0
    lost = 1 if ranks[v_seat] > ranks[o_seat] else 0
    pts = 1.0 if won else (0.5 if drawn else 0.0)

    d2r_turns = None
    if hills_razed > 0 and first_discovery_turn is not None and first_raze_turn is not None:
        d2r_turns = max(0, int(first_raze_turn) - int(first_discovery_turn))

    init_a = initial_ants if initial_ants is not None else 0
    food_gathered_match = max(0, len(seen_ant_ids) - init_a)
    revealed_passable = int(np.count_nonzero(explored_v & (~map_water))) if explored_v is not None else 0
    coverage_frac = revealed_passable / max(total_passable_cells, 1)

    if replays_dir_str is not None:
        rep_dir = Path(replays_dir_str) / vid / opp_name
        rep_dir.mkdir(parents=True, exist_ok=True)
        rep_file = rep_dir / f"{map_path.stem}_s{seed}_f{flip}.json"
        rep_payload = {
            "map": map_path.stem,
            "seed": seed,
            "flip": flip,
            "v_seat": v_seat,
            "o_seat": o_seat,
            "scores": ended_info.scores,
            "engine_ranks": ended_info.ranks,
            "reason": ended_info.reason,
            "turns": turns_played,
            "deltas": replay_deltas,
        }
        rep_file.write_text(json.dumps(rep_payload), encoding="utf-8")

    return {
        "variant": vid,
        "opponent": opp_name,
        "map_stem": map_path.stem,
        "seed": seed,
        "flip": flip,
        "won": won,
        "drawn": drawn,
        "lost": lost,
        "points": pts,
        "hills_razed": hills_razed,
        "hills_lost": hills_lost,
        "discovered": 1 if first_discovery_turn is not None else 0,
        "d2r_turns": d2r_turns,
        "zone_deaths": zone_deaths_total,
        "zone_kills": zone_kills_total,
        "own_ants_sum": own_ants_sum,
        "own_turns": own_turns,
        "turns_played": turns_played,
        "food_gathered_match": food_gathered_match,
        "unmatched_gatherer_turns": unmatched_gatherer_turns,
        "gatherer_turns": gatherer_turns,
        "cross_turn_switched": cross_turn_switched,
        "cross_turn_eligible": cross_turn_eligible,
        "single_turn_duplicate_dispatch_turns": single_turn_duplicate_dispatch_turns,
        "duplicate_explore_ants": duplicate_explore_ants,
        "explore_ants_total": explore_ants_total,
        "coverage_frac": coverage_frac,
        "revealed_passable": revealed_passable,
        "striker_rally_entered": striker_rally_entered,
        "striker_rally_eligible": striker_rally_eligible,
        "friendly_collisions_total": friendly_collisions_total,
        "pre_arbitration_colliding_proposals": pre_arbitration_colliding_proposals,
        "pre_arbitration_excess_contentions": pre_arbitration_excess_contentions,
        "bottleneck_blocked_turns": bottleneck_blocked_turns,
        "bottleneck_blocked_ant_turns": bottleneck_blocked_ant_turns,
        "striker_massing_supported": striker_massing_supported,
        "striker_massing_eligible": striker_massing_eligible,
    }


def _aggregate_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    wins = sum(r["won"] for r in records)
    draws = sum(r["drawn"] for r in records)
    losses = sum(r["lost"] for r in records)
    pts_list = [float(r["points"]) for r in records]
    points = sum(pts_list)
    score_rate = points / n if n > 0 else 0.0
    win_rate = wins / n if n > 0 else 0.0

    score_ci95, score_ci95_method, score_sem_ci95 = compute_score_rate_ci(pts_list, draws, wins, n)

    razed_matches = sum(1 for r in records if r["hills_razed"] > 0)
    hills_razed_total = sum(r["hills_razed"] for r in records)
    hills_lost_total = sum(r["hills_lost"] for r in records)
    discovered_matches = sum(r["discovered"] for r in records)
    d2r_vals = [r["d2r_turns"] for r in records if r["d2r_turns"] is not None]

    z_deaths = sum(r["zone_deaths"] for r in records)
    z_kills = sum(r["zone_kills"] for r in records)
    exch = float(z_kills) / float(max(z_deaths, 1))

    ants_sum = sum(r["own_ants_sum"] for r in records)
    own_turns_sum = sum(r["own_turns"] for r in records)
    turns_played_sum = sum(r["turns_played"] for r in records)

    food_gathered_total = sum(r["food_gathered_match"] for r in records)
    unmatched_gatherer_turns = sum(r["unmatched_gatherer_turns"] for r in records)
    gatherer_turns = sum(r["gatherer_turns"] for r in records)
    cross_turn_switched = sum(r["cross_turn_switched"] for r in records)
    cross_turn_eligible = sum(r["cross_turn_eligible"] for r in records)
    single_dup_turns = sum(r["single_turn_duplicate_dispatch_turns"] for r in records)

    dup_explore = sum(r["duplicate_explore_ants"] for r in records)
    explore_total = sum(r["explore_ants_total"] for r in records)
    cov_mean = float(statistics.mean([r["coverage_frac"] for r in records])) if records else 0.0
    revealed_sum = sum(r["revealed_passable"] for r in records)

    rally_entered = sum(r["striker_rally_entered"] for r in records)
    rally_eligible = sum(r["striker_rally_eligible"] for r in records)
    friendly_collisions = sum(r["friendly_collisions_total"] for r in records)
    pre_colliding = sum(r["pre_arbitration_colliding_proposals"] for r in records)
    pre_excess = sum(r["pre_arbitration_excess_contentions"] for r in records)
    bn_turns = sum(r["bottleneck_blocked_turns"] for r in records)
    bn_ant_turns = sum(r["bottleneck_blocked_ant_turns"] for r in records)
    massing_sup = sum(r["striker_massing_supported"] for r in records)
    massing_elig = sum(r["striker_massing_eligible"] for r in records)

    return {
        "matches": n,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "points": round(points, 2),
        "score_rate": round(score_rate, 6),
        "score_rate_ci95": score_ci95,
        "score_rate_ci95_method": score_ci95_method,
        "score_rate_sem_ci95": score_sem_ci95,
        "win_rate": round(win_rate, 6),
        "win_rate_wilson_ci95": _wilson_ci(wins, n),
        "enemy_hill_raze_rate": round(razed_matches / n, 6) if n > 0 else 0.0,
        "enemy_hill_raze_rate_wilson_ci95": _wilson_ci(razed_matches, n),
        "hills_razed_total": hills_razed_total,
        "hills_lost_total": hills_lost_total,
        "discovery_to_raze_turns": {
            "mean_turns": round(float(statistics.mean(d2r_vals)), 2) if d2r_vals else None,
            "median_turns": round(float(statistics.median(d2r_vals)), 2) if d2r_vals else None,
            "razed_matches": razed_matches,
            "discovered_matches": discovered_matches,
            "total_matches": n,
        },
        "assault_battle_loss": {
            "enemy_hill_zone_deaths": z_deaths,
            "enemy_hill_zone_kills": z_kills,
            "assault_exchange_ratio": round(float(exch), 4),
        },
        "mean_own_ants": round(ants_sum / own_turns_sum, 3) if own_turns_sum > 0 else 0.0,
        "mechanism_telemetry": {
            "food_gathered_total": food_gathered_total,
            "mean_food_gathered": round(food_gathered_total / n, 3) if n > 0 else 0.0,
            "food_per_100_turns": round(100.0 * food_gathered_total / turns_played_sum, 4) if turns_played_sum > 0 else 0.0,
            "unmatched_gatherer_ratio": round(unmatched_gatherer_turns / gatherer_turns, 6) if gatherer_turns > 0 else 0.0,
            "unmatched_gatherer_turns": unmatched_gatherer_turns,
            "gatherer_turns": gatherer_turns,
            "cross_turn_reassignment_rate": round(cross_turn_switched / cross_turn_eligible, 6) if cross_turn_eligible > 0 else 0.0,
            "cross_turn_switched": cross_turn_switched,
            "cross_turn_eligible": cross_turn_eligible,
            "single_turn_duplicate_dispatch_rate": round(single_dup_turns / gatherer_turns, 6) if gatherer_turns > 0 else 0.0,
            "duplicate_exploration_ratio": round(dup_explore / explore_total, 6) if explore_total > 0 else 0.0,
            "duplicate_explore_ants": dup_explore,
            "explore_ants_total": explore_total,
            "effective_exploration_coverage": round(cov_mean, 6),
            "unique_cells_per_100_ant_turns": round(100.0 * revealed_sum / ants_sum, 4) if ants_sum > 0 else 0.0,
            "striker_rally_entry_rate": round(rally_entered / rally_eligible, 6) if rally_eligible > 0 else 0.0,
            "striker_rally_entered": rally_entered,
            "striker_rally_eligible": rally_eligible,
            "friendly_collision_rate": round(friendly_collisions / ants_sum, 6) if ants_sum > 0 else 0.0,
            "friendly_collisions_total": friendly_collisions,
            "pre_arbitration_friendly_contention_rate": round(pre_colliding / ants_sum, 6) if ants_sum > 0 else 0.0,
            "pre_arbitration_colliding_proposals": pre_colliding,
            "pre_arbitration_excess_contentions": pre_excess,
            "bottleneck_blocked_turns": bn_turns,
            "bottleneck_blocked_ant_turns": bn_ant_turns,
            "striker_massing_rate": round(massing_sup / massing_elig, 6) if massing_elig > 0 else 0.0,
            "striker_massing_supported": massing_sup,
            "striker_massing_eligible": massing_elig,
            "total_ant_turns": ants_sum,
            "total_turns_played": turns_played_sum,
        },
    }


def _rel_pct(val: float | None, base: float | None) -> float | None:
    if val is None or base is None or base == 0.0:
        return None
    return round((val - base) / abs(base) * 100.0, 3)


def _compute_comparisons(
    variants_out: dict[str, Any],
    ctrl_bench: dict[str, Any] | None,
) -> dict[str, Any]:
    if ctrl_bench is None:
        return {}

    comparisons: dict[str, Any] = {}
    ctrl_tel = ctrl_bench["mechanism_telemetry"]

    for vid, v_block in variants_out.items():
        if vid == "baseline_421":
            continue
        bench = v_block["overall_benchmark"]
        tel = bench["mechanism_telemetry"]

        direct_block = v_block["by_opponent"].get(CONTROL_OPPONENT)
        direct_summary = None
        if direct_block is not None:
            direct_summary = {
                "score_rate": direct_block["score_rate"],
                "win_rate": direct_block["win_rate"],
                "enemy_hill_raze_rate": direct_block["enemy_hill_raze_rate"],
                "delta_score_rate_pp": round((direct_block["score_rate"] - 0.5) * 100.0, 3),
            }

        score_pp = round((bench["score_rate"] - ctrl_bench["score_rate"]) * 100.0, 3)
        win_pp = round((bench["win_rate"] - ctrl_bench["win_rate"]) * 100.0, 3)
        raze_pp = round((bench["enemy_hill_raze_rate"] - ctrl_bench["enemy_hill_raze_rate"]) * 100.0, 3)
        ants_rel = _rel_pct(bench["mean_own_ants"], ctrl_bench["mean_own_ants"])
        food_rel = _rel_pct(tel["food_per_100_turns"], ctrl_tel["food_per_100_turns"])
        d2r_rel = _rel_pct(
            bench["discovery_to_raze_turns"]["mean_turns"],
            ctrl_bench["discovery_to_raze_turns"]["mean_turns"],
        )
        reass_rel = _rel_pct(tel["cross_turn_reassignment_rate"], ctrl_tel["cross_turn_reassignment_rate"])
        dup_exp_rel = _rel_pct(tel["duplicate_exploration_ratio"], ctrl_tel["duplicate_exploration_ratio"])
        cov_pp = round((tel["effective_exploration_coverage"] - ctrl_tel["effective_exploration_coverage"]) * 100.0, 3)
        rally_pp = round((tel["striker_rally_entry_rate"] - ctrl_tel["striker_rally_entry_rate"]) * 100.0, 3)
        contention_rel = _rel_pct(
            tel["pre_arbitration_friendly_contention_rate"],
            ctrl_tel["pre_arbitration_friendly_contention_rate"],
        )
        bn_delta = int(tel["bottleneck_blocked_turns"]) - int(ctrl_tel["bottleneck_blocked_turns"])
        bn_rel = _rel_pct(float(tel["bottleneck_blocked_turns"]), float(ctrl_tel["bottleneck_blocked_turns"]))
        massing_pp = round((tel["striker_massing_rate"] - ctrl_tel["striker_massing_rate"]) * 100.0, 3)

        v_loss = bench["assault_battle_loss"]
        ctrl_loss = ctrl_bench["assault_battle_loss"]
        exch_delta = round(float(v_loss["assault_exchange_ratio"]) - float(ctrl_loss["assault_exchange_ratio"]), 4)
        exch_rel = _rel_pct(float(v_loss["assault_exchange_ratio"]), float(ctrl_loss["assault_exchange_ratio"]))
        deaths_delta = int(v_loss["enemy_hill_zone_deaths"]) - int(ctrl_loss["enemy_hill_zone_deaths"])
        deaths_rel = _rel_pct(float(v_loss["enemy_hill_zone_deaths"]), float(ctrl_loss["enemy_hill_zone_deaths"]))
        kills_delta = int(v_loss["enemy_hill_zone_kills"]) - int(ctrl_loss["enemy_hill_zone_kills"])

        matched_delta: dict[str, Any] | None = None
        gate_checks: dict[str, bool] = {}
        if vid in ("EXP-091A", "EXP-091A_mcmf_matched"):
            gate_checks = {
                "zero_single_turn_dup": tel["single_turn_duplicate_dispatch_rate"] == 0.0,
                "primary_improvement": (
                    (food_rel is not None and food_rel >= 1.0)
                    or (
                        reass_rel is not None
                        and reass_rel <= -10.0
                        and food_rel is not None
                        and food_rel >= -2.0
                    )
                ),
                "score_rate_bound": score_pp >= -2.0,
                "raze_rate_bound": raze_pp >= -2.0,
                "mean_ants_bound": ants_rel is not None and ants_rel >= -3.0,
            }
            if vid == "EXP-091A" and "EXP-091A_mcmf_matched" in variants_out:
                m_bench = variants_out["EXP-091A_mcmf_matched"]["overall_benchmark"]
                m_tel = m_bench["mechanism_telemetry"]
                m_loss = m_bench["assault_battle_loss"]
                m_score_pp = round((bench["score_rate"] - m_bench["score_rate"]) * 100.0, 3)
                m_win_pp = round((bench["win_rate"] - m_bench["win_rate"]) * 100.0, 3)
                m_raze_pp = round((bench["enemy_hill_raze_rate"] - m_bench["enemy_hill_raze_rate"]) * 100.0, 3)
                m_ants_rel = _rel_pct(bench["mean_own_ants"], m_bench["mean_own_ants"])
                m_food_rel = _rel_pct(tel["food_per_100_turns"], m_tel["food_per_100_turns"])
                m_reass_rel = _rel_pct(tel["cross_turn_reassignment_rate"], m_tel["cross_turn_reassignment_rate"])
                m_unmatched_pp = round(
                    (tel["unmatched_gatherer_ratio"] - m_tel["unmatched_gatherer_ratio"]) * 100.0, 3
                )
                m_exch_delta = round(
                    float(v_loss["assault_exchange_ratio"]) - float(m_loss["assault_exchange_ratio"]), 4
                )
                m_deaths_rel = _rel_pct(
                    float(v_loss["enemy_hill_zone_deaths"]), float(m_loss["enemy_hill_zone_deaths"])
                )
                matched_delta = {
                    "score_rate_pp": m_score_pp,
                    "win_rate_pp": m_win_pp,
                    "enemy_hill_raze_rate_pp": m_raze_pp,
                    "mean_own_ants_rel_pct": m_ants_rel,
                    "food_gathered_rel_pct": m_food_rel,
                    "cross_turn_reassignment_rel_pct": m_reass_rel,
                    "unmatched_gatherer_ratio_pp": m_unmatched_pp,
                    "assault_exchange_ratio_delta": m_exch_delta,
                    "enemy_hill_zone_deaths_rel_pct": m_deaths_rel,
                }
                gate_checks["matched_score_rate_bound"] = m_score_pp >= -2.0
                gate_checks["matched_raze_rate_bound"] = m_raze_pp >= -2.0
                gate_checks["matched_mean_ants_bound"] = m_ants_rel is not None and m_ants_rel >= -3.0
        elif vid == "EXP-091B":
            imp_cnt = sum([
                rally_pp >= 5.0,
                cov_pp >= 2.0,
                dup_exp_rel is not None and dup_exp_rel <= -5.0,
            ])
            d2r_ok = (
                (d2r_rel is not None and d2r_rel <= 10.0)
                or (
                    bench["discovery_to_raze_turns"]["mean_turns"] is not None
                    and ctrl_bench["discovery_to_raze_turns"]["mean_turns"] is not None
                    and (bench["discovery_to_raze_turns"]["mean_turns"] - ctrl_bench["discovery_to_raze_turns"]["mean_turns"]) <= 5.0
                )
                or bench["discovery_to_raze_turns"]["mean_turns"] is None
            )
            gate_checks = {
                "two_of_three_primary": imp_cnt >= 2,
                "food_bound": food_rel is not None and food_rel >= -3.0,
                "score_rate_bound": score_pp >= -2.0,
                "raze_rate_bound": raze_pp >= -2.0,
                "d2r_bound": d2r_ok,
            }
        elif vid == "EXP-091C":
            gate_checks = {
                "zero_friendly_collisions": tel["friendly_collision_rate"] == 0.0,
                "bottleneck_not_worse": bn_delta <= 0,
                "positive_behavior": (
                    (contention_rel is not None and contention_rel <= -10.0)
                    or cov_pp >= 1.0
                    or score_pp > 0.0
                ),
                "striker_massing_preserved": massing_pp >= -2.0,
                "score_rate_bound": score_pp >= -2.0,
                "raze_rate_bound": raze_pp >= -2.0,
                "food_bound": food_rel is not None and food_rel >= -2.0,
            }
        elif vid == "EXP-091D":
            gate_checks = {
                "score_rate_non_regression": score_pp >= 0.0,
                "raze_rate_non_regression": raze_pp >= 0.0,
                "bottleneck_bound": bn_rel is None or bn_rel <= 5.0,
                "assault_battle_loss_bound": (
                    (exch_rel is not None and exch_rel >= -2.0)
                    or (deaths_rel is not None and deaths_rel <= 2.0)
                ),
            }

        comp_entry: dict[str, Any] = {
            "direct_paired_vs_421": direct_summary,
            "vs_421_benchmark_delta": {
                "score_rate_pp": score_pp,
                "win_rate_pp": win_pp,
                "enemy_hill_raze_rate_pp": raze_pp,
                "mean_own_ants_rel_pct": ants_rel,
                "food_gathered_rel_pct": food_rel,
                "discovery_to_raze_turns_rel_pct": d2r_rel,
                "cross_turn_reassignment_rel_pct": reass_rel,
                "duplicate_exploration_rel_pct": dup_exp_rel,
                "effective_exploration_coverage_pp": cov_pp,
                "striker_rally_entry_pp": rally_pp,
                "pre_arbitration_contention_rel_pct": contention_rel,
                "bottleneck_blocked_turns_delta": bn_delta,
                "bottleneck_blocked_turns_rel_pct": bn_rel,
                "striker_massing_pp": massing_pp,
                "assault_exchange_ratio_delta": exch_delta,
                "assault_exchange_ratio_rel_pct": exch_rel,
                "enemy_hill_zone_deaths_delta": deaths_delta,
                "enemy_hill_zone_deaths_rel_pct": deaths_rel,
                "enemy_hill_zone_kills_delta": kills_delta,
            },
            "gate_checks": gate_checks,
            "gate_pass": bool(gate_checks) and all(gate_checks.values()),
        }
        if matched_delta is not None:
            comp_entry["vs_mcmf_matched_delta"] = matched_delta
        comparisons[vid] = comp_entry

    return comparisons


def _execute_variant_batch(
    vids: list[str],
    variant_specs_override: dict[str, dict[str, Any]],
    opponents_override: list[str] | None,
    seeds: list[int],
    max_turns: int,
    models_dir: Path,
    replays_dir_str: str | None,
    workers: int,
) -> tuple[dict[str, Any], float]:
    tasks: list[tuple[str, str, str, int, int, int, str, str | None, dict[str, Any] | None]] = []
    variant_opponents: dict[str, list[str]] = {}
    for vid in vids:
        if opponents_override is not None:
            opps = list(opponents_override)
        elif vid == "baseline_421":
            opps = list(BENCHMARK_OPPONENTS)
        else:
            opps = [CONTROL_OPPONENT] + list(BENCHMARK_OPPONENTS)
        variant_opponents[vid] = opps
        spec_ovr = variant_specs_override.get(vid)
        for opp_name in opps:
            for map_name in MAP_NAMES:
                for seed in seeds:
                    for flip in (0, 1):
                        tasks.append((
                            vid,
                            opp_name,
                            map_name,
                            int(seed),
                            int(flip),
                            int(max_turns),
                            str(models_dir),
                            replays_dir_str,
                            spec_ovr,
                        ))

    print(
        f"[exp091] 启动 {len(tasks)} 场对局评测 "
        f"(variants={vids}, workers={workers}, max_turns={max_turns})...",
        flush=True,
    )
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
        for i, item in enumerate(pool.map(_run_match, tasks, chunksize=4), start=1):
            results.append(item)
            if i % 30 == 0 or i == len(tasks):
                print(f"[exp091] 进度 {i}/{len(tasks)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    wall_seconds = round(time.perf_counter() - t0, 3)

    variants_out: dict[str, Any] = {}
    for vid in vids:
        v_recs = [r for r in results if r["variant"] == vid]
        bench_recs = [r for r in v_recs if r["opponent"] in BENCHMARK_OPPONENTS]
        opps = variant_opponents[vid]
        by_opp = {
            opp: _aggregate_records([r for r in v_recs if r["opponent"] == opp])
            for opp in opps
        }
        map_pool = bench_recs if bench_recs else v_recs
        by_map = {
            Path(m_name).stem: _aggregate_records([r for r in map_pool if r["map_stem"] == Path(m_name).stem])
            for m_name in MAP_NAMES
        }
        by_seed = {
            str(s_val): _aggregate_records([r for r in map_pool if r["seed"] == int(s_val)])
            for s_val in seeds
        }
        spec_used = dict(variant_specs_override.get(vid, VARIANT_SPECS[vid]))
        variants_out[vid] = {
            "config": spec_used,
            "overall_benchmark": _aggregate_records(bench_recs if bench_recs else v_recs),
            "overall_all_matches": _aggregate_records(v_recs),
            "by_opponent": by_opp,
            "by_map": by_map,
            "by_seed": by_seed,
        }
    return variants_out, wall_seconds


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="EXP-091 三角色协同机制对照评测脚本")
    parser.add_argument("--mode", choices=["baseline_421", "ablations", "all"], default="baseline_421")
    parser.add_argument("--variants", nargs="+", choices=list(VARIANT_SPECS.keys()), default=None)
    parser.add_argument("--opponents", nargs="+", choices=list(ALL_OPPONENTS), default=None)
    parser.add_argument("--include-combined", action="store_true")
    parser.add_argument("--combined-mechanisms", nargs="+", choices=["A", "B", "C"], default=None)
    parser.add_argument("--ablations-json", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--baseline-json", type=Path, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS)
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--replays-dir", type=Path, default=ROOT / "replays" / "exp091")
    parser.add_argument("--save-replays", action="store_true")

    args = parser.parse_args(argv)
    if args.workers < 1 or args.workers > 4:
        raise ValueError(f"--workers 必须处于 1..4 范围内，实际为 {args.workers}")
    if args.max_turns < 1:
        raise ValueError(f"--max-turns 必须大于等于 1，实际为 {args.max_turns}")

    os.environ["TINYBRAINS_REGISTRY"] = REGISTRY
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    if args.variants is not None:
        selected_variants = list(args.variants)
    elif args.mode == "baseline_421":
        selected_variants = ["baseline_421"]
    elif args.mode == "ablations":
        selected_variants = ["EXP-091A", "EXP-091A_mcmf_matched", "EXP-091B", "EXP-091C"]
    else:
        selected_variants = ["baseline_421", "EXP-091A", "EXP-091A_mcmf_matched", "EXP-091B", "EXP-091C"]

    if args.include_combined and "EXP-091D" not in selected_variants:
        selected_variants.append("EXP-091D")

    wants_combined = "EXP-091D" in selected_variants
    base_variants = [v for v in selected_variants if v != "EXP-091D"]

    if args.output is not None:
        output_path = args.output if args.output.is_absolute() else (ROOT / args.output)
    elif args.mode == "baseline_421" and selected_variants == ["baseline_421"]:
        output_path = ROOT / "runs" / "exp091" / "exp091_baseline_results.json"
    elif selected_variants == ["EXP-091D"]:
        output_path = ROOT / "runs" / "exp091" / "exp091_combination_results.json"
    else:
        output_path = ROOT / "runs" / "exp091" / "exp091_ablations_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    models_dir = args.models_dir if args.models_dir.is_absolute() else (ROOT / args.models_dir)
    replays_dir_str = str(args.replays_dir if args.replays_dir.is_absolute() else (ROOT / args.replays_dir)) if args.save_replays else None

    ctrl_bench = None
    if "baseline_421" not in base_variants:
        default_b_path = ROOT / "runs" / "exp091" / "exp091_baseline_results.json"
        b_path = (
            (args.baseline_json if args.baseline_json.is_absolute() else (ROOT / args.baseline_json))
            if args.baseline_json is not None
            else default_b_path
        )
        if b_path.exists():
            b_doc = json.loads(b_path.read_text(encoding="utf-8"))
            ctrl_bench = validate_baseline_parity(
                b_doc, EXPECTED_DIGEST, MAP_NAMES, [int(s) for s in args.seeds], int(args.max_turns)
            )
        elif args.baseline_json is not None:
            raise FileNotFoundError(f"基线结果文件不存在: {b_path}")

    variants_out: dict[str, Any] = {}
    wall_seconds = 0.0
    spec_overrides: dict[str, dict[str, Any]] = {}

    if base_variants:
        variants_out, base_wall = _execute_variant_batch(
            vids=base_variants,
            variant_specs_override=spec_overrides,
            opponents_override=args.opponents,
            seeds=args.seeds,
            max_turns=args.max_turns,
            models_dir=models_dir,
            replays_dir_str=replays_dir_str,
            workers=args.workers,
        )
        wall_seconds = round(wall_seconds + base_wall, 3)
        if "baseline_421" in variants_out:
            ctrl_bench = variants_out["baseline_421"]["overall_benchmark"]

    comparisons = _compute_comparisons(variants_out, ctrl_bench)

    combined_gating_decision: dict[str, Any] | None = None
    if wants_combined:
        mech_map = (("EXP-091A", "A"), ("EXP-091B", "B"), ("EXP-091C", "C"))
        if args.combined_mechanisms is not None:
            d_spec = resolve_combined_spec(args.combined_mechanisms)
            passing_mechs = list(d_spec["combined_mechanisms"])
            should_run_d = True
        else:
            if any(vid in comparisons for vid, _ in mech_map):
                passing_mechs = [tag for vid, tag in mech_map if comparisons.get(vid, {}).get("gate_pass")]
            else:
                a_path = (
                    (args.ablations_json if args.ablations_json.is_absolute() else (ROOT / args.ablations_json))
                    if args.ablations_json is not None
                    else (ROOT / "runs" / "exp091" / "exp091_ablations_results.json")
                )
                if not a_path.exists():
                    raise FileNotFoundError(f"未找到消融结果文件用于解析 EXP-091D 通过机制: {a_path}")
                a_doc = json.loads(a_path.read_text(encoding="utf-8"))
                a_cmp = a_doc.get("comparisons_vs_421_control", {})
                passing_mechs = [tag for vid, tag in mech_map if a_cmp.get(vid, {}).get("gate_pass")]

            if len(passing_mechs) >= 2:
                d_spec = resolve_combined_spec(passing_mechs)
                should_run_d = True
            else:
                d_spec = None
                should_run_d = False
                combined_gating_decision = {
                    "requested": True,
                    "executed": False,
                    "passing_mechanisms": passing_mechs,
                    "required_minimum": 2,
                    "reason": "通过 §4.3 单项门禁的机制少于 2 项，依据规定不执行 EXP-091D 组合实验",
                }

        if should_run_d and d_spec is not None:
            spec_overrides["EXP-091D"] = d_spec
            d_out, d_wall = _execute_variant_batch(
                vids=["EXP-091D"],
                variant_specs_override=spec_overrides,
                opponents_override=args.opponents,
                seeds=args.seeds,
                max_turns=args.max_turns,
                models_dir=models_dir,
                replays_dir_str=replays_dir_str,
                workers=args.workers,
            )
            variants_out.update(d_out)
            wall_seconds = round(wall_seconds + d_wall, 3)
            comparisons = _compute_comparisons(variants_out, ctrl_bench)
            combined_gating_decision = {
                "requested": True,
                "executed": True,
                "combined_mechanisms": list(d_spec["combined_mechanisms"]),
                "passing_mechanisms": passing_mechs,
            }
        elif selected_variants == ["EXP-091D"]:
            print(f"[exp091] {combined_gating_decision['reason']}", flush=True)
            return

    single_gate_summary: dict[str, Any] = {}
    for vid in ("EXP-091A", "EXP-091A_mcmf_matched", "EXP-091B", "EXP-091C"):
        if vid in comparisons:
            single_gate_summary[vid] = {
                "gate_pass": comparisons[vid]["gate_pass"],
                "failed_checks": [k for k, ok in comparisons[vid]["gate_checks"].items() if not ok],
            }
    if single_gate_summary and combined_gating_decision is None:
        passing_single = [
            tag
            for vid, tag in (("EXP-091A", "A"), ("EXP-091B", "B"), ("EXP-091C", "C"))
            if comparisons.get(vid, {}).get("gate_pass")
        ]
        combined_gating_decision = {
            "requested": False,
            "executed": False,
            "passing_mechanisms": passing_single,
            "required_minimum": 2,
            "eligible_for_exp091d": len(passing_single) >= 2,
        }

    tinybrain_dir = ROOT / "tinybrain"
    meta_out: dict[str, Any] = {
        "engine_digest": EXPECTED_DIGEST,
        "git_commit": _git_head(ROOT),
        "tinybrain_commit": _git_head(tinybrain_dir) if tinybrain_dir.exists() else "unknown",
        "maps": list(MAP_NAMES),
        "seeds": [int(s) for s in args.seeds],
        "max_turns": int(args.max_turns),
        "matches_per_opponent": len(MAP_NAMES) * len(args.seeds) * 2,
        "benchmark_opponents": list(BENCHMARK_OPPONENTS),
        "opponent_configs": {
            "MCMFTeacher": {"hill_lead": 6, "max_depth": 16, "dynamic_congestion": True},
            "TacticalLocalTeacher": {"hill_lead": 8, "max_depth": None, "defense_radius": 10},
            "exp085_fix": {"model_dir": "models/exp085_fix", "memory_mode": "where"},
            "exp033": {"model_dir": "models/exp033", "memory_mode": "where"},
        },
        "workers": int(args.workers),
        "wall_clock_seconds": wall_seconds,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if single_gate_summary:
        meta_out["single_mechanism_gate_summary"] = single_gate_summary
    if combined_gating_decision is not None:
        meta_out["combined_gating_decision"] = combined_gating_decision

    payload = {
        "schema_version": "exp091.v1",
        "mode": args.mode,
        "metadata": meta_out,
        "variants": variants_out,
        "comparisons_vs_421_control": comparisons,
    }

    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[exp091] 结果已写入 {output_path} (耗时 {wall_seconds:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
