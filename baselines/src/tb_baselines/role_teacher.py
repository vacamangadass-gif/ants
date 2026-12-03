# EXP-091 三角色协同调度教师策略模块（Gatherer / Vanguard / Striker）：
# 实现基于纯合法观测与显式记忆的基地防卫、角色分配、集中攻坚与聚火交战决策，
# 并预留采食稳定匹配（EXP-091A）、空间区块分割（EXP-091B）与局部磁力斥力（EXP-091C）开关接口。

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from .coordination import (
    DELTAS,
    FAR,
    HOLD,
    MCMFGraph,
    build_capacity_constrained_bipartite_graph,
    compute_batch_torus_geodesics,
    compute_corridor_width_grid,
    compute_cost_matrix_bitmask,
    extract_cluster_gathering_positions,
    solve_mcmf_ssp,
)
from .potential_memory import extract_vis_mask, torus_geodesic_distances
from .teacher import (
    TaskState,
    arbitrate_orders,
    compute_geodesic_potential_field,
    extract_exploration_frontier,
    known,
)
from .telemetry import (
    FieldMetadata,
    RejectionCode,
    SOURCE_FOOD_MEMORY,
    SOURCE_FOOD_VISIBLE,
    SOURCE_FRONTIER_UNSEEN,
    SOURCE_HILL_FOE,
    SOURCE_NONE,
    TelemetryRecord,
    evaluate_ant_telemetry,
)

SECTOR_UNASSIGNED = -1
SECTOR_FRONTLINE = 0
SECTOR_RALLY = 1
SECTOR_REAR = 2

ATTACK_RADIUS2 = 5
SUPPORT_RADIUS2 = 10
THREAT_SCAN_RADIUS2 = 18

_ATTACK_OFFSETS = tuple(
    (dr, dc)
    for dr in range(-2, 3)
    for dc in range(-2, 3)
    if dr * dr + dc * dc <= ATTACK_RADIUS2
)


class Role(str, Enum):
    DEFENDER = "defender"
    GATHERER = "gatherer"
    VANGUARD = "vanguard"
    STRIKER = "striker"
    EXPLORE = "explore"


@dataclass
class RoleTurnTelemetry:
    total_ants: int
    roles: list[str]
    role_counts: dict[str, int]
    gatherer_candidates: int
    gatherer_matched: int
    unmatched_gatherer_count: int
    assigned_food_by_ant_id: dict[int, tuple[int, int]]
    gatherer_targets: dict[int, tuple[int, int] | None]
    single_turn_duplicate_dispatch_count: int
    explore_targets: list[tuple[int, int]]
    duplicate_exploration_count: int
    striker_total: int
    striker_rally_eligible: int
    striker_rally_entered: int
    striker_in_rally_count: int
    striker_massing_eligible: int
    striker_massing_supported: int
    striker_massing_count: int
    pre_arbitration_primary_dests: list[tuple[int, int]]
    pre_arbitration_contention_count: int
    pre_arbitration_excess_contentions: int
    bottleneck_blocked_turns: int
    arbitration_rejections: dict[int, dict[int, str]]
    hill_reachable_any: bool = False
    striker_commit: bool = False
    in_assault: bool = False

    def to_exp091_dict(self) -> dict[str, Any]:
        return {
            "total_ants": self.total_ants,
            "roles": list(self.roles),
            "role_counts": dict(self.role_counts),
            "gatherer_candidates": self.gatherer_candidates,
            "gatherer_matched": self.gatherer_matched,
            "unmatched_gatherer_count": self.unmatched_gatherer_count,
            "assigned_food_by_ant_id": dict(self.assigned_food_by_ant_id),
            "gatherer_targets": dict(self.gatherer_targets),
            "single_turn_duplicate_dispatch_count": self.single_turn_duplicate_dispatch_count,
            "explore_targets": list(self.explore_targets),
            "duplicate_exploration_count": self.duplicate_exploration_count,
            "striker_total": self.striker_total,
            "striker_rally_eligible": self.striker_rally_eligible,
            "striker_rally_entered": self.striker_rally_entered,
            "striker_in_rally_count": self.striker_in_rally_count,
            "striker_massing_eligible": self.striker_massing_eligible,
            "striker_massing_supported": self.striker_massing_supported,
            "striker_massing_count": self.striker_massing_count,
            "pre_arbitration_primary_dests": list(self.pre_arbitration_primary_dests),
            "pre_arbitration_contention_count": self.pre_arbitration_contention_count,
            "pre_arbitration_excess_contentions": self.pre_arbitration_excess_contentions,
            "bottleneck_blocked_turns": self.bottleneck_blocked_turns,
            "arbitration_rejections": {k: dict(v) for k, v in self.arbitration_rejections.items()},
            "hill_reachable_any": self.hill_reachable_any,
            "striker_commit": self.striker_commit,
            "in_assault": self.in_assault,
        }


def _torus_manhattan(a: tuple[int, int], b: tuple[int, int], rows: int, cols: int) -> int:
    dr = abs(a[0] - b[0])
    dr = min(dr, rows - dr)
    dc = abs(a[1] - b[1])
    dc = min(dc, cols - dc)
    return dr + dc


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


def _empty_role_counts() -> dict[str, int]:
    return {
        Role.DEFENDER.value: 0,
        Role.GATHERER.value: 0,
        Role.VANGUARD.value: 0,
        Role.STRIKER.value: 0,
        Role.EXPLORE.value: 0,
    }


def _empty_role_telemetry() -> RoleTurnTelemetry:
    return RoleTurnTelemetry(
        total_ants=0,
        roles=[],
        role_counts=_empty_role_counts(),
        gatherer_candidates=0,
        gatherer_matched=0,
        unmatched_gatherer_count=0,
        assigned_food_by_ant_id={},
        gatherer_targets={},
        single_turn_duplicate_dispatch_count=0,
        explore_targets=[],
        duplicate_exploration_count=0,
        striker_total=0,
        striker_rally_eligible=0,
        striker_rally_entered=0,
        striker_in_rally_count=0,
        striker_massing_eligible=0,
        striker_massing_supported=0,
        striker_massing_count=0,
        pre_arbitration_primary_dests=[],
        pre_arbitration_contention_count=0,
        pre_arbitration_excess_contentions=0,
        bottleneck_blocked_turns=0,
        arbitration_rejections={},
        hill_reachable_any=False,
        striker_commit=False,
        in_assault=False,
    )


def _compute_nearest_frontier_coords(
    frontier_mask: np.ndarray,
    passable_known: np.ndarray,
    rows: int,
    cols: int,
) -> tuple[np.ndarray, np.ndarray]:
    nearest_r = np.full((rows, cols), -1, dtype=np.int32)
    nearest_c = np.full((rows, cols), -1, dtype=np.int32)
    src_mask = frontier_mask & passable_known
    if not src_mask.any():
        return nearest_r, nearest_c

    rr, cc = np.nonzero(src_mask)
    nearest_r[rr, cc] = rr.astype(np.int32)
    nearest_c[rr, cc] = cc.astype(np.int32)

    wave = src_mask.copy()
    visited = src_mask.copy()
    # 按照 N/E/S/W 固定方向优先级扩展，确保等距前沿坐标完全确定
    while wave.any():
        nxt_total = np.zeros((rows, cols), dtype=bool)
        for dr, dc in DELTAS:
            shifted_wave = np.roll(np.roll(wave, -dr, axis=0), -dc, axis=1)
            claim = shifted_wave & passable_known & (~visited) & (~nxt_total)
            if claim.any():
                shifted_r = np.roll(np.roll(nearest_r, -dr, axis=0), -dc, axis=1)
                shifted_c = np.roll(np.roll(nearest_c, -dr, axis=0), -dc, axis=1)
                nearest_r[claim] = shifted_r[claim]
                nearest_c[claim] = shifted_c[claim]
                nxt_total |= claim
        if not nxt_total.any():
            break
        visited |= nxt_total
        wave = nxt_total
    return nearest_r, nearest_c


class ThreeRoleTeacher:
    def __init__(
        self,
        hill_lead: int = 6,
        max_depth: int | None = None,
        n_assault: int = 16,
        vanguard_cap: int = 8,
        hill_alert_radius: int = 8,
        enable_stable_matching: bool = False,
        enable_sector_partition: bool = False,
        enable_magnetic_repulsion: bool = False,
        matched_mcmf_control: bool = False,
        repulsion_radius: int = 3,
        repulsion_cap: float = 2.0,
        repulsion_weight: float = 0.5,
    ) -> None:
        if hill_lead < 0:
            raise ValueError(f"hill_lead 必须为非负整数，实际为 {hill_lead}")
        if max_depth is not None and max_depth < 1:
            raise ValueError(f"max_depth 必须大于等于 1，实际为 {max_depth}")
        if n_assault < 1:
            raise ValueError(f"n_assault 必须大于等于 1，实际为 {n_assault}")
        if vanguard_cap < 0:
            raise ValueError(f"vanguard_cap 必须为非负整数，实际为 {vanguard_cap}")
        if hill_alert_radius < 1:
            raise ValueError(f"hill_alert_radius 必须大于等于 1，实际为 {hill_alert_radius}")
        if repulsion_radius < 1:
            raise ValueError(f"repulsion_radius 必须大于等于 1，实际为 {repulsion_radius}")
        if repulsion_cap < 0.0:
            raise ValueError(f"repulsion_cap 必须为非负数，实际为 {repulsion_cap}")
        if repulsion_weight < 0.0:
            raise ValueError(f"repulsion_weight 必须为非负数，实际为 {repulsion_weight}")

        self.hill_lead = int(hill_lead)
        self.max_depth = int(max_depth) if max_depth is not None else None
        self.n_assault = int(n_assault)
        self.vanguard_cap = int(vanguard_cap)
        self.hill_alert_radius = int(hill_alert_radius)
        self.enable_stable_matching = bool(enable_stable_matching)
        self.enable_sector_partition = bool(enable_sector_partition)
        self.enable_magnetic_repulsion = bool(enable_magnetic_repulsion)
        self.matched_mcmf_control = bool(matched_mcmf_control)
        self.repulsion_radius = int(repulsion_radius)
        self.repulsion_cap = float(repulsion_cap)
        self.repulsion_weight = float(repulsion_weight)

        self.stall_counters: dict[int, int] = {}
        self._turn_telemetry: list[TelemetryRecord] = []
        self._last_role_telemetry: RoleTurnTelemetry | None = None
        self.last_turn_telemetry: dict[str, Any] = {}
        self._last_ant_tasks: dict[int, TaskState] = {}
        self._last_roles: dict[int, Role] = {}
        self._last_gatherer_targets: dict[int, tuple[int, int]] = {}
        self._last_sector_map: np.ndarray | None = None
        self._cached_width_grids: dict[tuple[tuple[int, int], bytes], np.ndarray] = {}

    def reset_stall_counters(self) -> None:
        self.stall_counters.clear()

    def reset(self) -> None:
        self.reset_stall_counters()
        self._turn_telemetry.clear()
        self._last_role_telemetry = None
        self.last_turn_telemetry = {}
        self._last_ant_tasks.clear()
        self._last_roles.clear()
        self._last_gatherer_targets.clear()
        self._last_sector_map = None

    def export_turn_telemetry(self) -> list[TelemetryRecord]:
        return list(self._turn_telemetry)

    def export_role_telemetry(self) -> RoleTurnTelemetry | None:
        return self._last_role_telemetry

    def export_exp091_telemetry(self) -> dict[str, Any]:
        if self._last_role_telemetry is None:
            return _empty_role_telemetry().to_exp091_dict()
        return self._last_role_telemetry.to_exp091_dict()

    def get_last_tasks(self) -> dict[int, TaskState]:
        return dict(self._last_ant_tasks)

    def get_last_roles(self) -> dict[int, Role]:
        return dict(self._last_roles)

    def get_last_gatherer_targets(self) -> dict[int, tuple[int, int]]:
        return dict(self._last_gatherer_targets)

    def get_last_sector_map(self) -> np.ndarray | None:
        return None if self._last_sector_map is None else self._last_sector_map.copy()

    def _get_width_grid(self, water: np.ndarray) -> np.ndarray:
        key = (water.shape, water.tobytes())
        if key not in self._cached_width_grids:
            self._cached_width_grids[key] = compute_corridor_width_grid(water, use_cache=False)
        return self._cached_width_grids[key]

    def _empty_field_meta(self, rows: int, cols: int) -> FieldMetadata:
        return FieldMetadata(
            frontier_size=0,
            frontier_nonempty_at_limit=False,
            source_grid=np.zeros((rows, cols), dtype=np.int32),
        )

    def _compute_local_coverage(
        self,
        ant_positions: list[tuple[int, int]],
        foes: list[tuple[int, int]],
        rows: int,
        cols: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        friendly_grid = np.zeros((rows, cols), dtype=np.int32)
        for ar, ac in ant_positions:
            friendly_grid[ar, ac] += 1
        foe_grid = np.zeros((rows, cols), dtype=np.int32)
        for fr, fc in foes:
            foe_grid[fr, fc] += 1

        friendly_cov = np.zeros((rows, cols), dtype=np.int32)
        enemy_cov = np.zeros((rows, cols), dtype=np.int32)
        for dr, dc in _ATTACK_OFFSETS:
            friendly_cov += np.roll(np.roll(friendly_grid, dr, axis=0), dc, axis=1)
            enemy_cov += np.roll(np.roll(foe_grid, dr, axis=0), dc, axis=1)
        return friendly_cov, enemy_cov

    def _allocate_food(
        self,
        candidate_ants: list[int],
        candidate_foods: list[tuple[int, int]],
        ant_positions: list[tuple[int, int]],
        visible_food_set: set[tuple[int, int]],
        water: np.ndarray,
        passable: np.ndarray,
        rows: int,
        cols: int,
        effective_depth: int,
    ) -> tuple[dict[int, tuple[int, int]], dict[int, tuple[int, int]], dict[int, tuple[np.ndarray, FieldMetadata]]]:
        if not candidate_ants or not candidate_foods:
            return {}, {}, {}

        gathering_positions, food_to_gather, gather_to_food = extract_cluster_gathering_positions(
            candidate_foods, water, rows, cols
        )
        if not gathering_positions:
            return {}, {}, {}

        cand_ant_positions = [ant_positions[i] for i in candidate_ants]
        num_cand = len(candidate_ants)
        num_foods = len(candidate_foods)

        ant_arr = np.asarray(cand_ant_positions, dtype=np.int32)
        gather_arr = np.asarray(gathering_positions, dtype=np.int32)
        diff_r = np.abs(ant_arr[:, 0:1] - gather_arr[None, :, 0])
        dr = np.minimum(diff_r, rows - diff_r)
        diff_c = np.abs(ant_arr[:, 1:2] - gather_arr[None, :, 1])
        dc = np.minimum(diff_c, cols - diff_c)
        dist_ant_g = dr + dc

        min_dist_to_any_ant = np.min(dist_ant_g, axis=0)
        reachable_g_mask = min_dist_to_any_ant <= effective_depth
        if not reachable_g_mask.any():
            return {}, {}, {}

        # 对稳定匹配与配对 MCMF 对照保持全量可达候选集；默认 4.2.1 复用 MCMFTeacher 的粗筛窗口
        if self.enable_stable_matching or self.matched_mcmf_control:
            active_food_indices = set(range(num_foods))
        else:
            ant_food_dist = np.full((num_cand, num_foods), 10**9, dtype=np.int32)
            for f_idx in range(num_foods):
                g_list = food_to_gather[f_idx]
                if g_list:
                    ant_food_dist[:, f_idx] = np.min(dist_ant_g[:, g_list], axis=1)
            if num_foods <= 10:
                active_food_indices = set(range(num_foods))
            else:
                k_per_ant = min(num_foods, 10)
                top_k_foods = np.argpartition(ant_food_dist, k_per_ant - 1, axis=1)[:, :k_per_ant]
                active_food_indices = set(top_k_foods.ravel().tolist())

        candidate_g_set: set[int] = set()
        for f_idx in active_food_indices:
            for g_idx in food_to_gather[f_idx]:
                if reachable_g_mask[g_idx]:
                    candidate_g_set.add(g_idx)
        if not candidate_g_set:
            return {}, {}, {}

        filtered_g_indices = sorted(candidate_g_set)
        filtered_gathering_positions = [gathering_positions[idx] for idx in filtered_g_indices]
        old_to_new_g = {old_g: new_g for new_g, old_g in enumerate(filtered_g_indices)}
        filtered_gather_to_food = {
            new_k: gather_to_food[old_g]
            for new_k, old_g in enumerate(filtered_g_indices)
        }

        cost_matrix = compute_cost_matrix_bitmask(
            ant_positions=cand_ant_positions,
            gathering_positions=filtered_gathering_positions,
            passable_mask=passable,
            rows=rows,
            cols=cols,
            max_depth=effective_depth,
        )

        # (global_ant_idx, old_g_idx, f_idx, cost_dist)
        winning_allocations: list[tuple[int, int, int, int]] = []

        if self.enable_stable_matching or self.matched_mcmf_control:
            # 将每颗食物的候选采集位约简为到当前蚂蚁测地距离最小的唯一合法采集位 g*
            best_pair: dict[tuple[int, int], tuple[int, int, int, int, int, int]] = {}
            retained_foods_set: set[int] = set()
            for local_ant_idx in range(num_cand):
                for f_idx in range(num_foods):
                    fr, fc = candidate_foods[f_idx]
                    best_entry: tuple[int, int, int, int, int, int] | None = None
                    for old_g in food_to_gather[f_idx]:
                        new_g = old_to_new_g.get(old_g)
                        if new_g is None:
                            continue
                        d_val = int(cost_matrix[local_ant_idx, new_g])
                        if d_val > effective_depth or d_val >= int(FAR):
                            continue
                        gr, gc = gathering_positions[old_g]
                        cand_key = (d_val, gr, gc, fr, fc, old_g)
                        if best_entry is None or cand_key < best_entry:
                            best_entry = cand_key
                    if best_entry is not None:
                        best_pair[(local_ant_idx, f_idx)] = best_entry
                        retained_foods_set.add(f_idx)

            if not best_pair:
                return {}, {}, {}

            retained_foods = sorted(retained_foods_set)

            if self.enable_stable_matching:
                ant_prefs: dict[int, list[tuple[int, int, int, int, int, int]]] = {}
                food_ranks: dict[int, dict[int, tuple[int, int, int, int]]] = {f_idx: {} for f_idx in retained_foods}
                for local_ant_idx in range(num_cand):
                    global_ant_idx = candidate_ants[local_ant_idx]
                    ar, ac = ant_positions[global_ant_idx]
                    prefs: list[tuple[int, int, int, int, int, int]] = []
                    for f_idx in retained_foods:
                        entry = best_pair.get((local_ant_idx, f_idx))
                        if entry is None:
                            continue
                        d_val, gr, gc, fr, fc, _old_g = entry
                        prefs.append((d_val, gr, gc, fr, fc, f_idx))
                        food_ranks[f_idx][local_ant_idx] = (d_val, ar, ac, global_ant_idx)
                    if prefs:
                        prefs.sort()
                        ant_prefs[local_ant_idx] = prefs

                next_prop_idx: dict[int, int] = {a: 0 for a in ant_prefs}
                free_ants: deque[int] = deque(sorted(ant_prefs.keys()))
                food_held_ant: dict[int, int] = {}

                while free_ants:
                    local_ant_idx = free_ants.popleft()
                    prefs = ant_prefs[local_ant_idx]
                    p_idx = next_prop_idx[local_ant_idx]
                    if p_idx >= len(prefs):
                        continue
                    f_idx = prefs[p_idx][5]
                    next_prop_idx[local_ant_idx] = p_idx + 1

                    current_holder = food_held_ant.get(f_idx)
                    if current_holder is None:
                        food_held_ant[f_idx] = local_ant_idx
                    elif food_ranks[f_idx][local_ant_idx] < food_ranks[f_idx][current_holder]:
                        food_held_ant[f_idx] = local_ant_idx
                        if next_prop_idx[current_holder] < len(ant_prefs[current_holder]):
                            free_ants.append(current_holder)
                    else:
                        if next_prop_idx[local_ant_idx] < len(ant_prefs[local_ant_idx]):
                            free_ants.append(local_ant_idx)

                for f_idx, local_ant_idx in sorted(food_held_ant.items()):
                    d_val, _gr, _gc, _fr, _fc, old_g = best_pair[(local_ant_idx, f_idx)]
                    winning_allocations.append((candidate_ants[local_ant_idx], old_g, f_idx, d_val))
            else:
                # EXP-091A_mcmf_matched: 在完全一致的约简候选集与 1-to-1 食物容量上运行 MCMF
                food_remap = {f_idx: pos for pos, f_idx in enumerate(retained_foods)}
                num_ret = len(retained_foods)
                source = 0
                u_off = 1
                f_off = u_off + num_cand
                sink = f_off + num_ret
                graph = MCMFGraph(sink + 1, max_edges=max((num_cand + len(best_pair) + num_ret) * 2 + 16, 256))
                for local_ant_idx in range(num_cand):
                    graph.add_edge(source, u_off + local_ant_idx, 1, 0)
                for (local_ant_idx, f_idx), entry in best_pair.items():
                    graph.add_edge(u_off + local_ant_idx, f_off + food_remap[f_idx], 1, entry[0])
                for r_idx in range(num_ret):
                    graph.add_edge(f_off + r_idx, sink, 1, 0)

                _, _, flow_dict = solve_mcmf_ssp(
                    graph,
                    source,
                    sink,
                    max_flow_limit=min(num_cand, num_ret),
                )
                for (u, v), flow in flow_dict.items():
                    if flow > 0 and u_off <= u < f_off and f_off <= v < sink:
                        local_ant_idx = u - u_off
                        f_idx = retained_foods[v - f_off]
                        entry = best_pair[(local_ant_idx, f_idx)]
                        winning_allocations.append((candidate_ants[local_ant_idx], entry[5], f_idx, entry[0]))
        else:
            cluster_limit_val = min(num_foods, 10)
            graph, offsets = build_capacity_constrained_bipartite_graph(
                ant_positions=cand_ant_positions,
                food_positions=candidate_foods,
                gathering_positions=filtered_gathering_positions,
                geodesic_cost_matrix=cost_matrix,
                congestion_penalty_matrix=None,
                gather_to_food=filtered_gather_to_food,
                rows=rows,
                cols=cols,
                max_candidates_per_ant=None,
                cluster_limit=cluster_limit_val,
                g_per_cluster=1,
            )
            max_flow_limit = min(num_cand, num_foods)
            _, _, flow_dict = solve_mcmf_ssp(
                graph,
                offsets["source"],
                offsets["sink"],
                max_flow_limit=max_flow_limit,
            )

            g_to_assigned_food: dict[int, int] = {}
            for (u, v), flow in flow_dict.items():
                if (
                    flow > 0
                    and offsets["g_out_offset"] <= u < offsets["f_offset"]
                    and offsets["f_offset"] <= v < offsets["sink"]
                ):
                    new_g_idx = u - offsets["g_out_offset"]
                    f_idx = v - offsets["f_offset"]
                    g_to_assigned_food[new_g_idx] = f_idx

            for (u, v), flow in flow_dict.items():
                if (
                    flow > 0
                    and offsets["u_offset"] <= u < offsets["g_in_offset"]
                    and offsets["g_in_offset"] <= v < offsets["g_out_offset"]
                ):
                    local_ant_idx = u - offsets["u_offset"]
                    new_g_idx = v - offsets["g_in_offset"]
                    old_g_idx = filtered_g_indices[new_g_idx]
                    f_idx = g_to_assigned_food.get(new_g_idx)
                    if f_idx is None:
                        f_list = gather_to_food.get(old_g_idx, [])
                        f_idx = f_list[0] if f_list else 0
                    d_val = int(cost_matrix[local_ant_idx, new_g_idx])
                    winning_allocations.append((candidate_ants[local_ant_idx], old_g_idx, f_idx, d_val))

        if not winning_allocations:
            return {}, {}, {}

        unique_old_g = sorted({old_g for _, old_g, _, _ in winning_allocations})
        winning_targets = [gathering_positions[old_g] for old_g in unique_old_g]
        max_alloc_dist = max((d_val for _, _, _, d_val in winning_allocations), default=0)
        depth_limit = min(effective_depth, max(max_alloc_dist + 1, 1))
        winning_fields = compute_batch_torus_geodesics(
            winning_targets,
            passable,
            rows,
            cols,
            max_depth=depth_limit,
        )
        g_to_field = {old_g: winning_fields[k] for k, old_g in enumerate(unique_old_g)}

        bound_target: dict[int, tuple[int, int]] = {}
        bound_food: dict[int, tuple[int, int]] = {}
        ant_fields: dict[int, tuple[np.ndarray, FieldMetadata]] = {}

        for global_ant_idx, old_g_idx, f_idx, _ in winning_allocations:
            bound_target[global_ant_idx] = gathering_positions[old_g_idx]
            food_coord = candidate_foods[f_idx]
            bound_food[global_ant_idx] = food_coord
            st = SOURCE_FOOD_VISIBLE if food_coord in visible_food_set else SOURCE_FOOD_MEMORY
            g_meta = FieldMetadata(
                frontier_size=1,
                frontier_nonempty_at_limit=False,
                source_grid=np.full((rows, cols), st, dtype=np.int32),
            )
            ant_fields[global_ant_idx] = (g_to_field[old_g_idx], g_meta)

        return bound_target, bound_food, ant_fields

    def _compute_repulsion(
        self,
        cell_r: int,
        cell_c: int,
        self_idx: int,
        ant_positions: list[tuple[int, int]],
        passable: np.ndarray,
        rows: int,
        cols: int,
    ) -> float:
        r_lim = self.repulsion_radius
        max_d = r_lim - 1
        if max_d < 0 or self.repulsion_weight <= 0.0 or self.repulsion_cap <= 0.0:
            return 0.0

        # 局部小半径环面 BFS（深度 <= R-1=2），避免对全盘重算测地场
        dist_local: dict[tuple[int, int], int] = {(cell_r, cell_c): 0}
        queue: deque[tuple[int, int, int]] = deque([(cell_r, cell_c, 0)])
        while queue:
            cr, cc, cd = queue.popleft()
            if cd >= max_d:
                continue
            nd = cd + 1
            for dr, dc in DELTAS:
                nr, nc = (cr + dr) % rows, (cc + dc) % cols
                if passable[nr, nc] and (nr, nc) not in dist_local:
                    dist_local[(nr, nc)] = nd
                    queue.append((nr, nc, nd))

        total_p = 0.0
        for j, (ar, ac) in enumerate(ant_positions):
            if j == self_idx:
                continue
            d_ij = dist_local.get((ar, ac))
            if d_ij is not None and d_ij < r_lim:
                total_p += max(0.0, 1.0 - float(d_ij) / float(r_lim))
                if total_p >= self.repulsion_cap:
                    total_p = self.repulsion_cap
                    break
        return self.repulsion_weight * min(self.repulsion_cap, total_p)

    def orders(
        self,
        obs: dict,
        water: np.ndarray,
        seen: np.ndarray,
        memory: dict | None = None,
        collect_telemetry: bool = False,
        stall_counters: dict[int, int] | None = None,
        fair_mode: bool = True,
        explored: np.ndarray | None = None,
    ) -> np.ndarray:
        rows, cols = int(obs["size"][0]), int(obs["size"][1])
        mine = obs.get("mine")
        if not mine:
            self._turn_telemetry = []
            self._last_roles = {}
            self._last_ant_tasks = {}
            self._last_gatherer_targets = {}
            self._last_sector_map = None
            snap = _empty_role_telemetry()
            self._last_role_telemetry = snap
            self.last_turn_telemetry = snap.to_exp091_dict()
            return np.zeros(0, dtype=np.int64)

        total_ants = len(mine)
        ant_ids = [int(x) for x in obs["ids"]] if obs.get("ids") is not None else list(range(total_ants))
        ant_positions: list[tuple[int, int]] = [(int(m[0]), int(m[1])) for m in mine]
        water_bool = np.asarray(water, dtype=bool)
        seen_bool = np.asarray(seen, dtype=bool)

        # Stage 0: 严格分离单回合可见域 current_vis 与累计探索域 explored_mask，零迷雾泄漏
        vis_obs = obs.get("vis")
        if isinstance(vis_obs, dict) and "rle" in vis_obs:
            vis_raw = extract_vis_mask(obs)
            current_vis = vis_raw if vis_raw.any() else (seen_bool & (~water_bool))
        else:
            current_vis = seen_bool & (~water_bool)

        if explored is not None:
            explored_mask = np.asarray(explored, dtype=bool) | current_vis
        else:
            explored_mask = seen_bool | current_vis
        known_passable = explored_mask & (~water_bool)

        visible_food: list[tuple[int, int]] = []
        visible_food_set: set[tuple[int, int]] = set()
        for f in obs.get("food", []):
            coord = (int(f[0]), int(f[1]))
            if 0 <= coord[0] < rows and 0 <= coord[1] < cols and coord not in visible_food_set:
                visible_food_set.add(coord)
                visible_food.append(coord)

        mem_food: list[tuple[int, int]] = []
        mem_food_set: set[tuple[int, int]] = set()
        if memory:
            for item in memory.get("food_seen", ()):
                fr, fc = int(item[0]), int(item[1])
                coord = (fr, fc)
                if (
                    0 <= fr < rows
                    and 0 <= fc < cols
                    and not current_vis[fr, fc]
                    and not water_bool[fr, fc]
                    and coord not in visible_food_set
                    and coord not in mem_food_set
                ):
                    mem_food_set.add(coord)
                    mem_food.append(coord)

        all_food_coords = visible_food + mem_food
        food_mask = np.zeros((rows, cols), dtype=bool)
        for fr, fc in visible_food:
            food_mask[fr, fc] = True
        passable = (~water_bool) & (~food_mask)
        passable_known = known_passable & (~food_mask)

        friendly_hills_set: set[tuple[int, int]] = set()
        vis_enemy_hills: set[tuple[int, int]] = set()
        for h in obs.get("hills", []):
            if len(h) >= 3:
                hc = (int(h[0]), int(h[1]))
                if int(h[2]) == 0:
                    friendly_hills_set.add(hc)
                else:
                    vis_enemy_hills.add(hc)

        mem_enemy_hills: set[tuple[int, int]] = set()
        if memory:
            for item in memory.get("hill_foe_seen", ()):
                hr, hc = int(item[0]), int(item[1])
                if (
                    0 <= hr < rows
                    and 0 <= hc < cols
                    and not current_vis[hr, hc]
                    and not water_bool[hr, hc]
                ):
                    mem_enemy_hills.add((hr, hc))
        enemy_hills = vis_enemy_hills | mem_enemy_hills

        foes: list[tuple[int, int]] = [(int(f[0]), int(f[1])) for f in obs.get("foes", [])]

        # Stage 1: 基础测地势能场与基地防卫圈检查
        effective_depth = self.max_depth if self.max_depth is not None else max(32, max(rows, cols) // 2)

        hills_mask = np.zeros((rows, cols), dtype=bool)
        source_grid_hill = np.zeros((rows, cols), dtype=np.int32)
        for hr, hc in enemy_hills:
            if passable[hr, hc]:
                hills_mask[hr, hc] = True
                source_grid_hill[hr, hc] = SOURCE_HILL_FOE
        if hills_mask.any():
            dist_hill, meta_hill = compute_geodesic_potential_field(
                sources={0: hills_mask},
                passable_mask=passable,
                rows=rows,
                cols=cols,
                max_depth=None,
                return_meta=True,
                source_grid=source_grid_hill,
                initial_source_type=SOURCE_HILL_FOE,
            )
        else:
            dist_hill = np.full((rows, cols), FAR, dtype=np.int32)
            meta_hill = self._empty_field_meta(rows, cols)

        frontline_mask = hills_mask.copy()
        for fr, fc in foes:
            if passable[fr, fc] and dist_hill[fr, fc] <= self.hill_alert_radius:
                frontline_mask[fr, fc] = True
        if frontline_mask.any():
            dist_frontline = compute_geodesic_potential_field(
                sources={0: frontline_mask},
                passable_mask=passable,
                rows=rows,
                cols=cols,
                max_depth=None,
                return_meta=False,
            )
        else:
            dist_frontline = np.full((rows, cols), FAR, dtype=np.int32)

        g_frontier = extract_exploration_frontier(explored_mask, water_bool, rows, cols, food_mask)
        source_grid_frontier = np.zeros((rows, cols), dtype=np.int32)
        if g_frontier.any():
            source_grid_frontier[g_frontier] = SOURCE_FRONTIER_UNSEEN
            dist_frontier, meta_frontier = compute_geodesic_potential_field(
                sources={0: g_frontier},
                passable_mask=passable_known,
                rows=rows,
                cols=cols,
                max_depth=None,
                return_meta=True,
                source_grid=source_grid_frontier,
                initial_source_type=SOURCE_FRONTIER_UNSEEN,
            )
        else:
            dist_frontier = np.full((rows, cols), FAR, dtype=np.int32)
            meta_frontier = self._empty_field_meta(rows, cols)

        # 基地防卫圈（匹配 MCMFTeacher：dr + dc <= 12 或 dr^2 + dc^2 <= 100，上限 max(1, N // 2)）
        threatened_hills: set[tuple[int, int]] = set()
        hill_threat_counts: dict[tuple[int, int], int] = {}
        threat_foe_coords: list[tuple[int, int]] = []
        if friendly_hills_set and foes:
            for hr, hc in sorted(friendly_hills_set):
                near_foes = 0
                for fr, fc in foes:
                    diff_r = abs(hr - fr)
                    dr = min(diff_r, rows - diff_r)
                    diff_c = abs(hc - fc)
                    dc = min(diff_c, cols - diff_c)
                    if dr + dc <= 12 or (dr * dr + dc * dc) <= 100:
                        near_foes += 1
                        threat_foe_coords.append((fr, fc))
                if near_foes > 0:
                    threatened_hills.add((hr, hc))
                    hill_threat_counts[(hr, hc)] = near_foes

        defense_set: set[int] = set()
        max_defenders = max(1, total_ants // 2)
        if threatened_hills:
            for hr, hc in sorted(threatened_hills):
                if len(defense_set) >= max_defenders:
                    break
                needed_defenders = max(2, hill_threat_counts[(hr, hc)] + 1)
                available = [i for i in range(total_ants) if i not in defense_set]
                sorted_for_hill = sorted(
                    available,
                    key=lambda idx_ant: (_torus_manhattan(ant_positions[idx_ant], (hr, hc), rows, cols), idx_ant),
                )
                assigned_count = 0
                for idx_ant in sorted_for_hill:
                    d_h = _torus_manhattan(ant_positions[idx_ant], (hr, hc), rows, cols)
                    if d_h <= 16 or assigned_count < 2:
                        defense_set.add(idx_ant)
                        assigned_count += 1
                        if assigned_count >= needed_defenders or len(defense_set) >= max_defenders:
                            break

        dist_fortify: np.ndarray | None = None
        meta_fortify: FieldMetadata | None = None
        if threatened_hills and threat_foe_coords:
            intercept_mask = np.zeros((rows, cols), dtype=bool)
            for fr, fc in threat_foe_coords:
                if passable[fr, fc] and (fr, fc) not in friendly_hills_set:
                    intercept_mask[fr, fc] = True
                else:
                    for dr, dc in DELTAS:
                        nr, nc = (fr + dr) % rows, (fc + dc) % cols
                        if passable[nr, nc] and (nr, nc) not in friendly_hills_set:
                            intercept_mask[nr, nc] = True
            if intercept_mask.any():
                dist_fortify, meta_fortify = compute_geodesic_potential_field(
                    sources={0: intercept_mask},
                    passable_mask=passable,
                    rows=rows,
                    cols=cols,
                    max_depth=16,
                    return_meta=True,
                    source_grid=np.zeros((rows, cols), dtype=np.int32),
                )
            else:
                dist_fortify = np.full((rows, cols), FAR, dtype=np.int32)
                meta_fortify = self._empty_field_meta(rows, cols)

        friendly_cov, enemy_cov = self._compute_local_coverage(ant_positions, foes, rows, cols)
        rally_zone_mask = (dist_hill >= 9) & (dist_hill <= 14) & passable & (friendly_cov >= enemy_cov)

        # Stage 2: 空间区块分割接口（EXP-091B，默认关闭）
        sector_map: np.ndarray | None = None
        frontline_seeds: list[tuple[int, int]] = []
        rally_seeds: list[tuple[int, int]] = []
        rear_seeds: list[tuple[int, int]] = []
        if self.enable_sector_partition:
            sector_map = np.full((rows, cols), SECTOR_UNASSIGNED, dtype=np.int32)
            if known_passable.any():
                fl_coords = np.argwhere(frontline_mask & known_passable)
                frontline_seeds = [(int(r), int(c)) for r, c in fl_coords]
                rl_coords = np.argwhere(rally_zone_mask & known_passable)
                rally_seeds = [(int(r), int(c)) for r, c in rl_coords]
                rear_seeds = [(hr, hc) for hr, hc in sorted(friendly_hills_set) if known_passable[hr, hc]]

                d_front = torus_geodesic_distances(frontline_seeds, known_passable)
                d_rally = torus_geodesic_distances(rally_seeds, known_passable)
                d_rear = torus_geodesic_distances(rear_seeds, known_passable)

                inf_val = np.int32(1 << 29)
                c_front = np.where(d_front >= 0, d_front, inf_val)
                c_rally = np.where(d_rally >= 0, d_rally, inf_val)
                c_rear = np.where(d_rear >= 0, d_rear, inf_val)

                # 并列优先级严格按照 frontline (0) < rally (1) < rear (2)
                best_d = np.minimum(c_front, np.minimum(c_rally, c_rear))
                has_owner = known_passable & (best_d < inf_val)
                sector_map[has_owner & (c_rear == best_d)] = SECTOR_REAR
                sector_map[has_owner & (c_rally == best_d)] = SECTOR_RALLY
                sector_map[has_owner & (c_front == best_d)] = SECTOR_FRONTLINE
            self._last_sector_map = sector_map
        else:
            self._last_sector_map = None

        # Stage 3: 角色分配（Gatherer -> Vanguard -> Striker -> Explore/Fallback）
        offensive_ants = [i for i in range(total_ants) if i not in defense_set]
        hill_reachable_any = any(dist_hill[ant_positions[i]] < FAR for i in offensive_ants)

        if not hill_reachable_any:
            eligible_foods = list(all_food_coords)
            gatherer_candidates = list(offensive_ants)
        elif total_ants < self.n_assault:
            eligible_foods = list(all_food_coords)
            gatherer_candidates = list(offensive_ants)
        else:
            eligible_foods = [
                f1
                for idx1, f1 in enumerate(all_food_coords)
                if sum(
                    1
                    for idx2, f2 in enumerate(all_food_coords)
                    if idx2 != idx1 and _torus_manhattan(f1, f2, rows, cols) <= 4
                )
                >= 2
            ]
            if eligible_foods:
                hv_g_pos, _, _ = extract_cluster_gathering_positions(eligible_foods, water_bool, rows, cols)
                if hv_g_pos:
                    dist_hv = compute_geodesic_potential_field(
                        sources=hv_g_pos,
                        passable_mask=passable,
                        rows=rows,
                        cols=cols,
                        max_depth=effective_depth,
                        return_meta=False,
                    )
                    gatherer_candidates = [
                        i
                        for i in offensive_ants
                        if dist_hv[ant_positions[i]] < FAR
                        and dist_hv[ant_positions[i]] < dist_frontline[ant_positions[i]]
                    ]
                else:
                    gatherer_candidates = []
            else:
                gatherer_candidates = []

        ant_bound_target: dict[int, tuple[int, int]] = {}
        ant_bound_food: dict[int, tuple[int, int]] = {}
        ant_dist_map: dict[int, tuple[np.ndarray, FieldMetadata]] = {}

        if gatherer_candidates and eligible_foods:
            if self.enable_sector_partition and sector_map is not None:
                rear_foods: list[tuple[int, int]] = []
                for fr, fc in eligible_foods:
                    in_rear = sector_map[fr, fc] == SECTOR_REAR
                    if not in_rear:
                        for dr, dc in DELTAS:
                            nr, nc = (fr + dr) % rows, (fc + dc) % cols
                            if passable[nr, nc] and sector_map[nr, nc] == SECTOR_REAR:
                                in_rear = True
                                break
                    if in_rear:
                        rear_foods.append((fr, fc))
                if rear_foods:
                    ant_bound_target, ant_bound_food, ant_dist_map = self._allocate_food(
                        gatherer_candidates,
                        rear_foods,
                        ant_positions,
                        visible_food_set,
                        water_bool,
                        passable,
                        rows,
                        cols,
                        effective_depth,
                    )
                if not ant_bound_target:
                    ant_bound_target, ant_bound_food, ant_dist_map = self._allocate_food(
                        gatherer_candidates,
                        eligible_foods,
                        ant_positions,
                        visible_food_set,
                        water_bool,
                        passable,
                        rows,
                        cols,
                        effective_depth,
                    )
            else:
                ant_bound_target, ant_bound_food, ant_dist_map = self._allocate_food(
                    gatherer_candidates,
                    eligible_foods,
                    ant_positions,
                    visible_food_set,
                    water_bool,
                    passable,
                    rows,
                    cols,
                    effective_depth,
                )

        gather_set = set(ant_bound_target.keys())
        remaining_offense = [i for i in offensive_ants if i not in gather_set]

        vanguard_set: set[int] = set()
        striker_set: set[int] = set()
        explore_set: set[int] = set()

        if hill_reachable_any:
            hill_reachable = [i for i in remaining_offense if dist_hill[ant_positions[i]] < FAR]
            hill_reachable.sort(
                key=lambda idx_ant: (
                    int(dist_hill[ant_positions[idx_ant]]),
                    int(dist_frontline[ant_positions[idx_ant]]),
                    idx_ant,
                )
            )
            k_vanguard = min(self.vanguard_cap, total_ants // 3)
            vanguard_list = hill_reachable[:k_vanguard]
            striker_list = hill_reachable[k_vanguard:]
            vanguard_set = set(vanguard_list)
            striker_set = set(striker_list)
            fallback_ants = [i for i in remaining_offense if i not in vanguard_set and i not in striker_set]
        else:
            fallback_ants = list(remaining_offense)

        # 对无法到达敌丘或未进入三角色进攻队列的蚂蚁执行探索（或无法到达前沿时作为备选执行采食）
        fallback_gather_cands: list[int] = []
        for idx_ant in fallback_ants:
            ar, ac = ant_positions[idx_ant]
            if dist_frontier[ar, ac] < FAR:
                explore_set.add(idx_ant)
            elif all_food_coords:
                fallback_gather_cands.append(idx_ant)
            else:
                explore_set.add(idx_ant)

        if fallback_gather_cands and all_food_coords:
            already_assigned_foods = set(ant_bound_food.values())
            fallback_foods = [f for f in all_food_coords if f not in already_assigned_foods]
            fb_target, fb_food, fb_fields = (
                self._allocate_food(
                    fallback_gather_cands,
                    fallback_foods,
                    ant_positions,
                    visible_food_set,
                    water_bool,
                    passable,
                    rows,
                    cols,
                    effective_depth,
                )
                if fallback_foods
                else ({}, {}, {})
            )
            for idx_ant in fallback_gather_cands:
                if idx_ant in fb_target:
                    gather_set.add(idx_ant)
                    ant_bound_target[idx_ant] = fb_target[idx_ant]
                    ant_bound_food[idx_ant] = fb_food[idx_ant]
                    ant_dist_map[idx_ant] = fb_fields[idx_ant]
                else:
                    explore_set.add(idx_ant)

        ant_roles: dict[int, Role] = {}
        ant_tasks: dict[int, TaskState] = {}
        for i in defense_set:
            ant_roles[i] = Role.DEFENDER
            ant_tasks[i] = TaskState.FORTIFY
        for i in gather_set:
            ant_roles[i] = Role.GATHERER
            ant_tasks[i] = TaskState.GATHER
        for i in vanguard_set:
            ant_roles[i] = Role.VANGUARD
            ant_tasks[i] = TaskState.ASSAULT
        for i in striker_set:
            ant_roles[i] = Role.STRIKER
            ant_tasks[i] = TaskState.ASSAULT
        for i in explore_set:
            ant_roles[i] = Role.EXPLORE
            ant_tasks[i] = TaskState.EXPLORE

        # Stage 4: 角色目标势能场选择
        for i in defense_set:
            ar, ac = ant_positions[i]
            if dist_fortify is not None and dist_fortify[ar, ac] < FAR:
                ant_dist_map[i] = (dist_fortify, meta_fortify if meta_fortify is not None else self._empty_field_meta(rows, cols))
            elif dist_frontier[ar, ac] < FAR:
                ant_dist_map[i] = (dist_frontier, meta_frontier)
            else:
                ant_dist_map[i] = (dist_hill, meta_hill)

        dist_frontline_sector: np.ndarray | None = None
        if vanguard_set:
            if self.enable_sector_partition and sector_map is not None:
                fl_sector_mask = frontline_mask & (sector_map == SECTOR_FRONTLINE) & passable
                if fl_sector_mask.any():
                    dist_frontline_sector = compute_geodesic_potential_field(
                        sources={0: fl_sector_mask},
                        passable_mask=passable,
                        rows=rows,
                        cols=cols,
                        max_depth=None,
                        return_meta=False,
                    )
            for i in vanguard_set:
                ar, ac = ant_positions[i]
                if dist_frontline_sector is not None and dist_frontline_sector[ar, ac] < FAR:
                    ant_dist_map[i] = (dist_frontline_sector, meta_hill)
                elif dist_frontline[ar, ac] < FAR:
                    ant_dist_map[i] = (dist_frontline, meta_hill)
                else:
                    ant_dist_map[i] = (dist_hill, meta_hill)

        vanguard_engaged = any(
            dist_hill[ant_positions[v]] <= self.hill_alert_radius
            or any(
                _torus_dist2(ant_positions[v][0], ant_positions[v][1], fr, fc, rows, cols) <= THREAT_SCAN_RADIUS2
                for fr, fc in foes
            )
            for v in vanguard_set
        )
        striker_massed = (
            len(vanguard_set) == 0
            or sum(1 for s in striker_set if dist_hill[ant_positions[s]] <= 14) >= min(len(striker_set), 4)
        )
        striker_commit = vanguard_engaged or striker_massed

        dist_rally: np.ndarray | None = None
        dist_rally_sector: np.ndarray | None = None
        if striker_set and not striker_commit:
            if rally_zone_mask.any():
                dist_rally = compute_geodesic_potential_field(
                    sources={0: rally_zone_mask},
                    passable_mask=passable,
                    rows=rows,
                    cols=cols,
                    max_depth=None,
                    return_meta=False,
                )
            if self.enable_sector_partition and sector_map is not None:
                rally_sector_mask = rally_zone_mask & (sector_map == SECTOR_RALLY)
                if rally_sector_mask.any():
                    dist_rally_sector = compute_geodesic_potential_field(
                        sources={0: rally_sector_mask},
                        passable_mask=passable,
                        rows=rows,
                        cols=cols,
                        max_depth=None,
                        return_meta=False,
                    )

        for i in striker_set:
            ar, ac = ant_positions[i]
            if dist_hill[ar, ac] <= self.hill_alert_radius or striker_commit:
                ant_dist_map[i] = (dist_hill, meta_hill)
            elif dist_rally_sector is not None and dist_rally_sector[ar, ac] < FAR:
                ant_dist_map[i] = (dist_rally_sector, meta_hill)
            elif dist_rally is not None and dist_rally[ar, ac] < FAR:
                ant_dist_map[i] = (dist_rally, meta_hill)
            else:
                ant_dist_map[i] = (dist_hill, meta_hill)

        for i in explore_set:
            ar, ac = ant_positions[i]
            if dist_frontier[ar, ac] < FAR:
                ant_dist_map[i] = (dist_frontier, meta_frontier)
            elif dist_hill[ar, ac] < FAR:
                ant_dist_map[i] = (dist_hill, meta_hill)
            else:
                ant_dist_map[i] = (dist_frontier, meta_frontier)

        # Stage 5: 合法候选步评分、聚火交战与局部磁力斥力开关
        all_g_positions_set: set[tuple[int, int]] = set()
        width_grid: np.ndarray | None = self._get_width_grid(water_bool)
        if self.enable_magnetic_repulsion and all_food_coords:
            all_g_pos, _, _ = extract_cluster_gathering_positions(all_food_coords, water_bool, rows, cols)
            all_g_positions_set = set(all_g_pos)

        n_foes = len(foes)
        foe_reach: list[list[tuple[int, int]]] = []
        foe_ally_support: list[list[int]] = []
        if n_foes > 0:
            for fr, fc in foes:
                reach = [(fr, fc)]
                for dr, dc in DELTAS:
                    nr, nc = (fr + dr) % rows, (fc + dc) % cols
                    if passable[nr, nc]:
                        reach.append((nr, nc))
                foe_reach.append(reach)
                supporters = [
                    ai
                    for ai, (ar, ac) in enumerate(ant_positions)
                    if _torus_dist2(ar, ac, fr, fc, rows, cols) <= SUPPORT_RADIUS2
                ]
                foe_ally_support.append(supporters)

        candidate_sequences: list[list[int]] = []
        candidate_rejections_map: dict[int, dict[int, str]] = {i: {} for i in range(total_ants)}
        potentials = np.zeros(total_ants, dtype=np.int32)
        squad_tiers: list[int] = []
        pre_arbitration_primary_dests: list[tuple[int, int]] = []

        for i in range(total_ants):
            ar, ac = ant_positions[i]
            role = ant_roles[i]
            on_own_hill = (ar, ac) in friendly_hills_set
            dist_field, _ = ant_dist_map[i]
            cur_d = int(dist_field[ar, ac])
            potentials[i] = cur_d
            rejections = candidate_rejections_map[i]

            if on_own_hill:
                squad_tiers.append(0)
            elif role in (Role.DEFENDER, Role.VANGUARD, Role.STRIKER):
                squad_tiers.append(1)
            else:
                squad_tiers.append(2)

            local_foes: list[int] = []
            if n_foes > 0:
                for fi, (fr, fc) in enumerate(foes):
                    if _torus_dist2(ar, ac, fr, fc, rows, cols) <= THREAT_SCAN_RADIUS2:
                        local_foes.append(fi)

            at_bound_target = (not on_own_hill) and (i in ant_bound_target) and ((ar, ac) == ant_bound_target[i])

            # EXP-091C 局部磁力斥力四重状态门控：仅仅在分散/探索/空闲态生效
            can_repel = False
            if self.enable_magnetic_repulsion and width_grid is not None:
                near_food_g = (role == Role.GATHERER and cur_d <= 1) or any(
                    _torus_manhattan((ar, ac), gp, rows, cols) <= 1 for gp in all_g_positions_set
                )
                in_bottleneck = int(width_grid[ar, ac]) <= 2
                in_striker_rally = role == Role.STRIKER and (
                    dist_hill[ar, ac] <= 12 or bool(rally_zone_mask[ar, ac])
                )
                in_combat = len(local_foes) > 0
                can_repel = (not near_food_g) and (not in_bottleneck) and (not in_striker_rally) and (not in_combat)

            hold_staging_line = (
                role == Role.STRIKER
                and (not striker_commit)
                and dist_hill[ar, ac] > self.hill_alert_radius
            )

            if at_bound_target and not local_foes:
                cand_seq = [HOLD]
                candidate_sequences.append(cand_seq)
                pre_arbitration_primary_dests.append((ar, ac))
                continue

            if not local_foes:
                scored_no_foe: list[tuple[int, int, float, int, int, int]] = []
                for k in range(4):
                    dr, dc = DELTAS[k]
                    nr, nc = (ar + dr) % rows, (ac + dc) % cols
                    if water_bool[nr, nc]:
                        rejections[k] = RejectionCode.WATER.value
                        continue
                    if food_mask[nr, nc]:
                        rejections[k] = RejectionCode.FOOD.value
                        continue
                    if hold_staging_line and (not on_own_hill) and dist_hill[nr, nc] <= self.hill_alert_radius:
                        rejections[k] = RejectionCode.GRADIENT_NON_DECREASING.value
                        continue
                    nd = int(dist_field[nr, nc])
                    step_onto_own_hill = 1 if (not on_own_hill and (nr, nc) in friendly_hills_set) else 0
                    if nd < cur_d:
                        tier = 0
                    elif nd == cur_d:
                        tier = 1
                    elif on_own_hill:
                        tier = 2
                    else:
                        rejections[k] = RejectionCode.GRADIENT_NON_DECREASING.value
                        continue

                    rep_cost = 0.0
                    if can_repel and width_grid is not None:
                        dest_narrow = int(width_grid[nr, nc]) <= 2
                        dest_rally = role == Role.STRIKER and (
                            dist_hill[nr, nc] <= 12 or bool(rally_zone_mask[nr, nc])
                        )
                        if (not dest_narrow) and (not dest_rally):
                            rep_cost = self._compute_repulsion(nr, nc, i, ant_positions, passable, rows, cols)

                    scored_no_foe.append((tier, step_onto_own_hill, float(nd) + rep_cost, 0, k, k))

                scored_no_foe.sort()
                cand_seq = [item[5] for item in scored_no_foe]
                cand_seq.append(HOLD)
                candidate_sequences.append(cand_seq)
                best_k = cand_seq[0]
                if best_k == HOLD:
                    pre_arbitration_primary_dests.append((ar, ac))
                else:
                    dr, dc = DELTAS[best_k]
                    pre_arbitration_primary_dests.append(((ar + dr) % rows, (ac + dc) % cols))
                continue

            scored_moves: list[tuple[int, int, float, int, int, int]] = []
            for k in (0, 1, 2, 3, HOLD):
                if k == HOLD:
                    nr, nc = ar, ac
                else:
                    dr, dc = DELTAS[k]
                    nr, nc = (ar + dr) % rows, (ac + dc) % cols
                    if water_bool[nr, nc]:
                        rejections[k] = RejectionCode.WATER.value
                        continue
                    if food_mask[nr, nc]:
                        rejections[k] = RejectionCode.FOOD.value
                        continue

                nd = int(dist_field[nr, nc])
                threat_foes: list[int] = []
                min_threat_d2 = 999
                for fi in local_foes:
                    for fr2, fc2 in foe_reach[fi]:
                        if _torus_dist2(nr, nc, fr2, fc2, rows, cols) <= ATTACK_RADIUS2:
                            threat_foes.append(fi)
                            fd2 = _torus_dist2(nr, nc, foes[fi][0], foes[fi][1], rows, cols)
                            if fd2 < min_threat_d2:
                                min_threat_d2 = fd2
                            break

                my_threat = len(threat_foes)
                is_raze = (nr, nc) in enemy_hills
                is_hold = 1 if k == HOLD else 0
                own_hill_pen = (
                    2
                    if (on_own_hill and is_hold)
                    else (1 if (not on_own_hill and (nr, nc) in friendly_hills_set) else 0)
                )

                if my_threat == 0:
                    if is_raze:
                        tier = -1
                        tie1 = float(nd)
                    elif at_bound_target and k == HOLD:
                        tier = 1
                        tie1 = float(nd)
                    elif nd < cur_d and not (
                        hold_staging_line and (not on_own_hill) and dist_hill[nr, nc] <= self.hill_alert_radius
                    ):
                        tier = 1
                        tie1 = float(nd)
                    elif k != HOLD and not (
                        hold_staging_line and (not on_own_hill) and dist_hill[nr, nc] <= self.hill_alert_radius
                    ):
                        tier = 2
                        tie1 = float(nd)
                    else:
                        tier = 6 if on_own_hill else 3
                        tie1 = float(nd)
                else:
                    min_sup = 999
                    for fi in threat_foes:
                        sup_list = foe_ally_support[fi]
                        sup = len(sup_list) if i in sup_list else len(sup_list) + 1
                        if sup < min_sup:
                            min_sup = sup

                    if min_sup > my_threat:
                        if k != HOLD and nd <= cur_d + 1 and not (
                            hold_staging_line and (not on_own_hill) and dist_hill[nr, nc] <= self.hill_alert_radius
                        ):
                            tier = 0
                            tie1 = float(min_threat_d2 * 10 + nd)
                        elif k != HOLD and not (
                            hold_staging_line and (not on_own_hill) and dist_hill[nr, nc] <= self.hill_alert_radius
                        ):
                            tier = 2
                            tie1 = float(nd)
                        else:
                            tier = 6 if on_own_hill else 3
                            tie1 = float(nd)
                    elif min_sup == my_threat:
                        if k != HOLD and nd < cur_d and not is_raze and not (
                            hold_staging_line and (not on_own_hill) and dist_hill[nr, nc] <= self.hill_alert_radius
                        ):
                            tier = 1
                            tie1 = float(nd)
                        elif k != HOLD and nd == cur_d and not is_raze and not (
                            hold_staging_line and (not on_own_hill) and dist_hill[nr, nc] <= self.hill_alert_radius
                        ):
                            tier = 3
                            tie1 = float(nd)
                        else:
                            tier = 6 if on_own_hill else 4
                            tie1 = float(nd)
                    else:
                        tier = 7 if (on_own_hill and is_hold) else 5
                        tie1 = float(nd)

                move_order = 4 if k == HOLD else k
                scored_moves.append((tier, own_hill_pen, tie1, is_hold, move_order, k))

            scored_moves.sort()
            cand_seq = [item[5] for item in scored_moves]
            if HOLD not in cand_seq:
                cand_seq.append(HOLD)
            candidate_sequences.append(cand_seq)
            best_k = cand_seq[0]
            if best_k == HOLD:
                pre_arbitration_primary_dests.append((ar, ac))
            else:
                dr, dc = DELTAS[best_k]
                pre_arbitration_primary_dests.append(((ar + dr) % rows, (ac + dc) % cols))

        # Stage 6: 终点冲突仲裁（未显式传入 stall_counters 时严格保持无状态）
        out, updated_stalls = arbitrate_orders(
            mine_coords=mine,
            candidate_sequences=candidate_sequences,
            potentials=potentials,
            stall_counters=stall_counters,
            fair_mode=fair_mode if stall_counters is not None else False,
            rows=rows,
            cols=cols,
            ids=ant_ids,
            squad_tiers=squad_tiers,
            rejections_out=candidate_rejections_map,
        )

        if stall_counters is not None:
            stall_counters.clear()
            stall_counters.update(updated_stalls)

        # Stage 7: 状态快照与操作遥测统计
        self._last_ant_tasks = dict(ant_tasks)
        self._last_roles = {ant_ids[i]: ant_roles[i] for i in range(total_ants)}
        assigned_food_by_ant_id: dict[int, tuple[int, int]] = {
            ant_ids[i]: ant_bound_food[i] for i in gather_set
        }
        self._last_gatherer_targets = dict(assigned_food_by_ant_id)

        gatherer_targets: dict[int, tuple[int, int] | None] = {
            ant_ids[i]: ant_bound_food.get(i) for i in gatherer_candidates
        }
        for i in gather_set:
            if ant_ids[i] not in gatherer_targets:
                gatherer_targets[ant_ids[i]] = ant_bound_food[i]

        roles_list = [ant_roles[i].value for i in range(total_ants)]
        role_counts = _empty_role_counts()
        for r_val in roles_list:
            role_counts[r_val] += 1

        food_dispatch_counts = Counter(assigned_food_by_ant_id.values())
        single_turn_duplicate_dispatch_count = sum(
            1 for cnt in food_dispatch_counts.values() if cnt > 1
        )

        explore_targets: list[tuple[int, int]] = []
        if explore_set and g_frontier.any():
            nearest_fr_r, nearest_fr_c = _compute_nearest_frontier_coords(
                g_frontier, passable_known, rows, cols
            )
            for i in sorted(explore_set):
                ar, ac = ant_positions[i]
                tr, tc = int(nearest_fr_r[ar, ac]), int(nearest_fr_c[ar, ac])
                if tr >= 0 and tc >= 0:
                    explore_targets.append((tr, tc))

        duplicate_exploration_count = 0
        if len(explore_targets) > 1:
            for idx_a, tgt_a in enumerate(explore_targets):
                if any(
                    idx_b != idx_a and _torus_chebyshev(tgt_a, tgt_b, rows, cols) <= 2
                    for idx_b, tgt_b in enumerate(explore_targets)
                ):
                    duplicate_exploration_count += 1

        striker_total = len(striker_set)
        has_rally_zone = bool(rally_zone_mask.any())
        striker_rally_eligible = striker_total if has_rally_zone else 0
        striker_in_rally_count = 0
        striker_massing_eligible = 0
        striker_massing_count = 0

        for i in striker_set:
            ar, ac = ant_positions[i]
            in_rally = bool(rally_zone_mask[ar, ac])
            if in_rally:
                striker_in_rally_count += 1
            if dist_hill[ar, ac] <= 14:
                striker_massing_eligible += 1
                other_friendly = sum(
                    1
                    for j, (jr, jc) in enumerate(ant_positions)
                    if j != i and _torus_dist2(ar, ac, jr, jc, rows, cols) <= SUPPORT_RADIUS2
                )
                if other_friendly >= 1:
                    striker_massing_count += 1

        dest_counts = Counter(pre_arbitration_primary_dests)
        pre_arbitration_contention_count = sum(cnt for cnt in dest_counts.values() if cnt > 1)
        pre_arbitration_excess_contentions = sum(cnt - 1 for cnt in dest_counts.values() if cnt > 1)

        bottleneck_blocked_turns = 0
        if width_grid is not None:
            for i in range(total_ants):
                ar, ac = ant_positions[i]
                if int(out[i]) == HOLD and int(width_grid[ar, ac]) <= 2 and ant_roles[i] != Role.DEFENDER:
                    adj_food = any(
                        ((ar + dr) % rows, (ac + dc) % cols) in visible_food_set
                        for dr, dc in DELTAS
                    )
                    if not adj_food:
                        bottleneck_blocked_turns += 1

        in_assault = bool(
            hill_reachable_any
            and (len(vanguard_set) + len(striker_set) > 0)
            and (
                total_ants >= self.n_assault
                or (len(vanguard_set) > 0 and len(striker_set) > 0 and striker_commit)
            )
        )

        snap = RoleTurnTelemetry(
            total_ants=total_ants,
            roles=roles_list,
            role_counts=role_counts,
            gatherer_candidates=len(gatherer_candidates),
            gatherer_matched=len(ant_bound_target),
            unmatched_gatherer_count=max(0, len(gatherer_candidates) - len(ant_bound_target)),
            assigned_food_by_ant_id=assigned_food_by_ant_id,
            gatherer_targets=gatherer_targets,
            single_turn_duplicate_dispatch_count=single_turn_duplicate_dispatch_count,
            explore_targets=explore_targets,
            duplicate_exploration_count=duplicate_exploration_count,
            striker_total=striker_total,
            striker_rally_eligible=striker_rally_eligible,
            striker_rally_entered=striker_in_rally_count,
            striker_in_rally_count=striker_in_rally_count,
            striker_massing_eligible=striker_massing_eligible,
            striker_massing_supported=striker_massing_count,
            striker_massing_count=striker_massing_count,
            pre_arbitration_primary_dests=pre_arbitration_primary_dests,
            pre_arbitration_contention_count=pre_arbitration_contention_count,
            pre_arbitration_excess_contentions=pre_arbitration_excess_contentions,
            bottleneck_blocked_turns=bottleneck_blocked_turns,
            arbitration_rejections=candidate_rejections_map,
            hill_reachable_any=bool(hill_reachable_any),
            striker_commit=bool(striker_commit),
            in_assault=in_assault,
        )
        self._last_role_telemetry = snap
        self.last_turn_telemetry = snap.to_exp091_dict()

        telemetry_records: list[TelemetryRecord] = []
        if collect_telemetry:
            for i in range(total_ants):
                ant_id = ant_ids[i]
                ar, ac = ant_positions[i]
                dist_field, meta_field = ant_dist_map[i]
                pot_self = int(dist_field[ar, ac])
                has_reachable = bool((dist_field < FAR).any())
                is_stale = pot_self == int(FAR) and has_reachable
                record = evaluate_ant_telemetry(
                    ant_id=int(ant_id),
                    pos=(ar, ac),
                    dist=dist_field,
                    field_meta=meta_field,
                    candidate_rejections=candidate_rejections_map.get(i, {}),
                    action=int(out[i]),
                    visible_food=visible_food_set,
                    friendly_hills=friendly_hills_set,
                    is_stale=is_stale,
                )
                telemetry_records.append(record)
        self._turn_telemetry = telemetry_records
        return out

    def orders_with_telemetry(
        self,
        obs: dict,
        water: np.ndarray,
        seen: np.ndarray,
        memory: dict | None = None,
        stall_counters: dict[int, int] | None = None,
        fair_mode: bool = True,
        explored: np.ndarray | None = None,
    ) -> tuple[np.ndarray, list[TelemetryRecord]]:
        orders = self.orders(
            obs,
            water,
            seen,
            memory,
            collect_telemetry=True,
            stall_counters=stall_counters,
            fair_mode=fair_mode,
            explored=explored,
        )
        return orders, self.export_turn_telemetry()

    def act(
        self,
        obs: dict,
        memory: dict | None = None,
        collect_telemetry: bool = False,
        stall_counters: dict[int, int] | None = None,
        fair_mode: bool = True,
        explored: np.ndarray | None = None,
    ) -> list[int]:
        water, seen = known(obs)
        return self.orders(
            obs,
            water,
            seen,
            memory,
            collect_telemetry=collect_telemetry,
            stall_counters=stall_counters,
            fair_mode=fair_mode,
            explored=explored,
        ).tolist()

    def act_with_telemetry(
        self,
        obs: dict,
        memory: dict | None = None,
        stall_counters: dict[int, int] | None = None,
        fair_mode: bool = True,
        explored: np.ndarray | None = None,
    ) -> tuple[list[int], list[TelemetryRecord]]:
        water, seen = known(obs)
        orders = self.orders(
            obs,
            water,
            seen,
            memory,
            collect_telemetry=True,
            stall_counters=stall_counters,
            fair_mode=fair_mode,
            explored=explored,
        )
        return orders.tolist(), self.export_turn_telemetry()

    def step(
        self,
        obs: dict,
        water: np.ndarray,
        seen: np.ndarray,
        memory: dict | None = None,
        collect_telemetry: bool = False,
        stall_counters: dict[int, int] | None = None,
        fair_mode: bool = True,
        explored: np.ndarray | None = None,
    ) -> np.ndarray:
        return self.orders(
            obs,
            water,
            seen,
            memory,
            collect_telemetry=collect_telemetry,
            stall_counters=stall_counters,
            fair_mode=fair_mode,
            explored=explored,
        )
