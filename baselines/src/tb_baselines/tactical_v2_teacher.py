# IDEA-010 局部可学习战术教师策略模块（TacticalV2Teacher）：
# 严格限定在 31x31 感受野（半径 <= 15）与合法持久化记忆（explored / food_seen / hill_foe_seen）内决策，
# 消除全局人口阈值（N >= 16）、全局 top-K Vanguard、出生 ID 仲裁与迷雾泄漏，
# 修复蚁丘偷家、2v2/3v3 聚火战损、食物扎堆、友军自撞与探索失忆问题。

from __future__ import annotations

from collections import deque
import hashlib
from typing import Any

import numpy as np

from .coordination import (
    DELTAS,
    FAR,
    HOLD,
    compute_batch_torus_geodesics,
    compute_corridor_width_grid,
    compute_cost_matrix_bitmask,
    extract_cluster_gathering_positions,
)
from .planes import Board
from .teacher import (
    TaskState,
    arbitrate_orders,
    compute_geodesic_potential_field,
    extract_exploration_frontier,
    extract_food_gathering_points,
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

ATTACK_RADIUS2 = 5
THREAT_SCAN_RADIUS2 = 20
LOCAL_RF_RADIUS = 15

# 八种 D4 二面体变换下的动作置换表（MOVES = ("N", "E", "S", "W", "-")），与 coordination._D4_ACTION_PERM 一致
_D4_ACTION_PERM = (
    (0, 1, 2, 3, 4),
    (3, 0, 1, 2, 4),
    (2, 3, 0, 1, 4),
    (1, 2, 3, 0, 4),
    (0, 3, 2, 1, 4),
    (3, 2, 1, 0, 4),
    (2, 1, 0, 3, 4),
    (1, 0, 3, 2, 4),
)

_ATTACK_OFFSETS = tuple(
    (dr, dc)
    for dr in range(-2, 3)
    for dc in range(-2, 3)
    if dr * dr + dc * dc <= ATTACK_RADIUS2
)


def _torus_manhattan(a: tuple[int, int], b: tuple[int, int], rows: int, cols: int) -> int:
    dr = abs(a[0] - b[0])
    if dr > rows - dr:
        dr = rows - dr
    dc = abs(a[1] - b[1])
    if dc > cols - dc:
        dc = cols - dc
    return dr + dc


def _torus_dist2(r1: int, c1: int, r2: int, c2: int, rows: int, cols: int) -> int:
    dr = abs(r1 - r2)
    if dr > rows - dr:
        dr = rows - dr
    dc = abs(c1 - c2)
    if dc > cols - dc:
        dc = cols - dc
    return dr * dr + dc * dc


def _extract_memory_food_gathering_points_clean(
    mem_food_coords: list[tuple[int, int]],
    water_mask: np.ndarray,
    visible_food_mask: np.ndarray,
    g_food: np.ndarray,
    rows: int,
    cols: int,
) -> np.ndarray:
    # 提取迷雾记忆食物的正交采集位时严格排除 mem_mask 本身，避免记忆食物格自身被当作合法停靠采集位
    if not mem_food_coords:
        return np.zeros((rows, cols), dtype=bool)
    mem_mask = np.zeros((rows, cols), dtype=bool)
    for r, c in mem_food_coords:
        if 0 <= r < rows and 0 <= c < cols and (not visible_food_mask[r, c]) and (not water_mask[r, c]):
            mem_mask[r, c] = True
    if not mem_mask.any():
        return np.zeros((rows, cols), dtype=bool)
    neighbors = (
        np.roll(mem_mask, 1, 0)
        | np.roll(mem_mask, -1, 0)
        | np.roll(mem_mask, 1, 1)
        | np.roll(mem_mask, -1, 1)
    )
    passable = (~water_mask) & (~visible_food_mask) & (~mem_mask)
    return neighbors & passable & (~g_food)


class TacticalV2Teacher:
    def __init__(
        self,
        hill_lead: int = 8,
        food_match_radius: int = 15,
        guard_radius: int = 8,
        hill_alert_radius: int = 10,
        min_garrison_allies: int = 5,
        explore_horizon: int = 12,
        repulsion_radius: int = 3,
        repulsion_cap: float = 1.6,
        repulsion_weight: float = 0.45,
        max_depth: int | None = None,
    ) -> None:
        if hill_lead < 0:
            raise ValueError(f"hill_lead 必须为非负整数，实际为 {hill_lead}")
        if food_match_radius < 1:
            raise ValueError(f"food_match_radius 必须大于等于 1，实际为 {food_match_radius}")
        if guard_radius < 2:
            raise ValueError(f"guard_radius 必须大于等于 2，实际为 {guard_radius}")
        if hill_alert_radius < 2:
            raise ValueError(f"hill_alert_radius 必须大于等于 2，实际为 {hill_alert_radius}")
        if min_garrison_allies < 1:
            raise ValueError(f"min_garrison_allies 必须大于等于 1，实际为 {min_garrison_allies}")
        if explore_horizon < 1:
            raise ValueError(f"explore_horizon 必须大于等于 1，实际为 {explore_horizon}")
        if repulsion_radius < 1:
            raise ValueError(f"repulsion_radius 必须大于等于 1，实际为 {repulsion_radius}")
        if repulsion_cap < 0.0 or repulsion_weight < 0.0:
            raise ValueError("repulsion_cap 与 repulsion_weight 必须为非负数")
        if max_depth is not None and max_depth < 1:
            raise ValueError(f"max_depth 必须大于等于 1，实际为 {max_depth}")

        self.hill_lead = int(hill_lead)
        self.food_match_radius = int(food_match_radius)
        self.guard_radius = int(guard_radius)
        self.hill_alert_radius = int(hill_alert_radius)
        self.min_garrison_allies = int(min_garrison_allies)
        self.explore_horizon = int(explore_horizon)
        self.repulsion_radius = int(repulsion_radius)
        self.repulsion_cap = float(repulsion_cap)
        self.repulsion_weight = float(repulsion_weight)
        self.max_depth = int(max_depth) if max_depth is not None else None

        self.stall_counters: dict[int, int] = {}
        self._turn_telemetry: list[TelemetryRecord] = []
        self._last_ant_tasks: dict[int, TaskState] = {}
        self._cached_width_grids: dict[tuple[tuple[int, int], bytes], np.ndarray] = {}

    def reset_stall_counters(self) -> None:
        self.stall_counters.clear()

    def reset(self) -> None:
        self.reset_stall_counters()
        self._turn_telemetry.clear()
        self._last_ant_tasks.clear()

    def export_turn_telemetry(self) -> list[TelemetryRecord]:
        return list(self._turn_telemetry)

    def get_last_tasks(self) -> dict[int, TaskState]:
        return dict(self._last_ant_tasks)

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

    def _build_d4_cell_signature(
        self,
        board_u8: np.ndarray,
        r: int,
        c: int,
        rows: int,
        cols: int,
        radius: int = LOCAL_RF_RADIUS,
    ) -> tuple[int, int]:
        # 对以 (r, c) 为中心的局部 (2R+1)x(2R+1) 环面切片计算 D4 规范最小哈希及最优变换索引，
        # 采用纯 NumPy 切片替代 np.rot90/fliplr 消除百万次函数分派开销，保证严格 D4 等变性。
        dr = np.arange(-radius, radius + 1, dtype=np.int32)
        dc = np.arange(-radius, radius + 1, dtype=np.int32)
        patch = board_u8[np.ix_((r + dr) % rows, (c + dc) % cols)]
        p_flip = patch[:, ::-1]
        views = (
            patch,
            patch.T[::-1, :],
            patch[::-1, ::-1],
            patch.T[:, ::-1],
            p_flip,
            p_flip.T[::-1, :],
            p_flip[::-1, ::-1],
            p_flip.T[:, ::-1],
        )

        best_hash: int | None = None
        best_t = 0
        for t_idx, view in enumerate(views):
            digest = hashlib.blake2b(np.ascontiguousarray(view).tobytes(), digest_size=8).digest()
            h_val = int.from_bytes(digest, "little")
            if best_hash is None or h_val < best_hash:
                best_hash = h_val
                best_t = t_idx
        assert best_hash is not None
        return best_hash, best_t

    def _d4_tie_break_actions(
        self,
        tied_actions: list[int],
        d4_sig_cache: dict[tuple[int, int], tuple[int, int]],
        board_u8: np.ndarray,
        ar: int,
        ac: int,
        rows: int,
        cols: int,
    ) -> list[int]:
        if len(tied_actions) <= 1:
            return tied_actions
        sig = d4_sig_cache.get((ar, ac))
        if sig is None:
            sig = self._build_d4_cell_signature(board_u8, ar, ac, rows, cols)
            d4_sig_cache[(ar, ac)] = sig
        _, t_idx = sig
        perm = _D4_ACTION_PERM[t_idx]
        return sorted(tied_actions, key=lambda act: int(perm[act]))

    def _compute_local_food_matching(
        self,
        candidate_ants: list[int],
        visible_food: list[tuple[int, int]],
        mem_food: list[tuple[int, int]],
        ant_positions: list[tuple[int, int]],
        water_bool: np.ndarray,
        food_mask: np.ndarray,
        passable_known: np.ndarray,
        board_u8: np.ndarray,
        d4_sig_cache: dict[tuple[int, int], tuple[int, int]],
        rows: int,
        cols: int,
    ) -> tuple[
        dict[int, tuple[int, int]],
        dict[int, tuple[int, int]],
        dict[int, tuple[np.ndarray, FieldMetadata]],
        set[tuple[int, int]],
    ]:
        if not candidate_ants or (not visible_food and not mem_food):
            return {}, {}, {}, set()

        # 分别提取可见食物与记忆食物（严格排除记忆食物格本身）的合法采集位，并保持确定性顺序
        g_vis_mask = extract_food_gathering_points(visible_food, water_bool, rows, cols)
        g_mem_mask = _extract_memory_food_gathering_points_clean(
            mem_food, water_bool, food_mask, g_vis_mask, rows, cols
        )

        # 建立食物坐标到采集位列表的映射，仅保留位于 passable_known 且距候选蚂蚁 <= R_food 的食物
        food_list = [(f, False) for f in visible_food] + [(f, True) for f in mem_food]
        num_foods = len(food_list)
        gathering_positions: list[tuple[int, int]] = []
        gather_map: dict[tuple[int, int], int] = {}
        food_to_gather: list[list[int]] = [[] for _ in range(num_foods)]

        for f_idx, ((fr, fc), is_mem) in enumerate(food_list):
            valid_g_mask = g_mem_mask if is_mem else g_vis_mask
            for dr, dc in DELTAS:
                nr, nc = (fr + dr) % rows, (fc + dc) % cols
                if valid_g_mask[nr, nc] and passable_known[nr, nc]:
                    coord = (nr, nc)
                    if coord not in gather_map:
                        gather_map[coord] = len(gathering_positions)
                        gathering_positions.append(coord)
                    food_to_gather[f_idx].append(gather_map[coord])

        if not gathering_positions:
            return {}, {}, {}, set()

        cand_positions = [ant_positions[i] for i in candidate_ants]
        cost_matrix = compute_cost_matrix_bitmask(
            ant_positions=cand_positions,
            gathering_positions=gathering_positions,
            passable_mask=passable_known,
            rows=rows,
            cols=cols,
            max_depth=self.food_match_radius,
        )

        # 为每只蚂蚁与每颗食物寻找半径 <= food_match_radius 内的最优采集位 g*，并采用 D4 规范哈希打破等距平局
        best_pair: dict[tuple[int, int], tuple[int, int, int, int, int]] = {}
        retained_foods_set: set[int] = set()
        for local_a, global_a in enumerate(candidate_ants):
            for f_idx, (_f_coord, is_mem) in enumerate(food_list):
                g_indices = food_to_gather[f_idx]
                if not g_indices:
                    continue
                best_entry: tuple[int, int, int, int, int] | None = None
                for g_idx in g_indices:
                    d_val = int(cost_matrix[local_a, g_idx])
                    if d_val > self.food_match_radius or d_val >= int(FAR):
                        continue
                    gr, gc = gathering_positions[g_idx]
                    g_sig = d4_sig_cache.get((gr, gc))
                    if g_sig is None:
                        g_sig = self._build_d4_cell_signature(board_u8, gr, gc, rows, cols)
                        d4_sig_cache[(gr, gc)] = g_sig
                    # 可见食物优先于记忆食物（仅加 +2 软偏置以保持近处记忆食物可被拾取）
                    eff_cost = d_val + (2 if is_mem else 0)
                    cand_key = (eff_cost, d_val, 1 if is_mem else 0, g_sig[0], g_idx)
                    if best_entry is None or cand_key < best_entry:
                        best_entry = cand_key
                if best_entry is not None:
                    best_pair[(local_a, f_idx)] = best_entry
                    retained_foods_set.add(f_idx)

        if not best_pair:
            return {}, {}, {}, set()

        # 局部 Gale-Shapley 稳定匹配（1 蚁 <-> 1 食物，全由 31x31 感受野内相对距离与 D4 哈希决定）
        retained_foods = sorted(retained_foods_set)
        ant_prefs: dict[int, list[tuple[int, int, int, int, int]]] = {}
        food_ranks: dict[int, dict[int, tuple[int, int]]] = {f_idx: {} for f_idx in retained_foods}

        for local_a, global_a in enumerate(candidate_ants):
            ar, ac = ant_positions[global_a]
            a_sig = d4_sig_cache.get((ar, ac))
            if a_sig is None:
                a_sig = self._build_d4_cell_signature(board_u8, ar, ac, rows, cols)
                d4_sig_cache[(ar, ac)] = a_sig
            prefs: list[tuple[int, int, int, int, int]] = []
            for f_idx in retained_foods:
                entry = best_pair.get((local_a, f_idx))
                if entry is None:
                    continue
                eff_cost, d_val, is_mem_i, g_hash, _g_idx = entry
                prefs.append((eff_cost, d_val, is_mem_i, g_hash, f_idx))
                food_ranks[f_idx][local_a] = (d_val, a_sig[0])
            if prefs:
                prefs.sort()
                ant_prefs[local_a] = prefs

        next_prop: dict[int, int] = {a: 0 for a in ant_prefs}
        free_ants: deque[int] = deque(sorted(ant_prefs.keys(), key=lambda a: d4_sig_cache[ant_positions[candidate_ants[a]]][0]))
        food_held_ant: dict[int, int] = {}

        while free_ants:
            la = free_ants.popleft()
            prefs = ant_prefs[la]
            p_idx = next_prop[la]
            if p_idx >= len(prefs):
                continue
            f_idx = prefs[p_idx][4]
            next_prop[la] = p_idx + 1

            cur_holder = food_held_ant.get(f_idx)
            if cur_holder is None:
                food_held_ant[f_idx] = la
            elif food_ranks[f_idx][la] < food_ranks[f_idx][cur_holder]:
                food_held_ant[f_idx] = la
                if next_prop[cur_holder] < len(ant_prefs[cur_holder]):
                    free_ants.append(cur_holder)
            else:
                if next_prop[la] < len(ant_prefs[la]):
                    free_ants.append(la)

        winning: list[tuple[int, int, int, int]] = []
        claimed_foods: set[tuple[int, int]] = set()
        for f_idx, la in sorted(food_held_ant.items()):
            g_idx = best_pair[(la, f_idx)][4]
            d_val = best_pair[(la, f_idx)][1]
            winning.append((candidate_ants[la], g_idx, f_idx, d_val))
            claimed_foods.add(food_list[f_idx][0])

        if not winning:
            return {}, {}, {}, set()

        unique_g = sorted({g_idx for _, g_idx, _, _ in winning})
        targets = [gathering_positions[g] for g in unique_g]
        max_d = max((d for _, _, _, d in winning), default=1)
        fields = compute_batch_torus_geodesics(
            targets,
            passable_known,
            rows,
            cols,
            max_depth=min(self.food_match_radius + 1, max(max_d + 1, 1)),
        )
        g_to_field = {g: fields[k] for k, g in enumerate(unique_g)}

        bound_target: dict[int, tuple[int, int]] = {}
        bound_food: dict[int, tuple[int, int]] = {}
        ant_fields: dict[int, tuple[np.ndarray, FieldMetadata]] = {}
        for global_a, g_idx, f_idx, _ in winning:
            bound_target[global_a] = gathering_positions[g_idx]
            f_coord, is_mem = food_list[f_idx]
            bound_food[global_a] = f_coord
            st = SOURCE_FOOD_MEMORY if is_mem else SOURCE_FOOD_VISIBLE
            meta = FieldMetadata(
                frontier_size=1,
                frontier_nonempty_at_limit=False,
                source_grid=np.full((rows, cols), st, dtype=np.int32),
            )
            ant_fields[global_a] = (g_to_field[g_idx], meta)

        return bound_target, bound_food, ant_fields, claimed_foods

    def _compute_repulsion(
        self,
        cell_r: int,
        cell_c: int,
        self_idx: int,
        ant_positions: list[tuple[int, int]],
        passable_known: np.ndarray,
        rows: int,
        cols: int,
    ) -> float:
        r_lim = self.repulsion_radius
        max_d = r_lim - 1
        if max_d < 0 or self.repulsion_weight <= 0.0 or self.repulsion_cap <= 0.0:
            return 0.0

        dist_local: dict[tuple[int, int], int] = {(cell_r, cell_c): 0}
        queue: deque[tuple[int, int, int]] = deque([(cell_r, cell_c, 0)])
        while queue:
            cr, cc, cd = queue.popleft()
            if cd >= max_d:
                continue
            nd = cd + 1
            for dr, dc in DELTAS:
                nr, nc = (cr + dr) % rows, (cc + dc) % cols
                if passable_known[nr, nc] and (nr, nc) not in dist_local:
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

    def _bridge_frontier_toward_targets(
        self,
        targets: list[tuple[int, int]],
        g_frontier: np.ndarray,
        passable_known: np.ndarray,
        rows: int,
        cols: int,
    ) -> np.ndarray:
        # 当合法记忆坐标（如无状态单帧调用传入的迷雾敌丘/食物）在当前 explored_mask 中尚未连通时，
        # 严格只在 passable_known 内从距离目标最近的探索前沿格发起波前，杜绝迷雾通行泄漏。
        if not targets or not g_frontier.any():
            return np.full((rows, cols), FAR, dtype=np.int32)
        fr_coords = np.argwhere(g_frontier)
        best_lvl = np.full((rows, cols), FAR, dtype=np.int32)
        sources: dict[int, np.ndarray] = {}
        min_d = min(
            _torus_manhattan((int(r), int(c)), tgt, rows, cols)
            for r, c in fr_coords
            for tgt in targets
        )
        for r, c in fr_coords:
            ri, ci = int(r), int(c)
            d_tgt = min(_torus_manhattan((ri, ci), tgt, rows, cols) for tgt in targets)
            lvl = max(0, d_tgt - min_d)
            if lvl <= 8:
                if lvl not in sources:
                    sources[lvl] = np.zeros((rows, cols), dtype=bool)
                sources[lvl][ri, ci] = True
            best_lvl[ri, ci] = d_tgt
        if not sources:
            return np.full((rows, cols), FAR, dtype=np.int32)
        return compute_geodesic_potential_field(
            sources=sources,
            passable_mask=passable_known,
            rows=rows,
            cols=cols,
            max_depth=self.max_depth,
            return_meta=False,
        )

    def _evaluate_combat_candidates(
        self,
        ant_idx: int,
        ar: int,
        ac: int,
        cur_d: int,
        on_own_hill: bool,
        adj_occ_hill: bool,
        at_bound: bool,
        task: TaskState,
        near_own_hill: bool,
        hold_staging: bool,
        local_foes: list[int],
        min_cur_foe_d2: int,
        nbr_allies: list[int],
        foes: list[tuple[int, int]],
        foe_reach: list[list[tuple[int, int]]],
        foe_cluster_sz: list[int],
        ally_reach: list[list[tuple[int, int]]],
        ant_positions: list[tuple[int, int]],
        dist_field: np.ndarray,
        dist_hill: np.ndarray,
        water_known: np.ndarray,
        food_mask: np.ndarray,
        friendly_hills_set: set[tuple[int, int]],
        enemy_hills: set[tuple[int, int]],
        d4_sig_cache: dict[tuple[int, int], tuple[int, int]],
        board_u8: np.ndarray,
        rows: int,
        cols: int,
        rejections: dict[int, str],
        committed_dests: list[tuple[int, int]] | None = None,
    ) -> tuple[list[int], int]:
        # 评估局部交战各候选步的安全等级；Pass 1 允许局部人数占优时以友军可达集试探协同推进，
        # Pass 2 仅采信队友在 Pass 1 中已实际承诺的前压落点，彻底杜绝幻觉支援导致的 1vN 送死。
        scored_moves: list[tuple[int, int, float, int, int]] = []
        top_tier_by_move: dict[int, int] = {}

        for k in (0, 1, 2, 3, HOLD):
            if k == HOLD:
                nr, nc = ar, ac
            else:
                dr, dc = DELTAS[k]
                nr, nc = (ar + dr) % rows, (ac + dc) % cols
                if water_known[nr, nc]:
                    rejections[k] = RejectionCode.WATER.value
                    continue
                if food_mask[nr, nc]:
                    rejections[k] = RejectionCode.FOOD.value
                    continue

            nd = int(dist_field[nr, nc])
            allies_near_dest = 1 + sum(
                1 for j in nbr_allies
                if _torus_dist2(nr, nc, ant_positions[j][0], ant_positions[j][1], rows, cols) <= 25
            )
            foes_near_dest = sum(
                1 for fi in local_foes
                if _torus_dist2(nr, nc, foes[fi][0], foes[fi][1], rows, cols) <= 36
            )
            has_local_sup = allies_near_dest > foes_near_dest

            threat_foes: list[int] = []
            static_foes_cnt = 0
            worst_sup_curr = 999
            worst_sup_step = 999
            min_threat_d2 = 999

            for fi in local_foes:
                fr, fc = foes[fi]
                hitting_steps = [
                    (fr2, fc2)
                    for fr2, fc2 in foe_reach[fi]
                    if _torus_dist2(nr, nc, fr2, fc2, rows, cols) <= ATTACK_RADIUS2
                ]
                if not hitting_steps:
                    continue
                threat_foes.append(fi)
                fd2 = _torus_dist2(nr, nc, fr, fc, rows, cols)
                if fd2 <= ATTACK_RADIUS2:
                    static_foes_cnt += 1
                if fd2 < min_threat_d2:
                    min_threat_d2 = fd2

                allow_flank = (
                    committed_dests is None
                    and (
                        ((foe_cluster_sz[fi] == 1) and (len(threat_foes) == 1) and (len(local_foes) == 1))
                        or has_local_sup
                    )
                )
                min_step_for_fi = 999
                for fr2, fc2 in hitting_steps:
                    sc_step = 1
                    if committed_dests is not None:
                        for j in nbr_allies:
                            jr2, jc2 = committed_dests[j]
                            if _torus_dist2(jr2, jc2, fr2, fc2, rows, cols) <= ATTACK_RADIUS2:
                                sc_step += 1
                    elif allow_flank:
                        for j in nbr_allies:
                            if any(_torus_dist2(jr2, jc2, fr2, fc2, rows, cols) <= ATTACK_RADIUS2 for jr2, jc2 in ally_reach[j]):
                                sc_step += 1
                    else:
                        for j in nbr_allies:
                            jr, jc = ant_positions[j]
                            if _torus_dist2(jr, jc, fr2, fc2, rows, cols) <= ATTACK_RADIUS2:
                                sc_step += 1
                    if sc_step < min_step_for_fi:
                        min_step_for_fi = sc_step

                if committed_dests is not None:
                    cur_sup = 1 if fd2 <= ATTACK_RADIUS2 else 0
                    for j in nbr_allies:
                        jr2, jc2 = committed_dests[j]
                        if _torus_dist2(jr2, jc2, fr, fc, rows, cols) <= ATTACK_RADIUS2:
                            cur_sup += 1
                    # 仅对孤立单敌允许以承诺位合力击杀与敌逃逸下限结合评估
                    if foe_cluster_sz[fi] == 1 and len(local_foes) == 1:
                        sup_c = max(cur_sup, min_step_for_fi)
                    else:
                        sup_c = min(cur_sup, min_step_for_fi) if fd2 <= ATTACK_RADIUS2 else min_step_for_fi
                elif allow_flank:
                    cur_flank = 1 if fd2 <= ATTACK_RADIUS2 else 0
                    for j in nbr_allies:
                        if any(_torus_dist2(jr2, jc2, fr, fc, rows, cols) <= ATTACK_RADIUS2 for jr2, jc2 in ally_reach[j]):
                            cur_flank += 1
                    if foe_cluster_sz[fi] == 1 and len(local_foes) == 1:
                        sup_c = max(cur_flank, min_step_for_fi)
                    else:
                        sup_c = min(cur_flank, min_step_for_fi) if fd2 <= ATTACK_RADIUS2 else min_step_for_fi
                else:
                    sup_c = min_step_for_fi

                if sup_c < worst_sup_curr:
                    worst_sup_curr = sup_c
                if min_step_for_fi < worst_sup_step:
                    worst_sup_step = min_step_for_fi

            my_threat = len(threat_foes)
            is_raze = (nr, nc) in enemy_hills
            is_hold = 1 if k == HOLD else 0
            own_hill_pen = (
                2
                if (on_own_hill and is_hold)
                else (1 if ((not on_own_hill) and (nr, nc) in friendly_hills_set) else 0)
            )
            blocked_staging = hold_staging and (not on_own_hill) and dist_hill[nr, nc] < 7

            if my_threat == 0:
                step_onto_own = (not on_own_hill) and ((nr, nc) in friendly_hills_set)
                if is_raze:
                    tier = -1
                    tie1 = float(nd)
                elif at_bound and k == HOLD:
                    tier = 1
                    tie1 = float(nd)
                elif step_onto_own:
                    tier = 5
                    tie1 = float(nd)
                elif (nd < cur_d) and not blocked_staging:
                    tier = 1
                    tie1 = float(nd)
                elif (nd == cur_d and k != HOLD) and not blocked_staging:
                    tier = 2
                    tie1 = float(nd)
                elif (k != HOLD) and adj_occ_hill:
                    tier = 2
                    tie1 = float(nd)
                elif (k == HOLD) and (not on_own_hill) and (not adj_occ_hill):
                    tier = 3
                    tie1 = float(nd)
                elif (k != HOLD) and not blocked_staging:
                    tier = 3
                    tie1 = float(nd)
                else:
                    tier = 8 if on_own_hill else 4
                    tie1 = float(nd)
            else:
                if is_raze and worst_sup_curr > my_threat:
                    tier = -1
                    tie1 = float(nd)
                elif (
                    worst_sup_curr > my_threat
                    and worst_sup_step >= my_threat
                    and allies_near_dest > foes_near_dest
                    and k != HOLD
                    and nd <= cur_d + 1
                    and not blocked_staging
                ):
                    tier = 0
                    tie1 = float(min_threat_d2 * 10 + nd)
                elif worst_sup_curr > my_threat and k != HOLD and not blocked_staging:
                    tier = 2
                    tie1 = float(nd)
                elif worst_sup_curr == my_threat:
                    if near_own_hill and task == TaskState.FORTIFY and k != HOLD and nd < cur_d and not is_raze:
                        tier = 2
                        tie1 = float(nd)
                    elif on_own_hill and k != HOLD:
                        tier = 5
                        tie1 = float(-min_threat_d2 * 10 + nd)
                    elif static_foes_cnt == 0:
                        tier = 4
                        tie1 = float(-min_threat_d2 * 10 + nd)
                    else:
                        tier = 8 if (on_own_hill and is_hold) else 5
                        tie1 = float(-min_threat_d2 * 10 + nd)
                else:
                    in_static_death = static_foes_cnt >= max(1, worst_sup_curr)
                    if on_own_hill and is_hold:
                        tier = 9
                    elif in_static_death:
                        tier = 8
                    elif k == HOLD or min_threat_d2 >= min_cur_foe_d2:
                        tier = 6
                    else:
                        tier = 7
                    tie1 = float(-min_threat_d2 * 100 + nd)

            scored_moves.append((tier, own_hill_pen, tie1, is_hold, k))
            top_tier_by_move[k] = tier

        scored_moves.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
        cand_seq = self._group_and_d4_sort_combat(
            scored_moves, d4_sig_cache, board_u8, ar, ac, rows, cols
        )
        if HOLD not in cand_seq:
            cand_seq.append(HOLD)
        return cand_seq, top_tier_by_move.get(cand_seq[0], 9)

    def orders(
        self,
        obs: dict,
        water: np.ndarray,
        seen: np.ndarray,
        memory: dict | None = None,
        explored: np.ndarray | None = None,
        collect_telemetry: bool = False,
        stall_counters: dict[int, int] | None = None,
        fair_mode: bool = False,
    ) -> np.ndarray:
        if "size" in obs:
            rows, cols = int(obs["size"][0]), int(obs["size"][1])
        else:
            rows, cols = int(water.shape[0]), int(water.shape[1])
        mine = obs.get("mine")
        if not mine:
            self._turn_telemetry = []
            self._last_ant_tasks = {}
            return np.zeros(0, dtype=np.int64)

        total_ants = len(mine)
        ant_positions: list[tuple[int, int]] = [(int(m[0]), int(m[1])) for m in mine]
        water_bool = np.asarray(water, dtype=bool)
        seen_bool = np.asarray(seen, dtype=bool)

        # Stage 0: 严格隔离当前可见域与累计探索域，确保所有测地计算均仅在 passable_known 上扩展
        vis_obs = obs.get("vis")
        if isinstance(vis_obs, dict) and "rle" in vis_obs:
            vis_raw = Board(rows, cols).rle(vis_obs["rle"]).astype(bool)
            current_vis = vis_raw if vis_raw.any() else (seen_bool & (~water_bool))
        else:
            current_vis = seen_bool & (~water_bool)

        if explored is None:
            explored_mask = seen_bool | current_vis
        else:
            explored_mask = np.asarray(explored, dtype=bool) | seen_bool | current_vis

        # 严禁读取未探索迷雾内的任何水体信息，确保绝对零迷雾泄漏
        water_known = water_bool & explored_mask

        visible_food: list[tuple[int, int]] = []
        visible_food_set: set[tuple[int, int]] = set()
        for f in obs.get("food", []):
            fr, fc = int(f[0]), int(f[1])
            if 0 <= fr < rows and 0 <= fc < cols and current_vis[fr, fc] and (fr, fc) not in visible_food_set:
                visible_food_set.add((fr, fc))
                visible_food.append((fr, fc))

        mem_food: list[tuple[int, int]] = []
        mem_food_set: set[tuple[int, int]] = set()
        if memory:
            for item in memory.get("food_seen", ()):
                fr, fc = int(item[0]), int(item[1])
                coord = (fr, fc)
                if (
                    0 <= fr < rows
                    and 0 <= fc < cols
                    and (not current_vis[fr, fc])
                    and (not water_known[fr, fc])
                    and coord not in visible_food_set
                    and coord not in mem_food_set
                ):
                    mem_food_set.add(coord)
                    mem_food.append(coord)

        food_mask = np.zeros((rows, cols), dtype=bool)
        for fr, fc in visible_food:
            food_mask[fr, fc] = True

        # 严格零迷雾泄漏的可通行掩码：仅限已探索、非已知水域且非可见食物的格子
        passable_known = explored_mask & (~water_known) & (~food_mask)

        friendly_hills_set: set[tuple[int, int]] = set()
        vis_enemy_hills: set[tuple[int, int]] = set()
        for h in obs.get("hills", []):
            if len(h) >= 3:
                hc = (int(h[0]), int(h[1]))
                if 0 <= hc[0] < rows and 0 <= hc[1] < cols:
                    if int(h[2]) == 0:
                        friendly_hills_set.add(hc)
                    elif current_vis[hc[0], hc[1]]:
                        vis_enemy_hills.add(hc)

        mem_enemy_hills: set[tuple[int, int]] = set()
        if memory:
            for item in memory.get("hill_foe_seen", ()):
                hr, hc = int(item[0]), int(item[1])
                if (
                    0 <= hr < rows
                    and 0 <= hc < cols
                    and (not current_vis[hr, hc])
                    and (not water_known[hr, hc])
                ):
                    mem_enemy_hills.add((hr, hc))
        enemy_hills = vis_enemy_hills | mem_enemy_hills

        foes: list[tuple[int, int]] = [
            (int(f[0]), int(f[1]))
            for f in obs.get("foes", [])
            if 0 <= int(f[0]) < rows and 0 <= int(f[1]) < cols and current_vis[int(f[0]), int(f[1])]
        ]

        # 构造局部 8-bit 棋盘状态表以供惰性 D4 规范哈希使用（严禁写入未探索格的 water_bool）
        board_u8 = np.zeros((rows, cols), dtype=np.uint8)
        for ar, ac in ant_positions:
            board_u8[ar, ac] |= 1
        for fr, fc in foes:
            board_u8[fr, fc] |= 2
        board_u8[food_mask] |= 4
        board_u8[water_known] |= 8
        for hr, hc in friendly_hills_set:
            board_u8[hr, hc] |= 16
        for hr, hc in enemy_hills:
            board_u8[hr, hc] |= 32
        board_u8[explored_mask] |= 64
        for fr, fc in mem_food:
            board_u8[fr, fc] |= 128

        d4_sig_cache: dict[tuple[int, int], tuple[int, int]] = {}

        # Stage 1: 合法前沿场与敌丘势能场（严格基于 passable_known，无迷雾泄漏）
        g_frontier = extract_exploration_frontier(explored_mask, water_known, rows, cols, food_mask)
        source_grid_frontier = np.zeros((rows, cols), dtype=np.int32)
        if g_frontier.any():
            source_grid_frontier[g_frontier] = SOURCE_FRONTIER_UNSEEN
            dist_frontier, meta_frontier = compute_geodesic_potential_field(
                sources={0: g_frontier},
                passable_mask=passable_known,
                rows=rows,
                cols=cols,
                max_depth=self.max_depth,
                return_meta=True,
                source_grid=source_grid_frontier,
                initial_source_type=SOURCE_FRONTIER_UNSEEN,
            )
        else:
            dist_frontier = np.full((rows, cols), FAR, dtype=np.int32)
            meta_frontier = self._empty_field_meta(rows, cols)

        # 对局部多敌丘根据局部可见敌方守军数施加轻量级偏置（0..3），引导自然集中打击薄弱敌丘
        hills_sources: dict[int, np.ndarray] = {}
        source_grid_hill = np.zeros((rows, cols), dtype=np.int32)
        if enemy_hills:
            for hr, hc in enemy_hills:
                if passable_known[hr, hc]:
                    foe_defs = sum(
                        1 for fr, fc in foes if _torus_dist2(fr, fc, hr, hc, rows, cols) <= 25
                    )
                    lvl = min(3, foe_defs) if current_vis[hr, hc] else 0
                    if lvl not in hills_sources:
                        hills_sources[lvl] = np.zeros((rows, cols), dtype=bool)
                    hills_sources[lvl][hr, hc] = True
                    source_grid_hill[hr, hc] = SOURCE_HILL_FOE
        if hills_sources:
            dist_hill, meta_hill = compute_geodesic_potential_field(
                sources=hills_sources,
                passable_mask=passable_known,
                rows=rows,
                cols=cols,
                max_depth=self.max_depth,
                return_meta=True,
                source_grid=source_grid_hill,
                initial_source_type=SOURCE_HILL_FOE,
            )
        else:
            dist_hill = np.full((rows, cols), FAR, dtype=np.int32)
            meta_hill = self._empty_field_meta(rows, cols)

        # 若记忆敌丘在单帧无状态调用中尚未连通至己方蚂蚁，经 passable_known 内最近前沿牵引，绝不穿透迷雾
        if enemy_hills and any(dist_hill[ar, ac] >= FAR for ar, ac in ant_positions):
            bridge_hill = self._bridge_frontier_toward_targets(
                sorted(enemy_hills), g_frontier, passable_known, rows, cols
            )
            dist_hill = np.minimum(dist_hill, bridge_hill)

        # 基地前线掩码：敌丘及敌丘 8 格警戒圈内的敌蚁，用于集火清扫敌方守军
        frontline_mask = np.zeros((rows, cols), dtype=bool)
        for hr, hc in enemy_hills:
            if passable_known[hr, hc]:
                frontline_mask[hr, hc] = True
        for fr, fc in foes:
            if passable_known[fr, fc] and dist_hill[fr, fc] <= 8:
                frontline_mask[fr, fc] = True
        if frontline_mask.any():
            dist_frontline = compute_geodesic_potential_field(
                sources={0: frontline_mask},
                passable_mask=passable_known,
                rows=rows,
                cols=cols,
                max_depth=self.max_depth,
                return_meta=False,
            )
        else:
            dist_frontline = dist_hill

        # Stage 2: 逐蚁丘独立外环守备与局部威胁拦截（R <= 10，绝不跨图抽调或站丘阻塞）
        defense_ants: set[int] = set()
        ant_dist_map: dict[int, tuple[np.ndarray, FieldMetadata]] = {}
        ant_tasks: dict[int, TaskState] = {}

        if friendly_hills_set:
            # 按威胁紧迫度排序：受威胁越多、最近敌蚁越近的己方蚁丘优先获得就近蚂蚁分配
            hill_evals: list[tuple[int, int, int, tuple[int, int], np.ndarray, list[tuple[int, int]], list[int]]] = []
            for hr, hc in friendly_hills_set:
                if not passable_known[hr, hc]:
                    continue
                hill_src = np.zeros((rows, cols), dtype=bool)
                hill_src[hr, hc] = True
                d_from_h = compute_geodesic_potential_field(
                    sources={0: hill_src},
                    passable_mask=passable_known,
                    rows=rows,
                    cols=cols,
                    max_depth=self.hill_alert_radius + 2,
                    return_meta=False,
                )
                near_foes = [
                    (fr, fc)
                    for fr, fc in foes
                    if d_from_h[fr, fc] <= self.hill_alert_radius or _torus_dist2(fr, fc, hr, hc, rows, cols) <= 81
                ]
                local_allies = [
                    idx_a
                    for idx_a, (ar, ac) in enumerate(ant_positions)
                    if d_from_h[ar, ac] <= self.hill_alert_radius
                ]
                min_foe_d = min((int(d_from_h[fr, fc]) for fr, fc in near_foes), default=999)
                h_sig = self._build_d4_cell_signature(board_u8, hr, hc, rows, cols)[0]
                hill_evals.append((-len(near_foes), min_foe_d, h_sig, (hr, hc), d_from_h, near_foes, local_allies))

            hill_evals.sort(key=lambda item: (item[0], item[1], item[2]))
            for _neg_nf, _min_fd, _hsig, (hr, hc), d_from_h, near_foes, local_allies in hill_evals:
                avail = [idx_a for idx_a in local_allies if idx_a not in defense_ants]
                if not avail:
                    continue
                # 仅在局部存在足够多蚂蚁时保留和平哨兵，避免开局前几回合耽误采食；一旦有敌蚁逼近立即按 local_foes + 1 拦截
                if near_foes:
                    critical_foes = [(fr, fc) for fr, fc in near_foes if int(d_from_h[fr, fc]) <= 5]
                    close_foes = [(fr, fc) for fr, fc in near_foes if int(d_from_h[fr, fc]) <= 7]
                    if critical_foes:
                        target_foes = critical_foes
                        needed = min(len(avail), len(critical_foes) + 1)
                    elif close_foes:
                        target_foes = close_foes
                        # 中近距威胁最多调动 min(close_foes + 1, 4) 名守卫，防止大团战时把一半人口锁死在基地里断经济
                        needed = min(len(avail), len(close_foes) + 1, 4)
                    else:
                        target_foes = []
                        # 仅远端警戒圈 (d in 8..10) 有敌活动：最多留 2 名外环哨兵，绝不锁死 25 只蚂蚁导致断产
                        needed = min(len(avail), 2, len(near_foes))

                    avail.sort(
                        key=lambda idx_a: (
                            0 if (critical_foes or not any(((ant_positions[idx_a][0] + dr) % rows, (ant_positions[idx_a][1] + dc) % cols) in visible_food_set for dr, dc in DELTAS)) else 1,
                            int(d_from_h[ant_positions[idx_a]]),
                            self._build_d4_cell_signature(
                                board_u8, ant_positions[idx_a][0], ant_positions[idx_a][1], rows, cols
                            )[0],
                        )
                    )
                    chosen = avail[:needed]
                    intercept_mask = np.zeros((rows, cols), dtype=bool)
                    for fr, fc in target_foes:
                        if passable_known[fr, fc] and (fr, fc) not in friendly_hills_set:
                            intercept_mask[fr, fc] = True
                        else:
                            for dr, dc in DELTAS:
                                nr, nc = (fr + dr) % rows, (fc + dc) % cols
                                if passable_known[nr, nc] and (nr, nc) not in friendly_hills_set:
                                    intercept_mask[nr, nc] = True
                    if not intercept_mask.any():
                        shield_mask = (d_from_h == 2) & passable_known
                        if shield_mask.any():
                            intercept_mask |= shield_mask
                    if not intercept_mask.any():
                        for dr, dc in DELTAS:
                            nr, nc = (hr + dr) % rows, (hc + dc) % cols
                            if passable_known[nr, nc] and (nr, nc) not in friendly_hills_set:
                                intercept_mask[nr, nc] = True
                    if intercept_mask.any():
                        d_int, m_int = compute_geodesic_potential_field(
                            sources={0: intercept_mask},
                            passable_mask=passable_known,
                            rows=rows,
                            cols=cols,
                            max_depth=self.hill_alert_radius + 4,
                            return_meta=True,
                            source_grid=np.zeros((rows, cols), dtype=np.int32),
                        )
                        for idx_a in chosen:
                            if d_int[ant_positions[idx_a]] < FAR:
                                defense_ants.add(idx_a)
                                ant_tasks[idx_a] = TaskState.FORTIFY
                                ant_dist_map[idx_a] = (d_int, m_int)
                elif len(local_allies) >= self.min_garrison_allies:
                    # 和平期外环驻防：每座蚁丘独立保持 1 名 d in {1, 2} 哨兵（优先停在 d=2 外环避免堵住 d=1 出兵口）
                    near_r8 = [
                        idx_a for idx_a in avail if d_from_h[ant_positions[idx_a]] <= self.guard_radius
                    ]
                    if near_r8:
                        # 若周边 2 格内已有邻接食物待拾取，优先不拉采食手当哨兵
                        def _garrison_key(idx_a: int) -> tuple[int, int, int]:
                            ar, ac = ant_positions[idx_a]
                            d_h = int(d_from_h[ar, ac])
                            # 在已有 d in {1, 2} 蚂蚁时优先留用它，否则找最近但非刚出生在丘上的蚂蚁
                            on_h = 1 if (ar, ac) == (hr, hc) else 0
                            adj_fd = 1 if any(((ar + dr) % rows, (ac + dc) % cols) in visible_food_set for dr, dc in DELTAS) else 0
                            pref_d = 0 if d_h == 2 else (1 if d_h == 1 else d_h)
                            a_sig = d4_sig_cache.get((ar, ac))
                            if a_sig is None:
                                a_sig = self._build_d4_cell_signature(board_u8, ar, ac, rows, cols)
                                d4_sig_cache[(ar, ac)] = a_sig
                            return (on_h, adj_fd, pref_d * 100 + (a_sig[0] % 97))

                        near_r8.sort(key=_garrison_key)
                        guard_idx = near_r8[0]
                        ring_mask = (d_from_h == 2) & passable_known
                        if not ring_mask.any():
                            ring_mask = (d_from_h == 1) & passable_known
                        if ring_mask.any():
                            d_ring, m_ring = compute_geodesic_potential_field(
                                sources={0: ring_mask},
                                passable_mask=passable_known,
                                rows=rows,
                                cols=cols,
                                max_depth=self.guard_radius + 2,
                                return_meta=True,
                                source_grid=np.zeros((rows, cols), dtype=np.int32),
                            )
                            if d_ring[ant_positions[guard_idx]] < FAR:
                                defense_ants.add(guard_idx)
                                ant_tasks[guard_idx] = TaskState.FORTIFY
                                ant_dist_map[guard_idx] = (d_ring, m_ring)

        # Stage 3: 局部有界半径（R <= 12）1对1稳定采食匹配（彻底移除 N >= 16 全局断崖门控）
        # 注：若非防卫蚂蚁正位于未设防敌丘 3 格内且周围无敌军，允许其直接抢先摧毁敌丘
        gather_candidates: list[int] = []
        opportunistic_raze_ants: set[int] = set()
        for idx_a in range(total_ants):
            if idx_a in defense_ants:
                continue
            ar, ac = ant_positions[idx_a]
            if dist_hill[ar, ac] <= 3:
                local_e = sum(1 for fr, fc in foes if _torus_dist2(ar, ac, fr, fc, rows, cols) <= 25)
                if local_e == 0:
                    opportunistic_raze_ants.add(idx_a)
                    continue
            gather_candidates.append(idx_a)

        bound_target, _bound_food, gather_fields, claimed_foods = self._compute_local_food_matching(
            candidate_ants=gather_candidates,
            visible_food=visible_food,
            mem_food=mem_food,
            ant_positions=ant_positions,
            water_bool=water_known,
            food_mask=food_mask,
            passable_known=passable_known,
            board_u8=board_u8,
            d4_sig_cache=d4_sig_cache,
            rows=rows,
            cols=cols,
        )
        for idx_a, (df_g, mf_g) in gather_fields.items():
            ant_tasks[idx_a] = TaskState.GATHER
            ant_dist_map[idx_a] = (df_g, mf_g)

        # Stage 4: 远距未被认领食物场 + 探索与局部推进分流（永不停止探索未知近处前沿）
        unclaimed_vis = [f for f in visible_food if f not in claimed_foods]
        unclaimed_mem = [f for f in mem_food if f not in claimed_foods]
        dist_food_unclaimed: np.ndarray | None = None
        meta_food_unclaimed: FieldMetadata | None = None
        if unclaimed_vis or unclaimed_mem:
            g_vis_un = extract_food_gathering_points(unclaimed_vis, water_known, rows, cols)
            g_mem_un = _extract_memory_food_gathering_points_clean(
                unclaimed_mem, water_known, food_mask, g_vis_un, rows, cols
            )
            src_un: dict[int, np.ndarray] = {}
            sg_un = np.zeros((rows, cols), dtype=np.int32)
            if g_vis_un.any():
                src_un[0] = g_vis_un
                sg_un[g_vis_un] = SOURCE_FOOD_VISIBLE
            if g_mem_un.any():
                src_un[1] = g_mem_un
                sg_un[g_mem_un & (sg_un == SOURCE_NONE)] = SOURCE_FOOD_MEMORY
            if src_un:
                dist_food_unclaimed, meta_food_unclaimed = compute_geodesic_potential_field(
                    sources=src_un,
                    passable_mask=passable_known,
                    rows=rows,
                    cols=cols,
                    max_depth=self.max_depth,
                    return_meta=True,
                    source_grid=sg_un,
                )
            if (dist_food_unclaimed is None or not (dist_food_unclaimed < FAR).any()) and (unclaimed_vis or unclaimed_mem):
                dist_food_unclaimed = self._bridge_frontier_toward_targets(
                    unclaimed_vis + unclaimed_mem, g_frontier, passable_known, rows, cols
                )
                meta_food_unclaimed = FieldMetadata(
                    frontier_size=0,
                    frontier_nonempty_at_limit=False,
                    source_grid=sg_un,
                )

        remaining_ants = [i for i in range(total_ants) if i not in defense_ants and i not in gather_fields]
        for idx_a in remaining_ants:
            if idx_a in opportunistic_raze_ants:
                ant_tasks[idx_a] = TaskState.ASSAULT
                ant_dist_map[idx_a] = (dist_hill, meta_hill)
                continue
            ar, ac = ant_positions[idx_a]
            d_f = int(dist_frontier[ar, ac])
            d_h = int(dist_hill[ar, ac])
            d_uf = int(dist_food_unclaimed[ar, ac]) if dist_food_unclaimed is not None else int(FAR)

            # 在邻近存在近处前沿（<= explore_horizon 且明显近于敌丘）时优先探索；仅当附近食品比探索远且不在 16 格近圈内才让位给探索
            if d_h >= FAR:
                if d_uf < FAR and (d_f >= FAR or (d_uf <= 16 and d_uf <= d_f + 4) or d_uf + 4 <= d_f):
                    ant_tasks[idx_a] = TaskState.GATHER
                    ant_dist_map[idx_a] = (dist_food_unclaimed, meta_food_unclaimed if meta_food_unclaimed is not None else self._empty_field_meta(rows, cols))
                elif d_f < FAR:
                    ant_tasks[idx_a] = TaskState.EXPLORE
                    ant_dist_map[idx_a] = (dist_frontier, meta_frontier)
                else:
                    ant_tasks[idx_a] = TaskState.ASSAULT
                    ant_dist_map[idx_a] = (dist_hill, meta_hill)
            else:
                if d_f < FAR and d_f <= self.explore_horizon and d_f < d_h - 4 and d_uf >= d_f:
                    ant_tasks[idx_a] = TaskState.EXPLORE
                    ant_dist_map[idx_a] = (dist_frontier, meta_frontier)
                elif d_uf < FAR and d_uf + self.hill_lead < d_h:
                    ant_tasks[idx_a] = TaskState.GATHER
                    ant_dist_map[idx_a] = (dist_food_unclaimed, meta_food_unclaimed if meta_food_unclaimed is not None else self._empty_field_meta(rows, cols))
                else:
                    ant_tasks[idx_a] = TaskState.ASSAULT
                    # 若位于敌丘附近且有守军则使用 dist_frontline 先清兵再拆丘
                    f_field = dist_frontline if d_h <= 10 and dist_frontline[ar, ac] < FAR else dist_hill
                    ant_dist_map[idx_a] = (f_field, meta_hill)

        # Stage 5: 向量化邻域预计算 + 保守静态/协同双阶段聚火交战评估 + EXP-091C 局部斥力分散
        width_grid = self._get_width_grid(water_known)
        n_foes = len(foes)
        foe_reach: list[list[tuple[int, int]]] = []
        ally_reach: list[list[tuple[int, int]]] = []
        ally_pinned: list[bool] = [False] * total_ants
        ant_arr = np.asarray(ant_positions, dtype=np.int32)
        dr_aa = np.abs(ant_arr[:, 0:1] - ant_arr[None, :, 0])
        dr_aa = np.minimum(dr_aa, rows - dr_aa)
        dc_aa = np.abs(ant_arr[:, 1:2] - ant_arr[None, :, 1])
        dc_aa = np.minimum(dc_aa, cols - dc_aa)
        d2_aa = dr_aa * dr_aa + dc_aa * dc_aa

        d2_af = np.empty((total_ants, n_foes), dtype=np.int32)
        foe_cluster_sz = [1] * n_foes
        foe_static_ally_cover = [0] * n_foes
        nearby_unpinned: list[list[int]] = [[] for _ in range(total_ants)]

        if n_foes > 0:
            foe_arr = np.asarray(foes, dtype=np.int32)
            dr_af = np.abs(ant_arr[:, 0:1] - foe_arr[None, :, 0])
            dr_af = np.minimum(dr_af, rows - dr_af)
            dc_af = np.abs(ant_arr[:, 1:2] - foe_arr[None, :, 1])
            dc_af = np.minimum(dc_af, cols - dc_af)
            d2_af = dr_af * dr_af + dc_af * dc_af

            dr_ff = np.abs(foe_arr[:, 0:1] - foe_arr[None, :, 0])
            dr_ff = np.minimum(dr_ff, rows - dr_ff)
            dc_ff = np.abs(foe_arr[:, 1:2] - foe_arr[None, :, 1])
            dc_ff = np.minimum(dc_ff, cols - dc_ff)
            d2_ff = dr_ff * dr_ff + dc_ff * dc_ff
            foe_cluster_sz = (d2_ff <= 20).sum(axis=1).tolist()

            local_a_vec = (d2_aa <= 10).sum(axis=1)
            local_f_vec = (d2_af <= 13).sum(axis=1)
            ally_pinned = (local_f_vec > local_a_vec).tolist()
            unpinned_mask = ~np.asarray(ally_pinned, dtype=bool)

            for fi, (fr, fc) in enumerate(foes):
                reach = [(fr, fc)]
                for dr, dc in DELTAS:
                    nr, nc = (fr + dr) % rows, (fc + dc) % cols
                    if not water_known[nr, nc] and not food_mask[nr, nc]:
                        reach.append((nr, nc))
                foe_reach.append(reach)
                # 严格保守的静态覆盖火数：当前位置已处于 d2 <= 5 内且未受牵制的友军数
                foe_static_ally_cover[fi] = int((unpinned_mask & (d2_af[:, fi] <= ATTACK_RADIUS2)).sum())

            for ai, (ar, ac) in enumerate(ant_positions):
                a_reach = [(ar, ac)]
                for dr, dc in DELTAS:
                    nr, nc = (ar + dr) % rows, (ac + dc) % cols
                    if not water_known[nr, nc] and not food_mask[nr, nc]:
                        a_reach.append((nr, nc))
                ally_reach.append(a_reach)
                # 仅索引距离 <= 6 格（d2 <= 36）范围内的未受牵制友军，大幅降低内层循环开销
                nbrs = np.flatnonzero(unpinned_mask & (d2_aa[ai] <= 36))
                nearby_unpinned[ai] = [int(j) for j in nbrs if int(j) != ai]

        candidate_sequences: list[list[int]] = []
        candidate_rejections_map: dict[int, dict[int, str]] = {i: {} for i in range(total_ants)}
        potentials = np.zeros(total_ants, dtype=np.int32)
        squad_tiers: list[int] = []

        unpinned_arr = ~np.asarray(ally_pinned, dtype=bool) if n_foes > 0 else np.ones(total_ants, dtype=bool)
        occupied_own_hills = friendly_hills_set & set(ant_positions)
        combat_verify_ctx: list[tuple[int, int, int, int, bool, bool, TaskState, bool, bool, list[int], int, np.ndarray]] = []

        for i in range(total_ants):
            ar, ac = ant_positions[i]
            task = ant_tasks[i]
            on_own_hill = (ar, ac) in friendly_hills_set
            dist_field, _ = ant_dist_map[i]
            cur_d = int(dist_field[ar, ac])
            potentials[i] = cur_d
            rejections = candidate_rejections_map[i]

            if on_own_hill:
                squad_tiers.append(0)
            elif task == TaskState.FORTIFY:
                squad_tiers.append(1)
            elif task in (TaskState.GATHER, TaskState.ASSAULT):
                squad_tiers.append(2)
            else:
                squad_tiers.append(3)

            local_foes: list[int] = []
            if n_foes > 0:
                local_foes = [int(fi) for fi in np.flatnonzero(d2_af[i] <= THREAT_SCAN_RADIUS2)]

            # 判定局部敌丘集结：无友方局部人数优势时禁止孤身突入敌丘警戒圈 (<= 7 格)
            hold_staging = False
            if n_foes > 0 and task == TaskState.ASSAULT and (not on_own_hill) and dist_hill[ar, ac] in (7, 8, 9, 10):
                allies_r6 = int((unpinned_arr & (d2_aa[i] <= 36)).sum())
                foes_r7 = int((d2_af[i] <= 49).sum())
                if foes_r7 > 0 and allies_r6 <= foes_r7:
                    hold_staging = True

            # 已抵达精确绑定采食位或和平期外环驻防位的蚂蚁在无敌军威胁时原地待命；
            # 但若紧邻有友军站立的己方蚁丘（d=1），必须把让行移动排在 HOLD 之前防止锁死母巢出生
            adj_occ_hill = (not on_own_hill) and any(
                ((ar + dr) % rows, (ac + dc) % cols) in occupied_own_hills for dr, dc in DELTAS
            )
            at_bound = (not on_own_hill) and (
                (i in bound_target and (ar, ac) == bound_target[i])
                or (task == TaskState.FORTIFY and cur_d == 0)
            )
            if at_bound and not local_foes:
                if adj_occ_hill:
                    yield_moves = [
                        k for k in range(4)
                        if (not water_known[(ar + DELTAS[k][0]) % rows, (ac + DELTAS[k][1]) % cols])
                        and (not food_mask[(ar + DELTAS[k][0]) % rows, (ac + DELTAS[k][1]) % cols])
                        and ((ar + DELTAS[k][0]) % rows, (ac + DELTAS[k][1]) % cols) not in friendly_hills_set
                    ]
                    yield_moves = self._d4_tie_break_actions(yield_moves, d4_sig_cache, board_u8, ar, ac, rows, cols)
                    candidate_sequences.append(yield_moves + [HOLD])
                else:
                    candidate_sequences.append([HOLD])
                continue

            # 局部磁力斥力门控：保护采食接近、窄道（width <= 2）、防卫及敌丘集结冲锋圈（d_hill <= 14）
            can_repel = False
            if self.repulsion_weight > 0.0 and self.repulsion_cap > 0.0 and not local_foes:
                near_food_g = (task == TaskState.GATHER and cur_d <= 2)
                in_bottleneck = int(width_grid[ar, ac]) <= 2
                in_hill_zone = dist_hill[ar, ac] <= 14
                in_def = task == TaskState.FORTIFY
                can_repel = (not near_food_g) and (not in_bottleneck) and (not in_hill_zone) and (not in_def)

            if not local_foes:
                adj_to_own_hill = (not on_own_hill) and any(
                    ((ar + dr) % rows, (ac + dc) % cols) in friendly_hills_set for dr, dc in DELTAS
                )
                scored_no_foe: list[tuple[int, int, float, int]] = []
                for k in range(4):
                    dr, dc = DELTAS[k]
                    nr, nc = (ar + dr) % rows, (ac + dc) % cols
                    if water_known[nr, nc]:
                        rejections[k] = RejectionCode.WATER.value
                        continue
                    if food_mask[nr, nc]:
                        rejections[k] = RejectionCode.FOOD.value
                        continue
                    if hold_staging and (not on_own_hill) and dist_hill[nr, nc] < 7:
                        rejections[k] = RejectionCode.GRADIENT_NON_DECREASING.value
                        continue
                    nd = int(dist_field[nr, nc])
                    step_onto_own = 1 if ((not on_own_hill) and (nr, nc) in friendly_hills_set) else 0
                    # 非自身蚁丘上的蚂蚁尽量绕行己方蚁丘，避免堵死母巢出兵格；仅当无安全绕行路径时作为保底通道
                    if step_onto_own:
                        if nd <= cur_d or nd < FAR:
                            tier = 4
                        else:
                            rejections[k] = RejectionCode.GRADIENT_NON_DECREASING.value
                            continue
                    elif nd < cur_d:
                        tier = 0
                    elif nd == cur_d:
                        tier = 1
                    elif on_own_hill:
                        tier = 2
                    elif (adj_to_own_hill or adj_occ_hill) and (nd <= cur_d + 1 or adj_occ_hill):
                        tier = 2 if nd <= cur_d + 1 else 3
                    else:
                        rejections[k] = RejectionCode.GRADIENT_NON_DECREASING.value
                        continue

                    rep_cost = 0.0
                    if can_repel and int(width_grid[nr, nc]) > 2 and dist_hill[nr, nc] > 14:
                        rep_cost = self._compute_repulsion(nr, nc, i, ant_positions, passable_known, rows, cols)

                    scored_no_foe.append((tier, step_onto_own, round(float(nd) + rep_cost, 6), k))

                if scored_no_foe:
                    scored_no_foe.sort(key=lambda x: (x[0], x[1], x[2]))
                    cand_seq = self._group_and_d4_sort_no_foe(
                        scored_no_foe, d4_sig_cache, board_u8, ar, ac, rows, cols
                    )
                else:
                    cand_seq = []
                cand_seq.append(HOLD)
                candidate_sequences.append(cand_seq)
                continue

            # Pass 1 交战评估：局部占优群组允许尝试前压，否则严格静止/退让
            near_own_hill = any(
                _torus_dist2(ar, ac, hr, hc, rows, cols) <= 16 for hr, hc in friendly_hills_set
            )
            min_cur_foe_d2 = int(d2_af[i, local_foes].min()) if local_foes else 999
            cand_seq, top_tier = self._evaluate_combat_candidates(
                ant_idx=i,
                ar=ar,
                ac=ac,
                cur_d=cur_d,
                on_own_hill=on_own_hill,
                adj_occ_hill=adj_occ_hill,
                at_bound=(at_bound and not adj_occ_hill),
                task=task,
                near_own_hill=near_own_hill,
                hold_staging=hold_staging,
                local_foes=local_foes,
                min_cur_foe_d2=min_cur_foe_d2,
                nbr_allies=nearby_unpinned[i],
                foes=foes,
                foe_reach=foe_reach,
                foe_cluster_sz=foe_cluster_sz,
                ally_reach=ally_reach,
                ant_positions=ant_positions,
                dist_field=dist_field,
                dist_hill=dist_hill,
                water_known=water_known,
                food_mask=food_mask,
                friendly_hills_set=friendly_hills_set,
                enemy_hills=enemy_hills,
                d4_sig_cache=d4_sig_cache,
                board_u8=board_u8,
                rows=rows,
                cols=cols,
                rejections=rejections,
                committed_dests=None,
            )
            candidate_sequences.append(cand_seq)
            if top_tier in (-1, 0, 2):
                combat_verify_ctx.append((
                    i, ar, ac, cur_d, on_own_hill, adj_occ_hill,
                    (at_bound and not adj_occ_hill), task, near_own_hill, hold_staging,
                    local_foes, min_cur_foe_d2, dist_field,
                ))

        # Pass 2 承诺复核：对所有在 Pass 1 中打算压进交火的蚂蚁，仅采信队友实际承诺的 Pass-1 落点，剔除虚假 1vN 前压
        if combat_verify_ctx:
            pass1_dests: list[tuple[int, int]] = []
            for idx_a, (ar, ac) in enumerate(ant_positions):
                a0 = candidate_sequences[idx_a][0]
                if a0 == HOLD:
                    pass1_dests.append((ar, ac))
                else:
                    dr, dc = DELTAS[a0]
                    pass1_dests.append(((ar + dr) % rows, (ac + dc) % cols))
            for ctx in combat_verify_ctx:
                i, ar, ac, cur_d, on_own_hill, aoh_flag, ab_flag, task, near_own_hill, hold_staging, local_foes, min_cur_foe_d2, dist_field = ctx
                verified_seq, _ = self._evaluate_combat_candidates(
                    ant_idx=i,
                    ar=ar,
                    ac=ac,
                    cur_d=cur_d,
                    on_own_hill=on_own_hill,
                    adj_occ_hill=aoh_flag,
                    at_bound=ab_flag,
                    task=task,
                    near_own_hill=near_own_hill,
                    hold_staging=hold_staging,
                    local_foes=local_foes,
                    min_cur_foe_d2=min_cur_foe_d2,
                    nbr_allies=nearby_unpinned[i],
                    foes=foes,
                    foe_reach=foe_reach,
                    foe_cluster_sz=foe_cluster_sz,
                    ally_reach=ally_reach,
                    ant_positions=ant_positions,
                    dist_field=dist_field,
                    dist_hill=dist_hill,
                    water_known=water_known,
                    food_mask=food_mask,
                    friendly_hills_set=friendly_hills_set,
                    enemy_hills=enemy_hills,
                    d4_sig_cache=d4_sig_cache,
                    board_u8=board_u8,
                    rows=rows,
                    cols=cols,
                    rejections=candidate_rejections_map[i],
                    committed_dests=pass1_dests,
                )
                candidate_sequences[i] = verified_seq

        # Stage 6: 严格局部可学习、D4 等变的空间仲裁（禁止出生 ID 与全局停滞计数器）
        spatial_keys = [
            self._build_d4_cell_signature(board_u8, ar, ac, rows, cols)[0]
            if (ar, ac) not in d4_sig_cache
            else d4_sig_cache[(ar, ac)][0]
            for ar, ac in ant_positions
        ]
        # 若恰有两只不同坐标蚂蚁碰撞且具备完全相同的 31x31 哈希，仅在此极端全对称下回退至 0
        out, _ = arbitrate_orders(
            mine_coords=mine,
            candidate_sequences=candidate_sequences,
            potentials=potentials,
            stall_counters=stall_counters,
            fair_mode=fair_mode if stall_counters is not None else False,
            rows=rows,
            cols=cols,
            ids=spatial_keys,
            squad_tiers=squad_tiers,
            rejections_out=candidate_rejections_map,
        )

        # Stage 7: 快照与遥测采集
        self._last_ant_tasks = dict(ant_tasks)
        telemetry_records: list[TelemetryRecord] = []
        if collect_telemetry:
            ant_ids_raw = obs.get("ids")
            ant_ids = [int(x) for x in ant_ids_raw] if ant_ids_raw is not None else list(range(total_ants))
            for i in range(total_ants):
                ar, ac = ant_positions[i]
                dist_field, meta_field = ant_dist_map[i]
                pot_self = int(dist_field[ar, ac])
                has_reachable = bool((dist_field < FAR).any())
                is_stale = pot_self == int(FAR) and has_reachable
                telemetry_records.append(
                    evaluate_ant_telemetry(
                        ant_id=int(ant_ids[i]),
                        pos=(ar, ac),
                        dist=dist_field,
                        field_meta=meta_field,
                        candidate_rejections=candidate_rejections_map.get(i, {}),
                        action=int(out[i]),
                        visible_food=visible_food_set,
                        friendly_hills=friendly_hills_set,
                        is_stale=is_stale,
                    )
                )
        self._turn_telemetry = telemetry_records
        return out

    def _group_and_d4_sort_no_foe(
        self,
        scored: list[tuple[int, int, float, int]],
        d4_sig_cache: dict[tuple[int, int], tuple[int, int]],
        board_u8: np.ndarray,
        ar: int,
        ac: int,
        rows: int,
        cols: int,
    ) -> list[int]:
        out: list[int] = []
        idx = 0
        n = len(scored)
        while idx < n:
            key = scored[idx][:3]
            tied = [scored[idx][3]]
            j = idx + 1
            while j < n and scored[j][:3] == key:
                tied.append(scored[j][3])
                j += 1
            out.extend(self._d4_tie_break_actions(tied, d4_sig_cache, board_u8, ar, ac, rows, cols))
            idx = j
        return out

    def _group_and_d4_sort_combat(
        self,
        scored: list[tuple[int, int, float, int, int]],
        d4_sig_cache: dict[tuple[int, int], tuple[int, int]],
        board_u8: np.ndarray,
        ar: int,
        ac: int,
        rows: int,
        cols: int,
    ) -> list[int]:
        out: list[int] = []
        idx = 0
        n = len(scored)
        while idx < n:
            key = scored[idx][:4]
            tied = [scored[idx][4]]
            j = idx + 1
            while j < n and scored[j][:4] == key:
                tied.append(scored[j][4])
                j += 1
            out.extend(self._d4_tie_break_actions(tied, d4_sig_cache, board_u8, ar, ac, rows, cols))
            idx = j
        return out

    def orders_with_telemetry(
        self,
        obs: dict,
        water: np.ndarray,
        seen: np.ndarray,
        memory: dict | None = None,
        explored: np.ndarray | None = None,
        stall_counters: dict[int, int] | None = None,
        fair_mode: bool = False,
    ) -> tuple[np.ndarray, list[TelemetryRecord]]:
        orders = self.orders(
            obs,
            water,
            seen,
            memory=memory,
            explored=explored,
            collect_telemetry=True,
            stall_counters=stall_counters,
            fair_mode=fair_mode,
        )
        return orders, self.export_turn_telemetry()

    def act(
        self,
        obs: dict,
        memory: dict | None = None,
        explored: np.ndarray | None = None,
        collect_telemetry: bool = False,
        stall_counters: dict[int, int] | None = None,
        fair_mode: bool = False,
    ) -> list[int]:
        water, seen = known(obs)
        return self.orders(
            obs,
            water,
            seen,
            memory=memory,
            explored=explored,
            collect_telemetry=collect_telemetry,
            stall_counters=stall_counters,
            fair_mode=fair_mode,
        ).tolist()

    def act_with_telemetry(
        self,
        obs: dict,
        memory: dict | None = None,
        explored: np.ndarray | None = None,
        stall_counters: dict[int, int] | None = None,
        fair_mode: bool = False,
    ) -> tuple[list[int], list[TelemetryRecord]]:
        water, seen = known(obs)
        orders = self.orders(
            obs,
            water,
            seen,
            memory=memory,
            explored=explored,
            collect_telemetry=True,
            stall_counters=stall_counters,
            fair_mode=fair_mode,
        )
        return orders.tolist(), self.export_turn_telemetry()

    def step(
        self,
        obs: dict,
        water: np.ndarray,
        seen: np.ndarray,
        memory: dict | None = None,
        explored: np.ndarray | None = None,
        collect_telemetry: bool = False,
        stall_counters: dict[int, int] | None = None,
        fair_mode: bool = False,
    ) -> np.ndarray:
        return self.orders(
            obs,
            water,
            seen,
            memory=memory,
            explored=explored,
            collect_telemetry=collect_telemetry,
            stall_counters=stall_counters,
            fair_mode=fair_mode,
        )
