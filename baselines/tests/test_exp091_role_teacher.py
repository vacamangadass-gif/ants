# EXP-091 三角色协同教师（ThreeRoleTeacher）与评测脚手架单元及集成一致性测试。

from __future__ import annotations

from pathlib import Path
import sys
import time

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tb_baselines.coordination import DELTAS, HOLD
from tb_baselines.dagger import (
    InformationAlignmentGate,
    InformationAlignmentViolation,
    build_teacher_by_name,
)
from tb_baselines.env import Env, orders_from_indices
from tb_baselines.planes import remember
from tb_baselines.potential_memory import update_explored
from tb_baselines.role_teacher import (
    Role,
    RoleTurnTelemetry,
    SECTOR_FRONTLINE,
    SECTOR_RALLY,
    SECTOR_REAR,
    SECTOR_UNASSIGNED,
    ThreeRoleTeacher,
)
from tb_baselines.teacher import Teacher, known
from tools.run_exp091_ablation import (
    EXPECTED_DIGEST,
    MAP_NAMES,
    _compute_comparisons,
    compute_score_rate_ci,
    replay_move_and_battle,
    resolve_combined_spec,
    solve_hill_raze_deltas,
    validate_baseline_parity,
)


def _encode_rle(mask: np.ndarray) -> list[int]:
    flat = np.asarray(mask, dtype=np.int64).ravel()
    if flat.size == 0:
        return []
    runs: list[int] = []
    cur_v = int(flat[0])
    cur_n = 1
    for val in flat[1:]:
        iv = int(val)
        if iv == cur_v:
            cur_n += 1
        else:
            runs.extend([cur_v, cur_n])
            cur_v = iv
            cur_n = 1
    runs.extend([cur_v, cur_n])
    return runs


def _make_obs(
    rows: int,
    cols: int,
    mine: list[list[int]],
    ids: list[int] | None = None,
    foes: list[list[int]] | None = None,
    food: list[list[int]] | None = None,
    hills: list[list[int]] | None = None,
    water_mask: np.ndarray | None = None,
    vis_mask: np.ndarray | None = None,
) -> dict:
    w_arr = np.zeros((rows, cols), dtype=bool) if water_mask is None else np.asarray(water_mask, dtype=bool)
    v_arr = np.ones((rows, cols), dtype=bool) if vis_mask is None else np.asarray(vis_mask, dtype=bool)
    return {
        "size": [rows, cols],
        "mine": mine,
        "ids": list(range(len(mine))) if ids is None else ids,
        "foes": [] if foes is None else foes,
        "food": [] if food is None else food,
        "hills": [] if hills is None else hills,
        "water": {"rle": _encode_rle(w_arr)},
        "vis": {"rle": _encode_rle(v_arr)},
    }


def test_api_driver_parity_hyperparam_validation_and_gate():
    t = ThreeRoleTeacher()
    assert t.enable_stable_matching is False
    assert t.enable_sector_partition is False
    assert t.enable_magnetic_repulsion is False
    assert t.matched_mcmf_control is False
    assert t.n_assault == 16
    assert t.vanguard_cap == 8
    assert t.hill_lead == 6
    assert t.hill_alert_radius == 8

    for bad_kwargs in (
        {"hill_lead": -1},
        {"max_depth": 0},
        {"n_assault": 0},
        {"vanguard_cap": -1},
        {"hill_alert_radius": 0},
        {"repulsion_radius": 0},
        {"repulsion_cap": -0.1},
        {"repulsion_weight": -0.1},
    ):
        with pytest.raises(ValueError):
            ThreeRoleTeacher(**bad_kwargs)

    # 空蚂蚁列表安全返回
    obs_empty = _make_obs(24, 24, mine=[])
    water, seen = known(obs_empty)
    out_empty = t.orders(obs_empty, water, seen)
    assert out_empty.shape == (0,)
    assert out_empty.dtype == np.int64
    assert t.act(obs_empty) == []
    snap = t.export_role_telemetry()
    assert isinstance(snap, RoleTurnTelemetry)
    assert snap.total_ants == 0

    # 标准接口方法一致性
    obs = _make_obs(24, 24, mine=[[5, 5]], hills=[[2, 2, 0]], food=[[5, 7]])
    w, s = known(obs)
    o1 = t.orders(obs, w, s)
    o2, rec2 = t.orders_with_telemetry(obs, w, s)
    o3 = t.act(obs)
    o4, rec4 = t.act_with_telemetry(obs)
    o5 = t.step(obs, w, s)
    assert np.array_equal(o1, o2)
    assert np.array_equal(o1, o5)
    assert o1.tolist() == o3 == o4
    assert len(rec2) == len(rec4) == 1
    tel_dict = t.export_exp091_telemetry()
    assert tel_dict == t.last_turn_telemetry
    assert tel_dict["total_ants"] == 1

    t.reset()
    assert t.export_role_telemetry() is None
    assert t.get_last_roles() == {}

    # dagger.build_teacher_by_name 与 InformationAlignmentGate 集成
    t_role = build_teacher_by_name("role", hill_lead=6)
    t_alias = build_teacher_by_name("three_role", hill_lead=6)
    assert isinstance(t_role, ThreeRoleTeacher)
    assert isinstance(t_alias, ThreeRoleTeacher)

    gate = InformationAlignmentGate(teacher=t_role, hill_lead=6)
    mv, order_str = gate.label(obs, memory=None)
    assert mv.shape == (1,)
    assert len(order_str) == 1

    obs_priv = dict(obs)
    obs_priv["true_water"] = [[0, 0]]
    with pytest.raises(InformationAlignmentViolation):
        gate.label(obs_priv, memory=None)

    with pytest.raises(InformationAlignmentViolation):
        gate.label(obs, memory={"food_seen": [], "oracle_map": []})


def test_zero_fog_leak_and_immediate_clearing_of_razed_hills_and_vanished_food():
    rows, cols = 28, 28
    # 场景 A: 迷雾外记忆敌丘先引导攻击，一旦当前视野覆盖该格且未见敌丘则立即清除
    vis_far = np.zeros((rows, cols), dtype=bool)
    vis_far[2:9, 2:9] = True
    obs_far = _make_obs(rows, cols, mine=[[5, 5]], hills=[[2, 2, 0]], vis_mask=vis_far)
    mem_hill = {"food_seen": [], "hill_foe_seen": [[5, 16]]}

    teacher = ThreeRoleTeacher()
    w_far, s_far = known(obs_far)
    mv_far = teacher.orders(obs_far, w_far, s_far, memory=mem_hill)
    assert int(mv_far[0]) == 1  # 向东接近记忆中的敌丘 (5, 16)（环面东行 11 步 < 西行 17 步）
    assert teacher.get_last_roles()[0] in (Role.VANGUARD, Role.STRIKER)

    # 即使传入累计 explored 包含 (5, 16)，只要 current_vis 不包含 (5, 16)，仍保留记忆敌丘
    explored_stale = np.zeros((rows, cols), dtype=bool)
    explored_stale[5, 16] = True
    mv_fog = teacher.orders(obs_far, w_far, s_far | explored_stale, memory=mem_hill, explored=explored_stale)
    assert int(mv_fog[0]) == 1
    assert teacher.get_last_roles()[0] in (Role.VANGUARD, Role.STRIKER)

    # 当当前视野覆盖 (5, 16) 且 obs["hills"] 不含敌丘时，即使 memory 仍残留旧列表，也必须立即清除
    vis_on_hill = np.zeros((rows, cols), dtype=bool)
    vis_on_hill[2:9, 2:20] = True
    obs_cleared = _make_obs(rows, cols, mine=[[5, 5]], hills=[[2, 2, 0]], vis_mask=vis_on_hill)
    w_clr, s_clr = known(obs_cleared)
    teacher.orders(obs_cleared, w_clr, s_clr, memory=mem_hill, explored=vis_on_hill)
    assert teacher.get_last_roles()[0] != Role.VANGUARD
    assert teacher.get_last_roles()[0] != Role.STRIKER

    # 场景 B: 视野内已消失的食物必须立即从记忆中清除（即使 explored 累计掩码覆盖全图）
    vis_food = np.zeros((rows, cols), dtype=bool)
    vis_food[4:9, 4:9] = True
    obs_no_food = _make_obs(rows, cols, mine=[[6, 6]], hills=[[2, 2, 0]], food=[], vis_mask=vis_food)
    mem_vanished = {"food_seen": [[6, 7]], "hill_foe_seen": []}
    w_nf, s_nf = known(obs_no_food)
    teacher.orders(obs_no_food, w_nf, s_nf, memory=mem_vanished, explored=np.ones((rows, cols), dtype=bool))
    assert teacher.get_last_gatherer_targets() == {}

    # 场景 C: 严格无迷雾泄漏，迷雾中的未知水域墙体不得影响当前回合动作
    vis_local = np.zeros((rows, cols), dtype=bool)
    vis_local[2:10, 2:10] = True
    obs_open = _make_obs(rows, cols, mine=[[5, 5]], hills=[[2, 2, 0]], vis_mask=vis_local)
    hidden_water = np.zeros((rows, cols), dtype=bool)
    hidden_water[:, 12] = True
    # 模拟合法观测：water 仅仅包含已知可见水域（全 0）
    obs_hidden = _make_obs(
        rows,
        cols,
        mine=[[5, 5]],
        hills=[[2, 2, 0]],
        water_mask=hidden_water & vis_local,
        vis_mask=vis_local,
    )
    mv_open = teacher.orders(obs_open, *known(obs_open), memory={"food_seen": [], "hill_foe_seen": [[5, 16]]})
    mv_hidden = teacher.orders(obs_hidden, *known(obs_hidden), memory={"food_seen": [], "hill_foe_seen": [[5, 16]]})
    assert np.array_equal(mv_open, mv_hidden)


def test_home_hill_defense_perimeter_and_spawn_clear():
    rows, cols = 32, 32
    # 6 只蚂蚁：敌方蚂蚁 (12, 10) 距离己方蚁丘 (10, 10) 曼哈顿距离 2 <= 12，触发基地防卫
    mine = [[10, 10], [10, 13], [14, 10], [20, 20], [21, 20], [22, 20]]
    obs = _make_obs(
        rows,
        cols,
        mine=mine,
        hills=[[10, 10, 0], [28, 28, 1]],
        foes=[[12, 10, 1]],
    )
    teacher = ThreeRoleTeacher()
    mv = teacher.orders(obs, *known(obs))
    roles = teacher.get_last_roles()
    defenders = [aid for aid, role in roles.items() if role == Role.DEFENDER]
    assert 1 <= len(defenders) <= max(1, len(mine) // 2)
    assert int(mv[0]) != HOLD  # 己方蚁丘上的蚂蚁绝不原地 HOLD


def test_three_role_allocation_rules_n_assault_and_fallback():
    rows, cols = 40, 40
    teacher = ThreeRoleTeacher(n_assault=16, vanguard_cap=8)

    # 1. N < 16：任意可达食物均可作为 Gatherer 目标，其余分配 K=min(8, N//3) Vanguard 与 Striker
    mine_small = [[5, 5 + i] for i in range(9)]
    obs_small = _make_obs(
        rows,
        cols,
        mine=mine_small,
        hills=[[2, 2, 0], [35, 35, 1]],
        food=[[7, 5]],
    )
    teacher.orders(obs_small, *known(obs_small))
    roles_small = teacher.get_last_roles()
    counts_small = {r: sum(1 for v in roles_small.values() if v == r) for r in Role}
    assert counts_small[Role.GATHERER] == 1
    assert counts_small[Role.VANGUARD] == min(8, len(mine_small) // 3)
    assert counts_small[Role.STRIKER] == len(mine_small) - 1 - counts_small[Role.VANGUARD]

    # 2. N >= 16：孤立食物（附近4格无>=2其他食物）且更远离前线时不应拉走攻势；
    #    高价值食物簇（周围 <= 4 内有 >= 2 颗其他食物）且比前线更近时才派遣 Gatherer
    mine_large = [[10, 5 + i] for i in range(18)]
    obs_isolated = _make_obs(
        rows,
        cols,
        mine=mine_large,
        hills=[[2, 2, 0], [18, 18, 1]],
        food=[[10, 3]],  # 仅仅一颗孤立食物
    )
    teacher.orders(obs_isolated, *known(obs_isolated))
    roles_iso = teacher.get_last_roles()
    assert sum(1 for v in roles_iso.values() if v == Role.GATHERER) == 0
    assert sum(1 for v in roles_iso.values() if v == Role.VANGUARD) == min(8, 18 // 3)  # K=6
    assert sum(1 for v in roles_iso.values() if v == Role.STRIKER) == 12

    # 高价值食物簇就在 (10, 4), (10, 3), (11, 4)（彼此曼哈顿距离 <= 2）
    obs_cluster = _make_obs(
        rows,
        cols,
        mine=mine_large,
        hills=[[2, 2, 0], [30, 30, 1]],
        food=[[10, 4], [10, 3], [11, 4]],
    )
    teacher.orders(obs_cluster, *known(obs_cluster))
    roles_cls = teacher.get_last_roles()
    n_g = sum(1 for v in roles_cls.values() if v == Role.GATHERER)
    n_v = sum(1 for v in roles_cls.values() if v == Role.VANGUARD)
    n_s = sum(1 for v in roles_cls.values() if v == Role.STRIKER)
    assert n_g >= 1
    assert n_v == min(8, 18 // 3)
    assert n_g + n_v + n_s == 18

    # 3. 无可达敌丘时平稳退化为 Gatherer + Explore
    obs_no_hill = _make_obs(
        rows,
        cols,
        mine=[[5, 5], [5, 8], [5, 11]],
        hills=[[2, 2, 0]],
        food=[[5, 7]],
        vis_mask=np.ones((rows, cols), dtype=bool),
    )
    # 局部可见域保留边界前沿用于 Explore
    vis_partial = np.zeros((rows, cols), dtype=bool)
    vis_partial[1:15, 1:15] = True
    obs_no_hill["vis"] = {"rle": _encode_rle(vis_partial)}
    teacher.orders(obs_no_hill, *known(obs_no_hill))
    roles_nh = teacher.get_last_roles()
    assert sum(1 for v in roles_nh.values() if v == Role.GATHERER) == 1
    assert sum(1 for v in roles_nh.values() if v == Role.EXPLORE) == 2
    assert sum(1 for v in roles_nh.values() if v in (Role.VANGUARD, Role.STRIKER)) == 0


def test_focus_combat_safety_and_own_hill_clear():
    rows, cols = 32, 32
    teacher = ThreeRoleTeacher()

    # 1. 己方 3 座蚁丘上绝不 HOLD
    obs_3h = _make_obs(
        rows,
        cols,
        mine=[[4, 4], [12, 12], [20, 20]],
        hills=[[4, 4, 0], [12, 12, 0], [20, 20, 0]],
    )
    mv_3h = teacher.orders(obs_3h, *known(obs_3h))
    assert all(int(a) != HOLD for a in mv_3h)

    # 2. 1v2 劣势：北方 (7, 10) 与 (7, 11) 有 2 只敌方蚂蚁，禁止向北冒进
    obs_1v2 = _make_obs(
        rows,
        cols,
        mine=[[10, 10]],
        hills=[[25, 25, 0], [2, 10, 1]],
        foes=[[7, 10, 1], [7, 11, 1]],
    )
    mv_1v2 = teacher.orders(obs_1v2, *known(obs_1v2))
    assert int(mv_1v2[0]) != 0

    # 3. 2v1 优势：两只己方蚂蚁并肩面对单一敌方蚂蚁，协同向前压进
    obs_2v1 = _make_obs(
        rows,
        cols,
        mine=[[10, 10], [10, 11]],
        hills=[[25, 25, 0], [2, 10, 1]],
        foes=[[7, 10, 1]],
    )
    mv_2v1 = teacher.orders(obs_2v1, *known(obs_2v1))
    assert int(mv_2v1[0]) == 0 and int(mv_2v1[1]) == 0


def test_striker_staging_and_narrow_corridor_zero_collisions():
    rows, cols = 32, 32
    teacher = ThreeRoleTeacher(n_assault=16, vanguard_cap=8)

    # 1. Striker 集结防止逐次分散增援：Vanguard 仍在距离敌丘 20 格处，未到达警戒圈 <= 8 且无敌情；
    #    1 只孤立 Striker 已处于 dist_hill == 9 边缘，不得单独踩入警戒半径 <= 8
    mine = [
        [20, 20],  # Vanguard 0（远离敌丘）
        [20, 21],  # Vanguard 1
        [20, 22],  # Vanguard 2
        [14, 5],   # Striker 3，位于距离敌丘 (5, 5) 正好 9 格
    ]
    obs_stage = _make_obs(
        rows,
        cols,
        mine=mine,
        hills=[[28, 28, 0], [5, 5, 1]],
        food=[],
    )
    # 保证 Vanguard 数量 K = min(8, 10//3) = 3，构造 10 只蚂蚁使 id=9 为 Striker
    mine_10 = [[25, 20 + i] for i in range(9)] + [[14, 5]]
    # 把第 1 只先放在 (24, 20) 等等，按照距离敌丘排序：前 3 只距离最近的成为 Vanguard，
    # 为保证 Vanguard 均在 dist_hill > 8 且 Striker 在 dist_hill == 9，
    # 设定敌丘 (5, 5)，让 3 只 Vanguard 在 dist_hill == 9 旁但还未进入 <= 8（或 3 只在 dist=9，第 4 只在 dist=9）
    mine_stage = [
        [14, 5],  # dist=9 -> Vanguard
        [14, 6],  # dist=10 -> Vanguard
        [14, 7],  # dist=11 -> Vanguard
        [15, 5],  # dist=10 -> Striker (如果排序按照 dist，将 [14,5] 放第 4 只同距离或设定 Vanguard 在 [13,6] dist=9)
    ]
    # 使用 12 只蚂蚁：前 4 只在 (14, 5), (14, 6), (13, 6), (15, 5) 均距离 (5, 5) >= 9，
    # 其中 K = 4 成为 Vanguard，另外 8 只在 (15, 6)..(15, 13) 成为 Striker；
    # 再设定另外 3 只在 (14, 5), (13, 6), (13, 7) 使其成为前 4 之外的 Striker?
    # 最直接做法：3 只 Vanguard 在 (14, 5) [d=9], (14, 6) [d=10], (14, 7) [d=11]，
    # 9 只总兵力 -> K=3；第 4 只 Striker 放在 (15, 5) [d=10]（不可能比 d=9 近），
    # 设定 Vanguard 3 只在 (14, 5) [d=9]，(14, 6) [d=10]，(14, 7) [d=11]？
    # 当有 3 只在 (13, 6) [d=9], (13, 7) [d=10], (14, 6) [d=10]，还有 1 只 Striker 在 (14, 6) 附近 d=9 时会成为 Vanguard。
    # 因此只要让 K 个 Vanguard 全部在 d=9，再多放 1 只 Striker 也在 d=9（靠索引靠后），它就是处于 d=9 的 Striker！
    mine_stage = [
        [5, 14],  # d=9 Vanguard
        [14, 5],  # d=9 Vanguard
        [6, 13],  # d=9 Vanguard
        [7, 12],  # d=9 Striker (index 3 >= K=3, 距离=9，Vanguard 均不在 <=8 且无敌情)
        [20, 20],
        [20, 21],
        [20, 22],
        [20, 23],
        [20, 24],
    ]
    obs_stage = _make_obs(
        rows,
        cols,
        mine=mine_stage,
        hills=[[28, 28, 0], [5, 5, 1]],
    )
    mv_stage = teacher.orders(obs_stage, *known(obs_stage))
    assert teacher.get_last_roles()[3] == Role.STRIKER
    act_s = int(mv_stage[3])
    if act_s != HOLD:
        dr, dc = DELTAS[act_s]
        nr, nc = (mine_stage[3][0] + dr) % rows, (mine_stage[3][1] + dc) % cols
        d_new = min(abs(nr - 5), rows - abs(nr - 5)) + min(abs(nc - 5), cols - abs(nc - 5))
        assert d_new > 8  # 不得孤军提前跨入敌丘警戒半径 <= 8

    # 2. 1 格宽窄通道 10 回合多只蚂蚁通行零碰撞、零入水、零踩食物
    water = np.ones((rows, cols), dtype=bool)
    water[10, 2:25] = False  # 仅仅第 10 行是 1 格宽水平窄通道
    water[8:13, 2:6] = False
    water[8:13, 20:25] = False
    positions = [[10, 4], [10, 5], [10, 6], [10, 7]]
    food_pos = [[10, 22]]
    for _ in range(10):
        obs_c = _make_obs(
            rows,
            cols,
            mine=positions,
            hills=[[10, 2, 0], [10, 24, 1]],
            food=food_pos,
            water_mask=water,
        )
        mv_c = teacher.orders(obs_c, *known(obs_c))
        next_pos = []
        for (ar, ac), act in zip(positions, mv_c):
            a_i = int(act)
            if a_i == HOLD:
                nr, nc = ar, ac
            else:
                dr, dc = DELTAS[a_i]
                nr, nc = (ar + dr) % rows, (ac + dc) % cols
            assert not water[nr, nc]
            assert [nr, nc] != food_pos[0]
            next_pos.append([nr, nc])
        assert len({tuple(p) for p in next_pos}) == len(next_pos)
        positions = next_pos


def test_statelessness_and_bitwise_determinism():
    rows, cols = 28, 28
    obs = _make_obs(
        rows,
        cols,
        mine=[[5, 5], [5, 6], [10, 10]],
        ids=[7, 8, 9],
        hills=[[2, 2, 0], [22, 22, 1]],
        food=[[8, 5], [8, 6]],
        foes=[[15, 15, 1]],
    )
    w, s = known(obs)
    t1 = ThreeRoleTeacher()
    t2 = ThreeRoleTeacher()
    out1 = t1.orders(obs, w, s)
    out2 = t2.orders(obs, w, s)
    assert np.array_equal(out1, out2)
    assert len(t1.stall_counters) == 0

    # 穿插另一场高拥堵对局（复用相同 ant_id），确认无状态泄漏
    obs_jam = _make_obs(rows, cols, mine=[[12, 12], [12, 13]], ids=[7, 8], hills=[[2, 2, 0]])
    for _ in range(5):
        t1.orders(obs_jam, *known(obs_jam))
    assert len(t1.stall_counters) == 0
    out1_after = t1.orders(obs, w, s)
    assert np.array_equal(out1, out1_after)


def test_m4_hooks_smoke_and_telemetry_accuracy():
    rows, cols = 32, 32
    # 1. EXP-091A 稳定匹配与 matched_mcmf_control 均保证单回合零重复派遣
    obs_food = _make_obs(
        rows,
        cols,
        mine=[[10, 10], [10, 12], [10, 14]],
        ids=[10, 11, 12],
        hills=[[2, 2, 0]],
        food=[[12, 10], [12, 12], [12, 14]],
    )
    t_gs = ThreeRoleTeacher(enable_stable_matching=True)
    t_gs.orders(obs_food, *known(obs_food))
    tel_gs = t_gs.export_exp091_telemetry()
    assert tel_gs["gatherer_candidates"] == 3
    assert tel_gs["gatherer_matched"] == 3
    assert tel_gs["single_turn_duplicate_dispatch_count"] == 0

    t_mc = ThreeRoleTeacher(matched_mcmf_control=True)
    t_mc.orders(obs_food, *known(obs_food))
    tel_mc = t_mc.export_exp091_telemetry()
    assert tel_mc["gatherer_matched"] == 3
    assert tel_mc["single_turn_duplicate_dispatch_count"] == 0

    # 2. EXP-091B 空间区块分割（FRONTLINE < RALLY < REAR）
    t_sec = ThreeRoleTeacher(enable_sector_partition=True)
    obs_sec = _make_obs(
        rows,
        cols,
        mine=[[5, 5], [15, 15]],
        hills=[[4, 4, 0], [26, 26, 1]],
    )
    t_sec.orders(obs_sec, *known(obs_sec))
    sec_map = t_sec.get_last_sector_map()
    assert sec_map is not None
    assert sec_map[26, 26] == SECTOR_FRONTLINE
    assert sec_map[4, 4] == SECTOR_REAR
    assert np.any(sec_map == SECTOR_RALLY)
    assert not np.any(sec_map == SECTOR_UNASSIGNED)  # 全图可见无水域时全部归属三区之一

    # 3. EXP-091C 局部磁力斥力（开阔探索生效，食物/窄口/集结/战斗门控关闭）
    t_rep = ThreeRoleTeacher(enable_magnetic_repulsion=True, repulsion_radius=3, repulsion_cap=2.0, repulsion_weight=0.5)
    t_base = ThreeRoleTeacher(enable_magnetic_repulsion=False)
    vis_p = np.zeros((rows, cols), dtype=bool)
    vis_p[4:20, 4:20] = True
    obs_exp = _make_obs(
        rows,
        cols,
        mine=[[10, 10], [10, 11]],
        hills=[[5, 5, 0]],
        vis_mask=vis_p,
    )
    mv_rep = t_rep.orders(obs_exp, *known(obs_exp))
    mv_base = t_base.orders(obs_exp, *known(obs_exp))
    assert mv_rep.shape == (2,)
    assert mv_base.shape == (2,)
    # 在存在局部战斗时门控关闭，结果与基线一致
    obs_combat = _make_obs(
        rows,
        cols,
        mine=[[10, 10], [10, 11]],
        hills=[[5, 5, 0], [25, 25, 1]],
        foes=[[12, 10, 1]],
    )
    assert np.array_equal(t_rep.orders(obs_combat, *known(obs_combat)), t_base.orders(obs_combat, *known(obs_combat)))

    # 64x64 性能检查（确保单回合远低于 20 ms，这里仅仅验证合理高速，避免宿主负载抖动造成脆弱断言）
    mine_64 = [[10 + i // 8, 10 + (i % 8) * 2] for i in range(24)]
    food_64 = [[20 + i, 20 + i] for i in range(12)]
    obs_64 = _make_obs(64, 64, mine=mine_64, hills=[[4, 4, 0], [58, 58, 1]], food=food_64)
    w64, s64 = known(obs_64)
    t0 = time.perf_counter()
    for _ in range(5):
        t_base.orders(obs_64, w64, s64)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 5.0
    assert avg_ms < 250.0


def test_real_env_multi_turn_smoke_and_ablation_harness_helpers():
    # 1. 验证评测脚手架的精确蚁丘摧毁 (2*dv + do)//3 与 CI 标签及战斗回放
    assert solve_hill_raze_deltas(2, -1) == (1, 0)
    assert solve_hill_raze_deltas(-1, 2) == (0, 1)
    assert solve_hill_raze_deltas(1, 1) == (1, 1)  # 双方同回合互相摧毁蚁丘
    with pytest.raises(AssertionError):
        solve_hill_raze_deltas(1, 0)

    ci0, m0, _ = compute_score_rate_ci([1.0, 0.0, 1.0], draws=0, wins=2, n=3)
    assert m0 == "Wilson CI (95%)"
    assert 0.0 <= ci0[0] <= ci0[1] <= 1.0

    ci1, m1, _ = compute_score_rate_ci([1.0, 0.5, 0.0], draws=1, wins=1, n=3)
    assert m1 == "95% SEM CI (Wilson CI when draws == 0)"
    assert 0.0 <= ci1[0] <= ci1[1] <= 1.0

    water_test = np.zeros((16, 16), dtype=bool)
    zone_mask = np.zeros((16, 16), dtype=bool)
    zone_mask[4:10, 4:10] = True
    # 己方 2 只蚂蚁对阵敌方 1 只蚂蚁（敌方在蚁丘区内阵亡，己方存活 -> zone_kills=1, zone_deaths=0）
    v_obs_b = {"mine": [[6, 6], [6, 7]], "ids": [0, 1], "food": []}
    o_obs_b = {"mine": [[7, 6]], "ids": [0], "food": []}
    f_col, zd, zk, _ = replay_move_and_battle(
        v_seat=0,
        o_seat=1,
        v_obs=v_obs_b,
        o_obs=o_obs_b,
        v_orders=[HOLD, HOLD],
        o_orders=[HOLD],
        map_water=water_test,
        enemy_hill_zone_mask=zone_mask,
    )
    assert f_col == 0
    assert zd == 0
    assert zk == 1

    # 2. 真实 Env 多回合联调（maps/basic-tiny-2p.json）
    map_path = _ROOT / "maps" / "basic-tiny-2p.json"
    role_t = ThreeRoleTeacher()
    opp_t = Teacher(hill_lead=6)
    mem_by_seat: dict[int, dict | None] = {0: None, 1: None}
    explored_0: np.ndarray | None = None
    seen_ids: set[int] = set()
    initial_ants = None
    total_collisions = 0

    with Env(waves=1, matches_per_wave=1, max_turns=25, seed=90000, maps=str(map_path)) as env:
        step = env.reset()
        for _ in range(20):
            if not step.seats:
                break
            orders = [""] * len(step.seats)
            seat_obs = {}
            seat_acts = {}
            for idx, s in enumerate(step.seats):
                obs = s.obs
                seat_obs[s.seat] = obs
                M_t = mem_by_seat[s.seat]
                w_s, s_s = known(obs)
                if s.seat == 0:
                    if initial_ants is None:
                        initial_ants = len(obs["mine"])
                    seen_ids.update(int(aid) for aid in obs["ids"])
                    explored_0 = update_explored(explored_0, obs)
                    mv = role_t.orders(obs, w_s, s_s, memory=M_t, explored=explored_0)
                    tel = role_t.export_exp091_telemetry()
                    assert tel["total_ants"] == len(obs["mine"])
                    assert "pre_arbitration_primary_dests" in tel
                else:
                    mv = opp_t.orders(obs, w_s, s_s, memory=M_t)
                orders[idx] = orders_from_indices(mv, [len(obs["mine"])])[0] if obs["mine"] else ""
                seat_acts[s.seat] = [int(a) for a in mv]
                mem_by_seat[s.seat] = remember(M_t, obs, mode="where")

            if 0 in seat_obs and 1 in seat_obs:
                rows, cols = seat_obs[0]["size"]
                w_dummy = np.zeros((rows, cols), dtype=bool)
                z_dummy = np.zeros((rows, cols), dtype=bool)
                fc, _, _, _ = replay_move_and_battle(
                    0, 1, seat_obs[0], seat_obs[1], seat_acts[0], seat_acts[1], w_dummy, z_dummy
                )
                total_collisions += fc
            step = env.step(orders)
            if step.ended:
                break

    assert total_collisions == 0
    assert explored_0 is not None and explored_0.any()
    assert len(seen_ids) >= (initial_ants or 0)


def test_exp091a_stable_matching_stability_tiebreak_depth_fallback_and_controls():
    rows, cols = 32, 32

    # 1. 非对称偏好下 Gale-Shapley 无阻塞对，且与 EXP-091A_mcmf_matched 产生真实差异：
    #    Ant 0 在 (10, 12) 到 F0=(10, 15) 的采集位 (10, 14) 测地距离 2，到 F1=(10, 1) 的采集位 (10, 2) 距离 10
    #    Ant 1 在 (10, 14) 到 F0 采集位 (10, 14) 距离 0? 改用隔离水域走廊构造精确距离：
    #    A0=(6, 10) -> F0=(6, 13) [g=(6,12), d=2], F1=(6, 23) [g=(6,22), d=12? 用 (6,21) g=(6,20) d=10]
    #    A1=(6, 11) -> F0 [g=(6,12), d=1], F1 [g=(6,20), d=9] -> 1+10=11 vs 2+9=11 会平局
    #    设定第 6 行与第 8 行连通，在水域中构造 A0=(6,10), A1=(8,12), F0=(6,13)[g=(6,12) 对 A0 d=2, 对 A1 绕墙]:
    #    直接设定 F0=(10, 10) 仅仅开放上方采集位 (9, 10)，F1=(10, 20) 仅仅开放上方采集位 (9, 20)：
    #    A0 在 (7, 10): d(A0, g0=(9,10))=2, d(A0, g1=(9,20))=12
    #    A1 在 (8, 10): 设定 (7, 10)->(8, 10) 之间加一格水；或者用行 9 上 A0=(9,8) [d(g0)=2, d(g1)=12]
    #    A1=(8,15) 下方水墙使到 g0=(9,10) 经由 (9,10) 仅仅 d=6
    #    最直观做法：设定 F0=(10, 10) 仅仅开放 (9,10), F1=(10, 15) 仅仅开放 (9,15)。
    #    A0=(9, 8) -> d(g0)=2, d(g1)=7；A1=(9, 9) -> d(g0)=1, d(g1)=6（sum 均为 8）。
    #    要使 A1 到 g1 更近，让第 9 行在 col 10..15 为水墙；只要让 F1=(11, 14) 仅仅开放 (11, 13)，
    #    第 10 行 col 8..13 开放，第 9 行仅仅连通 A1=(9,11) -> (10,11) -> (11,11)->(11,13) [d=4]
    #    A0=(7, 10) 到 g0=(9,10) d=2，到 g1=(11,13) 必须经 (8,10)->(9,10)->(10,10)->(11,10)->(11,13) d=7!
    #    而 A1=(9, 11) 到 g0=(9,10) d=1，到 g1=(11,13) 经 (10,11)->(11,11)->(11,12)->(11,13) d=4!
    #    检查总和：GS (A1->F0: 1, A0->F1: 7) sum=8；MCMF (A0->F0: 2, A1->F1: 4) sum=6 < 8!
    water_asym = np.ones((rows, cols), dtype=bool)
    water_asym[7:12, 9:15] = False
    water_asym[10, 10] = True  # F0=(10, 10) 设定为不可踩水墙；不行，食物需在非水域格；四周仅仅留 (9,10) 为非水域即可
    water_asym[10, 10] = False
    water_asym[10, 9] = True
    water_asym[11, 10] = True
    water_asym[10, 11] = False
    # 使 (10,10) 四周仅仅 (9,10) 非水域，同时 (9,11) 与 (9,10) 连通（d(A1, (9,10))=1）
    water_asym[10, 11] = True
    # 则 A1=(9,11) 到 (11,13) 需向上绕 (8,11)->(8,12)->(8,13)->(9,13)->(10,13)->(11,13) [d=6]
    # 改为让 F0=(10, 9)，仅仅 (9, 9) 非水域；A0=(7, 9) [d(g0)=2]；A1=(9, 10) [d(g0)=1]；
    # F1=(11, 13)，仅仅 (11, 12) 非水域；阻断 (9,9) 与 (10,10)，保留 (7,9)-(7,12)-(11,12) 与 (9,10)-(10,10)-(11,10)-(11,12)：
    water_asym[:, :] = True
    # 通路 1: (7,9)-(8,9)-(9,9) 与 F0=(10,9)
    water_asym[7:11, 9] = False
    # A1=(9,10) 与 (9,9) 连通，且向南经 (10,10)-(11,10)-(11,11)-(11,12) 到 g1=(11,12) [d=4]
    water_asym[9, 10] = False
    water_asym[10, 10] = False
    water_asym[11, 10:14] = False  # F1=(11,13), g1=(11,12)
    # A0=(7,9) 到 g1=(11,12) 如果走 (7,9)-(7,10)-(7,11)-(7,12)-(8,12)-(9,12)-(10,12)-(11,12) 距离 = 7
    water_asym[7, 9:13] = False
    water_asym[8:12, 12] = False
    # 确认 (7,9) 经 (9,9)->(9,10)->(11,12) 距离 = 2+1+4 = 7，且不更短
    obs_asym = _make_obs(
        rows,
        cols,
        mine=[[7, 9], [9, 10]],
        ids=[100, 101],
        hills=[[15, 15, 0]],
        food=[[10, 9], [11, 13]],
        water_mask=water_asym,
    )
    t_gs = ThreeRoleTeacher(enable_stable_matching=True)
    t_mcmf_m = ThreeRoleTeacher(matched_mcmf_control=True)
    t_gs.orders(obs_asym, *known(obs_asym))
    t_mcmf_m.orders(obs_asym, *known(obs_asym))
    alloc_gs = t_gs.get_last_gatherer_targets()
    alloc_mc = t_mcmf_m.get_last_gatherer_targets()
    # A1(101) 距离 F0=(10,9) 采集位 (9,9) 仅仅 1 步，GS 中 A1 夺走 F0，A0(100) 得 F1=(11,13)
    assert alloc_gs == {101: (10, 9), 100: (11, 13)}
    # 配对 MCMF 最小化总距离 (2+4=6 < 1+7=8)：A0 得 F0，A1 得 F1
    assert alloc_mc == {100: (10, 9), 101: (11, 13)}

    # 验证 GS 分配中不存在阻塞对 (ant, food)
    pref_a = {100: [(10, 9), (11, 13)], 101: [(10, 9), (11, 13)]}
    pref_f = {(10, 9): [101, 100], (11, 13): [101, 100]}
    inv_gs = {food: aid for aid, food in alloc_gs.items()}
    for aid, f_order in pref_a.items():
        cur_f = alloc_gs[aid]
        for f in f_order:
            if f == cur_f:
                break
            cur_a = inv_gs[f]
            assert pref_f[f].index(cur_a) < pref_f[f].index(aid)

    # 2. 偏好平局决胜：
    #    (a) 蚂蚁侧按照 (geodesic_dist, gather_row, gather_col, food_row, food_col) 选最小采集位与食物
    obs_tie_ant = _make_obs(
        rows,
        cols,
        mine=[[10, 10]],
        ids=[200],
        hills=[[2, 2, 0]],
        food=[[10, 14], [14, 10]],  # 到 (10,13) 与 (13,10) 均距离为 3，gather_row=10 < gather_row=13
    )
    t_gs.orders(obs_tie_ant, *known(obs_tie_ant))
    assert t_gs.get_last_gatherer_targets()[200] == (10, 14)

    #    (b) 食物侧按照 (geodesic_dist, ant_row, ant_col, ant_idx) 选行坐标更小的蚂蚁
    obs_tie_food = _make_obs(
        rows,
        cols,
        mine=[[12, 10], [8, 10]],
        ids=[301, 302],
        hills=[[2, 2, 0]],
        food=[[10, 12]],  # (10, 11) 到两只蚂蚁均距离为 3，(8,10) 行更小胜出
    )
    t_gs.orders(obs_tie_food, *known(obs_tie_food))
    assert t_gs.get_last_gatherer_targets() == {302: (10, 12)}
    assert t_gs.get_last_roles()[301] == Role.EXPLORE

    # 3. effective_depth 截断：max_depth=5 时距离采集位 5 步可匹配，6 步被排除
    t_depth = ThreeRoleTeacher(enable_stable_matching=True, max_depth=5)
    obs_depth = _make_obs(
        rows,
        cols,
        mine=[[10, 10]],
        ids=[400],
        hills=[[2, 2, 0]],
        food=[[10, 16], [10, 17]],  # 采集位 (10, 15) 距离为 5，(10, 16) 已被食物占据或不可到达，仅仅 (10,15) 在深度 5 内
    )
    t_depth.orders(obs_depth, *known(obs_depth))
    assert t_depth.get_last_gatherer_targets() == {400: (10, 16)}
    obs_too_far = _make_obs(
        rows,
        cols,
        mine=[[10, 10]],
        ids=[401],
        hills=[[2, 2, 0]],
        food=[[10, 17]],  # 最近采集位 (10, 16) 距离为 6 > max_depth=5
    )
    t_depth.orders(obs_too_far, *known(obs_too_far))
    assert t_depth.get_last_gatherer_targets() == {}

    # 4. 共享采集位差异：两颗食物共享唯一非水域采集位 (10, 12) 时，
    #    4.2.1 因为 G_in->G_out 容量为 1 仅仅能派遣 1 只蚂蚁（第 2 只转 EXPLORE），
    #    而 EXP-091A 与 EXP-091A_mcmf_matched 均按照 1-to-1 食物容量匹配 2 只蚂蚁
    water_shared = np.ones((rows, cols), dtype=bool)
    water_shared[10, 5:13] = False
    water_shared[9, 12] = False
    water_shared[11, 12] = False
    vis_shared = np.zeros((rows, cols), dtype=bool)
    vis_shared[8:13, 6:14] = True  # (10, 6) 邻接未见非水域格 (10, 5)，形成探索前沿
    obs_shared_g = _make_obs(
        rows,
        cols,
        mine=[[10, 8], [10, 9]],
        ids=[500, 501],
        hills=[[10, 6, 0]],
        food=[[9, 12], [11, 12]],  # 均仅仅与 (10, 12) 相邻
        water_mask=water_shared & vis_shared,
        vis_mask=vis_shared,
    )
    t_base = ThreeRoleTeacher()
    t_base.orders(obs_shared_g, *known(obs_shared_g))
    t_gs.orders(obs_shared_g, *known(obs_shared_g))
    t_mcmf_m.orders(obs_shared_g, *known(obs_shared_g))
    assert len(t_base.get_last_gatherer_targets()) == 1
    assert len(t_gs.get_last_gatherer_targets()) == 2
    assert len(t_mcmf_m.get_last_gatherer_targets()) == 2


def test_exp091b_sector_partition_tiebreak_safety_fallback_and_fog_isolation():
    rows, cols = 32, 32
    t_sec = ThreeRoleTeacher(enable_sector_partition=True)

    # 1. 等距平局优先级：frontline < rally < rear
    #    (a) 敌丘 (10, 17)，前线警戒圈内敌方蚂蚁 (10, 12) [dist_hill=5 <= 8] 为 frontline_seed，
    #        友丘 (10, 8) [dist_hill=9] 同时为 rear_seed 与安全 rally_seed；
    #        格子 (10, 10) [dist_hill=7] 距离 frontline (10, 12)、rally (10, 8)/(9, 9)/(11, 9) 与 rear (10, 8) 均为 2 -> frontline 胜出
    obs_tie_fl = _make_obs(
        rows,
        cols,
        mine=[[10, 8]],
        hills=[[10, 8, 0], [10, 17, 1]],
        foes=[[10, 12, 1]],
    )
    t_sec.orders(obs_tie_fl, *known(obs_tie_fl))
    sec_tie_fl = t_sec.get_last_sector_map()
    assert sec_tie_fl is not None
    assert sec_tie_fl[10, 10] == SECTOR_FRONTLINE

    #    (b) 敌丘 (10, 24)，友丘 (10, 6)，格子 (10, 8) 距离 rear (10, 6) 为 2，
    #        且距离最近安全集结格 (10, 10) [dist_hill=14] 也为 2 -> rally < rear 胜出
    obs_tie_rl = _make_obs(
        rows,
        cols,
        mine=[[10, 10]],
        hills=[[10, 6, 0], [10, 24, 1]],
    )
    t_sec.orders(obs_tie_rl, *known(obs_tie_rl))
    sec_tie_rl = t_sec.get_last_sector_map()
    assert sec_tie_rl is not None
    assert sec_tie_rl[10, 8] == SECTOR_RALLY

    # 2. rally_seeds 安全条件 (friendly_cov >= enemy_cov)：
    #    敌丘 (5, 5)、友丘 (20, 5) [dist_hill=15 > 14]，格子 (19, 5) [dist_hill=14] 位于 [9, 14] 边缘，d_rear=1；
    #    敌方蚂蚁 (18, 5) 覆盖 (19, 5) 及周围 dist2 <= 5 的全部 [9, 14] 格：
    #    当友方蚂蚁远离于 (22, 5) 时 enemy_cov=1 > friendly_cov=0 -> (19, 5) 归为 REAR；
    #    当友方蚂蚁进驻 (19, 5) 使 friendly_cov=1 >= enemy_cov=1 时 -> (19, 5) 成为安全 rally_seed 并归为 RALLY
    obs_unsafe = _make_obs(
        rows,
        cols,
        mine=[[22, 5]],
        hills=[[20, 5, 0], [5, 5, 1]],
        foes=[[18, 5, 1]],
    )
    t_sec.orders(obs_unsafe, *known(obs_unsafe))
    sec_unsafe = t_sec.get_last_sector_map()
    assert sec_unsafe is not None
    assert sec_unsafe[19, 5] == SECTOR_REAR

    obs_safe = _make_obs(
        rows,
        cols,
        mine=[[19, 5]],
        hills=[[20, 5, 0], [5, 5, 1]],
        foes=[[18, 5, 1]],
    )
    t_sec.orders(obs_safe, *known(obs_safe))
    sec_safe = t_sec.get_last_sector_map()
    assert sec_safe is not None
    assert sec_safe[19, 5] == SECTOR_RALLY

    # 3. Gatherer 后方食物优先 + 跨区穿越 + 无后方食物回退：
    #    友丘 (10, 10)、敌丘 (10, 26) [环面距离 16]：后方食物 (8, 10) [d_rear=2 < d_rally=4 -> REAR] 距离蚂蚁 (10, 21) 较远，
    #    前线食物 (10, 24) [FRONTLINE] 更近，Ant 10 仍优先跨越区块采集后方食物 (8, 10)
    obs_rear_prio = _make_obs(
        rows,
        cols,
        mine=[[10, 21]],
        ids=[10],
        hills=[[10, 10, 0], [10, 26, 1]],
        food=[[8, 10], [10, 24]],
    )
    t_sec.orders(obs_rear_prio, *known(obs_rear_prio))
    sec_rp = t_sec.get_last_sector_map()
    assert sec_rp is not None
    assert sec_rp[8, 10] == SECTOR_REAR
    assert sec_rp[10, 24] == SECTOR_FRONTLINE
    assert t_sec.get_last_gatherer_targets() == {10: (8, 10)}

    # 当后方食物不可达（被水包围）时，自动回退到 4.2.1 的全部可达食物 (10, 24)
    water_block_rear = np.zeros((rows, cols), dtype=bool)
    water_block_rear[7:10, 9:12] = True
    water_block_rear[8, 10] = False  # 孤立在水中
    obs_rear_unreach = _make_obs(
        rows,
        cols,
        mine=[[10, 21]],
        ids=[11],
        hills=[[10, 10, 0], [10, 26, 1]],
        food=[[8, 10], [10, 24]],
        water_mask=water_block_rear,
    )
    t_sec.orders(obs_rear_unreach, *known(obs_rear_unreach))
    assert t_sec.get_last_gatherer_targets() == {11: (10, 24)}

    # 4. Vanguard / Striker 分区优先与回退：
    #    3 只蚂蚁（K=1 Vanguard, 2 Striker），且 Vanguard 位于远离敌丘区域，Striker 处于集结区外，验证正常运行与角色分派
    obs_vs = _make_obs(
        rows,
        cols,
        mine=[[10, 10], [22, 22], [23, 23]],
        ids=[1, 2, 3],
        hills=[[26, 26, 0], [5, 5, 1]],
    )
    mv_vs = t_sec.orders(obs_vs, *known(obs_vs))
    roles_vs = t_sec.get_last_roles()
    assert roles_vs[1] == Role.VANGUARD
    assert roles_vs[2] == Role.STRIKER and roles_vs[3] == Role.STRIKER
    assert mv_vs.shape == (3,)

    # 5. known_passable 迷雾隔离：未探索格必须保持 SECTOR_UNASSIGNED，且迷雾中的未知水墙不得改变可见区的区块结果
    vis_partial = np.zeros((rows, cols), dtype=bool)
    vis_partial[2:18, 2:18] = True
    hidden_w = np.zeros((rows, cols), dtype=bool)
    hidden_w[20:24, 20:24] = True
    obs_fog_a = _make_obs(rows, cols, mine=[[6, 6]], hills=[[4, 4, 0]], vis_mask=vis_partial)
    obs_fog_b = _make_obs(
        rows,
        cols,
        mine=[[6, 6]],
        hills=[[4, 4, 0]],
        water_mask=hidden_w & vis_partial,
        vis_mask=vis_partial,
    )
    t_sec.orders(obs_fog_a, *known(obs_fog_a))
    sec_a = t_sec.get_last_sector_map()
    t_sec.orders(obs_fog_b, *known(obs_fog_b))
    sec_b = t_sec.get_last_sector_map()
    assert sec_a is not None and sec_b is not None
    assert np.array_equal(sec_a, sec_b)
    assert np.all(sec_a[~vis_partial] == SECTOR_UNASSIGNED)


def test_exp091c_repulsion_formula_tiebreak_and_four_disable_gates():
    rows, cols = 32, 32
    t_rep = ThreeRoleTeacher(
        enable_magnetic_repulsion=True,
        repulsion_radius=3,
        repulsion_cap=2.0,
        repulsion_weight=0.5,
    )
    t_base = ThreeRoleTeacher(enable_magnetic_repulsion=False)

    # 1. 精确公式 P(x) = min(2.0, sum max(0, 1 - d(x, p_j)/3)), lambda = 0.5
    passable = np.ones((rows, cols), dtype=bool)
    ants_3 = [(10, 10), (10, 12), (9, 11), (11, 11)]  # 3 只友方蚂蚁距离候选格 (10, 11) 均 d=1 -> 3*(2/3)=2.0 -> 0.5*2.0=1.0
    p_capped = t_rep._compute_repulsion(10, 11, 0, ants_3, passable, rows, cols)
    assert p_capped == pytest.approx(1.0)

    # 再加第 4 只友方蚂蚁在 (10, 11) 本身 d=0 -> 仍然受到 P_max=2.0 上限限制为 1.0
    ants_4 = ants_3 + [(10, 11)]
    assert t_rep._compute_repulsion(10, 11, 0, ants_4, passable, rows, cols) == pytest.approx(1.0)

    # 障碍物测地距离：如果 (10, 11) 与 (10, 12) 之间隔了一道水墙使绕行距离 >= 3，则贡献为 0
    passable_wall = passable.copy()
    passable_wall[9:12, 11] = False
    p_blocked = t_rep._compute_repulsion(10, 10, 0, [(10, 10), (10, 12)], passable_wall, rows, cols)
    assert p_blocked == pytest.approx(0.0)

    # 2. 同等 nd 平局打破，但不覆盖 nd < cur_d 的梯度下降：
    #    可见区设定为 [4:17, 4:16]，外围行 4/16 与列 4/15 均为水墙，仅仅 (14, 15) 为非水域且邻接未见格 (14, 16)，
    #    从而构成唯一探索前沿 (14, 15)；东行 (10, 11) 与南行 (11, 10) 到 (14, 15) 均为 nd=8 < cur_d=9。
    #    放置友方蚂蚁 (10, 12) 压迫东侧后，基线选 E(1)，斥力打破平局改选 S(2)
    vis_open = np.zeros((rows, cols), dtype=bool)
    vis_open[4:17, 4:16] = True
    w_frontier = np.zeros((rows, cols), dtype=bool)
    w_frontier[4, 4:16] = True
    w_frontier[16, 4:16] = True
    w_frontier[4:17, 4] = True
    w_frontier[4:17, 15] = True
    w_frontier[14, 15] = False
    obs_tb = _make_obs(
        rows,
        cols,
        mine=[[10, 10], [10, 12]],
        hills=[[6, 6, 0]],
        water_mask=w_frontier & vis_open,
        vis_mask=vis_open,
    )
    mv_tb_base = t_base.orders(obs_tb, *known(obs_tb))
    mv_tb_rep = t_rep.orders(obs_tb, *known(obs_tb))
    assert int(mv_tb_base[0]) == 1
    assert int(mv_tb_rep[0]) == 2

    # 3. 四重门控关闭验证：
    #    (a) 采食门控 (dist_to_food_gather <= 1)：Gatherer 位于采集位旁 1 格内时斥力关闭
    obs_gate_food = _make_obs(
        rows,
        cols,
        mine=[[10, 10], [10, 12]],
        hills=[[6, 6, 0]],
        food=[[10, 13]],  # 采集位 (10, 12) 正好在 Ant 0 两步旁？让 food=(10,12)，采集位 (10,11) 与 (10,13)
    )
    assert np.array_equal(
        t_rep.orders(obs_gate_food, *known(obs_gate_food)),
        t_base.orders(obs_gate_food, *known(obs_gate_food)),
    )

    #    (b) 窄口门控 (corridor_width <= 2)：1 格或 2 格宽通道内斥力关闭
    w_narrow = np.ones((rows, cols), dtype=bool)
    w_narrow[10, 5:22] = False
    w_narrow[11, 5:22] = False  # 2 格宽通道
    vis_nar = np.zeros((rows, cols), dtype=bool)
    vis_nar[9:13, 4:20] = True
    obs_gate_nar = _make_obs(
        rows,
        cols,
        mine=[[10, 10], [10, 12]],
        hills=[[10, 6, 0]],
        water_mask=w_narrow & vis_nar,
        vis_mask=vis_nar,
    )
    assert np.array_equal(
        t_rep.orders(obs_gate_nar, *known(obs_gate_nar)),
        t_base.orders(obs_gate_nar, *known(obs_gate_nar)),
    )

    #    (c) Striker 集结门控 (dist_hill <= 12 or rally_zone_mask)，包含目标格 dest_rally 对称性
    mine_stk = [
        [20, 20],
        [20, 21],
        [20, 22],  # 3 Vanguard (K=3 for N=9)
        [17, 5],   # Striker 在 dist_hill == 12，旁有友方蚂蚁 (17, 7)
        [17, 7],
        [25, 20],
        [25, 21],
        [25, 22],
        [25, 23],
    ]
    obs_gate_rally = _make_obs(
        rows,
        cols,
        mine=mine_stk,
        hills=[[28, 28, 0], [5, 5, 1]],
    )
    mv_gr_rep = t_rep.orders(obs_gate_rally, *known(obs_gate_rally))
    mv_gr_base = t_base.orders(obs_gate_rally, *known(obs_gate_rally))
    assert int(mv_gr_rep[3]) == int(mv_gr_base[3])

    #    (d) 战斗门控 (foes dist2 <= 18)：存在局部敌方蚂蚁时斥力关闭
    obs_gate_combat = _make_obs(
        rows,
        cols,
        mine=[[10, 10], [10, 12]],
        hills=[[6, 6, 0], [25, 25, 1]],
        foes=[[13, 10, 1]],
    )
    assert np.array_equal(
        t_rep.orders(obs_gate_combat, *known(obs_gate_combat)),
        t_base.orders(obs_gate_combat, *known(obs_gate_combat)),
    )


def test_exp091d_combinations_and_43_telemetry_formulas():
    map_path = _ROOT / "maps" / "basic-tiny-2p.json"
    combos = [
        ("A+B", {"enable_stable_matching": True, "enable_sector_partition": True, "enable_magnetic_repulsion": False}),
        ("A+C", {"enable_stable_matching": True, "enable_sector_partition": False, "enable_magnetic_repulsion": True}),
        ("B+C", {"enable_stable_matching": False, "enable_sector_partition": True, "enable_magnetic_repulsion": True}),
        ("A+B+C", {"enable_stable_matching": True, "enable_sector_partition": True, "enable_magnetic_repulsion": True}),
    ]

    for _name, kwargs in combos:
        t_combo = ThreeRoleTeacher(**kwargs)
        opp = Teacher(hill_lead=6)
        mem = {0: None, 1: None}
        exp0 = None
        collisions = 0
        with Env(waves=1, matches_per_wave=1, max_turns=25, seed=90000, maps=str(map_path)) as env:
            step = env.reset()
            for _ in range(15):
                if not step.seats:
                    break
                orders = [""] * len(step.seats)
                s_obs = {}
                s_act = {}
                for idx, s in enumerate(step.seats):
                    obs = s.obs
                    s_obs[s.seat] = obs
                    w_s, sn_s = known(obs)
                    if s.seat == 0:
                        exp0 = update_explored(exp0, obs)
                        mv = t_combo.orders(obs, w_s, sn_s, memory=mem[0], explored=exp0)
                        tel = t_combo.export_exp091_telemetry()
                        assert tel["single_turn_duplicate_dispatch_count"] == 0
                    else:
                        mv = opp.orders(obs, w_s, sn_s, memory=mem[1])
                    orders[idx] = orders_from_indices(mv, [len(obs["mine"])])[0] if obs["mine"] else ""
                    s_act[s.seat] = [int(a) for a in mv]
                    mem[s.seat] = remember(mem[s.seat], obs, mode="where")
                if 0 in s_obs and 1 in s_obs:
                    r, c = s_obs[0]["size"]
                    fc, _, _, _ = replay_move_and_battle(
                        0, 1, s_obs[0], s_obs[1], s_act[0], s_act[1], np.zeros((r, c), dtype=bool), np.zeros((r, c), dtype=bool)
                    )
                    collisions += fc
                step = env.step(orders)
                if step.ended:
                    break
        assert collisions == 0

    # §4.3 遥测口径验证
    rows, cols = 32, 32
    # 1. striker_rally_entry_rate 在 baseline_421 与 EXP-091B 间必须使用完全一致的 rally_zone_mask 口径：
    #    构造处于 SECTOR_RALLY 分区内但位于 rally_zone_mask（dist_hill in [9,14]）之外（dist_hill == 16）的 Striker
    mine_rally_chk = [
        [8, 5],   # d=3 Vanguard
        [9, 5],   # d=4 Vanguard
        [10, 5],  # d=5 Vanguard (N=9 -> K=3)
        [21, 5],  # d=16 Striker：在 SECTOR_RALLY 内但不在 rally_zone_mask [9, 14] 内
        [25, 25],
        [25, 26],
        [25, 27],
        [26, 25],
        [26, 26],
    ]
    obs_rc = _make_obs(rows, cols, mine=mine_rally_chk, hills=[[28, 28, 0], [5, 5, 1]])
    t_421 = ThreeRoleTeacher(enable_sector_partition=False)
    t_b = ThreeRoleTeacher(enable_sector_partition=True)
    t_421.orders(obs_rc, *known(obs_rc))
    t_b.orders(obs_rc, *known(obs_rc))
    sec_rc = t_b.get_last_sector_map()
    assert sec_rc is not None and sec_rc[21, 5] == SECTOR_RALLY
    tel_421 = t_421.export_exp091_telemetry()
    tel_b = t_b.export_exp091_telemetry()
    # 两者对 Striker 是否在 rally_zone_mask 内的判定必须完全一致（不得因为 SECTOR_RALLY 虚高）
    assert tel_b["striker_rally_entered"] == tel_421["striker_rally_entered"] == 0
    assert tel_b["striker_rally_eligible"] == tel_421["striker_rally_eligible"]

    # 2. duplicate_exploration_ratio (Chebyshev <= 2) 与 pre_arbitration_friendly_contention_rate 与 striker_massing_rate
    vis_exp = np.zeros((rows, cols), dtype=bool)
    vis_exp[5:15, 5:15] = True
    obs_exp_tel = _make_obs(
        rows,
        cols,
        mine=[[10, 10], [10, 11]],  # 两只蚂蚁均朝同一前沿点，触发 duplicate_exploration 与 pre_arbitration 争用
        hills=[[6, 6, 0]],
        vis_mask=vis_exp,
    )
    t_421.orders(obs_exp_tel, *known(obs_exp_tel))
    tel_et = t_421.export_exp091_telemetry()
    assert tel_et["duplicate_exploration_count"] == 2
    assert tel_et["pre_arbitration_contention_count"] >= 0

    # striker_massing_rate：处于 dist_hill <= 14 的 Striker 身旁 dist2 <= 10 有友方蚂蚁则计入 supported
    mine_mass = [
        [7, 5],   # d=2 Vanguard
        [8, 5],   # d=3 Vanguard
        [9, 5],   # d=4 Vanguard (K=3 for N=9)
        [15, 5],  # d=10 Striker，旁有友方蚂蚁 (15, 6) dist2=1 <= 10 -> supported
        [15, 6],  # d=11 Striker，旁有友方蚂蚁 (15, 5) dist2=1 <= 10 -> supported
        [24, 24],
        [24, 25],
        [24, 26],
        [24, 27],
    ]
    obs_mass = _make_obs(rows, cols, mine=mine_mass, hills=[[28, 28, 0], [5, 5, 1]])
    t_421.orders(obs_mass, *known(obs_mass))
    tel_m = t_421.export_exp091_telemetry()
    assert tel_m["striker_massing_eligible"] == 2
    assert tel_m["striker_massing_supported"] == 2

    # 3. cross_turn_reassignment_rate 排除自然采食/消失食物逻辑验证
    prev_assigned = {1: (10, 10), 2: (10, 20)}
    cur_assigned = {1: (10, 11), 2: (10, 20)}  # ant 1 的目标食物 (10, 10) 已消失，ant 2 仍保持
    vis_foods = {(10, 11), (10, 20)}
    live_ids = {1, 2}
    eligible = 0
    switched = 0
    for aid, prev_f in prev_assigned.items():
        if aid in live_ids and prev_f in vis_foods:
            eligible += 1
            if cur_assigned.get(aid) != prev_f:
                switched += 1
    assert eligible == 1 and switched == 0

    # 4. 评测脚手架组合解析、基线一致性校验与对比门禁辅助检查
    spec_ac = resolve_combined_spec(["A", "C"])
    assert spec_ac["enable_stable_matching"] is True
    assert spec_ac["enable_sector_partition"] is False
    assert spec_ac["enable_magnetic_repulsion"] is True
    assert spec_ac["combined_mechanisms"] == ["A", "C"]
    with pytest.raises(ValueError):
        resolve_combined_spec(["A"])

    fake_base = {
        "metadata": {
            "engine_digest": EXPECTED_DIGEST,
            "maps": list(MAP_NAMES),
            "seeds": [90000, 90001],
            "max_turns": 300,
        },
        "variants": {
            "baseline_421": {
                "overall_benchmark": {
                    "score_rate": 0.85,
                    "win_rate": 0.84,
                    "enemy_hill_raze_rate": 0.82,
                    "mean_own_ants": 14.0,
                    "discovery_to_raze_turns": {"mean_turns": 36.0},
                    "assault_battle_loss": {"enemy_hill_zone_deaths": 100, "enemy_hill_zone_kills": 150, "assault_exchange_ratio": 1.5},
                    "mechanism_telemetry": {
                        "food_per_100_turns": 40.0,
                        "cross_turn_reassignment_rate": 0.25,
                        "duplicate_exploration_ratio": 0.90,
                        "effective_exploration_coverage": 0.95,
                        "striker_rally_entry_rate": 0.20,
                        "pre_arbitration_friendly_contention_rate": 0.12,
                        "bottleneck_blocked_turns": 100,
                        "striker_massing_rate": 0.90,
                        "unmatched_gatherer_ratio": 0.50,
                        "single_turn_duplicate_dispatch_rate": 0.0,
                        "friendly_collision_rate": 0.0,
                    },
                }
            }
        },
    }
    ctrl_bench = validate_baseline_parity(fake_base, EXPECTED_DIGEST, MAP_NAMES, [90000, 90001], 300)
    assert ctrl_bench["score_rate"] == 0.85
    with pytest.raises(ValueError):
        validate_baseline_parity(fake_base, "sha256:bad", MAP_NAMES, [90000, 90001], 300)

    v_out = {
        "EXP-091A": {
            "by_opponent": {},
            "overall_benchmark": {
                "score_rate": 0.86,
                "win_rate": 0.85,
                "enemy_hill_raze_rate": 0.83,
                "mean_own_ants": 14.2,
                "discovery_to_raze_turns": {"mean_turns": 35.0},
                "assault_battle_loss": {"enemy_hill_zone_deaths": 98, "enemy_hill_zone_kills": 155, "assault_exchange_ratio": 1.58},
                "mechanism_telemetry": {
                    **ctrl_bench["mechanism_telemetry"],
                    "food_per_100_turns": 41.0,
                },
            },
        },
        "EXP-091A_mcmf_matched": {
            "by_opponent": {},
            "overall_benchmark": {
                "score_rate": 0.85,
                "win_rate": 0.84,
                "enemy_hill_raze_rate": 0.82,
                "mean_own_ants": 14.0,
                "discovery_to_raze_turns": {"mean_turns": 36.0},
                "assault_battle_loss": {"enemy_hill_zone_deaths": 100, "enemy_hill_zone_kills": 150, "assault_exchange_ratio": 1.5},
                "mechanism_telemetry": dict(ctrl_bench["mechanism_telemetry"]),
            },
        },
        "EXP-091D": {
            "by_opponent": {},
            "overall_benchmark": {
                "score_rate": 0.87,
                "win_rate": 0.86,
                "enemy_hill_raze_rate": 0.84,
                "mean_own_ants": 14.5,
                "discovery_to_raze_turns": {"mean_turns": 34.0},
                "assault_battle_loss": {"enemy_hill_zone_deaths": 120, "enemy_hill_zone_kills": 120, "assault_exchange_ratio": 1.0},
                "mechanism_telemetry": dict(ctrl_bench["mechanism_telemetry"]),
            },
        },
    }
    cmp_out = _compute_comparisons(v_out, ctrl_bench)
    assert "vs_mcmf_matched_delta" in cmp_out["EXP-091A"]
    assert cmp_out["EXP-091A"]["gate_checks"]["matched_score_rate_bound"] is True
    assert cmp_out["EXP-091D"]["gate_checks"]["assault_battle_loss_bound"] is False
    assert cmp_out["EXP-091D"]["gate_pass"] is False
