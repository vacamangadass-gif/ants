from __future__ import annotations

# TacticalV2Teacher 的全量单元测试：覆盖 D4 对称等变、零迷雾泄漏、零友军碰撞与母巢滞留、多巢独立驻防、局部食物分配、动态战斗与真实对局稳定性。

from pathlib import Path
import numpy as np
import pytest

from tb_baselines.env import Env, orders_from_indices
from tb_baselines.planes import remember
from tb_baselines.tactical_v2_teacher import TacticalV2Teacher
from tb_baselines.teacher import DELTAS, HOLD, known


# 8 种 D4 群变换到动作索引 (0=N, 1=E, 2=S, 3=W, 4=HOLD) 的映射表
# 每项对应 (rot_k, flip_lr)，其中先把矩阵逆时针旋转 rot_k * 90 度，若 flip_lr=True 再水平翻转
_D4_TRANSFORMS: tuple[tuple[str, int, bool, tuple[int, int, int, int, int]], ...] = (
    ("id", 0, False, (0, 1, 2, 3, 4)),
    ("r90", 1, False, (3, 0, 1, 2, 4)),
    ("r180", 2, False, (2, 3, 0, 1, 4)),
    ("r270", 3, False, (1, 2, 3, 0, 4)),
    ("fliplr", 0, True, (0, 3, 2, 1, 4)),
    ("r90_fliplr", 1, True, (1, 0, 3, 2, 4)),
    ("r180_fliplr", 2, True, (2, 1, 0, 3, 4)),
    ("r270_fliplr", 3, True, (3, 2, 1, 0, 4)),
)


def _d4_coord(r: int, c: int, h: int, w: int, rot_k: int, flip_lr: bool) -> tuple[int, int, int, int]:
    """对坐标 (r, c) 施加与 np.rot90(..., rot_k) + 可选 np.fliplr 严格一致的变换。"""
    rr, cc = int(r), int(c)
    ch, cw = int(h), int(w)
    for _ in range(rot_k % 4):
        rr, cc = cw - 1 - cc, rr
        ch, cw = cw, ch
    if flip_lr:
        cc = cw - 1 - cc
    return rr, cc, ch, cw


def _d4_grid(grid: np.ndarray, rot_k: int, flip_lr: bool) -> np.ndarray:
    """对二维布尔/数值网格施加 D4 变换。"""
    out = np.rot90(grid, k=rot_k)
    if flip_lr:
        out = np.fliplr(out)
    return np.ascontiguousarray(out)


def _make_obs(
    rows: int,
    cols: int,
    *,
    mine: list[tuple[int, int]],
    foes: list[tuple[int, int, int]] | None = None,
    food: list[tuple[int, int]] | None = None,
    hills: list[tuple[int, int, int]] | None = None,
    water: np.ndarray | None = None,
    seen: np.ndarray | None = None,
    explored: np.ndarray | None = None,
    memory: dict | None = None,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, dict]:
    """构造与环境输出结构一致的合成观测、可见掩码及记忆字典。"""
    water_arr = np.zeros((rows, cols), dtype=bool) if water is None else np.asarray(water, dtype=bool).copy()
    if seen is None:
        seen_arr = np.ones((rows, cols), dtype=bool)
    else:
        seen_arr = np.asarray(seen, dtype=bool).copy()
    explored_arr = seen_arr.copy() if explored is None else np.asarray(explored, dtype=bool).copy()

    water_coords = [[int(r), int(c)] for r, c in np.argwhere(water_arr)]
    vis_rows = [
        "".join("1" if seen_arr[r, c] else "0" for c in range(cols))
        for r in range(rows)
    ]
    obs = {
        "size": [int(rows), int(cols)],
        "rows": int(rows),
        "cols": int(cols),
        "mine": [[int(r), int(c)] for r, c in mine],
        "foes": [[int(r), int(c), int(o)] for r, c, o in (foes or [])],
        "food": [[int(r), int(c)] for r, c in (food or [])],
        "hills": [[int(r), int(c), int(o)] for r, c, o in (hills or [])],
        "water": water_coords,
        "vis": vis_rows,
    }
    mem = {"food_seen": [], "hill_foe_seen": []} if memory is None else memory
    return obs, water_arr, seen_arr, explored_arr, mem


def _transform_scenario(
    obs: dict,
    water: np.ndarray,
    seen: np.ndarray,
    explored: np.ndarray,
    memory: dict,
    rot_k: int,
    flip_lr: bool,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, dict, list[int]]:
    """对完整状态施加 D4 对称变换，并保持蚂蚁顺序或返回对应重排索引。"""
    h, w = water.shape
    water_t = _d4_grid(water, rot_k, flip_lr)
    seen_t = _d4_grid(seen, rot_k, flip_lr)
    explored_t = _d4_grid(explored, rot_k, flip_lr)
    ht, wt = water_t.shape

    mine_t = []
    for r, c in obs["mine"]:
        rt, ct, _, _ = _d4_coord(r, c, h, w, rot_k, flip_lr)
        mine_t.append([rt, ct])

    # 在逆序场景中测试不依赖列表下标的等变性
    perm_idx = list(reversed(range(len(mine_t)))) if (rot_k + int(flip_lr)) % 2 == 1 else list(range(len(mine_t)))
    mine_reordered = [mine_t[i] for i in perm_idx]

    foes_t = []
    for r, c, o in obs["foes"]:
        rt, ct, _, _ = _d4_coord(r, c, h, w, rot_k, flip_lr)
        foes_t.append([rt, ct, int(o)])

    food_t = []
    for r, c in obs["food"]:
        rt, ct, _, _ = _d4_coord(r, c, h, w, rot_k, flip_lr)
        food_t.append([rt, ct])

    hills_t = []
    for r, c, o in obs["hills"]:
        rt, ct, _, _ = _d4_coord(r, c, h, w, rot_k, flip_lr)
        hills_t.append([rt, ct, int(o)])

    mem_t = {
        "food_seen": [
            [_d4_coord(item[0], item[1], h, w, rot_k, flip_lr)[0],
             _d4_coord(item[0], item[1], h, w, rot_k, flip_lr)[1]]
            for item in memory.get("food_seen", [])
        ],
        "hill_foe_seen": [
            [_d4_coord(item[0], item[1], h, w, rot_k, flip_lr)[0],
             _d4_coord(item[0], item[1], h, w, rot_k, flip_lr)[1],
             int(item[2]) if len(item) >= 3 else 1]
            for item in memory.get("hill_foe_seen", [])
        ],
    }

    obs_t, _, _, _, _ = _make_obs(
        ht,
        wt,
        mine=[(p[0], p[1]) for p in mine_reordered],
        foes=[(p[0], p[1], p[2]) for p in foes_t],
        food=[(p[0], p[1]) for p in food_t],
        hills=[(p[0], p[1], p[2]) for p in hills_t],
        water=water_t,
        seen=seen_t,
        explored=explored_t,
        memory=mem_t,
    )
    return obs_t, water_t, seen_t, explored_t, mem_t, perm_idx


def _torus_d2(r1: int, c1: int, r2: int, c2: int, h: int, w: int) -> int:
    dr = abs(r1 - r2)
    dc = abs(c1 - c2)
    dr = min(dr, h - dr)
    dc = min(dc, w - dc)
    return dr * dr + dc * dc


def _torus_step(r: int, c: int, act: int, h: int, w: int) -> tuple[int, int]:
    if act == HOLD:
        return r, c
    dr, dc = DELTAS[int(act)]
    return (r + dr) % h, (c + dc) % w


@pytest.mark.parametrize("shape", [(24, 24), (20, 28)])
def test_d4_dihedral_equivariance_square_and_rect(shape: tuple[int, int]) -> None:
    """验证 8 种 D4 变换在方形与非方形地图、部分迷雾、记忆目标和列表重排下完全等变。"""
    h, w = shape
    water = np.zeros((h, w), dtype=bool)
    water[5:9, 7] = True
    water[11, 12:17] = True
    water[3, 18] = True
    water[15, 4:6] = True

    seen = np.ones((h, w), dtype=bool)
    seen[:, w - 5 :] = False
    explored = seen.copy()
    explored[:10, w - 4] = True

    # 覆盖驻防、追食、近战、探索与母巢离巢等多个场景
    mine = [
        (6, 10),   # 站在己方母巢上
        (6, 11),
        (7, 9),
        (10, 10),
        (12, 10),
        (12, 11),
        (14, 15),
    ]
    hills = [(6, 10, 0), (16, 16, 1)]
    food = [(9, 10), (13, 16), (4, 12)]
    foes = [(12, 13, 1), (15, 16, 1)]
    memory = {
        "food_seen": [[3, w - 4]],
        "hill_foe_seen": [[16, 16, 1]],
    }

    obs, water_arr, seen_arr, explored_arr, mem = _make_obs(
        h, w, mine=mine, foes=foes, food=food, hills=hills,
        water=water, seen=seen, explored=explored, memory=memory,
    )
    teacher = TacticalV2Teacher()
    base_actions = teacher.orders(obs, water_arr, seen_arr, memory=mem, explored=explored_arr)
    assert base_actions.shape == (len(mine),)

    for name, rot_k, flip_lr, act_perm in _D4_TRANSFORMS:
        obs_t, water_t, seen_t, explored_t, mem_t, perm_idx = _transform_scenario(
            obs, water_arr, seen_arr, explored_arr, mem, rot_k, flip_lr
        )
        t_teacher = TacticalV2Teacher()
        trans_actions = t_teacher.orders(
            obs_t, water_t, seen_t, memory=mem_t, explored=explored_t
        )
        expected = np.asarray([act_perm[int(base_actions[orig_i])] for orig_i in perm_idx], dtype=np.int64)
        assert np.array_equal(trans_actions, expected), (
            f"D4 transform {name} on shape {shape} broke equivariance: "
            f"got {trans_actions.tolist()}, expected {expected.tolist()}"
        )


def test_zero_fog_leakage() -> None:
    """验证未探索迷雾区域的水体/实体扰动以及不可见区域内的实体注入绝不改变输出动作。"""
    h, w = 25, 25
    explored = np.zeros((h, w), dtype=bool)
    explored[:, :13] = True
    seen = np.zeros((h, w), dtype=bool)
    seen[5:19, 3:12] = True

    water_a = np.zeros((h, w), dtype=bool)
    water_a[10, 6] = True
    water_a[9:15, 11] = True  # 已知水域隔墙

    mine = [(8, 8), (11, 9), (12, 8), (15, 9), (12, 10)]
    hills_a = [(8, 8, 0)]
    food_a = [(14, 8)]
    foes_a = [(15, 10, 1)]
    mem_a = {"food_seen": [[2, 8]], "hill_foe_seen": [[12, 20, 1]]}

    obs_a, w_a, s_a, e_a, m_a = _make_obs(
        h, w, mine=mine, foes=foes_a, food=food_a, hills=hills_a,
        water=water_a, seen=seen, explored=explored, memory=mem_a,
    )
    act_a = TacticalV2Teacher().orders(obs_a, w_a, s_a, memory=m_a, explored=e_a)

    # 扰动 1：在 ~explored 区域剧烈增加水墙、隐藏食物、隐藏敌蚁与隐藏敌巢
    water_b = water_a.copy()
    water_b[0:24, 15:23] = True
    obs_b, w_b, s_b, e_b, m_b = _make_obs(
        h, w,
        mine=mine,
        foes=foes_a + [(12, 14, 1), (10, 15, 2)],
        food=food_a + [(11, 14), (8, 16)],
        hills=hills_a + [(11, 16, 1)],
        water=water_b,
        seen=seen,
        explored=explored,
        memory=m_a,
    )
    act_b = TacticalV2Teacher().orders(obs_b, w_b, s_b, memory=m_b, explored=e_b)
    assert np.array_equal(act_a, act_b), f"Fog leak across ~explored boundary: {act_a} vs {act_b}"

    # 扰动 2：在 explored & ~seen 区域强行注入不可见 foes/food，必须被 current_vis 过滤掉
    obs_c, w_c, s_c, e_c, m_c = _make_obs(
        h, w,
        mine=mine,
        foes=foes_a + [(2, 7, 1)],
        food=food_a + [(3, 9)],
        hills=hills_a + [(4, 6, 1)],
        water=water_a,
        seen=seen,
        explored=explored,
        memory=m_a,
    )
    act_c = TacticalV2Teacher().orders(obs_c, w_c, s_c, memory=m_c, explored=e_c)
    assert np.array_equal(act_a, act_c), f"Visibility filter leak in explored & ~seen: {act_a} vs {act_c}"


def test_zero_friendly_collisions_and_terrain_safety() -> None:
    """验证高密度友军簇和窄走廊中严格做到 0 友军碰撞、0 撞水、0 撞食物。"""
    h, w = 24, 24
    water = np.zeros((h, w), dtype=bool)
    # 构造宽 1 格窄廊与围墙
    water[9:15, 11] = True
    water[9:15, 13] = True
    water[12, 11:14] = False
    water[12, 12] = False  # 窄通道 (10..14, 12)
    water[10, 11] = True
    water[10, 13] = True

    mine = [
        (11, 12),
        (12, 11),
        (12, 12),
        (12, 13),
        (13, 12),
        (13, 11),
        (13, 13),
        (14, 12),
        (11, 10),
        (12, 10),
        (14, 10),
        (10, 12),
    ]
    food = [(8, 12), (16, 12)]
    hills = [(12, 12, 0), (4, 4, 1)]
    obs, water_arr, seen_arr, explored_arr, mem = _make_obs(
        h, w, mine=mine, food=food, hills=hills, water=water,
    )

    teacher = TacticalV2Teacher()
    actions = teacher.orders(obs, water_arr, seen_arr, memory=mem, explored=explored_arr)

    dests: set[tuple[int, int]] = set()
    food_set = set(food)
    for (r, c), act in zip(mine, actions):
        nr, nc = _torus_step(r, c, int(act), h, w)
        assert not water_arr[nr, nc], f"Ant {(r, c)} ordered into water {(nr, nc)}"
        assert (nr, nc) not in food_set, f"Ant {(r, c)} ordered onto food {(nr, nc)}"
        assert (nr, nc) not in dests, f"Friendly collision at {(nr, nc)}"
        dests.add((nr, nc))

    # 站在母巢 (12, 12) 上的蚂蚁不得原地停留或占死母巢
    hill_idx = mine.index((12, 12))
    assert actions[hill_idx] != HOLD
    assert _torus_step(12, 12, int(actions[hill_idx]), h, w) != (12, 12)


def test_multi_hill_independent_garrison_and_zero_own_hill_hold() -> None:
    """验证 2h/3h 场景下每个母巢独立维护外环守卫，不站母巢且不全局抽空远端母巢。"""
    h, w = 36, 36
    # 两个相距较远的己方母巢：Hill0=(6, 6), Hill1=(24, 24)
    # Hill0 附近有 4 只友军 + 2 只近距敌蚁进入 d<=10；Hill1 附近有 5 只安静友军（满足默认 min_garrison_allies=5）
    mine = [
        (6, 6),    # 正站在 Hill0 上
        (6, 7),
        (7, 6),
        (5, 6),
        (24, 24),  # 正站在 Hill1 上
        (24, 25),
        (25, 24),
        (23, 24),
        (24, 23),
    ]
    hills = [(6, 6, 0), (24, 24, 0), (6, 26, 1)]
    foes = [(6, 12, 1), (10, 6, 1)]  # 2 只敌蚁逼近 Hill0，Hill1 无直接威胁
    food = [(15, 15)]

    obs, water_arr, seen_arr, explored_arr, mem = _make_obs(
        h, w, mine=mine, foes=foes, food=food, hills=hills,
    )
    teacher = TacticalV2Teacher()
    actions = teacher.orders(obs, water_arr, seen_arr, memory=mem, explored=explored_arr)

    dests = [_torus_step(r, c, int(act), h, w) for (r, c), act in zip(mine, actions)]
    assert len(set(dests)) == len(mine)

    # 任何母巢上都不能停留友军
    assert (6, 6) not in dests, "Ant remained on Hill0"
    assert (24, 24) not in dests, "Ant remained on Hill1"

    # Hill1 附近应至少保留 1 只外环守卫 (d in {1, 2})
    hill1_outer = [
        pos for pos in dests
        if 1 <= (min(abs(pos[0] - 24), h - abs(pos[0] - 24)) + min(abs(pos[1] - 24), w - abs(pos[1] - 24))) <= 2
    ]
    assert len(hill1_outer) >= 1, f"Hill1 lost outer garrison: dests={dests}"

    # Hill0 面对威胁不应让所有 4 只全部跑去远离 Hill0 的地方
    hill0_defenders = [
        pos for pos in dests
        if (min(abs(pos[0] - 6), h - abs(pos[0] - 6)) + min(abs(pos[1] - 6), w - abs(pos[1] - 6))) <= 8
    ]
    assert len(hill0_defenders) >= 3, f"Hill0 defenders pulled away: dests={dests}"


def test_local_bounded_food_gathering_without_n16_gate_and_memory_food() -> None:
    """验证无 N>=16 限制下的局部 1 对 1 采食分配与合法记忆食物采食点。"""
    h, w = 28, 28
    # 故意放置 >= 18 只友军与一颗单果，检验无 N>=16 屏蔽导致饥荒
    mine = [
        (10 + i // 6, 10 + i % 6) for i in range(18)
    ]
    hills = [(2, 2, 0), (24, 24, 1)]
    food = [(9, 12)]  # 贴近顶部的一颗食物，合法采食点之一是 (9, 11) / (9, 13) / (8, 12) / (10, 12)

    obs, water_arr, seen_arr, explored_arr, mem = _make_obs(
        h, w, mine=mine, food=food, hills=hills,
    )
    teacher = TacticalV2Teacher()
    actions = teacher.orders(obs, water_arr, seen_arr, memory=mem, explored=explored_arr)
    dests = [_torus_step(r, c, int(act), h, w) for (r, c), act in zip(mine, actions)]
    assert (9, 12) not in dests
    # (10, 12) 已经正站在食物旁，应当维持或占住采食相邻格（与食物曼哈顿距离=1）
    adj_to_food = [
        d for d in dests
        if abs(d[0] - 9) + abs(d[1] - 12) == 1
    ]
    assert len(adj_to_food) >= 1, f"Food at (9,12) ignored when N=18: dests={dests}"

    # 记忆食物位于 explored & ~seen 区域时，周围有墙阻挡一侧，仅向合法可达采食格靠近
    water = np.zeros((h, w), dtype=bool)
    water[5, 19] = True
    water[4, 20] = True
    seen = np.zeros((h, w), dtype=bool)
    seen[2:12, 8:16] = True
    explored = np.zeros((h, w), dtype=bool)
    explored[2:12, 8:22] = True
    mem_food = {"food_seen": [[5, 20]], "hill_foe_seen": []}
    obs_m, w_m, s_m, e_m, m_m = _make_obs(
        h, w, mine=[(5, 15)], food=[], hills=[(5, 10, 0)],
        water=water, seen=seen, explored=explored, memory=mem_food,
    )
    act_m = TacticalV2Teacher().orders(obs_m, w_m, s_m, memory=m_m, explored=e_m)
    # (5, 20) 被西/北水域围挡，合法采集位为 (6, 20)/(5, 21)，从 (5, 15) 往东或往南均严格缩短到最近合法采集位的距离
    assert int(act_m[0]) in (1, 2), f"Expected East or South toward memory food gathering spot, got action {act_m[0]}"


def test_combat_move_aware_retreat_standoff_kill_and_hill_defense() -> None:
    """验证局部焦点战斗规则：1v2 撤退、1v1 安全对峙、2v1 果断击杀、近母巢敢死拦截。"""
    h, w = 24, 24
    hills = [(2, 2, 0), (20, 20, 1)]

    # 1) 1v2 撤退：己方孤蚁在 (12, 12)，敌方 2 只在 (12, 15) 与 (13, 15)
    # 往东 (12, 13) 会进入两只敌蚁的反击区，必须撤离/保持安全 (d2_min > 5)
    obs_1v2, w_1v2, s_1v2, e_1v2, m_1v2 = _make_obs(
        h, w, mine=[(12, 12)], foes=[(12, 15, 1), (13, 15, 1)], hills=hills,
    )
    act_1v2 = TacticalV2Teacher().orders(obs_1v2, w_1v2, s_1v2, memory=m_1v2, explored=e_1v2)
    dest_1v2 = _torus_step(12, 12, int(act_1v2[0]), h, w)
    # 若敌方下一步可能迈向己方，当前迈东 (12,13) 是绝对自杀（到 (12,14)/(13,14) 都落入 2v1 死区）
    assert dest_1v2 != (12, 13), f"1v2 ant stepped into focus trap at {dest_1v2}"
    assert int(act_1v2[0]) == 3 or _torus_d2(dest_1v2[0], dest_1v2[1], 12, 15, h, w) >= 9, (
        f"1v2 ant did not retreat safely: dest={dest_1v2}"
    )

    # 2) 1v1 安全对峙：己方 (12, 10) 对 敌方 (12, 13)，距离 d=3 且不在己方母巢 d<=4 内
    # 往东走到 (12, 11) 会与 (12, 13) 形成 d2=4<=5，对手不动即可 1v1 兑子，不得盲目迈入兑子陷阱
    obs_1v1, w_1v1, s_1v1, e_1v1, m_1v1 = _make_obs(
        h, w, mine=[(12, 10)], foes=[(12, 13, 1)], hills=hills,
    )
    act_1v1 = TacticalV2Teacher().orders(obs_1v1, w_1v1, s_1v1, memory=m_1v1, explored=e_1v1)
    dest_1v1 = _torus_step(12, 10, int(act_1v1[0]), h, w)
    assert _torus_d2(dest_1v1[0], dest_1v1[1], 12, 13, h, w) > 5, (
        f"1v1 ant walked into mutual-death d2<=5 trap at {dest_1v1}"
    )

    # 3) 2v1 击杀：己方 2 只 (12, 10) 与 (13, 11) 夹击敌方 1 只 (12, 13)
    # 两只友军可同时迈入敌蚁反击区或压缩空间形成 2v1 必杀，必须果断压上而非畏缩
    obs_2v1, w_2v1, s_2v1, e_2v1, m_2v1 = _make_obs(
        h, w, mine=[(12, 10), (13, 11)], foes=[(12, 13, 1)], hills=hills,
    )
    act_2v1 = TacticalV2Teacher().orders(obs_2v1, w_2v1, s_2v1, memory=m_2v1, explored=e_2v1)
    dests_2v1 = [_torus_step(r, c, int(a), h, w) for (r, c), a in zip([(12, 10), (13, 11)], act_2v1)]
    dists_before = [_torus_d2(12, 10, 12, 13, h, w), _torus_d2(13, 11, 12, 13, h, w)]
    dists_after = [_torus_d2(d[0], d[1], 12, 13, h, w) for d in dests_2v1]
    assert sum(dists_after) < sum(dists_before), (
        f"2v1 flank failed to press isolated enemy: before={dists_before}, after={dists_after}, dests={dests_2v1}"
    )

    # 4) 贴巢 1v1 敢死拦截：己方母巢在 (12, 10)，守卫在 (12, 11)，敌方逼近至 (12, 14)（距巢 d=4）
    # 守卫必须主动向外顶防拦截 (12, 12) 或坚守，绝不能后撤进母巢踩空自己母巢
    obs_def, w_def, s_def, e_def, m_def = _make_obs(
        h, w, mine=[(12, 11)], foes=[(12, 14, 1)], hills=[(12, 10, 0), (22, 22, 1)],
    )
    act_def = TacticalV2Teacher().orders(obs_def, w_def, s_def, memory=m_def, explored=e_def)
    dest_def = _torus_step(12, 11, int(act_def[0]), h, w)
    assert dest_def != (12, 10), "Hill guard stepped onto own hill instead of intercepting threat"


def test_persistent_exploration_even_with_known_enemy_hill() -> None:
    """验证发现敌巢后仍保持局部前沿探索（d_frontier <= 12 且 < d_hill - 4），避免 ThreeRoleTeacher 式探索枯竭。"""
    h, w = 36, 36
    # 已探索左半区，右半区边界外与下侧存在近距离未探索前沿；把东侧边界推到 22 保证南方前沿最近
    explored = np.zeros((h, w), dtype=bool)
    explored[6:22, 6:22] = True
    explored[6:10, 22:30] = True  # 仅通过窄观测走廊看到远处敌巢 (7, 29)
    seen = explored.copy()

    # 蚁群主体在 (16, 15..16) 一带，距敌巢 d_hill = |16-7| + |16-29| = 22，而距下方未探索前沿 (21, 15) 仅 d=4
    mine = [(16, 15), (16, 16), (17, 15), (8, 8)]
    hills = [(8, 8, 0), (7, 29, 1)]
    obs, water_arr, seen_arr, explored_arr, mem = _make_obs(
        h, w,
        mine=mine,
        hills=hills,
        seen=seen,
        explored=explored,
        memory={"food_seen": [], "hill_foe_seen": [[7, 29, 1]]},
    )
    actions = TacticalV2Teacher().orders(obs, water_arr, seen_arr, memory=mem, explored=explored_arr)
    # (17, 15) 紧挨南方未知前沿 (22, 15)，距前沿 d=5 <= 12 且远小于 d_hill-4=18，应向南拓展视野而非全军硬走顶廊
    dest_scout = _torus_step(17, 15, int(actions[2]), h, w)
    assert dest_scout == (18, 15), (
        f"Scout next to local frontier stopped exploring when far enemy hill was seen: moved to {dest_scout}"
    )


def test_real_env_multi_seat_multi_hill_rollout_stability() -> None:
    """在生成的 4p-2h 与 6p-3h 真实 Wasm 对局上运行 TacticalV2Teacher，验证多回合零碰撞零母巢滞留。"""
    proc_dir = Path("/home/host/project/ants/runs/audit_idea010/teacher-builder/proc_maps_v2")
    if not proc_dir.exists():
        pytest.skip("Procedural map pack proc_maps_v2 not present")

    map_4p = sorted(proc_dir.glob("*-4p-2h.json"))[:1]
    map_6p = sorted(proc_dir.glob("*-6p-3h.json"))[:1]
    test_maps = [str(p) for p in (map_4p + map_6p)]
    assert len(test_maps) >= 1, f"Expected multi-seat procedural maps in {proc_dir}"

    for map_path in test_maps:
        with Env(waves=1, matches_per_wave=1, max_turns=40, seed=42, maps=map_path) as env:
            step_data = env.reset()
            teachers: dict[int, TacticalV2Teacher] = {}
            memories: dict[int, dict | None] = {}
            exploreds: dict[int, np.ndarray | None] = {}

            turns_done = 0
            while step_data.seats and turns_done < 35:
                seat_indices: list[np.ndarray] = []
                seat_counts: list[int] = []
                for seat_obj in step_data.seats:
                    s_id = int(seat_obj.seat)
                    obs = seat_obj.obs
                    if s_id not in teachers:
                        teachers[s_id] = TacticalV2Teacher()
                        memories[s_id] = None
                        exploreds[s_id] = None
                    water, seen = known(obs)
                    mem = remember(memories[s_id], obs, mode="where")
                    exp = seen.copy() if exploreds[s_id] is None else (exploreds[s_id] | seen)
                    memories[s_id] = mem
                    exploreds[s_id] = exp

                    actions = teachers[s_id].orders(obs, water, seen, memory=mem, explored=exp)
                    mine = obs.get("mine", [])
                    assert len(actions) == len(mine)

                    h, w = water.shape
                    food_set = {(int(r), int(c)) for r, c in obs.get("food", [])}
                    own_hills = {(int(r), int(c)) for r, c, o in obs.get("hills", []) if int(o) == 0}
                    dests: set[tuple[int, int]] = set()
                    for (r, c), act in zip(mine, actions):
                        nr, nc = _torus_step(int(r), int(c), int(act), h, w)
                        assert not water[nr, nc], f"Map {map_path} turn {turns_done} seat {s_id}: water move {(nr, nc)}"
                        assert (nr, nc) not in food_set, f"Map {map_path} turn {turns_done} seat {s_id}: food move {(nr, nc)}"
                        assert (nr, nc) not in dests, f"Map {map_path} turn {turns_done} seat {s_id}: collision at {(nr, nc)}"
                        dests.add((nr, nc))
                        if (int(r), int(c)) in own_hills:
                            assert (nr, nc) not in own_hills, (
                                f"Map {map_path} turn {turns_done} seat {s_id}: own_hill hold/stay at {(r, c)}"
                            )

                    seat_indices.append(actions)
                    seat_counts.append(len(mine))

                merged_idx = np.concatenate(seat_indices) if seat_indices else np.zeros((0,), dtype=np.int64)
                step_data = env.step(orders_from_indices(merged_idx, seat_counts))
                turns_done += 1
            assert turns_done >= 10
