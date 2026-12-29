from __future__ import annotations

from collections import Counter
from pathlib import Path
import random
import re

import pytest

import eval_trueskill_arena as arena


def _make_fake_roster_entries() -> dict[str, arena.ModelEntry]:
    roster: dict[str, arena.ModelEntry] = {}
    for idx, mid in enumerate(arena.ARENA_ROSTER_24):
        size_b = 12000 + idx * 10 if idx < 3 else 70000 + idx * 100
        roster[mid] = arena.ModelEntry(
            model_id=mid,
            weight_class=arena.classify_weight_class(size_b),
            size_metric_bytes=size_b,
            weights=Path(f"models/{mid}/model.onnx"),
            manifest=Path(f"models/{mid}/manifest.json"),
            check_raw={"ok": True},
        )
    return roster


def test_trueskill_soma_calibration_match_a_and_b() -> None:
    env = arena.make_soma_trueskill_env()
    assert env.backend is None
    err = arena.verify_trueskill_calibration(env, tol=1e-12)
    assert err < 1e-12


def test_weight_class_boundaries() -> None:
    assert arena.classify_weight_class(1) == "nano"
    assert arena.classify_weight_class(16384) == "nano"
    assert arena.classify_weight_class(16385) == "micro"
    assert arena.classify_weight_class(131072) == "micro"
    assert arena.classify_weight_class(131073) == "mini"
    assert arena.classify_weight_class(1048576) == "mini"
    assert arena.classify_weight_class(1048577) == "small"
    assert arena.classify_weight_class(8388608) == "small"
    assert arena.classify_weight_class(8388609) == "large"
    assert arena.classify_weight_class(67108864) == "large"
    with pytest.raises(ValueError):
        arena.classify_weight_class(67108865)


def test_effective_ranks_with_ties_and_forfeits() -> None:
    # 无弃权时直接沿用 engine_ranks（含平局）
    eff0, ff0 = arena.compute_effective_ranks(
        [1, 2, 2, 4],
        [{"strikes": 0}, {"strikes": 4}, {"strikes": 1}, {"forfeit": False, "strikes": 0}],
    )
    assert eff0 == [1, 2, 2, 4]
    assert ff0 == [False, False, False, False]

    # 引擎第 1 名达 strike_limit=5 被判定弃权后，必须排在全部未弃权席位之后
    eff1, ff1 = arena.compute_effective_ranks(
        [1, 2, 2, 4],
        [
            {"strikes": 5, "forfeit": False},
            {"strikes": 0, "forfeit": False},
            {"strikes": 0, "forfeit": False},
            {"strikes": 0, "forfeit": False},
        ],
    )
    assert ff1 == [True, False, False, False]
    assert eff1 == [4, 1, 1, 3]

    # 多席位弃权均排在非弃权席位之后
    eff2, ff2 = arena.compute_effective_ranks(
        [1, 2, 3, 4],
        [
            {"strikes": 6},
            {"strikes": 0},
            {"forfeit": True},
            {"strikes": 0},
        ],
    )
    assert ff2 == [True, False, True, False]
    assert eff2[1] < eff2[3] < eff2[0] <= eff2[2]


def test_round_reset_provisional_and_class_leaderboard_order() -> None:
    ratings = {
        "m_nano_b": arena.RatingState("m_nano_b", "nano", 12000, mu=28.0, sigma=2.1, matches=10, round_matches=10, wins=6),
        "m_micro_a": arena.RatingState("m_micro_a", "micro", 80000, mu=35.0, sigma=2.5, matches=10, round_matches=10, wins=9),
        "m_nano_a": arena.RatingState("m_nano_a", "nano", 12000, mu=28.0, sigma=2.1, matches=7, round_matches=7, wins=4),
        "m_sigma_hi": arena.RatingState("m_sigma_hi", "micro", 90000, mu=30.0, sigma=3.2, matches=12, round_matches=12, wins=5),
    }
    assert ratings["m_nano_b"].provisional is False
    assert ratings["m_nano_a"].provisional is True
    assert ratings["m_sigma_hi"].provisional is True

    # 同 rating 时严格按 model_id 字典序排位，且 weight_class 榜单严格继承 Open 相对顺序
    open_before = arena.sort_leaderboard(ratings)
    assert [r["model_id"] for r in open_before] == ["m_micro_a", "m_nano_a", "m_nano_b", "m_sigma_hi"]
    cls_views = arena.build_class_leaderboards(open_before)
    assert [r["model_id"] for r in cls_views["nano"]] == ["m_nano_a", "m_nano_b"]
    assert [r["open_rank"] for r in cls_views["nano"]] == [2, 3]
    assert [r["class_rank"] for r in cls_views["nano"]] == [1, 2]

    # Round Reset：sigma 上抬至 >= 5.0，mu 不收缩，清零 round_matches，保留累计战绩
    arena.apply_official_round_reset(ratings)
    for st in ratings.values():
        assert st.sigma >= 5.0
        assert st.round_matches == 0
    assert ratings["m_micro_a"].mu == pytest.approx(35.0)
    assert ratings["m_micro_a"].sigma == pytest.approx(5.0)
    assert ratings["m_micro_a"].matches == 10
    assert ratings["m_micro_a"].wins == 9


def test_real_map_pool_and_24_roster_files_present() -> None:
    pool = arena.load_arena_map_pool()
    assert {sc: len(bs) for sc, bs in pool.items()} == {2: 30, 3: 4, 4: 34, 6: 12, 8: 4}
    assert sum(len(bs) for bs in pool.values()) == 84

    # 验证 24 个选手文件均位于本地 models/ 且可通过一次真实 tinybrains check
    for mid in arena.ARENA_ROSTER_24:
        mdir = arena.REPO_ROOT / "models" / mid
        assert (mdir / "model.onnx").is_file()
        assert (mdir / "manifest.json").is_file()
    nano_entry = arena.run_tinybrains_check_entry("nano-bc", arena.REPO_ROOT / "models" / "nano-bc")
    assert nano_entry.weight_class == "nano"
    assert nano_entry.check_raw["ok"] is True


def test_scheduler_round1_round2_round3_quotas_and_no_mirrors() -> None:
    roster = _make_fake_roster_entries()
    model_ids = sorted(roster.keys())
    map_pool = arena.load_arena_map_pool()
    ratings = {
        mid: arena.RatingState(mid, roster[mid].weight_class, roster[mid].size_metric_bytes)
        for mid in model_ids
    }
    model_map_plays: dict[str, Counter[str]] = {mid: Counter() for mid in model_ids}
    global_map_plays: Counter[str] = Counter()
    recent_2p_pairs: set[frozenset[str]] = set()
    rng = random.Random(20261229)
    seed_counter = 1000

    # Round 1: 1a + 1b = 166 场，每个模型精确 24 场
    r1_rows: list[dict] = []
    for wid, mode in (("1a", "stratified_random"), ("1b", "adaptive")):
        rows, seed_counter = arena.schedule_wave(
            wid,
            "round1_seeding",
            arena.WAVE_QUOTAS[wid],
            ratings,
            roster,
            map_pool,
            model_map_plays,
            global_map_plays,
            recent_2p_pairs,
            mode,
            seed_counter,
            rng,
        )
        r1_rows.extend(rows)

    assert len(r1_rows) == 166
    r1_counts: dict[str, Counter[int]] = {m: Counter() for m in model_ids}
    for row in r1_rows:
        labels = [s["label"] for s in row["seats"]]
        assert len(set(labels)) == len(labels) == row["seat_count"]
        for m in labels:
            r1_counts[m][row["seat_count"]] += 1
    for m in model_ids:
        assert dict(r1_counts[m]) == {2: 6, 3: 2, 4: 8, 6: 6, 8: 2}

    # 模拟评分更新并检验 Round 2 四波总计 166 场且每模型同样 24 场
    for idx, m in enumerate(model_ids):
        ratings[m].mu = 20.0 + idx * 0.5
        ratings[m].sigma = 2.0
    arena.apply_official_round_reset(ratings)

    r2_rows: list[dict] = []
    for wid in ("2a", "2b", "2c", "2d"):
        rows, seed_counter = arena.schedule_wave(
            wid,
            "round2_finals",
            arena.WAVE_QUOTAS[wid],
            ratings,
            roster,
            map_pool,
            model_map_plays,
            global_map_plays,
            recent_2p_pairs,
            "adaptive",
            seed_counter,
            rng,
        )
        r2_rows.extend(rows)

    assert len(r2_rows) == 166
    r2_counts: dict[str, Counter[int]] = {m: Counter() for m in model_ids}
    for row in r2_rows:
        labels = [s["label"] for s in row["seats"]]
        assert len(set(labels)) == len(labels) == row["seat_count"]
        for m in labels:
            r2_counts[m][row["seat_count"]] += 1
    for m in model_ids:
        assert dict(r2_counts[m]) == {2: 6, 3: 2, 4: 8, 6: 6, 8: 2}

    # Round 3 Top-8 Showcase：56 2p + 16 4p + 8 8p = 80 场，拉丁方 8p 席位均衡，2p 有向全配对
    top8 = model_ids[-8:]
    r3_rows, _ = arena.schedule_round3_showcase(
        top8_ids=top8,
        roster=roster,
        map_pool=map_pool,
        model_map_plays=model_map_plays,
        global_map_plays=global_map_plays,
        seed_counter=seed_counter,
        rng=rng,
    )
    assert len(r3_rows) == 80
    by_sc = Counter(int(r["seat_count"]) for r in r3_rows)
    assert dict(by_sc) == {2: 56, 4: 16, 8: 8}

    directed_2p: set[tuple[str, str]] = set()
    seat_pos_8p: dict[str, set[int]] = {m: set() for m in top8}
    r3_4p_counts: Counter[str] = Counter()
    for r in r3_rows:
        sc = int(r["seat_count"])
        labels = [s["label"] for s in r["seats"]]
        assert len(set(labels)) == sc
        if sc == 2:
            directed_2p.add((labels[0], labels[1]))
        elif sc == 4:
            for m in labels:
                r3_4p_counts[m] += 1
        elif sc == 8:
            for pos, m in enumerate(labels):
                seat_pos_8p[m].add(pos)
    assert len(directed_2p) == 56
    assert all(r3_4p_counts[m] == 8 for m in top8)
    assert all(seat_pos_8p[m] == set(range(8)) for m in top8)


def test_plackett_luce_mm_order_invariance_and_accuracy() -> None:
    models = ["alpha", "beta", "gamma", "delta"]
    records = [
        {"id": "m1", "seats": [{"model": "alpha", "effective_rank": 1}, {"model": "beta", "effective_rank": 2}]},
        {"id": "m2", "seats": [{"model": "beta", "effective_rank": 1}, {"model": "gamma", "effective_rank": 2}]},
        {"id": "m3", "seats": [{"model": "gamma", "effective_rank": 1}, {"model": "delta", "effective_rank": 2}]},
        {"id": "m4", "seats": [{"model": "alpha", "effective_rank": 1}, {"model": "gamma", "effective_rank": 2}, {"model": "delta", "effective_rank": 3}]},
        {"id": "m5", "seats": [{"model": "beta", "effective_rank": 1}, {"model": "gamma", "effective_rank": 1}, {"model": "delta", "effective_rank": 3}]},
        {"id": "m6", "seats": [{"model": "alpha", "effective_rank": 1}, {"model": "beta", "effective_rank": 2}, {"model": "gamma", "effective_rank": 3}, {"model": "delta", "effective_rank": 4}]},
    ]
    res1 = arena.fit_plackett_luce_mm(records, models)
    assert res1["converged"] is True
    assert [r["model_id"] for r in res1["rankings"]] == ["alpha", "beta", "gamma", "delta"]

    # 同时打乱对局顺序和每场席位顺序，结果必须保持一致
    rng = random.Random(12345)
    shuffled = []
    for rec in records:
        seats_copy = [dict(s) for s in rec["seats"]]
        rng.shuffle(seats_copy)
        shuffled.append({"id": rec["id"], "seats": seats_copy})
    rng.shuffle(shuffled)
    res2 = arena.fit_plackett_luce_mm(shuffled, list(reversed(models)))

    t1 = {r["model_id"]: r["theta"] for r in res1["rankings"]}
    t2 = {r["model_id"]: r["theta"] for r in res2["rankings"]}
    for m in models:
        assert abs(t1[m] - t2[m]) < 1e-12


def test_pairwise_dominance_rps_and_perm_stability() -> None:
    top3 = ["a", "b", "c"]
    rps_records = [
        {"seats": [{"model": "a", "effective_rank": 1}, {"model": "b", "effective_rank": 2}]},
        {"seats": [{"model": "b", "effective_rank": 1}, {"model": "c", "effective_rank": 2}]},
        {"seats": [{"model": "c", "effective_rank": 1}, {"model": "a", "effective_rank": 2}]},
    ]
    diag = arena.compute_pairwise_dominance_diagnostics(top3, rps_records)
    assert diag["condorcet_winner"] is None
    assert diag["rps_cycle_count"] == 1
    assert diag["rps_cycles_3"] == [["a", "b", "c"]]
    assert diag["win_rate_matrix"]["a"]["b"] == 1.0
    assert diag["win_rate_matrix"]["b"]["a"] == 0.0

    # 验证 Spearman 相关性与 100 次 Finals 排列稳定性诊断结构
    assert arena.spearman_correlation([1.0, 2.0, 3.0], [10.0, 20.0, 30.0]) == pytest.approx(1.0)
    assert arena.spearman_correlation([1.0, 2.0, 3.0], [30.0, 20.0, 10.0]) == pytest.approx(-1.0)

    post_reset = [{"model_id": m, "mu": 25.0, "sigma": 5.0} for m in top3]
    env = arena.make_soma_trueskill_env()
    cur = {m: env.create_rating(25.0, 5.0) for m in top3}
    for rec in rps_records:
        ms = [s["model"] for s in rec["seats"]]
        rs = [s["effective_rank"] for s in rec["seats"]]
        for m, (rn,) in zip(ms, env.rate([(cur[x],) for x in ms], ranks=rs)):
            cur[m] = rn
    ordered = sorted(top3, key=lambda m: (-(cur[m].mu - 3.0 * cur[m].sigma), m))
    actual_rows = [
        {"model_id": m, "open_rank": idx, "rating": cur[m].mu - 3.0 * cur[m].sigma}
        for idx, m in enumerate(ordered, start=1)
    ]
    stab = arena.run_finals_permutation_stability(post_reset, rps_records, actual_rows, n_perms=25, seed=7)
    assert stab["n_permutations"] == 25
    assert stab["n_finals_matches"] == 3
    assert set(stab["per_model"].keys()) == set(top3)


def test_arena_runner_cleanliness_rules() -> None:
    src = Path(arena.__file__).read_text(encoding="utf-8")
    assert ("/" + "tmp") not in src
    assert not src.startswith("#!")
    assert not src.lstrip().startswith('"""')
    assert not re.search(r"try\s*:\s*\n\s*import", src)
