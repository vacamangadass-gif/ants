# 验证 tools/eval_antisat.py：拓扑同构散列 D4 与环面平移不变性、留出隔离、720 场 2p 与 480 场 4p/6p 赛程及 Hodge 分解。

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import eval_antisat
import eval_live_suite


def _shift_board(board: dict, dr_shift: int, dc_shift: int) -> dict:
    water = eval_antisat.decode_board_water(board)
    rows, cols = water.shape
    w2 = np.roll(np.roll(water, dr_shift, axis=0), dc_shift, axis=1)
    flat = w2.astype(np.uint8).ravel()
    runs: list[int] = []
    cur = int(flat[0])
    cnt = 1
    for v in flat[1:]:
        iv = int(v)
        if iv == cur:
            cnt += 1
        else:
            runs.extend([cur, cnt])
            cur = iv
            cnt = 1
    runs.extend([cur, cnt])
    hills2 = [[(int(r) + dr_shift) % rows, (int(c) + dc_shift) % cols] for r, c in board["hills"]]
    return {**board, "water": runs, "hills": hills2}


def _d4_board(board: dict, d4: int) -> dict:
    water = eval_antisat.decode_board_water(board)
    hills = [(int(r), int(c)) for r, c in board["hills"]]
    w2, h2 = eval_antisat._d4_transform_board(water, hills, d4)
    rr, cc = w2.shape
    flat = w2.astype(np.uint8).ravel()
    runs: list[int] = []
    cur = int(flat[0])
    cnt = 1
    for v in flat[1:]:
        iv = int(v)
        if iv == cur:
            cnt += 1
        else:
            runs.extend([cur, cnt])
            cur = iv
            cnt = 1
    runs.extend([cur, cnt])
    return {**board, "rows": rr, "cols": cc, "water": runs, "hills": [[r, c] for r, c in h2]}


def test_topological_isomorphism_hash_d4_and_torus_invariant() -> None:
    live_dir = REPO_ROOT / "runs" / "eval_repro_audit" / "live_season_maps"
    rect_board = json.loads((live_dir / "tinywide-maze-2p-1h.json").read_text(encoding="utf-8"))
    sq_board = json.loads((live_dir / "tiny-cave-2p-1h.json").read_text(encoding="utf-8"))

    for board in (rect_board, sq_board):
        base_hash = eval_antisat.topological_isomorphism_hash(board)
        for d4 in range(8):
            transformed = _d4_board(board, d4)
            shifted = _shift_board(transformed, 5, 7)
            assert eval_antisat.topological_isomorphism_hash(transformed) == base_hash
            assert eval_antisat.topological_isomorphism_hash(shifted) == base_hash

        # 检测到 D4 + 平移派生同构副本泄漏时必须立即报错拒绝
        with pytest.raises(ValueError, match="拓扑同构棋盘"):
            eval_antisat.verify_board_holdout_disjointness({
                "train": [board],
                "blind": [_shift_board(_d4_board(board, 3), 4, 9)],
            })


def test_opponent_family_isolation_guard() -> None:
    ok_res = eval_antisat.verify_opponent_family_isolation(
        train_opponents=["nano-bc", "exp011", "exp100_cal"],
        prescreen_opponents=["exp100_arb", "exp101_cal"],
        blind_opponents=["exp085_fix"],
    )
    assert ok_res["isolated"] is True

    with pytest.raises(ValueError, match="盲测对手家族"):
        eval_antisat.verify_opponent_family_isolation(
            train_opponents=["nano-bc", "exp100_cal"],
            prescreen_opponents=["exp100_arb"],
            blind_opponents=["exp101_cal"],
        )


def test_schedules_2p_720_and_multiseat_480_exact_counts_and_pairing() -> None:
    live_dir = REPO_ROOT / "runs" / "eval_repro_audit" / "live_season_maps"
    models_root = REPO_ROOT / "models"
    cache_dir = REPO_ROOT / "runs" / "phase0_diag" / "tmp" / "antisat_cache"
    boards = eval_live_suite.load_board_catalog(live_dir, cache_dir=cache_dir)
    boards_2p = [b for b in boards if b.players == 2]
    assert len(boards_2p) == 30

    models_4 = [
        eval_live_suite.load_model_spec(models_root / m)
        for m in ("exp100_cal", "exp101_cal", "exp101_b6", "exp100_arb")
    ]
    rows_720, meta_720 = eval_antisat.build_2p_720_schedule(boards_2p, models_4, base_seed=20261227)
    assert len(rows_720) == 720
    assert len(meta_720) == 720

    # 验证 720 场赛程内所有 flip=0/1 配对严格共享同一 seed
    by_pair_key: dict[tuple[int, str, int], dict[int, int]] = {}
    for row, mt in zip(rows_720, meta_720):
        k = (mt["pair_idx"], mt["map_id"], mt["seed_idx"])
        by_pair_key.setdefault(k, {})[mt["flip"]] = int(row["seed"])
    assert len(by_pair_key) == 360
    for seeds in by_pair_key.values():
        assert set(seeds.keys()) == {0, 1}
        assert seeds[0] == seeds[1]

    # 验证 480 场多席位预筛选赛程（192 场 4p + 288 场 6p）与严格配对背景阵容
    b_ms = eval_antisat.select_representative_multiseat_boards(boards, per_seat_target=6)
    assert len(b_ms[4]) == 6 and len(b_ms[6]) == 6
    opps = eval_live_suite.resolve_opponents(
        opponent_names=["exp033", "exp085_fix", "exp100_arb", "micro-bc"],
        models_root=models_root,
        starter_root=Path("/home/host/project/ants-starter/models"),
        exclude_names={"exp100_cal", "exp101_cal"},
    )
    rows_480, meta_480 = eval_antisat.build_multiseat_480_schedule(
        b_ms,
        candidate=eval_live_suite.load_model_spec(models_root / "exp101_cal"),
        baseline=eval_live_suite.load_model_spec(models_root / "exp100_cal"),
        opponents=opps,
    )
    assert len(rows_480) == 480
    assert sum(1 for r in rows_480 if r["seat_count"] == 4) == 192
    assert sum(1 for r in rows_480 if r["seat_count"] == 6) == 288

    by_trial: dict[str, dict[str, dict]] = {}
    rows_map = {r["id"]: r for r in rows_480}
    for mt in meta_480:
        by_trial.setdefault(mt["trial_key"], {})[mt["focal_model"]] = rows_map[mt["match_id"]]
    assert len(by_trial) == 240
    for pair in by_trial.values():
        assert set(pair.keys()) == {"exp100_cal", "exp101_cal"}
        assert pair["exp100_cal"]["seed"] == pair["exp101_cal"]["seed"]
        assert pair["exp100_cal"]["map"] == pair["exp101_cal"]["map"]


def test_hodge_antisymmetric_decomposition_detects_cycles() -> None:
    trans = eval_antisat.compute_hodge_antisymmetric_decomposition(
        ["A", "B", "C"],
        {("A", "B"): 0.7, ("B", "C"): 0.7, ("A", "C"): 0.9},
    )
    assert trans["three_cycles"] == []
    assert trans["non_transitivity_ratio"] < 0.1

    rps = eval_antisat.compute_hodge_antisymmetric_decomposition(
        ["R", "P", "S"],
        {("P", "R"): 0.8, ("R", "S"): 0.8, ("S", "P"): 0.8},
    )
    assert len(rps["three_cycles"]) == 1
    assert rps["non_transitivity_ratio"] > 0.99
