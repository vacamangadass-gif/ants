# 验证 benchmarks/micro_scenarios_32.py：S01–S32 完整覆盖、D4 对称坐标与网格变换一致性、真实 ONNX 推理验证。

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks import micro_scenarios_32
from tb_baselines.planes import encode


def test_32_scenarios_catalog_complete_and_diagnostic_flagged() -> None:
    assert len(micro_scenarios_32.MICRO_SCENARIOS) == 32
    expected_ids = {f"S{i:02d}" for i in range(1, 33)}
    assert set(micro_scenarios_32.MICRO_SCENARIOS.keys()) == expected_ids

    cat_counts: dict[str, int] = {}
    for sid in sorted(expected_ids):
        sc = micro_scenarios_32.MICRO_SCENARIOS[sid]
        cat_counts[sc.category] = cat_counts.get(sc.category, 0) + 1
        case = micro_scenarios_32.build_scenario_case(sid)
        assert len(case["obs_seq"]) >= 1
        for obs in case["obs_seq"]:
            arr = encode(obs)
            assert arr.shape[0] == 1 and arr.shape[1] == 7
            assert arr.shape[2] == obs["size"][0] and arr.shape[3] == obs["size"][1]

    assert len(cat_counts) == 8
    assert all(v == 4 for v in cat_counts.values())


def test_d4_coord_grid_and_action_perm_consistency_on_rectangular_board() -> None:
    rows, cols = 24, 30
    r0, c0 = 5, 9
    for d4 in range(8):
        grid = np.zeros((rows, cols), dtype=np.int8)
        grid[r0, c0] = 1
        tr_grid = micro_scenarios_32.transform_grid_d4(grid, d4)
        nr, nc = micro_scenarios_32.transform_coord_d4(r0, c0, rows, cols, d4)
        exp_shape = micro_scenarios_32.d4_transformed_shape(rows, cols, d4)
        assert tr_grid.shape == exp_shape
        assert tr_grid[nr, nc] == 1
        assert int(tr_grid.sum()) == 1

        # 验证动作向量（N/E/S/W）在坐标变换前后严格对应 D4_ACTION_PERM[d4]
        for act_idx, (dr, dc) in enumerate(micro_scenarios_32.DELTAS):
            r1, c1 = r0 + dr, c0 + dc
            nr1, nc1 = micro_scenarios_32.transform_coord_d4(r1, c1, rows, cols, d4)
            mapped_act = micro_scenarios_32.D4_ACTION_PERM[d4][act_idx]
            mdr, mdc = micro_scenarios_32.DELTAS[mapped_act]
            assert (nr1 - nr, nc1 - nc) == (mdr, mdc), f"d4={d4}, act={act_idx} 映射不一致"


def test_real_exp100_cal_runs_all_32_micro_scenarios() -> None:
    model_dir = REPO_ROOT / "models" / "exp100_cal"
    rep = micro_scenarios_32.run_all_32_onnx(model_dir, d4_list=(0,))
    assert rep["diagnostic_only"] is True
    assert rep["cannot_replace_full_board_matches"] is True
    assert rep["total_runs"] == 32
    # S15 己方蚁穴离开与 S21/S22 幽灵敌穴清除在 exp100_cal 上必须通过
    by_id = {r["scenario_id"]: r for r in rep["results"]}
    assert by_id["S15"]["passed"] is True
    assert by_id["S21"]["passed"] is True
    assert by_id["S22"]["passed"] is True
    assert by_id["S26"]["latency_ms"] <= 500.0
