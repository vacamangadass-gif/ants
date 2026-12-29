# 验证 tools/eval_live_suite.py 同种子换座 H2H 调度修复。

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import eval_live_suite


def _resolve_models_root() -> Path:
    local_models = REPO_ROOT / "models"
    if (local_models / "exp100_cal" / "model.onnx").is_file():
        return local_models
    fallback = Path("/home/host/project/ants/models")
    if (fallback / "exp100_cal" / "model.onnx").is_file():
        return fallback
    raise FileNotFoundError("未找到 models/exp100_cal/model.onnx")


def _resolve_live_maps_dir() -> Path:
    cand = REPO_ROOT / "runs" / "eval_repro_audit" / "live_season_maps"
    if cand.is_dir():
        return cand
    fallback = Path("/home/host/project/ants/runs/eval_repro_audit/live_season_maps")
    if fallback.is_dir():
        return fallback
    raise FileNotFoundError("未找到 runs/eval_repro_audit/live_season_maps")


def test_h2h_flip_pairs_use_identical_seed() -> None:
    models_root = _resolve_models_root()
    live_maps_dir = _resolve_live_maps_dir()
    base = eval_live_suite.load_model_spec(models_root / "exp100_cal")
    cand = eval_live_suite.load_model_spec(models_root / "exp101_cal")
    opps = eval_live_suite.resolve_opponents(
        opponent_names=["exp011", "exp021"],
        models_root=models_root,
        starter_root=None,
        exclude_names={base.name, cand.name},
    )
    cache_dir = REPO_ROOT / "runs" / "phase0_diag" / "tmp" / "board_cache_test"
    boards = eval_live_suite.load_board_catalog(live_maps_dir, cache_dir=cache_dir)
    boards_2p = [b for b in boards if b.players == 2]
    assert len(boards_2p) == 30

    rows, trial_meta, h2h_meta = eval_live_suite.build_paired_live_schedule(
        boards=boards,
        evaluated_models=[base, cand],
        opponents=opps,
        seed=20261120,
        trials_2p_per_opp=1,
        trials_multiseat=1,
        include_h2h=True,
        baseline_name=base.name,
    )

    rows_by_id = {r["id"]: r for r in rows}
    by_map_pair: dict[tuple[str, str, str], dict[int, dict]] = {}
    for hm in h2h_meta:
        key = (hm["map_id"], hm["candidate"], hm["baseline"])
        by_map_pair.setdefault(key, {})[int(hm["candidate_seat"])] = rows_by_id[hm["match_id"]]

    assert len(by_map_pair) == 30
    seen_pair_seeds: set[int] = set()
    for (map_id, cand_name, base_name), flips in by_map_pair.items():
        assert set(flips.keys()) == {0, 1}, f"{map_id} 缺少 flip=0/1 配对"
        row_f0 = flips[0]
        row_f1 = flips[1]
        # 同图同配对的 flip=0 与 flip=1 必须使用完全相同的随机种子与棋盘路径
        assert row_f0["seed"] == row_f1["seed"], (
            f"{map_id} ({cand_name} vs {base_name}) 换座种子不一致: {row_f0['seed']} vs {row_f1['seed']}"
        )
        assert row_f0["map"] == row_f1["map"]
        # 席位顺序严格互换
        assert row_f0["seats"][0]["label"] == cand_name
        assert row_f0["seats"][1]["label"] == base_name
        assert row_f1["seats"][0]["label"] == base_name
        assert row_f1["seats"][1]["label"] == cand_name
        assert row_f0["seats"][0]["weights"] == row_f1["seats"][1]["weights"]
        assert row_f0["seats"][1]["weights"] == row_f1["seats"][0]["weights"]
        seen_pair_seeds.add(int(row_f0["seed"]))

    # 不同棋盘的 H2H 配对种子互不相同，且与常规配对赛程种子完全不相交
    assert len(seen_pair_seeds) == 30
    paired_seeds = {int(rows_by_id[mt["match_id"]]["seed"]) for mt in trial_meta}
    assert seen_pair_seeds.isdisjoint(paired_seeds)
