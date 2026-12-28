# IDEA-013 三阶交通流遥测、T14 受控分流、食物负反馈与 ONNX 导出单元测试。

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import onnxruntime as ort
import pytest
import torch

from tb_baselines import export as tb_export
from tb_baselines.coordination import compute_corridor_width_grid
from tb_baselines.dagger import InformationAlignmentGate
from tb_baselines.idea013_traffic import (
    GenericOnnxPolicyAgent,
    MISSING_VALUE,
    TrafficControlledTeacher,
    UnmaskedWhereOnnxPredictor,
    analyze_replay_three_stage,
    bootstrap_paired_ci,
    build_default_predictors,
    build_stage2_student_model,
    build_t14_corridor_map,
    decode_replays_with_wasm,
    mask_to_rle,
    run_env_matches_three_stage,
)
from tb_baselines.planes import Board, MOVES, VIEW_RADIUS2
from tb_baselines.teacher import HOLD, known

_WS_ROOT = Path(__file__).resolve().parents[2]
_HOST_ROOT = Path("/home/host/project/ants")
_MAIN_ROOT = _HOST_ROOT if _HOST_ROOT.exists() else _WS_ROOT
EXPECTED_DIGEST = "sha256:819166e7918117a1cbbd67dc042e7368a076a2dd45cea5122683983912d591e1"


def _asset(rel_path: str) -> Path:
    for base in (_WS_ROOT, _MAIN_ROOT):
        cand = base / rel_path
        if cand.exists():
            return cand.resolve()
    raise FileNotFoundError(f"未找到测试资产: {rel_path}")


def _registry_path() -> Path:
    return (_MAIN_ROOT / "baselines" / "games.toml").resolve()


def test_three_stage_telemetry_reveals_hidden_arbitration_loss_and_missing_fields(tmp_path: Path):
    os.environ["TINYBRAINS_REGISTRY"] = str(_registry_path())
    replay_path = _asset(
        "runs/exp101/live76_cal_vs_085fix_replays/h2h-2p-medium-maze-2p-3h-exp100_cal-vs-exp085_fix-f0.json"
    )
    dist_dir = _asset("dist")
    decoded = decode_replays_with_wasm([replay_path], dist_dir=dist_dir, work_tmp_dir=tmp_path)
    frames = decoded[str(replay_path.resolve())]
    replay_obj = json.loads(replay_path.read_text(encoding="utf-8"))

    # 1. 携带真实原始意图推理器时，准确拆解 exp100_cal 零表面阻塞下的仲裁隐藏损耗
    predictors = build_default_predictors(_MAIN_ROOT)
    res = analyze_replay_three_stage(replay_obj, frames, predictors_by_label=predictors)
    seat0, seat1 = res["seats"][0], res["seats"][1]
    assert seat0["label"] == "exp100_cal"
    assert seat1["label"] == "exp085_fix"

    assert seat0["M36_engine_blocked_rate"] == 0.0
    assert isinstance(seat0["M36_arb_forced_hold_rate"], float)
    assert isinstance(seat0["M36_arb_divert_rate"], float)
    assert seat0["M36_arb_forced_hold_rate"] + seat0["M36_arb_divert_rate"] > 0.0
    assert seat0["M36_calibrated_blocked_rate"] > 0.0
    assert seat0["replay_exec_match_rate"] >= 0.99
    assert seat0["M11_active_hill_razes"] + seat0["M14_lone_survivor_credits"] == 3
    assert isinstance(seat0["M44_corridor_mean_flux"], float)
    assert isinstance(seat0["M46_chokepoint_throughput_100"], float)

    # 2. 对黑盒模型不提供原始意图推理器时，相关字段必须显式记录为 "缺失"，严禁以 0 占位
    res_blackbox = analyze_replay_three_stage(replay_obj, frames, predictors_by_label={})
    bb0 = res_blackbox["seats"][0]
    assert bb0["M36_calibrated_blocked_rate"] == MISSING_VALUE
    assert bb0["M36_arb_forced_hold_rate"] == MISSING_VALUE
    assert bb0["M36_arb_divert_rate"] == MISSING_VALUE
    assert bb0["M38_arb_rewrite_rate"] == MISSING_VALUE


def test_t14_corridor_maps_pass_engine_validation_and_width_metrics(tmp_path: Path):
    reg_path = _registry_path()
    cli_env = os.environ.copy()
    cli_env["TINYBRAINS_REGISTRY"] = str(reg_path)
    map_files: list[Path] = []
    for w in (1, 2, 3):
        for dm in ("bypass_+2", "bypass_+4", "bypass_+8", "single_mouth"):
            board_dict, meta = build_t14_corridor_map(width=w, detour_mode=dm)
            mp = tmp_path / f"{meta['map_id']}.json"
            mp.write_text(json.dumps(board_dict, separators=(",", ":")), encoding="utf-8")
            map_files.append(mp)

            water = Board(board_dict["rows"], board_dict["cols"]).rle(board_dict["water"]).astype(bool)
            w_grid = compute_corridor_width_grid(water, use_cache=False)
            main_widths = [int(w_grid[r, c]) for r, c in meta["main_cells"]]
            assert min(main_widths) == w
            assert max(main_widths) == w
            if dm == "single_mouth":
                assert len(meta["bypass_cells"]) == 0
            else:
                assert len(meta["bypass_cells"]) > 0

    chk = subprocess.run(
        ["tinybrains", "maps", "check"] + [str(p) for p in map_files],
        cwd=str(_MAIN_ROOT),
        env=cli_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert chk.returncode == 0


def test_flux_diversion_vs_no_control_and_frontline_siege_guard():
    board_dict, _ = build_t14_corridor_map(width=1, detour_mode="bypass_+4")
    rows, cols = int(board_dict["rows"]), int(board_dict["cols"])
    b_helper = Board(rows, cols)
    water = b_helper.rle(board_dict["water"]).astype(bool)

    # 决策蚂蚁位于分叉口外侧 (5, 8)，主走廊 (4, 9..18) 内拥塞了 4 只友军，目标食物群位于出口厅
    ants = [(5, 8), (4, 10), (4, 12), (4, 14), (4, 16)]
    foods = [[4, 21], [4, 22], [5, 21], [5, 22], [6, 21]]
    explored = ~water
    vis = b_helper.dilate(b_helper.scatter(ants), VIEW_RADIUS2).astype(bool) | (~water)

    obs = {
        "size": [rows, cols],
        "mine": [list(p) for p in ants],
        "ids": list(range(len(ants))),
        "foes": [],
        "food": foods,
        "hills": [[5, 5, 0], [25, 29, 1]],
        "water": {"rle": mask_to_rle(water)},
        "vis": {"rle": mask_to_rle(vis)},
    }

    t_base = TrafficControlledTeacher(traffic_mode="no_control")
    t_flux = TrafficControlledTeacher(traffic_mode="flux_diversion")
    # 模拟前方狭窄走廊刚出现停滞，触发通量分流
    t_flux._prev_positions = {i: ants[i] for i in range(len(ants))}
    o_base = t_base.orders(obs, water, vis, explored=explored)
    o_flux = t_flux.orders(obs, water, vis, explored=explored)
    assert int(o_base[0]) == 0  # North 迈向窄主走廊入口 (4, 8)
    assert int(o_flux[0]) == 2  # South 绕行前往低负载旁路

    # 一旦敌方蚁穴或敌方守军进入前线围攻警戒区 (dist_hill <= 14)，必须立即关闭分流以守卫集结
    obs_front = dict(obs)
    obs_front["hills"] = [[5, 5, 0], [4, 20, 1]]
    obs_front["foes"] = [[4, 19, 1]]
    t_flux_front = TrafficControlledTeacher(traffic_mode="flux_diversion")
    t_flux_front._prev_positions = {i: ants[i] for i in range(len(ants))}
    o_flux_front = t_flux_front.orders(obs_front, water, vis, explored=explored)
    assert int(o_flux_front[0]) != 2  # 围攻区内禁止分流拆散队列


def test_single_mouth_temporal_stagger_avoids_own_hill_hold_and_respects_max_wait():
    board_dict, _ = build_t14_corridor_map(width=1, detour_mode="single_mouth")
    rows, cols = int(board_dict["rows"]), int(board_dict["cols"])
    b_helper = Board(rows, cols)
    water = b_helper.rle(board_dict["water"]).astype(bool)
    explored = ~water

    # 蚁穴 (5, 5) 上有 1 只蚂蚁，单口 (4, 9..11) 拥塞，入口外 (4, 8) 与 (5, 8) 排队
    ants = [(5, 5), (5, 8), (4, 8), (4, 9), (4, 10)]
    obs = {
        "size": [rows, cols],
        "mine": [list(p) for p in ants],
        "ids": [10, 11, 12, 13, 14],
        "foes": [],
        "food": [[4, 21]],
        "hills": [[5, 5, 0], [25, 29, 1]],
        "water": {"rle": mask_to_rle(water)},
        "vis": {"rle": mask_to_rle(~water)},
    }
    teacher = TrafficControlledTeacher(traffic_mode="temporal_stagger", stagger_max_wait=2)
    orders_1 = teacher.orders(obs, water, ~water, explored=explored)
    # 自己蚁穴 (5, 5) 上的蚂蚁严禁驻留，守住 M40 = 0.00%
    assert int(orders_1[0]) != HOLD
    # 验证错峰计数器受 stagger_max_wait=2 严格约束，不会无限停滞
    for _ in range(3):
        orders_n = teacher.orders(obs, water, ~water, explored=explored)
        assert int(orders_n[0]) != HOLD
    assert all(v <= 2 for v in teacher._stagger_streaks.values())


def test_duplicate_food_negative_feedback_and_alignment_gate():
    rows, cols = 28, 28
    water = np.zeros((rows, cols), dtype=bool)
    b_helper = Board(rows, cols)
    # 3 只蚂蚁集中靠近 F1 (10, 14)，另一颗食物 F2 位于 (14, 10)
    ants = [(10, 13), (10, 12), (11, 12)]
    foods = [[10, 14], [14, 10]]
    vis = b_helper.dilate(b_helper.scatter(ants), VIEW_RADIUS2).astype(bool)

    obs = {
        "size": [rows, cols],
        "mine": [list(p) for p in ants],
        "ids": [1, 2, 3],
        "foes": [],
        "food": foods,
        "hills": [[3, 3, 0]],
        "water": {"rle": mask_to_rle(water)},
        "vis": {"rle": mask_to_rle(vis)},
    }

    t_dup = TrafficControlledTeacher(traffic_mode="duplicate_food_feedback")
    gate = InformationAlignmentGate(teacher=t_dup)
    moves, order_str = gate.label(obs, memory={"food_seen": [], "hill_foe_seen": []}, explored=vis)
    assert len(moves) == 3 and len(order_str) == 3
    # Ant 0 (10,13) 已紧邻 F1；其余冗余蚂蚁不能全部往 East 扎堆追逐 F1
    assert any(int(moves[i]) != 1 for i in (1, 2))

    # 零迷雾泄漏检查：未探索区域放置水域不应改变仅在已知域内的决策
    water_hidden = water.copy()
    water_hidden[25, 25] = True
    water_known_seen, _ = known(obs)
    moves_clean = t_dup.orders(obs, water_known_seen, vis, explored=vis)
    moves_fog = t_dup.orders(obs, water_hidden, vis, explored=vis)
    np.testing.assert_array_equal(moves_clean, moves_fog)


def test_stage2_onnx_export_whitelist_budget_and_parity(tmp_path: Path):
    os.environ["TINYBRAINS_REGISTRY"] = str(_registry_path())
    ckpt_100 = _asset("runs/exp100/k4/best.pt")
    out_dir = tmp_path / "idea013_test_export"

    model = build_stage2_student_model(
        channels=40,
        blocks=3,
        stay_detour_bias=6.0,
        traffic_logit_bias=1.5,
        stay_logit_bias=-0.75,
        weights_path=ckpt_100,
    ).eval()

    metrics = tb_export.export(
        trunk=model,
        name="micro",
        out=out_dir,
        method="test_idea013: PerBlockResTrunk(40,3) + wavefront + traffic_bias=1.5",
        repro="pytest test_idea013_traffic.py",
        memory_flat_bytes=102400,
        memory_cell_bytes=1,
    )
    said = tb_export.verdict(
        out_dir / "model.onnx",
        out_dir / "manifest.json",
        memory_flat_bytes=102400,
        memory_cell_bytes=1,
    )
    assert said["ok"] is True
    assert said["engine_digest"] == EXPECTED_DIGEST
    assert int(said["size_metric_bytes"]) <= 131_072
    assert int(metrics["adapter_ops_max"]) <= 1_000_000
    assert int(metrics["infer_us_max"]) <= 500_000
    mem_rep = said["memory"]
    assert int(mem_rep["bytes_at_max"]) == 89_280
    assert int(mem_rep["round_trip"]["failed"]) == 0

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(out_dir / "model.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
    board_np = np.zeros((1, 7, 32, 32), dtype=np.int8)
    board_np[0, 6] = 1
    board_np[0, 0, 5:12, 5:10] = 1
    board_np[0, 2, 6, 12] = 1
    board_np[0, 3, 2, 4:20] = 1
    board_np[0, 4, 5, 5] = 1
    board_np[0, 5, 25, 25] = 1
    mem_np = np.zeros((1, 6, 32, 32), dtype=np.int8)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(p.half().float())
        pt_pol, pt_mem = model(torch.from_numpy(board_np), torch.from_numpy(mem_np))
    ort_pol, ort_mem = sess.run(None, {"board": board_np, "memory_in": mem_np})
    assert int((pt_pol.numpy().argmax(axis=1) != ort_pol.argmax(axis=1)).sum()) == 0
    assert int(np.abs(pt_mem.numpy().astype(np.int32) - ort_mem.astype(np.int32)).max()) == 0


def test_env_matches_three_stage_e2e_and_bootstrap(tmp_path: Path):
    os.environ["TINYBRAINS_REGISTRY"] = str(_registry_path())
    dist_dir = _asset("dist")
    board_dict, meta = build_t14_corridor_map(width=1, detour_mode="bypass_+4")
    mp = tmp_path / "t14_test_map.json"
    mp.write_text(json.dumps(board_dict, separators=(",", ":")), encoding="utf-8")

    specs = []
    for flip in (0, 1):
        c_cfg = {"label": "adaptive_steam", "kind": "teacher", "kwargs": {"traffic_mode": "adaptive_steam"}}
        b_cfg = {"label": "no_control", "kind": "teacher", "kwargs": {"traffic_mode": "no_control"}}
        seats = [c_cfg, b_cfg] if flip == 0 else [b_cfg, c_cfg]
        specs.append({
            "match_id": f"e2e-t14-f{flip}",
            "map_id": meta["map_id"],
            "map_path": str(mp),
            "seed": 20261399,
            "max_turns": 35,
            "seats": seats,
            "bypass_metadata": meta,
        })

    recs = run_env_matches_three_stage(
        specs,
        replays_dir=tmp_path / "replays",
        dist_dir=dist_dir,
        work_tmp_dir=tmp_path / "decode_tmp",
    )
    assert len(recs) == 2
    assert recs[0]["seed"] == recs[1]["seed"] == 20261399
    for rec in recs:
        for st in rec["seats"]:
            assert st["raw_counts"]["all_orders"] > 0
            assert isinstance(st["M36_calibrated_blocked_rate"], float)
            assert isinstance(st["M56_food_per_100_turns"], float)

    ci = bootstrap_paired_ci([2.0, 3.0, 1.5, 4.0, 2.5], n_boot=500, seed=7)
    assert ci["ci_low"] > 0.0
    assert ci["mean"] == pytest.approx(2.6, abs=1e-6)


def test_run_idea013_cli_parser_and_batch_guard():
    import tools.run_idea013 as cli_mod

    parser = cli_mod.build_parser()
    args = parser.parse_args(["exp133", "--smoke", "--seeds", "11,22,33"])
    assert args.cmd == "exp133"
    assert args.smoke is True
    assert args.batch_size == 64

    with pytest.raises(ValueError):
        cli_mod._train_single_seed_exp133(
            seed=1,
            data_path=Path("unused.jsonl.gz"),
            run_dir=Path("unused_run"),
            model_dir=Path("unused_model"),
            epochs=1,
            batch_size=128,
            lr=1e-3,
            traffic_logit_bias=0.0,
            init_weights=None,
            use_local_flock=False,
        )


def test_onnx_agent_and_where_predictor_multisant_count_gt5():
    exp085_dir = _asset("models/exp085_fix")
    exp100_dir = _asset("models/exp100_cal")
    exp100_ckpt = _asset("runs/exp100/k4/best.pt")

    rows, cols = 28, 28
    water = np.zeros((rows, cols), dtype=bool)
    ants = [[6, 6], [6, 8], [7, 10], [8, 12], [9, 14], [10, 16], [11, 18], [12, 20]]
    vis = Board(rows, cols).dilate(Board(rows, cols).scatter(ants), VIEW_RADIUS2).astype(bool)
    obs = {
        "size": [rows, cols],
        "mine": ants,
        "ids": list(range(1, len(ants) + 1)),
        "foes": [],
        "food": [[6, 7], [10, 17]],
        "hills": [[4, 4, 0], [22, 22, 1]],
        "water": {"rle": mask_to_rle(water)},
        "vis": {"rle": mask_to_rle(vis)},
    }

    pred_where = UnmaskedWhereOnnxPredictor(label="exp085_fix", model_dir=exp085_dir)
    u, r, a = pred_where.predict_turn(obs)
    assert u is not None and r is not None and a is not None
    assert len(u) == len(ants) == 8
    assert u == r == a

    agent_085 = GenericOnnxPolicyAgent(label="exp085_fix", model_dir=exp085_dir)
    exec_085, raw_085 = agent_085.act(obs)
    assert len(exec_085) == len(ants) == 8
    assert exec_085 == a
    assert raw_085 == exec_085

    agent_100 = GenericOnnxPolicyAgent(label="exp100_cal", model_dir=exp100_dir, raw_wavefront_ckpt=exp100_ckpt)
    exec_100, raw_100 = agent_100.act(obs)
    assert len(exec_100) == len(ants) == 8
    assert raw_100 is not None and len(raw_100) == 8


def test_run_idea013_4090_path_resolution_and_bin_fallback():
    import tools.run_idea013 as cli_mod

    env_ctx = cli_mod.ensure_runtime_env()
    assert cli_mod._MAIN_ROOT.exists()
    assert env_ctx["dist_dir"].exists()
    assert env_ctx["wasm"].exists()
    assert cli_mod.resolve_asset_path("dist/tb-ants.wasm") == env_ctx["wasm"]


def test_per_seat_colliding_ant_ids_and_single_mouth_m47_missing():
    rows, cols = 12, 12
    water = np.zeros((rows, cols), dtype=bool)
    water_rle = mask_to_rle(water)
    frames = [
        {
            "turn": 0,
            "size": [rows, cols],
            "water": {"rle": water_rle},
            "ants": [
                [4, 4, 0, 0],
                [8, 8, 1, 0],
            ],
            "food": [],
            "hills": [[2, 2, 0], [10, 10, 1]],
            "discovered": [[], []],
        },
        {
            "turn": 1,
            "size": [rows, cols],
            "water": {"rle": water_rle},
            "ants": [
                [4, 5, 0, 0],
                [8, 8, 1, 0],
            ],
            "food": [],
            "hills": [[2, 2, 0], [10, 10, 1]],
            "discovered": [[], []],
            "deaths": [],
            "razed": [],
        },
        {
            "turn": 2,
            "size": [rows, cols],
            "water": {"rle": water_rle},
            "ants": [
                [4, 4, 0, 0],
                [8, 8, 1, 0],
            ],
            "food": [],
            "hills": [[2, 2, 0], [10, 10, 1]],
            "discovered": [[], []],
            "deaths": [],
            "razed": [],
        },
    ]
    replay = {
        "match_id": "colliding-id-test",
        "map_id": "mediumasm-corridor-2p-1h",
        "seats": [{"seat": 0, "label": "s0"}, {"seat": 1, "label": "s1"}],
        "deltas": [{"t": 0, "a": ["E", "E"]}, {"t": 1, "a": ["W", "E"]}],
        "ranks": [1, 1],
        "scores": [1, 1],
        "reason": "turn_limit",
    }
    single_mouth_meta = {
        "map_id": "mediumasm-corridor-2p-1h",
        "main_cells": [(4, 5)],
        "bypass_cells": [],
    }
    res = analyze_replay_three_stage(replay, frames, predictors_by_label={}, bypass_metadata=single_mouth_meta)
    s0, s1 = res["seats"][0], res["seats"][1]
    assert s0["M36_engine_blocked_rate"] == 0.0
    assert s1["M36_engine_blocked_rate"] == 1.0
    assert s0["M64_osc2_rate"] == 1.0 and s0["M65_idle3_rate"] == 0.0
    assert s1["M64_osc2_rate"] == 0.0 and s1["M65_idle3_rate"] == 1.0
    assert s0["M47_bypass_diversion_ratio"] == MISSING_VALUE
    assert s1["M47_bypass_diversion_ratio"] == MISSING_VALUE


def test_collect_traffic_dataset_teacher_isolation_and_stage2_holdout_disjointness(tmp_path: Path):
    import eval_antisat
    import tools.run_idea013 as cli_mod

    env_ctx = cli_mod.ensure_runtime_env()
    os.environ["TINYBRAINS_REGISTRY"] = str(env_ctx["registry"])
    proc_dir = _asset("data/proc_maps_60")
    proc_manifest = json.loads((proc_dir / "manifest.json").read_text(encoding="utf-8"))
    train_maps = [str(Path(m["path"]).resolve()) for m in proc_manifest["maps"][:4]]
    out_gz = tmp_path / "isolated_rollout.jsonl.gz"
    res = cli_mod._collect_traffic_dataset(
        out_path=out_gz,
        seat_turns=40,
        maps_list=train_maps,
        seed=20261377,
        max_turns=15,
    )
    assert res["rows"] >= 40
    assert out_gz.exists()

    ood_dir = _asset("runs/eval_repro_audit/ood_maps")
    train_boards = [json.loads(Path(p).read_text(encoding="utf-8")) for p in train_maps]
    ood_boards = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(ood_dir.glob("*-2p-*.json"))[:4]]
    disjoint = eval_antisat.verify_board_holdout_disjointness({"train": train_boards, "ood_blind": ood_boards})
    assert disjoint["disjoint_iso_verified"] is True
    iso = eval_antisat.verify_opponent_family_isolation(
        train_opponents=["exp100_cal"],
        prescreen_opponents=["exp101_cal"],
        blind_opponents=["exp085_fix", "exp100_arb"],
    )
    assert iso["isolated"] is True
