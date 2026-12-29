# IDEA-018 种群评估、反对称分解、对手隔离与 PSRO 混合调度单元测试套件。

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "baselines" / "src"
TOOLS_DIR = REPO_ROOT / "tools"
for _p in (str(SRC_DIR), str(REPO_ROOT), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eval_live_suite
from tb_baselines import export, nets
from tb_baselines import idea018_population as pop


def _dummy_boards(n: int, players: int = 2) -> list[eval_live_suite.BoardMeta]:
    terrains = ["maze", "cave", "rooms", "open"]
    out: list[eval_live_suite.BoardMeta] = []
    for i in range(n):
        out.append(
            eval_live_suite.BoardMeta(
                map_id=f"m{i:02d}-{terrains[i % 4]}-{players}p-{(i % 3) + 1}h",
                path=REPO_ROOT / "maps" / "basic-tiny-2p.json",
                players=players,
                rows=24 + 12 * (i % 3),
                cols=24 + 12 * (i % 4),
                hills_per_seat=(i % 3) + 1,
                terrain=terrains[i % 4],
                shape="square" if (i % 3) == (i % 4) else "rect",
            )
        )
    return out


def _dummy_models(names: list[str]) -> list[eval_live_suite.ModelSpec]:
    base = pop.DEFAULT_MODELS_DIR / "exp100_cal"
    return [eval_live_suite.ModelSpec(name=nm, weights=base / "model.onnx", manifest=base / "manifest.json") for nm in names]


def test_h2h_same_seed_across_flips_and_counts():
    boards_2p = _dummy_boards(30, players=2)
    models_4 = _dummy_models(["exp100_cal", "exp101_cal", "exp101_b6", "exp100_arb"])
    rows, meta = pop.build_same_seed_h2h_schedule(boards_2p, models_4, base_seed=20261227, seeds_per_map=2)
    assert len(rows) == 720
    assert len(meta) == 720

    # 验证每个 (pair, map_id, seed_idx) 下 flip=0 与 flip=1 的种子严格相等且席位正确互换
    by_pair_map_seed: dict[tuple[str, str, int], list[dict]] = {}
    for mt in meta:
        by_pair_map_seed.setdefault((mt["pair_key"], mt["map_id"], mt["seed_idx"]), []).append(mt)
    assert len(by_pair_map_seed) == 360
    row_by_id = {r["id"]: r for r in rows}
    for group in by_pair_map_seed.values():
        assert len(group) == 2
        g0, g1 = sorted(group, key=lambda x: x["flip"])
        assert g0["flip"] == 0 and g1["flip"] == 1
        assert g0["seed"] == g1["seed"]
        r0 = row_by_id[g0["match_id"]]
        r1 = row_by_id[g1["match_id"]]
        assert r0["seed"] == r1["seed"]
        assert r0["seats"][0]["label"] == r1["seats"][1]["label"]
        assert r0["seats"][1]["label"] == r1["seats"][0]["label"]


def test_multiseat_480_prescreen_schedule_counts_and_pairing():
    boards_by_seat = {4: _dummy_boards(6, players=4), 6: _dummy_boards(6, players=6)}
    focal = _dummy_models(["exp100_cal", "exp101_cal"])
    bgs_raw = _dummy_models(["exp100_arb", "exp101_b6", "exp085_fix", "exp033"])
    backgrounds = {
        4: [bgs_raw[:3], [bgs_raw[0], bgs_raw[2], bgs_raw[3]]],
        6: [
            [bgs_raw[0], bgs_raw[1], bgs_raw[0], bgs_raw[2], bgs_raw[1]],
            [bgs_raw[0], bgs_raw[2], bgs_raw[3], bgs_raw[1], bgs_raw[2]],
        ],
    }
    rows, meta = pop.build_multiseat_prescreen_schedule(
        boards_by_seat, focal_models=focal, backgrounds_by_seat=backgrounds, base_seed=20261280, seeds_per_map=2
    )
    assert len(rows) == 480
    assert sum(1 for m in meta if m["players"] == 4) == 192
    assert sum(1 for m in meta if m["players"] == 6) == 288

    # 确认同一 trial_key 下候选与基线具有完全相同的种子、席位号与背景席位
    by_trial: dict[str, list[dict]] = {}
    for m in meta:
        by_trial.setdefault(m["trial_key"], []).append(m)
    assert len(by_trial) == 240
    row_by_id = {r["id"]: r for r in rows}
    for t_items in by_trial.values():
        assert len(t_items) == 2
        m0, m1 = t_items
        assert m0["seed"] == m1["seed"]
        assert m0["focal_seat"] == m1["focal_seat"]
        r0 = row_by_id[m0["match_id"]]
        r1 = row_by_id[m1["match_id"]]
        for s_i in range(len(r0["seats"])):
            if s_i != m0["focal_seat"]:
                assert r0["seats"][s_i]["label"] == r1["seats"][s_i]["label"]


def test_antisymmetric_payoff_decomposition_transitive_and_rps():
    # 1) 严格传递性零和博弈: A_cyc 应恒为 0
    labels = ["A", "B", "C", "D"]
    ratings = np.array([0.30, 0.10, -0.15, -0.25])
    w_trans = 0.5 + (ratings[:, None] - ratings[None, :])
    res_t = pop.decompose_antisymmetric_payoff(labels, w_trans)
    assert abs(res_t["cyclic_energy_fraction"]) < 1e-12
    assert abs(res_t["nontransitivity_norm_ratio"]) < 1e-12
    assert abs(res_t["orthogonal_inner_product"]) < 1e-12
    assert res_t["strict_rps_cycles"] == []

    # 2) 纯石头剪刀布 3-环: 传递分量恒为 0, 环分量占 100%, Nash 均衡为 [1/3, 1/3, 1/3]
    w_rps = np.array([
        [0.5, 0.8, 0.2],
        [0.2, 0.5, 0.8],
        [0.8, 0.2, 0.5],
    ])
    res_r = pop.decompose_antisymmetric_payoff(["Rock", "Scissors", "Paper"], w_rps)
    assert abs(res_r["transitive_energy_fraction"]) < 1e-12
    assert abs(res_r["cyclic_energy_fraction"] - 1.0) < 1e-12
    assert len(res_r["strict_rps_cycles"]) == 1
    assert abs(res_r["triples"][0]["curl"] - 0.9) < 1e-6
    for p in res_r["nash_mixture"].values():
        assert abs(p - 1.0 / 3.0) < 1e-3
    assert res_r["nash_duality_gap"] < 1e-4

    # 3) 混合矩阵正交分解勾股定理校验 ||A||^2 == ||A_trans||^2 + ||A_cyc||^2
    w_mix = np.array([
        [0.50, 0.70, 0.65, 0.40],
        [0.30, 0.50, 0.75, 0.60],
        [0.35, 0.25, 0.50, 0.80],
        [0.60, 0.40, 0.20, 0.50],
    ])
    res_m = pop.decompose_antisymmetric_payoff(labels, w_mix)
    e_tot = res_m["frobenius_norm_total"] ** 2
    e_sum = res_m["frobenius_norm_transitive"] ** 2 + res_m["frobenius_norm_cyclic"] ** 2
    assert abs(e_tot - e_sum) < 1e-5
    assert abs(res_m["orthogonal_inner_product"]) < 1e-10
    assert res_m["nash_duality_gap"] < 1e-3


def test_bootstrap_and_missing_marker():
    vals = {f"map_{i:02d}": 0.5 + 0.01 * i for i in range(30)}
    b1 = pop.map_clustered_bootstrap(vals, n_boot=10000, seed=42)
    b2 = pop.map_clustered_bootstrap(vals, n_boot=10000, seed=42)
    assert b1 == b2
    assert b1["n_maps"] == 30
    assert b1["n_boot"] == 10000
    assert b1["ci95"][0] < b1["mean"] < b1["ci95"][1]
    assert pop.missing_if_none(None) == "缺失"
    assert pop.missing_if_none(0) == 0


def test_cross_host_4090_model_relocation_and_cli_resolution():
    fake_entry = {
        "opponent_id": "idea018_rush_train_wf",
        "model_dir": "/nonexistent/host/ants/models/idea018_rush_train_wf",
    }
    resolved = pop.resolve_opponent_model_dir(fake_entry, models_root=pop.DEFAULT_MODELS_DIR)
    assert resolved == (pop.DEFAULT_MODELS_DIR / "idea018_rush_train_wf").resolve()
    assert (resolved / "model.onnx").is_file()
    cli_path = pop.resolve_tinybrains_cli()
    assert Path(cli_path).exists()


@pytest.mark.parametrize("style", ["rush", "defensive", "congestion"])
@pytest.mark.parametrize("memory_mode", ["where", "wavefront"])
def test_style_modulated_wrapper_onnx_parity_and_legality(style: str, memory_mode: str):
    torch.manual_seed(7)
    arch = "res_trunk" if memory_mode == "wavefront" else "trunk"
    base = nets.build({"arch": arch, "channels": 16, "blocks": 2, "dilate": True}, memory=memory_mode).eval()
    params = pop.StyleParams(
        style=style,
        hill_gain=1.5,
        foe_gain=0.8,
        intercept_gain=1.6,
        caution_gain=1.2,
        cohesion_gain=1.0,
        choke_gain=0.4,
        stay_bias=-0.8 if style == "rush" else 0.3,
        stay_detour_bias=6.0 if style != "congestion" else 2.0,
        arbitrate_rounds=3,
    )
    wrapper = pop.StyleModulatedPolicyWrapper(base, params).eval()

    rows, cols = 24, 30
    board = torch.zeros((1, 7, rows, cols), dtype=torch.int8)
    board[0, 0, 5, 5] = 1
    board[0, 4, 5, 5] = 1
    board[0, 3, 4, 5] = 1  # N 为水域，必须被屏蔽
    board[0, 2, 5, 6] = 1  # E 为食物，必须被屏蔽
    board[0, 1, 7, 5] = 1  # 敌方蚂蚁
    board[0, 5, 10, 10] = 1  # 敌方蚁穴
    board[0, 6, :, :] = 1
    mem_planes = 6 if memory_mode == "wavefront" else 2
    mem_in = torch.zeros((1, mem_planes, rows, cols), dtype=torch.int8)

    with torch.no_grad():
        pol_pt, mem_pt = wrapper(board, mem_in)
    assert pol_pt.shape == (1, 5, rows, cols)
    assert mem_pt.shape == (1, mem_planes, rows, cols)
    assert mem_pt.dtype == torch.int8
    # N(0) 水域与 E(1) 食物动作对数几率必须处于屏蔽区间 (<= -5000)
    assert float(pol_pt[0, 0, 5, 5].item()) <= -5000.0
    assert float(pol_pt[0, 1, 5, 5].item()) <= -5000.0
    # 己方蚁穴存在合法南/西移动格，STAY(4) 不应成为首选
    assert int(pol_pt[0, :, 5, 5].argmax().item()) in (2, 3)

    # 导出 ONNX opset-17 并验证 ONNX Runtime 与 PyTorch 输出一致
    onnx_dir = pop.DEFAULT_RUNS_DIR / "tmp" / "pytest_onnx" / f"{style}_{memory_mode}"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = onnx_dir / "model.onnx"
    export.to_onnx(wrapper, onnx_path)
    export.halve(onnx_path)
    export.shorten(onnx_path)

    model_onnx = onnx.load(str(onnx_path))
    ops = {node.op_type for node in model_onnx.graph.node}
    assert "GreaterOrEqual" not in ops
    assert "LessOrEqual" not in ops

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    pol_ort, mem_ort = sess.run(["policy", "memory"], {"board": board.numpy(), "memory_in": mem_in.numpy()})
    assert np.array_equal(mem_ort, mem_pt.numpy())
    assert np.allclose(pol_ort, pol_pt.numpy(), atol=5e-2, rtol=1e-2)
    assert int(pol_ort[0, :, 5, 5].argmax()) == int(pol_pt[0, :, 5, 5].argmax().item())


def test_exp181_isolation_guards_reject_leakage_and_teachers():
    manifest = {
        "compliant_onnx_opponents": [
            {
                "opponent_id": "train_r1",
                "family": "rush",
                "split": "train",
                "exportable": True,
                "onnx_compliant": True,
                "base_checkpoint": "runs/exp085/best.pt",
                "weights_hash": "sha256:aaa",
            },
            {
                "opponent_id": "train_d1",
                "family": "defensive",
                "split": "train",
                "exportable": True,
                "onnx_compliant": True,
                "base_checkpoint": "runs/exp083/best.pt",
                "weights_hash": "sha256:bbb",
            },
            {
                "opponent_id": "train_c1",
                "family": "congestion",
                "split": "train",
                "exportable": True,
                "onnx_compliant": True,
                "base_checkpoint": "runs/exp033/best.pt",
                "weights_hash": "sha256:ccc",
            },
            {
                "opponent_id": "hold_r1",
                "family": "rush",
                "split": "blind_holdout",
                "exportable": True,
                "onnx_compliant": True,
                "base_checkpoint": "runs/exp092/best.pt",
                "weights_hash": "sha256:ddd",
            },
            {
                "opponent_id": "hold_d1",
                "family": "defensive",
                "split": "blind_holdout",
                "exportable": True,
                "onnx_compliant": True,
                "base_checkpoint": "runs/exp084/best.pt",
                "weights_hash": "sha256:eee",
            },
            {
                "opponent_id": "hold_c1",
                "family": "congestion",
                "split": "blind_holdout",
                "exportable": True,
                "onnx_compliant": True,
                "base_checkpoint": "runs/exp101/best.pt",
                "weights_hash": "sha256:fff",
            },
        ],
        "teacher_study_group": [
            {
                "opponent_id": "study_tactical_v2_teacher",
                "split": "study_only",
                "exportable": False,
                "onnx_compliant": False,
            }
        ],
    }
    pop.verify_manifest_isolation(manifest)

    manifest_path = pop.DEFAULT_RUNS_DIR / "tmp" / "pytest_manifest_test.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    # 试图在训练期加载盲测对手或不可导出教师必须立即报错
    with pytest.raises(ValueError):
        pop.load_opponents_by_split(manifest_path, split="train", requested_ids=["train_r1", "hold_r1"])
    with pytest.raises(ValueError):
        pop.load_opponents_by_split(manifest_path, split="train", requested_ids=["study_tactical_v2_teacher"])

    # 共享同一 base_checkpoint 或 weights_hash 的清单必须被 verify_manifest_isolation 拒绝
    bad_ckpt = json.loads(json.dumps(manifest))
    bad_ckpt["compliant_onnx_opponents"][3]["base_checkpoint"] = "runs/exp085/best.pt"
    with pytest.raises(ValueError):
        pop.verify_manifest_isolation(bad_ckpt)

    bad_teacher = json.loads(json.dumps(manifest))
    bad_teacher["compliant_onnx_opponents"].append({
        "opponent_id": "study_tactical_v2_teacher",
        "family": "rush",
        "split": "train",
        "exportable": False,
        "onnx_compliant": False,
        "base_checkpoint": "none",
        "weights_hash": "none",
    })
    with pytest.raises(ValueError):
        pop.verify_manifest_isolation(bad_teacher)


def test_psro_adaptive_mixture_and_scheduler_and_tail_metrics():
    scores = np.array([0.10, 0.50, 0.90])
    probs = pop.psro_adaptive_mixture(scores, eps_min=0.15, tau=0.15)
    assert abs(probs.sum() - 1.0) < 1e-12
    assert probs.min() >= 0.15 / 3.0 - 1e-12
    # 最弱胜率对手 (0.10) 获得最高采样权重
    assert probs[0] > probs[1] > probs[2]

    # 精确校验公式 p_j = (1 - eps) * softmax((0.5 - S_j) / tau) + eps / |Pi|
    raw = np.exp((0.5 - scores) / 0.15)
    expected = 0.85 * (raw / raw.sum()) + 0.15 / 3.0
    assert np.allclose(probs, expected, atol=1e-12)

    sched = pop.MixtureOpponentScheduler(["opp_hard", "opp_mid", "opp_easy"], regime="psro_adaptive", eps_min=0.15, tau=0.15, seed=7)
    sched.update_scores({"opp_hard": [0.0, 0.2], "opp_mid": [0.5, 0.5], "opp_easy": [1.0, 1.0]})
    p_after = sched.probabilities()
    assert p_after[0] > p_after[1] > p_after[2]

    # 验证 M07 与 M08 尾部指标计算准确性
    frame_metrics = []
    match_meta = []
    for i in range(10):
        opp = "opp_hard" if i < 5 else "opp_easy"
        rp = 0.2 if i == 0 else (0.4 if i < 5 else 0.9)
        mid = f"m_{i}"
        frame_metrics.append({
            "match_id": mid,
            "seats": [{
                "seat": 0,
                "rank": 1 if rp > 0.5 else 2,
                "rank_pct": rp,
                "score": 4,
                "hold_rate": 0.03,
                "on_own_hill_hold_rate": 0.0,
                "friendly_collision_rate": 0.001,
                "active_hills_razed": 1,
                "lone_survivor_hills_credited": 0,
                "infer_us_max": 20000,
                "strikes": 0,
                "forfeit": False,
            }],
        })
        match_meta.append({
            "match_id": mid,
            "players": 2,
            "map_id": f"map_{i}",
            "terrain": "cave" if i % 2 == 0 else "maze",
            "focal_model": "cand",
            "focal_seat": 0,
            "opponent_id": opp,
        })
    tail = pop.compute_tail_metrics_m07_m08(frame_metrics, match_meta, focal_model="cand")
    assert tail["m07_worst_opponent_id"] == "opp_hard"
    assert abs(tail["m07_worst_opponent_pct"] - 36.0) < 1e-6
    assert abs(tail["m08_worst_10pct_boards_pct"] - 20.0) < 1e-6
    assert tail["active_hills_razed_m11"] == 10
    assert tail["lone_survivor_hills_m14"] == 0


def test_code_hygiene_rules_for_idea018_files():
    files = [
        REPO_ROOT / "baselines" / "src" / "tb_baselines" / "idea018_population.py",
        REPO_ROOT / "tools" / "run_idea018.py",
        REPO_ROOT / "baselines" / "tests" / "test_idea018_population.py",
    ]
    for fp in files:
        text = fp.read_text(encoding="utf-8")
        first_line = text.splitlines()[0]
        assert not first_line.startswith("#!")
        assert not first_line.startswith('"""')
        assert not first_line.startswith("'''")
        forbidden_tmp = chr(47) + "tmp"
        assert forbidden_tmp not in text
        lines = text.splitlines()
        for idx, ln in enumerate(lines):
            if ln.strip().startswith("try:"):
                block = "\n".join(lines[idx : idx + 6])
                assert "import " not in block, f"禁止 try-except import: {fp}:{idx + 1}"


def test_stage2_cli_gpu_lock_and_alloc_conf():
    import os
    import run_idea018

    assert os.environ.get("PYTORCH_CUDA_ALLOC_CONF") == "expandable_segments:True"
    ap = run_idea018.build_parser()
    ns_default = ap.parse_args(["train-psro", "--regime", "psro_adaptive", "--run-dir", "r", "--export-dir", "e"])
    assert ns_default.flock_gpu is True
    ns_no_flock = ap.parse_args(["train-psro", "--regime", "psro_adaptive", "--run-dir", "r", "--export-dir", "e", "--no-flock"])
    assert ns_no_flock.flock_gpu is False
    ns_s2 = ap.parse_args(["run-stage2", "--no-flock", "--init-weights", "runs/exp100/k4/best.pt"])
    assert ns_s2.flock_gpu is False
    assert ns_s2.init_weights == "runs/exp100/k4/best.pt"


def test_stage2_mixed_2p_4p_smoke_harvest_psro_and_logit_parity(tmp_path):
    import json
    import shutil
    import onnxruntime as ort
    import torch
    from tb_baselines import export, nets
    from tb_baselines.env import Env

    manifest = pop.DEFAULT_RUNS_DIR / "exp181_opponent_manifest.json"
    init_pt = pop.resolve_existing_path("runs/exp100/k4/best.pt")
    maps_root = pop.DEFAULT_RUNS_DIR / "maps"
    train_2p = next((maps_root / "train").glob("*-2p-*.json"))
    train_4p = next((maps_root / "train").glob("*-4p-*.json"))
    val_2p = next((maps_root / "val").glob("*-2p-*.json"))
    val_4p = next((maps_root / "val").glob("*-4p-*.json"))

    tr_dir = tmp_path / "maps_train"
    va_dir = tmp_path / "maps_val"
    tr_dir.mkdir()
    va_dir.mkdir()
    for src, dst_dir in ((train_2p, tr_dir), (train_4p, tr_dir), (val_2p, va_dir), (val_4p, va_dir)):
        shutil.copy2(src, dst_dir / src.name)

    run_dir = tmp_path / "smoke_run"
    exp_dir = tmp_path / "smoke_export"
    res = pop.train_exp182_regime(
        regime="psro_adaptive",
        seed=101,
        manifest_path=manifest,
        train_maps_dir=tr_dir,
        val_maps_dir=va_dir,
        out_dir=run_dir,
        export_dir=exp_dir,
        init_weights=init_pt,
        iters=2,
        critic_warmup_iters=1,
        rollout_steps=12,
        waves=2,
        matches_per_wave=1,
        max_turns=120,
        minibatch=16,
        epochs=1,
        lr=0.0,
        stay_detour_bias=6.0,
        stay_logit_bias=-0.75,
        device_name="cpu",
        flock_gpu=False,
        smoke=True,
    )
    history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
    assert len(history) == 3
    # 即使 episodes == 0，未结束轨迹保留在 batch 中也必须产出真实样本用于更新
    assert all(int(rec.get("samples", 0)) > 0 for rec in history)
    assert history[-1]["samples"] > 0
    assert sum(res["final_scheduler"]["match_counts"].values()) > 0
    assert res["tinybrains_check"]["ok"] is True

    # 校验校准后验证推理与 best.pt / 导出 ONNX 严格一致（lr=0.0 时权重完全一致）
    ckpt = torch.load(init_pt, map_location="cpu", weights_only=True)
    best_ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    spec = dict(export.classes()["micro"])
    spec.update(ckpt.get("spec", {}))
    spec.pop("stride", None)
    val_actor = nets.build(spec, memory="wavefront").eval()
    val_actor.load_state_dict(ckpt["trunk"], strict=True)
    val_actor.stay_detour_bias = 6.0
    val_actor.arbitrate_rounds = 3
    with torch.no_grad():
        val_actor.trunk.head.bias[4] += -0.75

    exp_actor = nets.build(spec, memory="wavefront").eval()
    exp_actor.load_state_dict(best_ckpt["trunk"], strict=True)
    exp_actor.stay_detour_bias = 6.0
    exp_actor.arbitrate_rounds = 3
    with torch.no_grad():
        exp_actor.trunk.head.bias[4] += -0.75

    with Env(waves=1, matches_per_wave=1, max_turns=20, seed=11, maps=str(val_2p)) as env:
        step = env.reset()
        b_np = step.groups[0].boards[:1]
        h, w = b_np.shape[2], b_np.shape[3]
        mem_np = np.zeros((1, pop.WAVEFRONT_N_MEMORY, h, w), dtype=np.int8)
        with torch.no_grad():
            pt_logits, pt_mem = val_actor(torch.from_numpy(b_np), torch.from_numpy(mem_np))
            exp_logits, exp_mem = exp_actor(torch.from_numpy(b_np), torch.from_numpy(mem_np))
        assert np.allclose(pt_logits.numpy(), exp_logits.numpy(), atol=1e-6)
        assert np.array_equal(pt_mem.numpy(), exp_mem.numpy())
        sess = ort.InferenceSession(str(exp_dir / "model.onnx"), providers=["CPUExecutionProvider"])
        pol_ort, mem_ort = sess.run(["policy", "memory"], {"board": b_np, "memory_in": mem_np})
        assert np.array_equal(pt_mem.numpy(), mem_ort)
        mine = step.seats[0].obs["mine"]
        assert len(mine) > 0
        rr = [r for r, _ in mine]
        cc = [c for _, c in mine]
        pt_mine = pt_logits[0][:, rr, cc].numpy()
        ort_mine = pol_ort[0][:, rr, cc]
        assert np.allclose(pt_mine, ort_mine, atol=5e-2, rtol=1e-2)
        assert np.array_equal(pt_mine.argmax(axis=0), ort_mine.argmax(axis=0))


def test_runner_terminal_reward_early_elimination_and_val_per_seat_opp_memory(tmp_path):
    import torch
    from tb_baselines import export, nets
    from tb_baselines.env import Ended, Group, Seat, Step
    from tb_baselines.train.mappo import MAPPOTrajectory, RewardConfig

    manifest = pop.DEFAULT_RUNS_DIR / "exp181_opponent_manifest.json"
    train_opps = pop.load_opponents_by_split(manifest, split="train")
    opp_drivers = {
        e["opponent_id"]: pop.CompliantONNXOpponentDriver(pop.resolve_opponent_model_dir(e), name=e["opponent_id"])
        for e in train_opps[:2]
    }
    opp_ids = list(opp_drivers.keys())
    val_4p = str(next((pop.DEFAULT_RUNS_DIR / "maps" / "val").glob("*-4p-*.json")))

    init_pt = pop.resolve_existing_path("runs/exp100/k4/best.pt")
    ckpt = torch.load(init_pt, map_location="cpu", weights_only=True)
    spec = dict(export.classes()["micro"])
    spec.update(ckpt.get("spec", {}))
    spec.pop("stride", None)
    actor = nets.build(spec, memory="wavefront")
    actor.load_state_dict(ckpt["trunk"], strict=True)

    # 1) 验证 _quick_validation_score 在 4p 棋盘上隔离多席位对手记忆并完整恢复 actor 参数
    orig_bias4 = float(actor.trunk.head.bias[4].item())
    actor.train()
    mean_sr, by_opp = pop._quick_validation_score(
        actor,
        [val_4p],
        opp_drivers,
        opp_ids,
        max_turns=25,
        seed=5,
        n_eval=1,
        stay_detour_bias=6.0,
        stay_logit_bias=-0.75,
        arbitrate_rounds=3,
    )
    assert 0.0 <= mean_sr <= 1.0
    assert sum(len(v) for v in by_opp.values()) == 1
    assert actor.training is True
    assert float(actor.stay_detour_bias) == 0.0
    assert abs(float(actor.trunk.head.bias[4].item()) - orig_bias4) < 1e-6

    # 2) 验证 4p 中途淘汰与终局奖励结算不丢失最后一步得分变化
    class _DummyEnv:
        def __init__(self, first_step):
            self._first = first_step

        def reset(self):
            return self._first

    s_obs = {"size": [8, 8], "mine": [[1, 1], [1, 2]]}
    prev_step = Step(
        seats=[
            Seat(ep=7, seat=0, wave=0, match=0, turn=4, obs=s_obs),
            Seat(ep=7, seat=1, wave=0, match=0, turn=4, obs=s_obs),
            Seat(ep=7, seat=2, wave=0, match=0, turn=4, obs=s_obs),
            Seat(ep=8, seat=0, wave=1, match=0, turn=4, obs=s_obs),
            Seat(ep=8, seat=1, wave=1, match=0, turn=4, obs=s_obs),
        ],
        groups=[Group(size=(8, 8), indices=[0, 1, 2, 3, 4], boards=np.zeros((5, 7, 8, 8), dtype=np.int8))],
        scores={7: [2, 2, 2, 2], 8: [2, 2, 2, 2]},
        ended=[],
        turn=4,
    )
    model = pop.ActorCriticWithSeparateCritic(actor, privileged_dim=11, critic_channels=40)
    sched = pop.MixtureOpponentScheduler(opp_ids, regime="psro_adaptive", seed=3)
    runner = pop.PopulationMAPPORunner(model, _DummyEnv(prev_step), torch.device("cpu"), RewardConfig(score=1.0, ants=0.02, win=2.0), opp_drivers, sched)
    runner.ep_assignments = {7: (0, opp_ids[0]), 8: (0, opp_ids[1])}
    t7 = MAPPOTrajectory(obs=[s_obs], last_score=2, last_rival=2.0, last_ants=2, primed=True)
    t8 = MAPPOTrajectory(obs=[s_obs], last_score=2, last_rival=2.0, last_ants=2, primed=True)
    runner.open = {(7, 0): t7, (8, 0): t8}
    runner.opp_memories[(7, 2)] = np.zeros((1, 2, 8, 8), dtype=np.int8)

    # ep=7 中途淘汰 seat 0 和 seat 2（ep 未结束）；ep=8 终局且 seat 0 得分增至 5 (+3 终局加分)
    runner.step = Step(
        seats=[Seat(ep=7, seat=1, wave=0, match=0, turn=5, obs=s_obs)],
        groups=[],
        scores={7: [1, 3, 2, 2]},
        ended=[Ended(ep=8, seat_count=4, ranks=[1, 2, 2, 2], scores=[5, 0, 0, 0], reason="solo", turns=5, map="m", map_id="m", seed=1)],
        turn=5,
    )
    runner._reward_and_close(prev_step)
    assert (7, 0) not in runner.open
    assert (7, 2) not in runner.opp_memories
    assert (8, 0) not in runner.open
    assert len(runner.done) == 2
    # ep=7: ds=-1, d_ants=-2 (-0.04), early win=-2.0 -> -3.04
    assert abs(t7.rewards[-1] - (-1.0 - 0.04 - 2.0)) < 1e-6
    # ep=8: ds=+3, d_ants=-2 (-0.04), win=+2.0 -> +4.96
    assert abs(t8.rewards[-1] - (3.0 - 0.04 + 2.0)) < 1e-6
    assert runner.recent_outcomes[opp_ids[1]] == [1.0]


def test_train_psro_sync_stay_bonus_export_and_fusion_gate_parity(tmp_path):
    import shutil
    import run_fusion_gate
    import run_idea018

    assert run_idea018.build_parser().parse_args(["train-psro", "--regime", "fixed_pool", "--run-dir", "r", "--export-dir", "e"]).sync_stay_bonus == 0.0
    assert run_idea018.build_parser().parse_args(["train-psro", "--regime", "fixed_pool", "--run-dir", "r", "--export-dir", "e", "--sync-stay-bonus", "1.5"]).sync_stay_bonus == 1.5
    assert run_idea018.build_parser().parse_args(["run-stage2", "--sync-stay-bonus", "1.5"]).sync_stay_bonus == 1.5

    manifest = pop.DEFAULT_RUNS_DIR / "exp181_opponent_manifest.json"
    init_pt = pop.resolve_existing_path("runs/exp100/k4/best.pt")
    maps_root = pop.DEFAULT_RUNS_DIR / "maps"
    train_2p = next((maps_root / "train").glob("*-2p-*.json"))
    val_2p = next((maps_root / "val").glob("*-2p-*.json"))

    tr_dir = tmp_path / "maps_train"
    va_dir = tmp_path / "maps_val"
    tr_dir.mkdir()
    va_dir.mkdir()
    shutil.copy2(train_2p, tr_dir / train_2p.name)
    shutil.copy2(val_2p, va_dir / val_2p.name)

    run_dir = tmp_path / "sync_run"
    exp_dir = tmp_path / "sync_export"
    res = pop.train_exp182_regime(
        regime="fixed_pool",
        seed=101,
        manifest_path=manifest,
        train_maps_dir=tr_dir,
        val_maps_dir=va_dir,
        out_dir=run_dir,
        export_dir=exp_dir,
        init_weights=init_pt,
        iters=1,
        critic_warmup_iters=0,
        rollout_steps=6,
        waves=1,
        matches_per_wave=1,
        max_turns=40,
        minibatch=16,
        epochs=1,
        lr=0.0,
        stay_detour_bias=6.0,
        stay_logit_bias=-0.75,
        sync_stay_bonus=1.5,
        device_name="cpu",
        flock_gpu=False,
        smoke=True,
    )
    assert res["sync_stay_bonus"] == 1.5
    assert res["tinybrains_check"]["ok"] is True

    best_ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    assert best_ckpt["sync_stay_bonus"] == 1.5
    assert "sync_kernel" not in best_ckpt["trunk"]
    assert not any(k.startswith("base.") for k in best_ckpt["trunk"])

    onnx_model = onnx.load(str(exp_dir / "model.onnx"))
    init_names = {init.name for init in onnx_model.graph.initializer}
    assert any(name.startswith("base.") for name in init_names)
    assert sum(1 for n in onnx_model.graph.node if n.op_type == "Conv") == 7

    loaded_pt = run_fusion_gate.load_pytorch_model_from_checkpoint(
        run_dir / "best.pt",
        stay_detour_bias=6.0,
        stay_logit_bias=-0.75,
        arbitrate_rounds=3,
    )
    assert isinstance(loaded_pt, pop.ConditionalSyncBufferGate)
    assert loaded_pt.sync_stay_bonus == 1.5

    parity = run_fusion_gate.run_three_backend_parity_check(
        model_dir=exp_dir,
        pt_checkpoint=run_dir / "best.pt",
        stay_detour_bias=6.0,
        stay_logit_bias=-0.75,
        arbitrate_rounds=3,
        out_dir=tmp_path / "parity_check",
    )
    assert parity["pass"] is True
    assert parity["ant_steps_checked"] > 0
    assert parity["ort_vs_tract_action_flips"] == 0
    assert parity["pt_vs_ort_action_flips"] == 0
    assert parity["pt_vs_tract_action_flips"] == 0
    assert parity["pt_vs_ort_int8_mem_max_abs_diff"] == 0
