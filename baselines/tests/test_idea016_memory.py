# IDEA-016 动态空间记忆、Backward Support Peeling、迷雾不确定性衰减、三端一致性与 T18 四档模型单元测试

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
_HOST_ROOT = Path("/home/host/project/ants")
_MAIN_ROOT = _HOST_ROOT if _HOST_ROOT.exists() else _REPO_ROOT
_BASELINES_SRC = _REPO_ROOT / "baselines" / "src"
_MAIN_TOOLS = _MAIN_ROOT / "tools" if (_MAIN_ROOT / "tools" / "metrics_m81.py").exists() else _REPO_ROOT / "tools"
for _p in (_BASELINES_SRC, _REPO_ROOT, _MAIN_TOOLS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from tb_baselines import adapters, export, nets, planes
from tb_baselines.idea016_memory import (
    DynamicWavefrontMemory,
    EXPECTED_ENGINE_DIGEST,
    MISSING,
    WhereMemoryArbitratedPolicy,
    ZeroMemoryArbitratedPolicy,
    backward_support_peel,
    build_idea016_model,
    converged_bellman_ford_oracle,
    run_exp161_t17_suite,
    verify_three_backend_parity,
)
from tb_baselines.train import bc

TEST_WORK_ROOT = _MAIN_ROOT / "runs" / "idea016" / "tmp" / "pytest_artifacts"


def _tinybrains_env() -> dict[str, str]:
    TEST_WORK_ROOT.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["TMPDIR"] = str(TEST_WORK_ROOT)
    if "TINYBRAINS_REGISTRY" not in env:
        env["TINYBRAINS_REGISTRY"] = str(_MAIN_ROOT / "baselines" / "games.toml")
    return env


def _cli() -> str:
    found = shutil.which("tinybrains")
    if found:
        return found
    brew = Path("/home/linuxbrew/.linuxbrew/bin/tinybrains")
    assert brew.exists(), "未找到 tinybrains 可执行文件"
    return str(brew)


def test_exp161_t17_delete_near_keep_far_m66_zero():
    report = run_exp161_t17_suite(m_peel=6, k_steps=8)
    assert report["M66_overall_max_collateral_drop"] == 0.0
    assert report["M66_overall_monotonicity_violations"] == 0
    assert report["full_module_far_hill_peak_after_near_delete"] == 127
    assert report["full_module_far_hill_nbr_after_near_delete"] == 126

    ss = report["single_source_64x64_clear_turns"]
    assert ss["original"]["clear_turn_hill_foe"] == 16
    assert ss["backward_support_peeling"]["clear_turn_hill_foe"] <= 6
    assert ss["backward_support_peeling"]["clear_turn_food"] < ss["original"]["clear_turn_food"]
    assert ss["backward_support_peeling"]["clear_turn_frontier"] < ss["original"]["clear_turn_frontier"]

    for case in report["two_hill_cases"]:
        assert case["backward_support_peeling"]["M66_max_collateral_drop"] == 0.0
        assert case["backward_support_peeling"]["M66_monotonicity_violations"] == 0


def test_backward_support_peeling_preserves_distant_gradient_inside_vis():
    trunk = nets.PerBlockResTrunk(channels=8, blocks=1, planes=13, dilate=True).eval()
    dyn = DynamicWavefrontMemory(
        trunk, k_steps=8, m_peel=6, arbitrate_rounds=3, fog_mode="combined", food_ttl=64, hill_grace=48
    ).eval()

    board = torch.zeros((1, 7, 24, 36), dtype=torch.int8)
    board[0, 6] = 1
    board[0, 5, 12, 8] = 1   # 近端敌丘
    board[0, 5, 12, 24] = 1  # 远端第二存活敌丘

    mem = torch.zeros((1, 6, 24, 36), dtype=torch.int8)
    with torch.no_grad():
        for _ in range(12):
            mem = dyn.step_memory_i8(board, mem)
        assert int(mem[0, 3, 12, 8].item()) == 127
        assert int(mem[0, 3, 12, 24].item()) == 127

        # 近端敌丘 (12, 8) 在视野内消失，远端敌丘 (12, 24) 存活（即使部分区域同样落入视野或迷雾）
        board_del = torch.zeros((1, 7, 24, 36), dtype=torch.int8)
        board_del[0, 6, 6:19, 2:15] = 1  # 视野覆盖近端敌丘，远端在迷雾中保持记忆
        for _ in range(4):
            mem = dyn.step_memory_i8(board_del, mem)

    # 远端存活敌丘梯度完整保留，且近端旧址收敛到由远端决定的真实距离 127 - 16 = 111
    assert int(mem[0, 1, 12, 8].item()) == 0
    assert int(mem[0, 1, 12, 24].item()) == 1
    assert int(mem[0, 3, 12, 24].item()) == 127
    assert int(mem[0, 3, 12, 23].item()) == 126
    assert int(mem[0, 3, 12, 8].item()) == 111


def test_fog_uncertainty_decay_food_expires_and_hill_respects_grace():
    trunk = nets.PerBlockResTrunk(channels=8, blocks=1, planes=13, dilate=True).eval()
    dyn = DynamicWavefrontMemory(
        trunk, k_steps=8, m_peel=6, arbitrate_rounds=3, fog_mode="combined", food_ttl=64, hill_grace=48
    ).eval()

    board_see = torch.zeros((1, 7, 24, 24), dtype=torch.int8)
    board_see[0, 6, 4:14, 4:14] = 1
    board_see[0, 2, 10, 10] = 1  # 食物
    board_see[0, 5, 8, 8] = 1    # 敌丘
    board_fog = torch.zeros((1, 7, 24, 24), dtype=torch.int8)

    m = torch.zeros((1, 6, 24, 24), dtype=torch.int8)
    with torch.no_grad():
        m = dyn.step_memory_i8(board_see, m)
        assert int(m[0, 0, 10, 10].item()) == 1
        assert int(m[0, 1, 8, 8].item()) == 1
        assert int(m[0, 3, 8, 8].item()) == 127
        assert int(m[0, 4, 10, 10].item()) == 127

        # 32 回合迷雾：食物置信度半衰期衰减至 63，敌丘仍在 48 回合宽限期内保持 127
        for _ in range(32):
            m = dyn.step_memory_i8(board_fog, m)
        assert int(m[0, 2, 10, 10].item()) == 95
        assert int(m[0, 4, 10, 10].item()) == 63
        assert int(m[0, 3, 8, 8].item()) == 127

        # 64 回合迷雾：食物过期清除为 0（phi_food 同步剥离清空），敌丘温和衰减但未丢失
        for _ in range(32):
            m = dyn.step_memory_i8(board_fog, m)
        assert int(m[0, 0, 10, 10].item()) == 0
        assert int(m[0, 4, 10, 10].item()) == 0
        assert int(m[0, 1, 8, 8].item()) == 1
        assert 90 <= int(m[0, 3, 8, 8].item()) < 127


def test_exp162_onnx_check_and_three_backend_parity():
    k4_pt = _MAIN_ROOT / "runs" / "exp100" / "k4" / "best.pt"
    assert k4_pt.exists(), f"缺少只读基线权重: {k4_pt}"
    ckpt = torch.load(k4_pt, map_location="cpu", weights_only=True)

    trunk = nets.PerBlockResTrunk(channels=40, blocks=3, planes=13, dilate=True).eval()
    dyn = DynamicWavefrontMemory(
        trunk, k_steps=8, m_peel=6, arbitrate_rounds=3, stay_detour_bias=6.0, fog_mode="combined", food_ttl=64, hill_grace=48
    ).eval()
    dyn.load_state_dict(ckpt["trunk"], strict=True)
    with torch.no_grad():
        dyn.trunk.head.bias[4] += -0.75

    out_dir = TEST_WORK_ROOT / "exp162_unit_export"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = _tinybrains_env()
    old_reg = os.environ.get("TINYBRAINS_REGISTRY")
    os.environ["TINYBRAINS_REGISTRY"] = env["TINYBRAINS_REGISTRY"]
    try:
        mp = out_dir / "model.onnx"
        manp = out_dir / "manifest.json"
        manp.write_text(adapters.dumps("tb.idea016_unit", memory="wavefront"))
        export.to_onnx(dyn, mp)
        export.halve(mp)
        export.shorten(mp)

        r = subprocess.run(
            [_cli(), "check", str(mp), str(manp), "--memory-flat-bytes", "102400", "--memory-cell-bytes", "1", "--json"],
            cwd=str(export.ROOT),
            capture_output=True,
            text=True,
            env=env,
        )
        assert r.returncode == 0, r.stderr
        said = json.loads(r.stdout)
        assert said["ok"] is True, said.get("reason")
        assert said["engine_digest"] == EXPECTED_ENGINE_DIGEST
        assert said["surface"]["ok"] is True
        assert said["surface"]["op_not_allowed"] == []
        assert said["graph"]["opset"] == 17
        assert said["size_metric_bytes"] <= 131072
        assert said["infer_us_max"] <= 500000
        mem = said["memory"]
        assert mem["cell_bytes"] == 6
        assert mem["bytes_at_max"] <= 89280
        assert mem["round_trip"]["checked"] == 202
        assert mem["round_trip"]["failed"] == 0

        parity = verify_three_backend_parity(
            dyn,
            mp,
            manp,
            work_dir=out_dir / "parity",
            map_paths=[_MAIN_ROOT / "dist" / "maps" / "basic-tiny-2p.json"],
            seed=90021,
            max_turns=30,
        )
        assert parity["total_ant_decisions_checked"] > 0
        assert parity["pt_vs_ort_int8_mem_max_diff"] == 0
        assert parity["ort_vs_tract_action_flips"] == 0
        assert parity["pt_vs_ort_action_flips"] == 0
        assert parity["pt_vs_tract_action_flips"] == 0
    finally:
        if old_reg is None:
            os.environ.pop("TINYBRAINS_REGISTRY", None)
        else:
            os.environ["TINYBRAINS_REGISTRY"] = old_reg


def test_t18_four_arms_build_export_and_cli_dry_run():
    env = _tinybrains_env()
    old_reg = os.environ.get("TINYBRAINS_REGISTRY")
    os.environ["TINYBRAINS_REGISTRY"] = env["TINYBRAINS_REGISTRY"]
    try:
        # 验证 0 / 2-where / 6-orig / 6-dynamic 均可在统一 3 轮仲裁下前向与导出合规 ONNX
        for arm, exp_ports, exp_cell_bytes in (
            ("0ch", False, 0),
            ("2ch_where", True, 2),
            ("6ch_orig", True, 6),
            ("6ch_dynamic", True, 6),
        ):
            m = build_idea016_model(arm, channels=8, blocks=1, arbitrate_rounds=3, stay_detour_bias=6.0).eval()
            assert getattr(m, "memory_ports", False) is exp_ports
            b = torch.zeros((1, 7, 24, 24), dtype=torch.int8)
            b[0, 6] = 1
            b[0, 0, 5, 5] = 1
            if exp_ports:
                mem_in = torch.zeros((1, exp_cell_bytes, 24, 24), dtype=torch.int8)
                pol_raw = m.forward_raw(b, mem_in)[0]
                pol, mem_out = m(b, mem_in)
                assert mem_out.shape == (1, exp_cell_bytes, 24, 24)
                assert mem_out.dtype == torch.int8
            else:
                mem_in = None
                pol_raw = m.forward_raw(b)[0]
                pol = m(b)
            assert pol_raw.shape == (1, 5, 24, 24)
            assert pol.shape == (1, 5, 24, 24)

            # 验证训练期 forward_raw 可正常执行单步交叉熵反向传播
            m.train(True)
            train_pol = m.forward_raw(b, mem_in)[0]
            loss = torch.nn.functional.cross_entropy(train_pol[:, :, 5, 5], torch.tensor([0], dtype=torch.long))
            loss.backward()
            m.zero_grad()
            m.eval()

            # 校验 0ch 无 memory_in/memory 端口，2ch_where 为 2 B/cell
            if arm in ("0ch", "2ch_where"):
                arm_dir = TEST_WORK_ROOT / f"t18_{arm}_export"
                if arm_dir.exists():
                    shutil.rmtree(arm_dir)
                arm_dir.mkdir(parents=True, exist_ok=True)
                mp = arm_dir / "model.onnx"
                manp = arm_dir / "manifest.json"
                manp.write_text(adapters.dumps(f"tb.t18_{arm}", memory=getattr(m, "memory_kind", False)))
                export.to_onnx(m, mp)
                export.halve(mp)
                export.shorten(mp)
                onnx_doc = onnx.load(str(mp))
                in_names = [i.name for i in onnx_doc.graph.input]
                out_names = [o.name for o in onnx_doc.graph.output]
                if arm == "0ch":
                    assert in_names == ["board"] and out_names == ["policy"]
                else:
                    assert in_names == ["board", "memory_in"] and out_names == ["policy", "memory"]
                said = export.verdict(mp, manp, memory_flat_bytes=102400, memory_cell_bytes=1)
                assert said["ok"] is True
                if arm == "2ch_where":
                    assert said["memory"]["cell_bytes"] == 2
                    assert said["memory"]["round_trip"]["failed"] == 0

        # 验证 Stage 2 CLI dry-run 与 batch_size 约束
        cli_out = TEST_WORK_ROOT / "cli_dry_run"
        cli_out.mkdir(parents=True, exist_ok=True)
        run_script = _REPO_ROOT / "tools" / "run_idea016.py"
        r163 = subprocess.run(
            [
                sys.executable,
                str(run_script),
                "exp163",
                "--out-dir",
                str(cli_out),
                "--models-root",
                str(_MAIN_ROOT / "models"),
                "--dry-run",
                "--flock",
            ],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            env=env,
        )
        assert r163.returncode == 0, r163.stderr
        p163 = json.loads((cli_out / "exp163_t18_plan.json").read_text(encoding="utf-8"))
        assert p163["historical_non_retrained_ref"]["name"] == "exp100_arb"
        assert [a["arm"] for a in p163["arms"]] == ["0ch", "2ch_where", "6ch_orig", "6ch_dynamic"]

        r164 = subprocess.run(
            [
                sys.executable,
                str(run_script),
                "exp164",
                "--out-dir",
                str(cli_out),
                "--candidates",
                str(_MAIN_ROOT / "models" / "exp100_cal"),
                "--maps",
                str(_MAIN_ROOT / "runs" / "eval_repro_audit" / "live_season_maps"),
                "--dry-run",
            ],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            env=env,
        )
        assert r164.returncode == 0, r164.stderr
        p164 = json.loads((cli_out / "exp164_blind_plan.json").read_text(encoding="utf-8"))
        assert p164["max_turns"] == 1000
    finally:
        if old_reg is None:
            os.environ.pop("TINYBRAINS_REGISTRY", None)
        else:
            os.environ["TINYBRAINS_REGISTRY"] = old_reg


def test_exp160_forensics_on_real_replay_and_frame_encoder_parity():
    from metrics_m81 import decode_rle_grid, decode_single_replay_wasm, reconstruct_observation_sequence
    from tb_baselines.idea016_memory import _build_board_from_frame, run_exp160_forensics

    replay_dir = _MAIN_ROOT / "runs" / "exp101" / "live76_cal_vs_100arb_replays"
    sample = replay_dir / "live-2p-tiny-cave-2p-1h-exp011-r0-exp100_cal.json"
    assert sample.exists()
    rep, frames = decode_single_replay_wasm(sample)
    obs_seq = reconstruct_observation_sequence(rep, frames, seat=0)
    rows_h, cols_w = int(frames[0]["size"][0]), int(frames[0]["size"][1])
    full_water = decode_rle_grid(frames[0]["water"]["rle"], rows_h, cols_w)
    known_mask = np.zeros((rows_h, cols_w), dtype=bool)
    bh = planes.Board(rows_h, cols_w)
    for t in range(int(rep["turns"])):
        b_fast, mine_fast = _build_board_from_frame(frames[t], 0, full_water, known_mask, bh)
        b_ref = planes.encode(obs_seq[t])
        assert np.array_equal(b_fast, b_ref)
        assert mine_fast == obs_seq[t]["mine"]

    # 在 2 场真实回放上执行端到端 EXP-160 审计并验证三元字段与缺失值规范
    res = run_exp160_forensics(
        replay_dirs=[replay_dir],
        models_cfg={
            "exp100_cal": {
                "weights_path": str(_MAIN_ROOT / "runs" / "exp100" / "k4" / "best.pt"),
                "stay_logit_bias": -0.75,
            }
        },
        max_matches_per_model=2,
        workers=1,
    )
    m_rep = res["models"]["exp100_cal"]
    assert m_rep["matches_audited"] == 2
    assert m_rep["active_hill_raze_delta"] == MISSING
    assert "three_way_breakdown" in m_rep
    assert m_rep["M60_residual_nonzero_cells_mean"] >= 0.0
    assert 0.0 <= m_rep["M62_residual_region_flip_rate"] <= 1.0
