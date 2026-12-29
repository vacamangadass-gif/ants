# IDEA-015 参数共享循环卷积与神经规划单元测试与合规校验套件

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import warnings

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "baselines" / "src"
for _p in (str(SRC_ROOT), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tb_baselines import adapters, export, nets, planes
from tb_baselines.idea015_recurrent import (
    AdditiveRecurrentCell,
    D4EquivariantPolicyHead,
    D4TiedConv2d,
    GPPNRecurrentCell,
    RecurrentPlannerTrunk,
    VINRecurrentCell,
    WhereMemoryRecurrentPlanner,
    ZeroMemoryRecurrentPlanner,
    apply_stay_logit_bias,
    build_idea015_model,
    inspect_onnx_sharing,
    resolve_step_dilations,
)
from tb_baselines.train.bc import D4_LABEL_MAPS
from tools import run_idea015

warnings.filterwarnings("ignore", category=UserWarning, message=".*CUDA initialization.*")
warnings.filterwarnings("ignore", category=DeprecationWarning, message=".*legacy TorchScript-based ONNX export.*")

MAIN_REPO = run_idea015.resolve_project_root()
SCRATCH_ROOT = MAIN_REPO / "runs" / "idea015" / "tmp" / "pytest_artifacts"


def _resolve_existing(rel: str) -> Path:
    for base in (REPO_ROOT, MAIN_REPO):
        cand = base / rel
        if cand.exists():
            return cand.resolve()
    raise FileNotFoundError(f"未找到文件 {rel}")


def _tinybrains_env() -> dict[str, str]:
    env = os.environ.copy()
    if "TINYBRAINS_REGISTRY" not in env or not Path(env["TINYBRAINS_REGISTRY"]).exists():
        env["TINYBRAINS_REGISTRY"] = str(_resolve_existing("baselines/games.toml"))
    SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    env["TMPDIR"] = str(SCRATCH_ROOT)
    return env


def _export_probe(model: torch.nn.Module, sub_name: str, mem_kind: str | bool | None) -> tuple[Path, Path, dict]:
    out_dir = SCRATCH_ROOT / sub_name
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mp = out_dir / "model.onnx"
    manp = out_dir / "manifest.json"
    mem_arg = mem_kind if mem_kind else False
    manp.write_text(adapters.dumps(f"tb.{sub_name}", memory=mem_arg))
    model.eval()
    export.to_onnx(model, mp)
    export.halve(mp)
    export.shorten(mp)
    return mp, manp, inspect_onnx_sharing(mp)


def _apply_d4_tensor(x: torch.Tensor, op_idx: int) -> torch.Tensor:
    if op_idx == 0:
        return x
    if op_idx == 1:
        return torch.rot90(x, 1, dims=(-2, -1))
    if op_idx == 2:
        return torch.rot90(x, 2, dims=(-2, -1))
    if op_idx == 3:
        return torch.rot90(x, 3, dims=(-2, -1))
    if op_idx == 4:
        return torch.flip(x, dims=(-1,))
    if op_idx == 5:
        return torch.flip(x, dims=(-2,))
    if op_idx == 6:
        return x.transpose(-2, -1).contiguous()
    if op_idx == 7:
        return torch.flip(x, dims=(-2, -1)).transpose(-2, -1).contiguous()
    raise ValueError(f"非法 D4 op_idx={op_idx}")


class TestRecurrentUnitsAndTorusWrap:
    def test_step_dilation_schedules_enforce_24x24_safety(self):
        assert resolve_step_dilations(4, "fixed1") == [1, 1, 1, 1]
        assert resolve_step_dilations(5, "alt12") == [1, 2, 1, 2, 1]
        assert resolve_step_dilations(6, "cycle124") == [1, 2, 4, 1, 2, 4]
        assert resolve_step_dilations(5, "doubling_cap4") == [1, 2, 4, 4, 4]
        with pytest.raises(ValueError):
            resolve_step_dilations(2, explicit_dilations=[1, 9])

    @pytest.mark.parametrize("cell_type", ["additive", "gppn", "vin"])
    @pytest.mark.parametrize("H,W", [(24, 24), (36, 48), (120, 124)])
    def test_all_cells_wrap_safely_at_k8_from_24x24_to_120x124(self, cell_type: str, H: int, W: int):
        torch.manual_seed(15)
        cfg = {
            "arch": "recurrent",
            "cell_type": cell_type,
            "channels": 12,
            "inj_channels": 8,
            "short_channels": 8,
            "steps": 8,
            "dilation_mode": "cycle124",
            "branch_mode": "dual",
            "vin_actions": 4,
        }
        model = build_idea015_model(cfg, memory="wavefront").eval()
        b = torch.randint(0, 2, (1, 7, H, W), dtype=torch.int8)
        m = torch.zeros(1, 6, H, W, dtype=torch.int8)
        with torch.no_grad():
            pol, mem_out = model(b, m)
        assert pol.shape == (1, 5, H, W)
        assert mem_out.shape == (1, 6, H, W)
        assert mem_out.dtype == torch.int8
        assert torch.isfinite(pol).all()

    @pytest.mark.parametrize("cell_type", ["additive", "gppn", "vin"])
    def test_torus_shift_equivariance_across_24x24_boundaries(self, cell_type: str):
        torch.manual_seed(21)
        cfg = {
            "arch": "recurrent",
            "cell_type": cell_type,
            "channels": 12,
            "inj_channels": 8,
            "short_channels": 8,
            "steps": 8,
            "dilation_mode": "cycle124",
            "branch_mode": "dual",
        }
        trunk = build_idea015_model(cfg, memory=None).trunk.eval()
        b = torch.zeros(1, 7, 24, 24, dtype=torch.int8)
        b[0, 6, :, :] = 1
        b[0, 0, 0, 0] = 1
        b[0, 2, 23, 22] = 1
        b[0, 3, 1, 23] = 1
        b[0, 5, 22, 1] = 1
        shift_r, shift_c = 7, 11
        b_shifted = torch.roll(b, shifts=(shift_r, shift_c), dims=(-2, -1))
        with torch.no_grad():
            out = trunk(b)
            out_shifted = trunk(b_shifted)
        expected = torch.roll(out, shifts=(shift_r, shift_c), dims=(-2, -1))
        max_diff = float(torch.max(torch.abs(out_shifted - expected)).item())
        assert max_diff < 1e-4, f"{cell_type} 在 24x24 K=8 跨边界环面移位偏差过大: {max_diff}"

    @pytest.mark.parametrize("branch_mode", ["dual", "short_only", "long_only"])
    def test_t21_branch_modes_build_and_forward(self, branch_mode: str):
        cfg = {
            "arch": "recurrent",
            "cell_type": "gppn",
            "channels": 16,
            "inj_channels": 8,
            "short_channels": 8,
            "steps": 4,
            "branch_mode": branch_mode,
        }
        m = build_idea015_model(cfg, memory="wavefront").eval()
        b = torch.randint(0, 2, (1, 7, 24, 24), dtype=torch.int8)
        mem = torch.zeros(1, 6, 24, 24, dtype=torch.int8)
        with torch.no_grad():
            pol, mem_next = m(b, mem)
        assert pol.shape == (1, 5, 24, 24)
        assert mem_next.shape == (1, 6, 24, 24)
        if branch_mode == "short_only":
            assert m.trunk.cell is None and m.trunk.short_convs is not None
        elif branch_mode == "long_only":
            assert m.trunk.short_convs is None and m.trunk.cell is not None
        else:
            assert m.trunk.short_convs is not None and m.trunk.cell is not None


class TestD4EquivarianceAndKernelTying:
    @pytest.mark.parametrize("cell_type", ["additive", "gppn", "vin"])
    @pytest.mark.parametrize("memory_mode", [None, "wavefront"])
    def test_full_d4_group_equivariance_all_8_elements(self, cell_type: str, memory_mode: str | None):
        torch.manual_seed(99)
        cfg = {
            "arch": "recurrent",
            "cell_type": cell_type,
            "channels": 12,
            "inj_channels": 8,
            "short_channels": 8,
            "steps": 4,
            "dilation_mode": "alt12",
            "branch_mode": "dual",
            "d4_tie": True,
            "d4_head": True,
        }
        model = build_idea015_model(cfg, memory=memory_mode).eval()
        b_np = np.zeros((1, 7, 24, 28), dtype=np.int8)
        rng = np.random.default_rng(7)
        b_np[0, 6, :, :] = 1
        b_np[0, 3] = (rng.random((24, 28)) < 0.15).astype(np.int8)
        b_np[0, 0] = ((rng.random((24, 28)) < 0.10) & (b_np[0, 3] == 0)).astype(np.int8)
        b_np[0, 2] = ((rng.random((24, 28)) < 0.08) & (b_np[0, 3] == 0)).astype(np.int8)
        b_np[0, 5, 6, 9] = 1
        b_np[0, 4, 18, 20] = 1
        b = torch.from_numpy(b_np)
        m = torch.zeros(1, 6, 24, 28, dtype=torch.int8) if memory_mode == "wavefront" else None

        with torch.no_grad():
            if memory_mode == "wavefront":
                raw_ref, mem_ref = model.forward_raw(b, m)
                mem_in_ref = torch.cat([mem_ref[:, 0:2].float(), mem_ref[:, 2:6].float() / 127.0], dim=1)
                trunk_ref = model.trunk(torch.cat([b.float(), mem_in_ref], dim=1))
            else:
                raw_ref = model.raw_logits(b)
                mem_ref = None
                trunk_ref = model.trunk(b)

        for op_idx, perm in enumerate(D4_LABEL_MAPS):
            b_t = _apply_d4_tensor(b, op_idx)
            with torch.no_grad():
                if memory_mode == "wavefront":
                    m_t = _apply_d4_tensor(m, op_idx)
                    raw_t, mem_t = model.forward_raw(b_t, m_t)
                    assert torch.equal(mem_t, _apply_d4_tensor(mem_ref, op_idx))
                    mem_in_t = torch.cat([mem_t[:, 0:2].float(), mem_t[:, 2:6].float() / 127.0], dim=1)
                    trunk_t = model.trunk(torch.cat([b_t.float(), mem_in_t], dim=1))
                else:
                    raw_t = model.raw_logits(b_t)
                    trunk_t = model.trunk(b_t)

            expected_trunk = _apply_d4_tensor(trunk_ref, op_idx)
            expected_raw = _apply_d4_tensor(raw_ref, op_idx)
            for old_ch, new_ch in enumerate(perm):
                torch.testing.assert_close(
                    trunk_t[:, new_ch],
                    expected_trunk[:, old_ch],
                    rtol=1e-4,
                    atol=1e-5,
                )
                # 含 -1e4 掩码的 float32 ULP 为 2^-10 = 9.77e-4
                torch.testing.assert_close(
                    raw_t[:, new_ch],
                    expected_raw[:, old_ch],
                    rtol=1e-4,
                    atol=2e-3,
                )

    def test_d4_tied_conv_reduces_parameters_3x_and_supports_stay_bias(self):
        std_conv = torch.nn.Conv2d(16, 16, 3, bias=True)
        d4_conv = D4TiedConv2d(16, 16, bias=True)
        assert sum(p.numel() for p in d4_conv.parameters()) - 16 == (sum(p.numel() for p in std_conv.parameters()) - 16) // 3

        head = D4EquivariantPolicyHead(16)
        b0 = float(head.stay_conv.bias[0].item())
        head.add_stay_bias(-0.75)
        assert abs(float(head.stay_conv.bias[0].item()) - (b0 - 0.75)) < 1e-6


class TestONNXOpset17SharingAndZeroMemGate:
    def test_initializer_single_copy_sharing_invariant_across_k(self):
        init_counts = []
        init_bytes = []
        reuses = []
        for k in (1, 4, 6):
            torch.manual_seed(0)
            cfg = {
                "arch": "recurrent",
                "cell_type": "gppn",
                "channels": 36,
                "inj_channels": 18,
                "short_channels": 16,
                "steps": k,
                "dilation_mode": "alt12",
                "branch_mode": "dual",
            }
            model = build_idea015_model(cfg, memory="wavefront")
            _, _, sharing = _export_probe(model, f"share_gppn_k{k}", "wavefront")
            assert sharing["opset"] == 17
            assert sharing["single_copy_cast_verified"] is True
            assert sharing["duplicate_init_casts"] == {}
            assert sharing["fp32_initializer_count"] == 0
            init_counts.append(sharing["initializer_count"])
            init_bytes.append(sharing["initializer_nbytes"])
            reuses.append(sharing["max_weight_reuse"])

        assert len(set(init_counts)) == 1, f"初始化器数量随 K 膨胀: {init_counts}"
        assert len(set(init_bytes)) == 1, f"初始化器字节数随 K 膨胀: {init_bytes}"
        assert reuses == [1, 4, 6], f"卷积权重复用次数未随 K 增长: {reuses}"

    def test_gppn_and_vin_whitelist_and_tinybrains_check(self):
        env = _tinybrains_env()
        cli = export.cli()

        # 1. GPPN (Opset 17 + 白名单 + 6 B/cell 往返零失败)
        gppn_cfg = {
            "arch": "recurrent",
            "cell_type": "gppn",
            "channels": 38,
            "inj_channels": 18,
            "short_channels": 14,
            "steps": 4,
            "dilation_mode": "alt12",
            "branch_mode": "dual",
        }
        gppn_model = build_idea015_model(gppn_cfg, memory="wavefront")
        mp_g, manp_g, sh_g = _export_probe(gppn_model, "check_gppn_k4", "wavefront")
        for req_op in ("Conv", "Sigmoid", "Tanh", "Mul", "Add", "Sub", "Slice", "Concat"):
            assert req_op in sh_g["op_counts"], f"GPPN 缺少期望算子 {req_op}"

        r_g = subprocess.run(
            [cli, "check", str(mp_g), str(manp_g), "--memory-flat-bytes", "102400", "--memory-cell-bytes", "1", "--json"],
            cwd=REPO_ROOT, capture_output=True, text=True, env=env,
        )
        assert r_g.returncode == 0, r_g.stderr
        said_g = json.loads(r_g.stdout)
        assert said_g["ok"] is True
        assert said_g["surface"]["op_not_allowed"] == []
        assert said_g["size_metric_bytes"] <= 131_072
        assert said_g["ops_max"] <= 1_000_000
        assert said_g["memory"]["round_trip"]["failed"] == 0

        # 2. 无门控 VIN (含 ReduceMax，不含 Sigmoid/Tanh)
        vin_cfg = {
            "arch": "recurrent",
            "cell_type": "vin",
            "channels": 16,
            "inj_channels": 24,
            "vin_actions": 4,
            "steps": 4,
            "dilation_mode": "alt12",
            "branch_mode": "long_only",
        }
        vin_model = build_idea015_model(vin_cfg, memory="wavefront")
        mp_v, manp_v, sh_v = _export_probe(vin_model, "check_vin_k4", "wavefront")
        assert "ReduceMax" in sh_v["op_counts"]
        assert "Sigmoid" not in sh_v["op_counts"]
        assert "Tanh" not in sh_v["op_counts"]

        r_v = subprocess.run(
            [cli, "check", str(mp_v), str(manp_v), "--memory-flat-bytes", "102400", "--memory-cell-bytes", "1", "--json"],
            cwd=REPO_ROOT, capture_output=True, text=True, env=env,
        )
        assert r_v.returncode == 0, r_v.stderr
        said_v = json.loads(r_v.stdout)
        assert said_v["ok"] is True
        assert said_v["surface"]["op_not_allowed"] == []
        assert said_v["size_metric_bytes"] <= 131_072
        assert said_v["memory"]["round_trip"]["failed"] == 0

    def test_zero_memory_contingency_has_no_memory_ports_and_ort_parity(self):
        env = _tinybrains_env()
        cli = export.cli()
        cfg = {
            "arch": "recurrent",
            "cell_type": "gppn",
            "channels": 28,
            "inj_channels": 14,
            "short_channels": 12,
            "steps": 6,
            "dilation_mode": "alt12",
            "branch_mode": "dual",
        }
        model = build_idea015_model(cfg, memory=None).eval()
        assert isinstance(model, ZeroMemoryRecurrentPlanner)
        assert model.memory_ports is False
        assert model.memory_kind is None
        assert model.memory_planes == 0

        mp, manp, sh = _export_probe(model, "check_zero_mem_k6", None)
        assert sh["inputs"] == ["board"]
        assert sh["outputs"] == ["policy"]
        man_doc = json.loads(manp.read_text())
        assert [i["name"] for i in man_doc["inputs"]] == ["board"]
        assert [o["name"] for o in man_doc["outputs"]] == ["policy"]
        assert man_doc["inputs"][0]["shape"] == [1, 7, "H", "W"]

        r = subprocess.run(
            [cli, "check", str(mp), str(manp), "--memory-flat-bytes", "0", "--memory-cell-bytes", "0", "--json"],
            cwd=REPO_ROOT, capture_output=True, text=True, env=env,
        )
        assert r.returncode == 0, r.stderr
        said = json.loads(r.stdout)
        assert said["ok"] is True
        assert said["memory"] is None
        assert said["surface"]["op_not_allowed"] == []
        assert said["size_metric_bytes"] <= 131_072

        parity = run_idea015.verify_pytorch_ort_parity(model, mp, None)
        assert parity["max_action_flips"] == 0
        assert parity["max_logit_diff"] < 5e-3

        # 验证 24x24 最小棋盘真实 tinybrains 零记忆对局推演成功
        m24_dir = SCRATCH_ROOT / "zero_mem_m24"
        m24_dir.mkdir(parents=True, exist_ok=True)
        batch24 = m24_dir / "batch.json"
        map24 = _resolve_existing("dist/maps/basic-tiny-2p.json")
        batch24.write_text(json.dumps({
            "game": "ants",
            "vars": {"max_turns": 15},
            "rows": [{
                "id": "zero_m24",
                "seed": 15,
                "map": str(map24),
                "seat_count": 2,
                "seats": [
                    {"seat": 0, "label": "z0", "weights": str(mp.resolve()), "manifest": str(manp.resolve())},
                    {"seat": 1, "label": "z1", "weights": str(mp.resolve()), "manifest": str(manp.resolve())},
                ],
            }],
        }))
        rm = subprocess.run([cli, str(batch24), "--out", str(m24_dir)], cwd=REPO_ROOT, capture_output=True, text=True, env=env)
        assert rm.returncode == 0, rm.stderr
        rep = json.loads((m24_dir / "zero_m24.json").read_text())
        assert rep["seats"][0]["infer_us_total"] > 0


class TestStage2CLIReadiness:
    @pytest.mark.parametrize("exp_id", ["EXP-151", "EXP-152", "EXP-153", "EXP-154", "EXP-155"])
    def test_stage2_variants_build_and_stay_logit_bias(self, exp_id: str):
        variants = run_idea015.get_experiment_variants(exp_id)
        assert len(variants) >= 2
        for v in variants:
            m = build_idea015_model(v.cfg, memory=v.memory).eval()
            apply_stay_logit_bias(m, -0.75)
            b = torch.zeros(1, 7, 24, 24, dtype=torch.int8)
            if v.memory == "wavefront":
                out, mem_next = m(b, torch.zeros(1, 6, 24, 24, dtype=torch.int8))
                assert mem_next.shape == (1, 6, 24, 24)
            elif v.memory == "where":
                out, mem_next = m(b, torch.zeros(1, 2, 24, 24, dtype=torch.int8))
                assert mem_next.shape == (1, 2, 24, 24)
            else:
                out = m(b)
            assert out.shape == (1, 5, 24, 24)

    def test_bootstrap_ci_and_missing_marker(self):
        empty_ci = run_idea015.bootstrap_paired_ci([])
        assert empty_ci["mean"] == "缺失" and empty_ci["ci_low"] == "缺失"
        ci = run_idea015.bootstrap_paired_ci([0.05, 0.10, 0.02, 0.08], n_boot=10_000, seed=1)
        assert ci["n"] == 4
        assert ci["ci_low"] > 0.0
        assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]

    def test_same_seed_h2h_uses_identical_seed_for_flip0_and_flip1(self):
        env = _tinybrains_env()
        os.environ["TINYBRAINS_REGISTRY"] = env["TINYBRAINS_REGISTRY"]
        os.environ["TMPDIR"] = env["TMPDIR"]
        exp100_cal = MAIN_REPO / "models" / "exp100_cal"
        if not exp100_cal.exists():
            pytest.skip("缺少 exp100_cal 只读对照模型")
        map24 = _resolve_existing("dist/maps/basic-tiny-2p.json")
        out_dir = SCRATCH_ROOT / "h2h_same_seed_test"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        res = run_idea015.eval_same_seed_h2h(
            candidate_dir=exp100_cal,
            baseline_dir=exp100_cal,
            maps=[map24],
            out_dir=out_dir,
            max_turns=20,
            base_seed=777000,
            n_seeds_per_map=1,
        )
        batch_doc = json.loads((out_dir / "h2h_batch.json").read_text())
        seeds = [r["seed"] for r in batch_doc["rows"]]
        assert len(seeds) == 2 and seeds[0] == seeds[1] == 777000
        assert res["matches"] == 2

    def test_train_single_variant_cpu_end_to_end_export_and_grad_audit(self):
        from tb_baselines.train import bc as bc_mod

        env = _tinybrains_env()
        os.environ["TINYBRAINS_REGISTRY"] = env["TINYBRAINS_REGISTRY"]
        os.environ["TMPDIR"] = env["TMPDIR"]
        run_idea015.ensure_runtime_env()

        work = SCRATCH_ROOT / "train_e2e_smoke"
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True, exist_ok=True)
        data_gz = work / "tiny.jsonl.gz"

        header = {"kind": "teacher-rollout", "engine_digest": run_idea015.EXPECTED_DIGEST, "memory": ["food_seen", "hill_foe_seen"], "teacher_remembers": True}
        sample_obs = {
            "size": [24, 24],
            "mine": [[4, 4], [4, 5]],
            "foes": [[10, 10, 1]],
            "food": [[4, 6]],
            "hills": [[4, 4, 0], [18, 18, 1]],
            "water": {"rle": [0, 24 * 24]},
            "vis": {"rle": [1, 24 * 24]},
            "ids": [1, 2],
        }
        with gzip.open(data_gz, "wt", encoding="utf-8") as f:
            f.write(json.dumps(header) + "\n")
            for ep in range(4):
                for t in range(2):
                    row = {"o": sample_obs, "k": [ep, 0, t], "m": {}, "a": "EN"}
                    f.write(json.dumps(row, separators=(",", ":")) + "\n")

        rows = bc_mod.Rows(data_gz)
        rows.wavefront_planes = 6
        wf_probe = build_idea015_model({"arch": "recurrent", "cell_type": "gppn", "channels": 12, "steps": 2}, memory="wavefront").eval()
        rows.wavefront_mem_zlib = bc_mod.precompute_wavefront_memory(rows, wf_probe.step_memory_i8, 6)
        train_idx, val_idx = bc_mod.episode_split_indices(rows, holdout=0.25, rng=random.Random(15))
        assert len(set(rows.keys[i][0] for i in train_idx).intersection(rows.keys[i][0] for i in val_idx)) == 0

        var = run_idea015.TrainVariant(
            variant_id="smoke_gppn_k2",
            cfg={"arch": "recurrent", "cell_type": "gppn", "channels": 16, "inj_channels": 8, "short_channels": 8, "steps": 2, "branch_mode": "dual"},
            memory="wavefront",
            role="smoke_test",
        )
        res = run_idea015.train_single_variant(
            variant=var,
            rows=rows,
            train_idx=train_idx,
            val_idx=val_idx,
            out_run_dir=work / "run",
            model_out_dir=work / "model",
            seed=15,
            epochs=1,
            batch_size=4,
            lr=1e-3,
            bc_workers=0,
            grad_spike_threshold=5.0,
            stay_detour_bias=6.0,
            stay_logit_bias=-0.75,
            arbitrate_rounds=3,
            resume=False,
            target_device="cpu",
        )

        assert res["history"]["total_opt_steps"] >= 1
        assert "grad_spike_rate" in res["history"]
        assert res["export"]["pass_all_gates"] is True
        assert res["export"]["pytorch_ort_parity"]["max_action_flips"] == 0
        assert res["export"]["pytorch_ort_parity"]["max_mem_i8_diff"] == 0

    def test_4090_root_resolution_and_cli_overrides(self):
        sim_root = SCRATCH_ROOT / "sim_4090_root"
        if sim_root.exists():
            shutil.rmtree(sim_root)
        (sim_root / "data").mkdir(parents=True)
        (sim_root / "models").mkdir(parents=True)
        (sim_root / "runs" / "idea015").mkdir(parents=True)
        fake_data = sim_root / "data" / "exp100_agg_k4.jsonl.gz"
        fake_data.write_bytes(b"")

        root, rdir, mdir, lpath = run_idea015.resolve_runtime_paths(work_root=sim_root)
        assert root == sim_root.resolve()
        assert rdir == (sim_root / "runs" / "idea015").resolve()
        assert mdir == (sim_root / "models").resolve()
        assert lpath == (sim_root / "runs" / "cluster_locks" / "local_gpu.lock").resolve()
        assert run_idea015.resolve_default_data_path(sim_root) == fake_data.resolve()

        custom_runs = SCRATCH_ROOT / "custom_runs_4090"
        custom_models = SCRATCH_ROOT / "custom_models_4090"
        parsed = run_idea015.build_parser().parse_args([
            "--exp", "EXP-151",
            "--profile", "4090",
            "--work-root", str(sim_root),
            "--runs-dir", str(custom_runs),
            "--models-root", str(custom_models),
            "--device", "cpu",
        ])
        assert parsed.profile == "4090"
        assert parsed.work_root == sim_root
        assert parsed.runs_dir == custom_runs
        assert parsed.models_root == custom_models
        assert parsed.device == "cpu"

        reg = None
        orig_tmpdir = os.environ.get("TMPDIR")
        orig_reg = os.environ.get("TINYBRAINS_REGISTRY")
        try:
            reg = run_idea015.ensure_runtime_env(work_root=sim_root, runs_dir=custom_runs)
            assert reg.exists()
            assert os.environ["TMPDIR"] == str((custom_runs / "tmp").resolve())
        finally:
            if orig_tmpdir is not None:
                os.environ["TMPDIR"] = orig_tmpdir
            if orig_reg is not None:
                os.environ["TINYBRAINS_REGISTRY"] = orig_reg

    def test_zero_memory_train_and_val_skips_arbitration_on_colliding_ants(self):
        from tb_baselines.train import bc as bc_mod

        env = _tinybrains_env()
        os.environ["TINYBRAINS_REGISTRY"] = env["TINYBRAINS_REGISTRY"]
        os.environ["TMPDIR"] = env["TMPDIR"]
        run_idea015.ensure_runtime_env()

        work = SCRATCH_ROOT / "zero_mem_collision_val_audit"
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True, exist_ok=True)
        data_gz = work / "colliding.jsonl.gz"

        # 构造两只相邻蚂蚁同时瞄准同一空格 (4, 5) 的冲突样本：(4,4)->E=(4,5) 与 (5,5)->N=(4,5)
        header = {"kind": "teacher-rollout", "engine_digest": run_idea015.EXPECTED_DIGEST, "memory": ["food_seen", "hill_foe_seen"], "teacher_remembers": True}
        colliding_obs = {
            "size": [24, 24],
            "mine": [[4, 4], [5, 5]],
            "foes": [[14, 14, 1]],
            "food": [[4, 8]],
            "hills": [[2, 2, 0], [18, 18, 1]],
            "water": {"rle": [0, 24 * 24]},
            "vis": {"rle": [1, 24 * 24]},
            "ids": [1, 2],
        }
        with gzip.open(data_gz, "wt", encoding="utf-8") as f:
            f.write(json.dumps(header) + "\n")
            for ep in range(4):
                for t in range(2):
                    row = {"o": colliding_obs, "k": [ep, 0, t], "m": {}, "a": "EN"}
                    f.write(json.dumps(row, separators=(",", ":")) + "\n")

        rows = bc_mod.Rows(data_gz)
        train_idx, val_idx = bc_mod.episode_split_indices(rows, holdout=0.25, rng=random.Random(2026))
        var = run_idea015.TrainVariant(
            variant_id="zero_mem_colliding_probe",
            cfg={"arch": "res_trunk", "channels": 16, "blocks": 2, "dilate": True},
            memory=None,
            role="zero_memory_collision_regression",
        )
        res = run_idea015.train_single_variant(
            variant=var,
            rows=rows,
            train_idx=train_idx,
            val_idx=val_idx,
            out_run_dir=work / "run",
            model_out_dir=work / "model",
            seed=7,
            epochs=80,
            batch_size=1,
            lr=2e-2,
            bc_workers=0,
            grad_spike_threshold=5.0,
            stay_detour_bias=6.0,
            stay_logit_bias=-0.75,
            arbitrate_rounds=3,
            resume=False,
            target_device="cpu",
        )

        # 加载 best.pt 核对 val_loss 严格等于未仲裁 raw_logits CE（不包含 -1e4 仲裁惩罚）
        ckpt = torch.load(work / "run" / "best.pt", map_location="cpu", weights_only=True)
        eval_model = build_idea015_model(var.cfg, memory=None, arbitrate_rounds=3, stay_detour_bias=6.0).eval()
        eval_model.load_state_dict(ckpt["trunk"], strict=True)

        val_chunks = bc_mod.batches(rows, val_idx, 1, random.Random(7 + 99), shuffle=False)
        raw_loss_sum, arb_loss_sum, w_sum = 0.0, 0.0, 0.0
        with torch.no_grad():
            for chunk in val_chunks:
                boards_cpu, _, b_cpu, r_cpu, c_cpu, y_cpu, w_cpu = bc_mod._prepare_cpu_batch(
                    rows, chunk, False, board_balance="sqrt", return_weights=True
                )
                raw_pol = eval_model.raw_logits(boards_cpu)
                arb_pol = eval_model(boards_cpu)
                raw_ce = torch.nn.functional.cross_entropy(bc_mod.ant_logits(raw_pol, b_cpu, r_cpu, c_cpu).float(), y_cpu, reduction="none")
                arb_ce = torch.nn.functional.cross_entropy(bc_mod.ant_logits(arb_pol, b_cpu, r_cpu, c_cpu).float(), y_cpu, reduction="none")
                w_f = w_cpu.double()
                raw_loss_sum += float((raw_ce.double() * w_f).sum().item())
                arb_loss_sum += float((arb_ce.double() * w_f).sum().item())
                w_sum += float(w_f.sum().item())

        exact_raw_val = raw_loss_sum / max(w_sum, 1e-12)
        exact_arb_val = arb_loss_sum / max(w_sum, 1e-12)
        recorded_best_val = res["history"]["best_val_loss"]
        assert exact_arb_val > 1000.0, f"预期冲突蚂蚁仲裁后 CE > 1000，实际 {exact_arb_val}"
        assert recorded_best_val < 5.0, f"val_loss 不应包含仲裁 -1e4 惩罚，实际 {recorded_best_val}"
        assert abs(recorded_best_val - exact_raw_val) < 1e-4, f"best_val_loss ({recorded_best_val}) 与 raw_logits CE ({exact_raw_val}) 不一致"

    def test_exp155_mixed_memory_stage2_isolates_0ch_2ch_6ch(self):
        env = _tinybrains_env()
        os.environ["TINYBRAINS_REGISTRY"] = env["TINYBRAINS_REGISTRY"]
        os.environ["TMPDIR"] = env["TMPDIR"]
        run_idea015.ensure_runtime_env()

        work = SCRATCH_ROOT / "exp155_mixed_mem_smoke"
        if work.exists():
            shutil.rmtree(work)
        (work / "data").mkdir(parents=True, exist_ok=True)
        (work / "models").mkdir(parents=True, exist_ok=True)
        (work / "runs").mkdir(parents=True, exist_ok=True)
        data_gz = work / "data" / "tiny_exp155.jsonl.gz"

        header = {"kind": "teacher-rollout", "engine_digest": run_idea015.EXPECTED_DIGEST, "memory": ["food_seen", "hill_foe_seen"], "teacher_remembers": True}
        obs = {
            "size": [24, 24],
            "mine": [[4, 4], [5, 5]],
            "foes": [[14, 14, 1]],
            "food": [[4, 8]],
            "hills": [[2, 2, 0], [18, 18, 1]],
            "water": {"rle": [0, 24 * 24]},
            "vis": {"rle": [1, 24 * 24]},
            "ids": [1, 2],
        }
        with gzip.open(data_gz, "wt", encoding="utf-8") as f:
            f.write(json.dumps(header) + "\n")
            for ep in range(4):
                for t in range(2):
                    f.write(json.dumps({"o": obs, "k": [ep, 0, t], "m": {"food_seen": [[4, 8]], "hill_foe_seen": [[18, 18]]}, "a": "EN"}, separators=(",", ":")) + "\n")

        report = run_idea015.run_stage2_experiment(
            exp_id="EXP-155",
            data_path=data_gz,
            seeds=[0],
            epochs=1,
            batch_size=4,
            lr=1e-3,
            bc_workers=0,
            use_gpu_lock=False,
            smoke=True,
            resume=False,
            eval_h2h=False,
            max_turns_eval=20,
            work_root=REPO_ROOT,
            runs_dir=work / "runs",
            models_root=work / "models",
            target_device="cpu",
        )
        variants = report["variants"]
        assert set(variants.keys()) == {
            "zero_mem_feedforward_res_trunk",
            "zero_mem_gppn_k4",
            "zero_mem_gppn_k6",
            "where_2b_gppn_k4_ref",
            "wf_6b_gppn_k4_ref",
        }
        for vid, info in variants.items():
            assert info["val_loss_mean"] < 10.0, f"{vid} val_loss 异常: {info['val_loss_mean']}"
            assert info["pass_all_gates"] is True, f"{vid} 未通过门禁"

    def test_variants_filter_skips_wavefront_and_writes_partial_summary(self):
        env = _tinybrains_env()
        prev_tmpdir = os.environ.get("TMPDIR")
        prev_registry = os.environ.get("TINYBRAINS_REGISTRY")
        os.environ["TINYBRAINS_REGISTRY"] = env["TINYBRAINS_REGISTRY"]
        os.environ["TMPDIR"] = env["TMPDIR"]
        run_idea015.ensure_runtime_env()

        parsed = run_idea015.build_parser().parse_args(
            ["--exp", "EXP-155", "--variants", "zero_mem_gppn_k6,where_2b_gppn_k4_ref"]
        )
        assert parsed.variants == "zero_mem_gppn_k6,where_2b_gppn_k4_ref"

        work = SCRATCH_ROOT / "exp155_variants_filter_smoke"
        if work.exists():
            shutil.rmtree(work)
        (work / "data").mkdir(parents=True, exist_ok=True)
        (work / "models").mkdir(parents=True, exist_ok=True)
        (work / "runs").mkdir(parents=True, exist_ok=True)
        data_gz = work / "data" / "tiny_no_k.jsonl.gz"

        header = {"kind": "teacher-rollout", "engine_digest": run_idea015.EXPECTED_DIGEST}
        obs = {
            "size": [24, 24],
            "mine": [[4, 4], [5, 5]],
            "foes": [[14, 14, 1]],
            "food": [[4, 8]],
            "hills": [[2, 2, 0], [18, 18, 1]],
            "water": {"rle": [0, 24 * 24]},
            "vis": {"rle": [1, 24 * 24]},
            "ids": [1, 2],
        }
        try:
            # 不写入 k=[ep, seat, turn]，若未提前跳过 wavefront 预计算则会立即触发 SystemExit
            with gzip.open(data_gz, "wt", encoding="utf-8") as f:
                f.write(json.dumps(header) + "\n")
                for _ in range(6):
                    f.write(json.dumps({"o": obs, "a": "EN"}, separators=(",", ":")) + "\n")

            with pytest.raises(ValueError, match="未知变体 ID"):
                run_idea015.run_stage2_experiment(
                    exp_id="EXP-155",
                    data_path=data_gz,
                    seeds=[0],
                    epochs=1,
                    batch_size=4,
                    lr=1e-3,
                    bc_workers=0,
                    use_gpu_lock=False,
                    smoke=True,
                    resume=False,
                    eval_h2h=False,
                    max_turns_eval=20,
                    work_root=REPO_ROOT,
                    runs_dir=work / "runs",
                    models_root=work / "models",
                    target_device="cpu",
                    variants_filter=["unknown_variant_id"],
                )

            report = run_idea015.run_stage2_experiment(
                exp_id="EXP-155",
                data_path=data_gz,
                seeds=[0],
                epochs=1,
                batch_size=4,
                lr=1e-3,
                bc_workers=0,
                use_gpu_lock=False,
                smoke=True,
                resume=False,
                eval_h2h=False,
                max_turns_eval=20,
                work_root=REPO_ROOT,
                runs_dir=work / "runs",
                models_root=work / "models",
                target_device="cpu",
                variants_filter=["zero_mem_gppn_k6"],
            )
            assert set(report["variants"].keys()) == {"zero_mem_gppn_k6"}
            assert report["variants"]["zero_mem_gppn_k6"]["pass_all_gates"] is True
            exp155_dir = work / "runs" / "exp155"
            assert not (exp155_dir / "exp155_summary.json").exists()
            partial_path = exp155_dir / "exp155_partial_summary_zero_mem_gppn_k6_s0.json"
            assert partial_path.is_file()
            assert set(json.loads(partial_path.read_text(encoding="utf-8"))["variants"].keys()) == {"zero_mem_gppn_k6"}
        finally:
            if prev_tmpdir is None:
                os.environ.pop("TMPDIR", None)
            else:
                os.environ["TMPDIR"] = prev_tmpdir
            if prev_registry is None:
                os.environ.pop("TINYBRAINS_REGISTRY", None)
            else:
                os.environ["TINYBRAINS_REGISTRY"] = prev_registry
            shutil.rmtree(work, ignore_errors=True)

    def test_exp155_amp_bf16_one_step_and_onnx_export(self):
        env = _tinybrains_env()
        prev_tmpdir = os.environ.get("TMPDIR")
        prev_registry = os.environ.get("TINYBRAINS_REGISTRY")
        os.environ["TINYBRAINS_REGISTRY"] = env["TINYBRAINS_REGISTRY"]
        os.environ["TMPDIR"] = env["TMPDIR"]
        run_idea015.ensure_runtime_env()

        assert run_idea015.build_parser().parse_args(["--exp", "EXP-155"]).amp == "none"
        assert run_idea015.build_parser().parse_args(["--exp", "EXP-155", "--amp", "bf16"]).amp == "bf16"

        work = SCRATCH_ROOT / "exp155_amp_bf16_smoke"
        if work.exists():
            shutil.rmtree(work)
        (work / "data").mkdir(parents=True, exist_ok=True)
        (work / "models").mkdir(parents=True, exist_ok=True)
        (work / "runs").mkdir(parents=True, exist_ok=True)
        data_gz = work / "data" / "tiny_amp.jsonl.gz"

        header = {"kind": "teacher-rollout", "engine_digest": run_idea015.EXPECTED_DIGEST}
        obs = {
            "size": [24, 24],
            "mine": [[4, 4], [5, 5]],
            "foes": [[14, 14, 1]],
            "food": [[4, 8]],
            "hills": [[2, 2, 0], [18, 18, 1]],
            "water": {"rle": [0, 24 * 24]},
            "vis": {"rle": [1, 24 * 24]},
            "ids": [1, 2],
        }
        try:
            with gzip.open(data_gz, "wt", encoding="utf-8") as f:
                f.write(json.dumps(header) + "\n")
                for ep in range(4):
                    for t in range(2):
                        f.write(json.dumps({"o": obs, "k": [ep, 0, t], "a": "EN"}, separators=(",", ":")) + "\n")

            targets = ["zero_mem_gppn_k6", "where_2b_gppn_k4_ref", "wf_6b_gppn_k4_ref"]
            report = run_idea015.run_stage2_experiment(
                exp_id="EXP-155",
                data_path=data_gz,
                seeds=[0],
                epochs=1,
                batch_size=4,
                lr=1e-3,
                bc_workers=0,
                use_gpu_lock=False,
                smoke=True,
                resume=False,
                eval_h2h=False,
                max_turns_eval=20,
                work_root=REPO_ROOT,
                runs_dir=work / "runs",
                models_root=work / "models",
                target_device="cpu",
                variants_filter=targets,
                amp="bf16",
            )
            assert set(report["variants"].keys()) == set(targets)
            for vid in targets:
                info = report["variants"][vid]
                assert np.isfinite(float(info["val_loss_mean"]))
                assert info["pass_all_gates"] is True

                hist = json.loads((work / "runs" / "exp155" / vid / "seed_0" / "history.json").read_text(encoding="utf-8"))
                assert hist["amp"] == "bf16"
                assert np.isfinite(float(hist["epochs"][0]["train_loss"]))
                assert np.isfinite(float(hist["epochs"][0]["val_loss"]))
                assert np.isfinite(float(hist["max_grad_norm"]))

                ckpt = torch.load(work / "runs" / "exp155" / vid / "seed_0" / "best.pt", map_location="cpu", weights_only=True)
                assert all(v.dtype == torch.float32 for v in ckpt["trunk"].values() if v.is_floating_point())

                probe = json.loads((work / "models" / f"idea015_exp155_{vid}_s0" / "probe_summary.json").read_text(encoding="utf-8"))
                assert probe["check_ok"] is True
                assert probe["pass_all_gates"] is True
                if vid == "zero_mem_gppn_k6":
                    assert probe["pass_round_trip"] is True
                    assert probe["memory_round_trip_failed"] == "缺失"
                else:
                    assert probe["memory_round_trip_failed"] == 0
                assert probe["pytorch_ort_parity"]["max_mem_i8_diff"] == 0
                assert np.isfinite(float(probe["pytorch_ort_parity"]["max_logit_diff"]))
        finally:
            if prev_tmpdir is None:
                os.environ.pop("TMPDIR", None)
            else:
                os.environ["TMPDIR"] = prev_tmpdir
            if prev_registry is None:
                os.environ.pop("TINYBRAINS_REGISTRY", None)
            else:
                os.environ["TINYBRAINS_REGISTRY"] = prev_registry
            shutil.rmtree(work, ignore_errors=True)

