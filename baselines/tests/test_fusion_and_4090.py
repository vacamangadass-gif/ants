# cluster_4090_runner 与 run_fusion_gate 的无 Mock 真实集成与单元测试

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import cluster_4090_runner as c4090
import gen_procedural_maps
import run_fusion_gate as fg


def _make_sample_board(rows: int = 24, cols: int = 24, players: int = 2) -> dict:
    spec = gen_procedural_maps.MapSpec(
        map_id="test-sample-2p",
        rows=rows,
        cols=cols,
        players=players,
        hills_per_seat=1,
        style="maze",
        food_per_seat=8,
        seed=12345,
        shift_pick=0,
    )
    return gen_procedural_maps.build_board(spec)


class TestCluster4090Runner:
    def test_ssh_command_never_bypasses_auth_and_unreachable_fails_cleanly(self):
        ep = c4090.SshEndpoint(
            name="closed_local",
            target="nonexistent_user@127.0.0.1",
            bind_ip=None,
            identity_file="/home/host/.ssh/id_ed25519",
            identities_only=True,
        )
        cmd = c4090.build_ssh_base_cmd(ep, connect_timeout=2)
        assert "BatchMode=yes" in cmd
        assert "NumberOfPasswordPrompts=0" in cmd
        assert "-i" in cmd and "/home/host/.ssh/id_ed25519" in cmd
        assert "IdentitiesOnly=yes" in cmd
        assert not any("Bypass" in item for item in cmd)

        res = c4090.probe_ssh_endpoint(ep, connect_timeout=2)
        assert res.reachable is False
        assert res.auth_locked is True

    def test_parsers_handle_real_4090_formats_and_mark_missing(self):
        gpu_csv = "0, NVIDIA GeForce RTX 4090, 49140, 28730, 19779, 100\n"
        gpus = c4090.parse_nvidia_smi_gpus(gpu_csv)
        assert len(gpus) == 1
        assert gpus[0]["memory_total_mb"] == 49140
        assert gpus[0]["memory_used_mb"] == 28730

        apps_csv = "4089, /root/miniconda3/envs/weather/bin/python, 520\n7000, VLLM::EngineCore, 8208\n"
        apps = c4090.parse_nvidia_smi_apps(apps_csv)
        assert len(apps) == 2 and apps[1]["pid"] == 7000 and apps[1]["used_memory_mb"] == 8208

        free_h = "               total        used        free      shared  buff/cache   available\nMem:            91Gi        12Gi       1.0Gi       200Mi        78Gi        78Gi\n"
        free_m = "               total        used        free      shared  buff/cache   available\nMem:           94189       13041        1024         200       80124       80075\n"
        mem = c4090.parse_free_output(free_h, raw_mb=free_m)
        assert mem["mem_total_h"] == "91Gi" and mem["mem_available_mb"] == 80075

        df_out = "Filesystem      Size  Used Avail Use% Mounted on\n/dev/nvme0n1p2  1.8T  1.1T  689G  61% /\n"
        df_rows = c4090.parse_df_output(df_out)
        assert len(df_rows) == 1 and df_rows[0]["avail"] == "689G"

        cn_progress = (
            "DepthBridge 5B    2026-12-27 18:48:48 北京时间\n"
            "阶段  训练 Baseline\n"
            "主进程  PID 2910685\n"
            "子进程  PID 2910710   CPU 99.9%   3-21:13:50   python3\n"
            "Baseline  已记录 [#####################---] 88.50%  4,425,008,088 / 4,999,998,106 token\n"
        )
        p_cn = c4090.parse_depthbridge_progress(cn_progress)
        assert p_cn["parsed"] is True
        assert p_cn["stage"] == "baseline"
        assert p_cn["reported_driver_pid"] == 2910685
        assert p_cn["reported_child_pid"] == 2910710
        assert p_cn["progress_pct"] == 88.5
        assert p_cn["latest_checkpoint_path"] == c4090.MISSING

        p_empty = c4090.parse_depthbridge_progress("")
        assert p_empty["parsed"] is False and p_empty["stage"] == c4090.MISSING

    def test_depthbridge_safety_and_checkpoint_intact_checks(self, tmp_path: Path):
        ckpt_dir = tmp_path / "checkpoint-00540426"
        ckpt_dir.mkdir(parents=True)
        (ckpt_dir / "model.safetensors").write_bytes(b"real-weights-bytes")
        (ckpt_dir / "trainer_state.json").write_text("{\"global_step\": 540426}", encoding="utf-8")

        ok, info = c4090.verify_local_checkpoint_dir_intact(ckpt_dir)
        assert ok is True and info["file_count"] == 2

        tmp_marker = ckpt_dir / "shard.tmp"
        tmp_marker.write_bytes(b"partial")
        bad_ok, bad_info = c4090.verify_local_checkpoint_dir_intact(ckpt_dir)
        assert bad_ok is False and any("incomplete_markers" in x for x in bad_info["issues"])

        valid_snap = {
            "depthbridge": {
                "progress": {
                    "returncode": 0,
                    "parsed": True,
                    "stage": "baseline",
                    "latest_checkpoint_path": "/home/nanfeng/hong_project/DepthBridge/runs/cpt-5b-seed42/baseline/checkpoint-00540426",
                },
                "processes": [
                    {"pid": 2910685, "cmd": "bash /home/nanfeng/hong_project/DepthBridge/runs/cpt-5b-seed42/launcher/run.sh"},
                    {"pid": 2910710, "cmd": "python3 -m depthbridge.train --resume"},
                ],
            }
        }
        good_ckpt = {"exists": True, "file_count": 5, "total_bytes": 1000, "issues": []}
        assert c4090.verify_depthbridge_resumable(valid_snap, good_ckpt) == (True, [])

        # 若进入 dca 或混入受保护进程（weather/VLLM），必须立即判定不可暂停
        dca_snap = {
            "depthbridge": {
                "progress": dict(valid_snap["depthbridge"]["progress"], stage="dca"),
                "processes": valid_snap["depthbridge"]["processes"],
            }
        }
        safe_dca, issues_dca = c4090.verify_depthbridge_resumable(dca_snap, good_ckpt)
        assert safe_dca is False and any("unsafe_or_unexpected_stage:dca" in i for i in issues_dca)

        vllm_snap = {
            "depthbridge": {
                "progress": valid_snap["depthbridge"]["progress"],
                "processes": [{"pid": 7000, "cmd": "VLLM::EngineCore"}],
            }
        }
        safe_vllm, issues_vllm = c4090.verify_depthbridge_resumable(vllm_snap, good_ckpt)
        assert safe_vllm is False and any("protected_process_matched" in i for i in issues_vllm)

    def test_rsync_plans_protect_historical_assets_and_venv(self):
        ep = c4090.DEFAULT_ENDPOINTS[0]
        up_cmds = c4090.build_rsync_up_plan(REPO_ROOT, ep)
        joined_up = [" ".join(c) for c in up_cmds]
        assert any("data/proc_maps_60/" in s for s in joined_up)
        assert any("data/exp100_agg_k4.jsonl.gz" in s for s in joined_up)
        assert all("--exclude=.venv/" in s for s in joined_up)

        down_cmds = c4090.build_rsync_down_plan(REPO_ROOT, ep)
        models_cmd = " ".join(down_cmds[1])
        runs_cmd = " ".join(down_cmds[0])
        for prot in ("exp100_cal", "exp101_cal", "exp085_fix"):
            assert f"--exclude={prot}/" in models_cmd
        for prot in ("exp100", "exp101"):
            assert f"--exclude={prot}/" in runs_cmd

    def test_parallel_gpu_scheduler_and_local_flock_mutual_exclusion(self, tmp_path: Path):
        # 1. 验证 4090 并发与显存/内存边界校验
        jobs = [
            c4090.GpuJobSpec(
                job_id=f"job-{i}",
                command=[sys.executable, "-c", f"import time; time.sleep(0.05); print('ok-{i}')"],
                est_vram_mb=7000,
                est_ram_mb=12000,
                log_path=tmp_path / "logs" / f"job-{i}.log",
            )
            for i in range(6)
        ]
        assert 4 <= c4090.recommended_4090_concurrency(jobs) <= 6
        with pytest.raises(ValueError):
            c4090.validate_remote_schedule(jobs, max_concurrent=8)

        manifest_path = tmp_path / "manifest.json"
        summary = c4090.run_parallel_jobs(
            jobs,
            max_concurrent=4,
            vram_limit_mb=40_000,
            ram_limit_mb=78_000,
            manifest_path=manifest_path,
            poll_interval_s=0.02,
        )
        assert summary["failed_jobs"] == 0
        assert all(isinstance(j["pid"], int) and j["returncode"] == 0 for j in summary["jobs"])

        # 2. 验证本机 flock 约束与真并发互斥
        bad_batch = c4090.GpuJobSpec(
            job_id="bad-bs",
            command=[sys.executable, "-c", "print(1)"],
            est_vram_mb=1000,
            est_ram_mb=1000,
            log_path=tmp_path / "bad.log",
            batch_size=128,
            bc_workers=0,
        )
        with pytest.raises(ValueError):
            c4090.validate_local_gpu_job(bad_batch)

        lock_file = tmp_path / "local_gpu.lock"
        trace_file = tmp_path / "intervals.jsonl"
        local_jobs = [
            c4090.GpuJobSpec(
                job_id=f"local-{idx}",
                command=[
                    sys.executable,
                    "-c",
                    (
                        "import json, os, time; "
                        f"t0=time.monotonic(); time.sleep(0.08); t1=time.monotonic(); "
                        f"open({str(trace_file)!r}, 'a').write(json.dumps({{'id': {idx}, 't0': t0, 't1': t1, 'alloc': os.environ.get('PYTORCH_CUDA_ALLOC_CONF')}}) + '\\n')"
                    ),
                ],
                est_vram_mb=2000,
                est_ram_mb=2000,
                log_path=tmp_path / f"local-{idx}.log",
                batch_size=64,
                bc_workers=0,
            )
            for idx in range(3)
        ]
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(
                pool.map(
                    lambda j: c4090.run_local_gpu_job_with_flock(
                        j, lock_path=lock_file, tmp_dir=tmp_path / "tmp"
                    ),
                    local_jobs,
                )
            )
        assert all(r["returncode"] == 0 for r in results)
        intervals = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
        intervals.sort(key=lambda x: x["t0"])
        assert len(intervals) == 3
        assert all(iv["alloc"] == c4090.LOCAL_ALLOC_CONF for iv in intervals)
        for prev, nxt in zip(intervals, intervals[1:]):
            assert nxt["t0"] >= prev["t1"] - 1e-4

        wrapper = c4090.build_remote_ssh_job_wrapper(c4090.DEFAULT_ENDPOINTS[0])
        wrapped = wrapper(
            c4090.GpuJobSpec(
                job_id="w1",
                command=["python", "tools/run_idea011.py", "--smoke"],
                est_vram_mb=5000,
                est_ram_mb=8000,
                log_path=tmp_path / "w1.log",
            )
        )
        assert wrapped[0] == "ssh"
        assert "nanfeng@10.157.195.174" in wrapped
        assert "/home/nanfeng/hong_project/ants/baselines/.venv/bin/python" in wrapped[-1]
        assert "TINYBRAINS_REGISTRY=/home/nanfeng/hong_project/ants/baselines/games.toml" in wrapped[-1]


class TestRunFusionGate:
    def test_d4_torus_canonical_hash_and_blind_isolation(self, tmp_path: Path):
        board = _make_sample_board(24, 24, 2)
        h_orig = fg.d4_torus_canonical_hash(board)

        # 构造 D4 + 环面平移同构副本，其规范同构哈希必须严格相等
        rows, cols = int(board["rows"]), int(board["cols"])
        water = fg.decode_water_rle(board["water"], rows, cols)
        shifted_w = np.roll(water, shift=(7, 11), axis=(0, 1))
        rot_w = np.rot90(shifted_w, 1)
        hills = np.asarray(board["hills"], dtype=np.int64)
        sh_hills = np.stack([(hills[:, 0] + 7) % rows, (hills[:, 1] + 11) % cols], axis=1)
        rot_hills = np.stack([(cols - 1) - sh_hills[:, 1], sh_hills[:, 0]], axis=1)
        iso_board = {
            "rows": cols,
            "cols": rows,
            "players": int(board["players"]),
            "water": gen_procedural_maps.to_rle(rot_w.tolist()),
            "hills": rot_hills.tolist(),
        }
        assert fg.d4_torus_canonical_hash(iso_board) == h_orig

        train_dir = tmp_path / "train_maps"
        blind_dir = tmp_path / "blind_maps"
        train_dir.mkdir()
        blind_dir.mkdir()
        (train_dir / "orig.json").write_text(json.dumps(board), encoding="utf-8")
        (blind_dir / "iso.json").write_text(json.dumps(iso_board), encoding="utf-8")

        with pytest.raises(ValueError):
            fg.verify_blind_isolation(blind_dir, [train_dir], {"blind_opp"}, {"train_opp"})

        # 更换不同棋盘与互斥对手应通过隔离检查
        other_board = _make_sample_board(36, 48, 2)
        (blind_dir / "iso.json").unlink()
        (blind_dir / "other.json").write_text(json.dumps(other_board), encoding="utf-8")
        iso_res = fg.verify_blind_isolation(blind_dir, [train_dir], {"blind_opp"}, {"train_opp"})
        assert iso_res["isolated"] is True

        with pytest.raises(ValueError):
            fg.verify_blind_isolation(blind_dir, [train_dir], {"shared_opp"}, {"shared_opp"})

    def test_bootstrap_10000_lofo_holm_and_2x2_factorial(self):
        rng = np.random.default_rng(42)
        terrains = ["maze", "cave", "rooms", "open", "islands"]
        arm_records: dict[str, list[dict]] = {"baseline": [], "a_only": [], "b_only": [], "ab": []}
        for idx in range(25):
            mid = f"map-{idx:02d}"
            ter = terrains[idx % len(terrains)]
            pl = 2 if idx < 15 else 4
            base_rp = 0.50 + float(rng.uniform(-0.05, 0.05))
            a_rp = base_rp + 0.04
            b_rp = base_rp + 0.05
            ab_rp = base_rp + 0.12
            for arm, rp in (("baseline", base_rp), ("a_only", a_rp), ("b_only", b_rp), ("ab", ab_rp)):
                arm_records[arm].append(
                    {
                        "map_id": mid,
                        "players": pl,
                        "terrain": ter,
                        "rank_pct": rp,
                        "all_orders": 200,
                        "hold_orders": 8,
                        "on_own_hill_steps": 20,
                        "on_own_hill_hold_orders": 0,
                    }
                )

        fac = fg.compute_2x2_factorial_analysis(arm_records, n_boot=10_000, seed=20261227)
        assert fac["effects"]["ab_vs_base"]["bootstrap_ci95"]["n_boot"] == 10_000
        assert fac["effects"]["ab_vs_base"]["bootstrap_ci95"]["ci95_low"] > 0.0
        assert fac["effects"]["interaction_ab"]["ci95_low"] > 0.0
        assert len(fac["effects"]["ab_vs_base"]["leave_one_family_out"]["families"]) == 5
        assert fac["verdict"] == "PROMOTE_AB"

        holm = fg.holm_bonferroni({"h1": 0.004, "h2": 0.02, "h3": 0.06})
        assert holm["h1"]["reject_null"] is True
        assert holm["h2"]["reject_null"] is True
        assert holm["h3"]["reject_null"] is False

    def test_compile_phase0_stage1_summary_marks_missing(self, tmp_path: Path):
        runs_root = tmp_path / "runs"
        (runs_root / "idea011").mkdir(parents=True)
        (runs_root / "idea017").mkdir(parents=True)
        (runs_root / "idea011" / "exp110_audit.json").write_text(
            json.dumps({"affected_maps": 18, "affected_matches": 64, "active_hill_raze_delta": 12}),
            encoding="utf-8",
        )
        (runs_root / "idea017" / "exp170_verdict.json").write_text(
            json.dumps({"trigger_exp173": True, "affected_maps": 12}),
            encoding="utf-8",
        )
        (runs_root / "idea011" / "exp114_replays").mkdir(parents=True)
        (runs_root / "idea011" / "exp114_replays" / "match_01.json").write_text("{}", encoding="utf-8")
        (runs_root / "idea011" / "_batch_0.json").write_text("{}", encoding="utf-8")
        out_file = tmp_path / "summary.json"
        res = fg.compile_phase0_stage1_summary(runs_root=runs_root, out_path=out_file)
        assert res["tracks"]["idea011"]["affected_maps"] == 18
        assert res["tracks"]["idea011"]["report_count"] == 1
        assert res["tracks"]["idea017"]["trigger_exp173"] is True
        assert res["tracks"]["idea017"]["affected_matches"] == fg.MISSING
        assert res["tracks"]["idea013"]["status"] == "pending"
        assert res["tracks"]["idea013"]["affected_maps"] == fg.MISSING

    def test_full_envelope_7_terrains_and_t30_exp100_cal_parity(self, tmp_path: Path):
        # 1. 验证 compact 全包络棋盘生成（2p/4p/6p/8p x 1h/2h/3h x 24x24..120x124 x 7 地形族）全部通过 tinybrains maps check
        env_dir = tmp_path / "env_maps"
        manifest = fg.build_full_envelope_boards(env_dir, base_seed=20261227, compact=True, validate_cli=True)
        assert set(manifest["terrains"]) == set(fg.ALL_SEVEN_TERRAINS)
        assert manifest["seats"] == [2, 4, 6, 8]
        assert manifest["hills_per_seat"] == [1, 2, 3]
        assert any(m["rows"] == 24 and m["cols"] == 24 for m in manifest["maps"])
        assert any(m["rows"] == 120 and m["cols"] == 124 for m in manifest["maps"])

        # 2. 验证 T30 在 models/exp100_cal + runs/exp100/k4/best.pt 上的真实合规与三端一致（PyTorch == ORT == tract）
        t30_out = tmp_path / "t30_report.json"
        t30 = fg.run_t30_gate(
            model_dir=REPO_ROOT / "models" / "exp100_cal",
            pt_checkpoint=REPO_ROOT / "runs" / "exp100" / "k4" / "best.pt",
            stay_detour_bias=6.0,
            stay_logit_bias=-0.75,
            out_path=t30_out,
        )
        assert t30["overall_pass"] is True
        assert t30["deny_sh"]["pass"] is True
        chk = t30["tinybrains_check"]
        assert chk["pass"] is True
        assert chk["m78_size_metric_bytes"] == 125734
        assert chk["m80_nodes"] == 612
        assert chk["m81_memory"]["bytes_at_max"] == 89280
        assert chk["m81_memory"]["round_trip"]["failed"] == 0
        p75 = t30["three_backend_parity_m75"]
        assert p75["pass"] is True
        assert p75["ant_steps_checked"] > 0
        assert p75["ort_vs_tract_action_flips"] == 0
        assert p75["pt_vs_ort_action_flips"] == 0
        assert p75["pt_vs_tract_action_flips"] == 0
        assert p75["pt_vs_ort_int8_mem_max_abs_diff"] == 0

    def test_split_active_and_lone_razes_on_real_replay_and_envelope_8p_separation(self, tmp_path: Path):
        src_rep = REPO_ROOT / "runs" / "exp101" / "live76_cal_vs_085fix_replays" / "h2h-2p-small-maze-2p-1h-exp101_cal-vs-exp085_fix-f0.json"
        rep_dir = tmp_path / "rep_single"
        rep_dir.mkdir()
        target = rep_dir / src_rep.name
        target.write_bytes(src_rep.read_bytes())

        split = fg.split_active_and_lone_razes_node(rep_dir)
        assert len(split) == 1
        seat_map = next(iter(split.values()))
        total_razed_split = sum(v["active_razes"] + v["lone_survivor_razes"] for v in seat_map.values())
        assert total_razed_split >= 1

        # 验证 8p 独立作为压力切片报告，不会混入 2p/4p/6p 线上加权 M01
        boards = [
            fg.eval_live_suite.BoardMeta("m2", tmp_path / "m2.json", 2, 24, 24, 1, "maze", "square"),
            fg.eval_live_suite.BoardMeta("m4", tmp_path / "m4.json", 4, 48, 64, 2, "cave", "rect"),
            fg.eval_live_suite.BoardMeta("m6", tmp_path / "m6.json", 6, 80, 96, 1, "rooms", "rect"),
            fg.eval_live_suite.BoardMeta("m8", tmp_path / "m8.json", 8, 120, 124, 2, "fortress", "rect"),
        ]
        fm = []
        tm = []
        for bm, rp in zip(boards, (1.0, 1.0, 1.0, 0.0)):
            mid = f"match-{bm.map_id}"
            fm.append(
                {
                    "match_id": mid,
                    "seats": [
                        {
                            "seat": 0,
                            "rank": 1 if rp > 0.5 else 8,
                            "rank_pct": rp,
                            "score": 2 if rp > 0.5 else 0,
                            "all_orders": 100,
                            "hold_orders": 2,
                            "on_own_hill_steps": 10,
                            "on_own_hill_hold_orders": 0,
                            "infer_us_max": 20000,
                        }
                    ],
                }
            )
            tm.append({"match_id": mid, "map_id": bm.map_id, "focal_model": "cand", "focal_seat": 0})
        slices = fg.evaluate_envelope_slices(fm, boards, tm, candidate_name="cand", baseline_name="cand")
        assert slices["cand"]["weighted_live_rank_pct_m01"] == 100.0
        assert slices["cand"]["stress_8p"]["rank_pct"] == 0.0
        assert slices["cand"]["worst_terrain_slice"]["slice"] == "fortress"

    def test_load_pytorch_checkpoint_supports_sync_gate_and_idea015_recurrent(self, tmp_path: Path):
        import torch
        from tb_baselines import export as tb_export
        from tb_baselines import nets
        from tb_baselines.idea014_siege import ConditionalSyncBufferGate
        from tb_baselines.idea015_recurrent import apply_stay_logit_bias, build_idea015_model

        # 1. 验证 ConditionalSyncBufferGate：覆盖未包装检查点 + ONNX 自动识别，以及已包装检查点
        spec_sync = {"arch": "res_trunk", "channels": 16, "blocks": 1, "dilate": True}
        torch.manual_seed(14)
        base_unwrapped = nets.build(spec_sync, memory="wavefront").eval()
        raw_sd = {k: v.detach().clone() for k, v in base_unwrapped.state_dict().items()}
        unwrapped_pt = tmp_path / "unwrapped_sync.pt"
        torch.save({"trunk": raw_sd, "spec": spec_sync, "memory": "wavefront"}, unwrapped_pt)

        base_export = nets.build(spec_sync, memory="wavefront").eval()
        base_export.load_state_dict(raw_sd, strict=True)
        base_export.stay_detour_bias = 6.0
        base_export.arbitrate_rounds = 3
        with torch.no_grad():
            base_export.trunk.head.bias[4] += -0.75
        wrapped_export = ConditionalSyncBufferGate(
            base_export, sync_stay_bonus=1.5, arbitrate_rounds=3, stay_detour_bias=6.0
        ).eval()
        sync_model_dir = tmp_path / "sync_model"
        tb_export.export(
            wrapped_export,
            name="micro",
            out=sync_model_dir,
            method="test_sync_gate",
            repro="pytest",
            memory_flat_bytes=102400,
            memory_cell_bytes=1,
        )
        assert fg._detect_onnx_sync_gate(sync_model_dir) is True

        parity_sync = fg.run_three_backend_parity_check(
            model_dir=sync_model_dir,
            pt_checkpoint=unwrapped_pt,
            stay_detour_bias=6.0,
            stay_logit_bias=-0.75,
            arbitrate_rounds=3,
            max_turns=10,
            out_dir=tmp_path / "parity_sync",
        )
        assert parity_sync["pass"] is True
        assert parity_sync["pt_vs_ort_action_flips"] == 0
        assert parity_sync["pt_vs_tract_action_flips"] == 0
        assert parity_sync["pt_vs_ort_int8_mem_max_abs_diff"] == 0

        wrapped_pt = tmp_path / "wrapped_sync.pt"
        base_raw_for_wrap = nets.build(spec_sync, memory="wavefront").eval()
        base_raw_for_wrap.load_state_dict(raw_sd, strict=True)
        wrapped_raw = ConditionalSyncBufferGate(
            base_raw_for_wrap, sync_stay_bonus=1.5, arbitrate_rounds=3, stay_detour_bias=6.0
        ).eval()
        torch.save(
            {
                "trunk": wrapped_raw.state_dict(),
                "spec": spec_sync,
                "memory": "wavefront",
                "with_sync_gate": True,
                "sync_stay_bonus": 1.5,
            },
            wrapped_pt,
        )
        loaded_wrapped = fg.load_pytorch_model_from_checkpoint(
            wrapped_pt,
            stay_detour_bias=6.0,
            stay_logit_bias=-0.75,
            arbitrate_rounds=3,
        )
        assert isinstance(loaded_wrapped, ConditionalSyncBufferGate)
        with pytest.raises(ValueError):
            fg.load_pytorch_model_from_checkpoint(wrapped_pt, with_sync_gate=False)

        bonus_only_pt = tmp_path / "bonus_only_sync.pt"
        torch.save({"trunk": raw_sd, "spec": spec_sync, "memory": "wavefront", "sync_stay_bonus": 1.5}, bonus_only_pt)
        loaded_bonus_only = fg.load_pytorch_model_from_checkpoint(
            bonus_only_pt,
            stay_detour_bias=6.0,
            stay_logit_bias=-0.75,
            arbitrate_rounds=3,
        )
        assert isinstance(loaded_bonus_only, ConditionalSyncBufferGate)
        assert loaded_bonus_only.sync_stay_bonus == 1.5

        # 2. 验证 idea015_recurrent 检查点加载、校准与 PyTorch == ORT == tract 三端一致
        cfg_15 = {
            "arch": "recurrent",
            "cell_type": "gppn",
            "channels": 16,
            "inj_channels": 8,
            "short_channels": 8,
            "short_layers": 1,
            "steps": 2,
            "dilation_mode": "alt12",
            "branch_mode": "dual",
        }
        torch.manual_seed(15)
        rec_raw = build_idea015_model(cfg_15, memory="wavefront", arbitrate_rounds=3, stay_detour_bias=6.0).eval()
        rec_sd = {k: v.detach().clone() for k, v in rec_raw.state_dict().items()}
        rec_pt = tmp_path / "rec_best.pt"
        torch.save({"trunk": rec_sd, "cfg": cfg_15, "memory": "wavefront"}, rec_pt)

        rec_export = build_idea015_model(cfg_15, memory="wavefront", arbitrate_rounds=3, stay_detour_bias=6.0).eval()
        rec_export.load_state_dict(rec_sd, strict=True)
        apply_stay_logit_bias(rec_export, -0.75)
        rec_model_dir = tmp_path / "rec_model"
        tb_export.export(
            rec_export,
            name="micro",
            out=rec_model_dir,
            method="test_idea015_recurrent",
            repro="pytest",
            memory_flat_bytes=102400,
            memory_cell_bytes=1,
        )
        assert fg._detect_onnx_sync_gate(rec_model_dir) is False

        parity_rec = fg.run_three_backend_parity_check(
            model_dir=rec_model_dir,
            pt_checkpoint=rec_pt,
            stay_detour_bias=6.0,
            stay_logit_bias=-0.75,
            arbitrate_rounds=3,
            max_turns=10,
            out_dir=tmp_path / "parity_rec",
        )
        assert parity_rec["pass"] is True
        assert parity_rec["pt_vs_ort_action_flips"] == 0
        assert parity_rec["pt_vs_tract_action_flips"] == 0
        assert parity_rec["pt_vs_ort_int8_mem_max_abs_diff"] == 0

    def test_no_tmp_or_try_except_imports_in_owned_tools(self):
        import re

        sys_tmp_pat = re.compile(r"""(["'])/tmp(?:[/\\"']|$)""")
        for path in (TOOLS_DIR / "cluster_4090_runner.py", TOOLS_DIR / "run_fusion_gate.py"):
            src = path.read_text(encoding="utf-8")
            assert not sys_tmp_pat.search(src), f"发现非法系统 /tmp 引用: {path}"
            assert not src.startswith("#!")
            assert not src.lstrip().startswith('"""')
            lines = src.splitlines()
            for idx, line in enumerate(lines):
                if line.strip().startswith("try:"):
                    window = "\n".join(lines[idx : idx + 6])
                    assert "import " not in window
