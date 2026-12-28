# IDEA-014 阶段一诊断（EXP-140..143）与阶段二多入口协同围攻 3 种子训练及盲测（EXP-144）自包含 CLI 工具

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np
import onnxruntime as ort
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_HOST_MAIN_REPO = Path("/home/host/project/ants")
_MAIN_REPO = _HOST_MAIN_REPO if _HOST_MAIN_REPO.is_dir() else _REPO_ROOT
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "baselines" / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "baselines" / "src"))
if str(_MAIN_REPO / "tools") not in sys.path:
    sys.path.insert(0, str(_MAIN_REPO / "tools"))

from tb_baselines import nets
from tb_baselines.collect import collect, update_explored_from_obs
from tb_baselines.dagger import DatasetAggregator, ONNXOpponentDriver, StudentDriver, TeacherOpponentDriver, rollout_iteration
from tb_baselines.env import Env, orders_from_indices
from tb_baselines.export import export as export_onnx_model
from tb_baselines.idea014_siege import (
    ConditionalSyncBufferGate,
    EXPECTED_ENGINE_DIGEST,
    TemporalSyncTacticalV2Teacher,
    cluster_bootstrap_ci,
    load_exp100_pytorch_model,
    resolve_dist_dir,
    resolve_registry,
    resolve_tinybrains_cli,
    run_exp140_audit,
    run_exp141_lag_scan,
    run_exp142_freeze_perturbation,
    run_exp143_counterfactual,
    verify_onnx_export_and_check,
)
from tb_baselines.planes import encode, remember
from tb_baselines.teacher import known
from tools.gen_procedural_maps import canonical_board_hash, generate_map_pool, load_excluded_hashes

DEFAULT_OUT_ROOT = _MAIN_REPO / "runs" / "idea014"
DEFAULT_MODELS_ROOT = _MAIN_REPO / "models"
DEFAULT_LOCK_PATH = _MAIN_REPO / "runs" / "cluster_locks" / "local_gpu.lock"


def _build_env(registry_path: Path, disable_cuda: bool = False, out_dir: Path | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["TINYBRAINS_REGISTRY"] = str(registry_path.resolve())
    tmp_dir = (out_dir or DEFAULT_OUT_ROOT) / "tmp"
    tb_home = tmp_dir / "tb_home"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tb_home.mkdir(parents=True, exist_ok=True)
    env["TMPDIR"] = str(tmp_dir.resolve())
    env.setdefault("TINYBRAINS_HOME", str(tb_home.resolve()))
    pp = [str((_REPO_ROOT / "baselines" / "src").resolve()), str(_REPO_ROOT.resolve()), str((_MAIN_REPO / "tools").resolve())]
    if env.get("PYTHONPATH"):
        pp.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pp)
    if disable_cuda:
        env["CUDA_VISIBLE_DEVICES"] = ""
    else:
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    return env


def run_stage1(
    out_dir: Path,
    max_per_group: int | None = None,
    max_forks: int = 10,
    dist_dir: Path | None = None,
    registry_path: Path | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    reg = resolve_registry(registry_path)
    r140 = run_exp140_audit(out_dir=out_dir, dist_dir=dist_dir, max_per_group=max_per_group)
    r141 = run_exp141_lag_scan(out_dir=out_dir, registry_path=reg, dist_dir=dist_dir)
    r142 = run_exp142_freeze_perturbation(out_dir=out_dir, registry_path=reg, dist_dir=dist_dir)
    r143 = run_exp143_counterfactual(out_dir=out_dir, registry_path=reg, dist_dir=dist_dir, max_forks=max_forks)

    summary = {
        "idea": "IDEA-014",
        "stage": "stage1_zero_retrain",
        "engine_digest": EXPECTED_ENGINE_DIGEST,
        "exp140": {
            "total_replays_audited": r140["total_replays_audited"],
            "affected_maps": r140["affected_maps"],
            "affected_matches": r140["affected_matches"],
            "total_missed_active_hill_razes": r140["total_missed_active_hill_razes"],
            "missed_with_vanguard_isolation": r140["missed_with_vanguard_isolation"],
            "models": r140["models"],
        },
        "exp141_t15_curve": r141["curve"],
        "exp142_t16_summary": r142["summary"],
        "exp143_t13_summary": {
            "M67_conditional_wait_net_ants_gain_vs_push": r143["M67_conditional_wait_net_ants_gain_vs_push"],
            "fork_counterfactual_summary": r143["fork_counterfactual_summary"],
            "full_match_guardrails": r143["full_match_guardrails"],
            "onnx_sync_gate_probe": r143["onnx_sync_gate_probe"],
        },
    }
    (out_dir / "stage1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def prepare_stage2_map_pools(
    out_dir: Path,
    seed: int,
    registry_path: Path,
    smoke: bool = False,
) -> dict[str, Any]:
    live_maps_dir = _MAIN_REPO / "runs" / "eval_repro_audit" / "live_season_maps"
    ood_maps_dir = _MAIN_REPO / "runs" / "eval_repro_audit" / "ood_maps"
    train_pool_dir = out_dir / "stage2_train_maps"
    blind_pool_dir = out_dir / "stage2_blind_maps"

    excluded_hashes = load_excluded_hashes(live_maps_dir)
    if ood_maps_dir.is_dir():
        excluded_hashes |= load_excluded_hashes(ood_maps_dir)

    if not (train_pool_dir / "manifest.json").is_file():
        existing_proc = _MAIN_REPO / "data" / "proc_maps_60"
        if smoke and (existing_proc / "manifest.json").is_file():
            train_pool_dir.mkdir(parents=True, exist_ok=True)
            proc_manifest = json.loads((existing_proc / "manifest.json").read_text(encoding="utf-8"))
            for entry in proc_manifest.get("maps", []):
                ep_path = Path(entry["path"])
                if not ep_path.is_file():
                    cand_ep = existing_proc / ep_path.name
                    if cand_ep.is_file():
                        entry["path"] = str(cand_ep.resolve())
            (train_pool_dir / "manifest.json").write_text(
                json.dumps(proc_manifest, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        else:
            generate_map_pool(
                out_dir=train_pool_dir,
                base_seed=seed + 100,
                exclude_boards=live_maps_dir,
                validate_cli=True,
                registry_path=registry_path,
            )

    train_manifest = json.loads((train_pool_dir / "manifest.json").read_text(encoding="utf-8"))
    train_hashes = set()
    train_multi_paths: list[str] = []
    train_all_paths: list[str] = []
    for entry in train_manifest["maps"]:
        p = Path(entry["path"]).resolve()
        board = json.loads(p.read_text(encoding="utf-8"))
        bh = canonical_board_hash(board)
        if bh in excluded_hashes:
            continue
        train_hashes.add(bh)
        train_all_paths.append(str(p))
        if entry.get("style") in ("cave", "rooms", "maze") or int(entry.get("hills_per_seat", 1)) >= 2:
            train_multi_paths.append(str(p))

    # 盲测留出棋盘池：与训练池及线上池均保持严格零拓扑同构交集（无 ood_maps 时回退至 live_season_maps）
    if not (blind_pool_dir / "manifest.json").is_file():
        blind_pool_dir.mkdir(parents=True, exist_ok=True)
        blind_candidates: list[dict[str, Any]] = []
        blind_src_dir = ood_maps_dir if ood_maps_dir.is_dir() else live_maps_dir
        for p in sorted(blind_src_dir.glob("*.json")):
            board = json.loads(p.read_text(encoding="utf-8"))
            bh = canonical_board_hash(board)
            if bh not in train_hashes:
                dst = blind_pool_dir / p.name
                shutil.copy2(p, dst)
                blind_candidates.append({
                    "map_id": str(board.get("id") or p.stem),
                    "path": str(dst.resolve()),
                    "players": int(board["players"]),
                    "hills_per_seat": max(1, len(board["hills"]) // max(int(board["players"]), 1)),
                    "hash": bh,
                })
        (blind_pool_dir / "manifest.json").write_text(
            json.dumps({"maps": blind_candidates}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    blind_manifest = json.loads((blind_pool_dir / "manifest.json").read_text(encoding="utf-8"))
    blind_hashes = {str(e["hash"]) for e in blind_manifest["maps"] if e.get("hash")}
    assert train_hashes.isdisjoint(blind_hashes), "训练池与盲测池存在拓扑同构交集"
    blind_paths = [str(Path(e["path"]).resolve()) for e in blind_manifest["maps"]]
    if smoke:
        train_all_paths = train_all_paths[:4]
        train_multi_paths = train_multi_paths[:4] if train_multi_paths else train_all_paths[:2]
        blind_paths = [p for p in blind_paths if "2p" in Path(p).name][:2] or blind_paths[:2]

    return {
        "train_all": train_all_paths,
        "train_multi": train_multi_paths,
        "blind_maps": blind_paths,
        "train_hashes_count": len(train_hashes),
        "blind_dir": str(blind_pool_dir),
    }


def _collect_temporal_sync_rollout(
    out_path: Path,
    maps_list: list[str],
    seat_turns: int,
    seed: int,
    max_turns: int,
    waves: int,
    matches_per_wave: int,
    registry_path: Path,
    init_student_weights: Path | None = None,
    models_root: Path | None = None,
) -> Path:
    if out_path.is_file():
        return out_path
    os.environ["TINYBRAINS_REGISTRY"] = str(registry_path.resolve())
    teacher = TemporalSyncTacticalV2Teacher(hill_lead=8, sync_window=3, max_sync_wait=2)

    if init_student_weights is None:
        # 使用 TemporalSyncTacticalV2Teacher 采集 D0 轨迹并补充 sample_weight（交战缓冲等待态权重翻倍）
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # 直接使用 collect 接口写入基础轨迹并保持 header 与 bc.py 严格兼容
        with Env(
            waves=waves,
            matches_per_wave=matches_per_wave,
            max_turns=max_turns,
            seed=seed,
            maps=",".join(maps_list),
        ) as env, gzip.open(out_path, "wt", compresslevel=1, encoding="utf-8") as fw:
            fw.write(
                json.dumps({
                    "kind": "teacher-rollout",
                    "engine_digest": env.engine_digest,
                    "evaluator": env.evaluator,
                    "maps": [m["id"] for m in env.hello["maps"]],
                    "max_turns": max_turns,
                    "env_seed": seed,
                    "teacher": "TemporalSyncTacticalV2Teacher (hill_lead=8, sync_window=3)",
                    "teacher_type": "temporal_sync_tactical_v2",
                    "teacher_remembers": True,
                    "hill_lead": 8,
                    "memory_mode": "where",
                    "memory": ["food_seen", "hill_foe_seen"],
                })
                + "\n"
            )
            remembered: dict[tuple[int, int], dict[str, Any]] = {}
            explored_by_seat: dict[tuple[int, int], np.ndarray] = {}
            teachers_by_seat: dict[tuple[int, int], TemporalSyncTacticalV2Teacher] = {}
            written = 0
            step = env.reset()
            while written < seat_turns and step.seats:
                actions: list[str] = []
                for s in step.seats:
                    w, sn = known(s.obs)
                    key = (s.ep, s.seat)
                    state = remembered.get(key)
                    explored_by_seat[key] = update_explored_from_obs(explored_by_seat.get(key), s.obs)
                    seat_teacher = teachers_by_seat.get(key)
                    if seat_teacher is None:
                        seat_teacher = TemporalSyncTacticalV2Teacher(hill_lead=8, sync_window=3, max_sync_wait=2)
                        teachers_by_seat[key] = seat_teacher
                    moves = seat_teacher.orders(s.obs, w, sn, state, explored=explored_by_seat[key])
                    sync_waits = seat_teacher.get_last_sync_waits()
                    order = orders_from_indices(moves, [len(s.obs["mine"])])[0]
                    actions.append(order)
                    if written < seat_turns and s.obs["mine"]:
                        row = {
                            "o": s.obs,
                            "k": [s.ep, s.seat, s.turn],
                            "m": state or {},
                            "a": order,
                            "sw": 2.0 if sync_waits else 1.0,
                        }
                        fw.write(json.dumps(row, separators=(",", ":")) + "\n")
                        written += 1
                    remembered[key] = remember(state, s.obs, mode="where")
                step = env.step(actions)
                for e in step.ended:
                    for sc in range(e.seat_count):
                        remembered.pop((e.ep, sc), None)
                        explored_by_seat.pop((e.ep, sc), None)
                        teachers_by_seat.pop((e.ep, sc), None)
        return out_path

    # DAgger 交互推演分支：结合强敌对手混合与 TemporalSyncTacticalV2Teacher 纠偏
    from tb_baselines.dagger import InformationAlignmentGate

    gate = InformationAlignmentGate(teacher)
    student = StudentDriver(
        weights_path=init_student_weights,
        cls="micro",
        arch="res_trunk",
        channels=40,
        blocks=3,
        memory="wavefront",
        device="cpu",
    )
    mroot = models_root or DEFAULT_MODELS_ROOT
    opps: list[Any] = [TeacherOpponentDriver(teacher, name="temporal_sync"), student]
    for opp_name in ("exp100_arb", "exp085_fix", "exp033"):
        if (mroot / opp_name / "model.onnx").is_file():
            opps.append(ONNXOpponentDriver(mroot / opp_name, name=opp_name))
    rollout_iteration(
        student_driver=student,
        gate=gate,
        out_path=out_path,
        seat_turns=seat_turns,
        k_iter=1,
        offset_stride=100_000,
        waves=waves,
        matches_per_wave=matches_per_wave,
        max_turns=max_turns,
        maps=",".join(maps_list),
        seed=seed,
        opponent_drivers=opps,
    )
    return out_path


def _verify_three_backend_parity(model_dir: Path, pt_model: torch.nn.Module) -> dict[str, Any]:
    cli = resolve_tinybrains_cli()
    board_np = np.zeros((1, 7, 36, 36), dtype=np.int8)
    board_np[0, 0, 10, 10] = 1
    board_np[0, 1, 13, 10] = 1
    board_np[0, 0, 12, 10] = 1
    board_np[0, 3, 9, 10] = 1
    board_np[0, 5, 16, 10] = 1
    board_np[0, 6, 8:18, 8:18] = 1
    mem_np = np.zeros((1, 6, 36, 36), dtype=np.int8)

    pt_model.eval()
    with torch.no_grad():
        pol_pt, mem_pt = pt_model(torch.from_numpy(board_np), torch.from_numpy(mem_np))
        pol_pt_np = pol_pt.numpy()
        mem_pt_np = mem_pt.numpy()

    sess = ort.InferenceSession(str((model_dir / "model.onnx").resolve()), providers=["CPUExecutionProvider"])
    pol_ort, mem_ort = sess.run(None, {"board": board_np, "memory_in": mem_np})

    ant_rc = [(10, 10), (12, 10)]
    rr = np.asarray([p[0] for p in ant_rc], dtype=np.int64)
    cc = np.asarray([p[1] for p in ant_rc], dtype=np.int64)
    act_pt = pol_pt_np[0][:, rr, cc].argmax(axis=0)
    act_ort = pol_ort[0][:, rr, cc].argmax(axis=0)
    max_act_diff = int(np.sum(act_pt != act_ort))
    max_pol_diff = float(np.max(np.abs(pol_pt_np - pol_ort)))
    max_mem_diff = int(np.max(np.abs(mem_pt_np.astype(np.int32) - mem_ort.astype(np.int32))))

    # 同时调用真实 tinybrains check 确认 tract 端 202 次往返校验零失败
    chk = subprocess.run(
        [
            cli,
            "check",
            str((model_dir / "model.onnx").resolve()),
            str((model_dir / "manifest.json").resolve()),
            "--json",
            "--memory-flat-bytes",
            "102400",
            "--memory-cell-bytes",
            "1",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    said = json.loads(chk.stdout)
    rt_failed = int(((said.get("memory") or {}).get("round_trip") or {}).get("failed", 0))
    return {
        "pt_vs_ort_action_flips": max_act_diff,
        "pt_vs_ort_policy_max_diff": round(max_pol_diff, 6),
        "pt_vs_ort_mem_max_diff": max_mem_diff,
        "tract_round_trip_failed": rt_failed,
        "tinybrains_ok": bool(said.get("ok")),
        "size_metric_bytes": int(said.get("size_metric_bytes", 0)),
        "engine_digest": str(said.get("engine_digest", "缺失")),
    }


def _run_with_optional_flock(cmd: list[str], env: dict[str, str], use_flock: bool, lock_path: Path) -> None:
    if use_flock:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        full_cmd = ["flock", str(lock_path.resolve()), *cmd]
        subprocess.run(full_cmd, cwd=str(_REPO_ROOT), env=env, check=True)
    else:
        subprocess.run(cmd, cwd=str(_REPO_ROOT), env=env, check=True)


def run_stage2_exp144(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    reg = resolve_registry(args.registry)
    os.environ["TINYBRAINS_REGISTRY"] = str(reg)
    mroot = Path(args.models_root).resolve()

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    if args.smoke:
        seeds = seeds[:1]

    pools = prepare_stage2_map_pools(out_dir=out_dir, seed=seeds[0], registry_path=reg, smoke=bool(args.smoke))
    data_dir = out_dir / "stage2_data"
    data_dir.mkdir(parents=True, exist_ok=True)

    d0_path = data_dir / ("exp144_d0_smoke.jsonl.gz" if args.smoke else "exp144_d0.jsonl.gz")
    _collect_temporal_sync_rollout(
        out_path=d0_path,
        maps_list=pools["train_multi"] or pools["train_all"],
        seat_turns=80 if args.smoke else int(args.d0_samples),
        seed=seeds[0],
        max_turns=60 if args.smoke else int(args.max_turns),
        waves=1 if args.smoke else 2,
        matches_per_wave=2 if args.smoke else 8,
        registry_path=reg,
    )

    raw_init = getattr(args, "init_weights", None)
    init_weights = Path(raw_init).resolve() if raw_init is not None else (_MAIN_REPO / "runs" / "exp100" / "k4" / "best.pt")
    if not init_weights.is_file():
        init_weights = None

    seed_results: list[dict[str, Any]] = []
    train_env = _build_env(reg, disable_cuda=bool(args.cpu), out_dir=out_dir)
    batch_sz = min(int(args.batch_size), 64) if not args.no_flock else int(args.batch_size)
    bc_workers = 0 if not args.no_flock else int(args.bc_workers)

    for s_val in seeds:
        s_run_dir = out_dir / f"exp144_seed{s_val}"
        s_model_dir = mroot / (f"idea014_smoke_seed{s_val}" if args.smoke else f"idea014_seed{s_val}")
        s_run_dir.mkdir(parents=True, exist_ok=True)

        train_data = d0_path
        if args.dagger_iters > 0 and not args.smoke and init_weights is not None:
            delta_path = data_dir / f"exp144_dagger_s{s_val}.jsonl.gz"
            _collect_temporal_sync_rollout(
                out_path=delta_path,
                maps_list=pools["train_multi"] or pools["train_all"],
                seat_turns=int(args.samples_per_iter),
                seed=s_val + 77,
                max_turns=int(args.max_turns),
                waves=2,
                matches_per_wave=8,
                registry_path=reg,
                init_student_weights=init_weights,
                models_root=mroot,
            )
            agg_path = data_dir / f"exp144_agg_s{s_val}.jsonl.gz"
            if not agg_path.is_file():
                DatasetAggregator().merge([d0_path, delta_path], out=agg_path, iteration=1)
            train_data = agg_path

        bc_cmd = [
            sys.executable,
            "-m",
            "tb_baselines.train.bc",
            "--class",
            "micro",
            "--arch",
            "res_trunk",
            "--channels",
            "40",
            "--blocks",
            "3",
            "--memory",
            "wavefront",
            "--data",
            str(train_data.resolve()),
            "--epochs",
            str(1 if args.smoke else int(args.epochs)),
            "--batch",
            str(16 if args.smoke else batch_sz),
            "--lr",
            str(args.lr),
            "--ema-decay",
            "0.999",
            "--warmup-frac",
            "0.05",
            "--board-balance",
            "sqrt",
            "--sample-weight-key",
            "sw",
            "--workers",
            str(bc_workers),
            "--seed",
            str(s_val),
            "--augment-d4",
            "--out",
            str(s_run_dir.resolve()),
        ]
        if init_weights is not None and not args.from_scratch:
            bc_cmd.extend(["--init-weights", str(init_weights.resolve())])

        _run_with_optional_flock(bc_cmd, env=train_env, use_flock=not bool(args.no_flock), lock_path=Path(args.gpu_lock_path))
        best_pt = s_run_dir / "best.pt"
        pt_base = load_exp100_pytorch_model(best_pt, stay_detour_bias=6.0, stay_logit_bias=float(args.stay_logit_bias))
        export_mod: torch.nn.Module = (
            ConditionalSyncBufferGate(pt_base, sync_stay_bonus=float(args.sync_stay_bonus)).eval()
            if args.with_sync_gate
            else pt_base
        )
        verdict_info = verify_onnx_export_and_check(
            module=export_mod,
            out_dir=s_model_dir,
            method=f"idea014_seed{s_val}: TemporalSyncTacticalV2Teacher D4-BC/DAgger + sync_gate={bool(args.with_sync_gate)}",
            registry_path=reg,
        )
        parity = _verify_three_backend_parity(s_model_dir, export_mod)
        if parity["pt_vs_ort_action_flips"] != 0 or parity["pt_vs_ort_mem_max_diff"] != 0 or parity["tract_round_trip_failed"] != 0:
            raise AssertionError(f"三端一致性核验失败: {parity}")

        seed_results.append({
            "seed": s_val,
            "run_dir": str(s_run_dir),
            "model_dir": str(s_model_dir),
            "verdict": verdict_info,
            "parity": parity,
        })

    # 盲测评估（对比 models/exp100_cal/，按棋盘聚类 10,000-bootstrap CI，附加 T15 与 T16 门禁校验）
    blind_eval: dict[str, Any] = {}
    if not args.skip_eval:
        blind_eval = evaluate_stage2_blind(
            seed_models=[Path(r["model_dir"]) for r in seed_results],
            baseline_dir=mroot / "exp100_cal",
            blind_maps=[Path(p) for p in pools["blind_maps"]],
            out_dir=out_dir / "stage2_blind_eval",
            registry_path=reg,
            dist_dir=args.dist_dir,
            max_turns=80 if args.smoke else int(args.max_turns),
            workers=min(2, int(args.eval_workers)),
        )

    final_doc = {
        "exp_id": "EXP-144",
        "smoke": bool(args.smoke),
        "engine_digest": EXPECTED_ENGINE_DIGEST,
        "map_pools": {
            "train_all_count": len(pools["train_all"]),
            "train_multi_count": len(pools["train_multi"]),
            "blind_count": len(pools["blind_maps"]),
        },
        "seeds": seed_results,
        "blind_eval": blind_eval,
    }
    (out_dir / "exp144_summary.json").write_text(json.dumps(final_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return final_doc


def evaluate_stage2_blind(
    seed_models: list[Path],
    baseline_dir: Path,
    blind_maps: list[Path],
    out_dir: Path,
    registry_path: Path,
    dist_dir: Path | None = None,
    max_turns: int = 500,
    workers: int = 2,
) -> dict[str, Any]:
    from tools.eval_live_suite import GateConfig, aggregate_live_evaluation, build_paired_live_schedule, execute_match_rows, extract_frame_metrics, load_board_catalog, load_model_spec, resolve_opponents

    out_dir.mkdir(parents=True, exist_ok=True)
    replays_dir = out_dir / "replays"
    base_spec = load_model_spec(baseline_dir)
    cand_specs = [load_model_spec(p) for p in seed_models]
    board_cache = out_dir / "_board_cache"
    boards = load_board_catalog(blind_maps[0].parent, cache_dir=board_cache)
    allowed_ids = {p.stem for p in blind_maps}
    boards = [b for b in boards if b.map_id in allowed_ids] or boards

    starter_cand = _MAIN_REPO.parent / "ants-starter" / "models"
    opponents = resolve_opponents(
        opponent_names=["exp085_fix", "exp033"],
        models_root=baseline_dir.parent,
        starter_root=starter_cand if starter_cand.is_dir() else None,
    )
    rows, trial_meta, h2h_meta = build_paired_live_schedule(
        boards=boards,
        evaluated_models=[base_spec, *cand_specs],
        opponents=opponents,
        seed=20261440,
        trials_2p_per_opp=1,
        trials_multiseat=1,
        include_h2h=True,
        baseline_name=base_spec.name,
    )
    execute_match_rows(rows=rows, replays_dir=replays_dir, max_turns=max_turns, workers=min(2, max(1, workers)), registry=str(registry_path))
    frame_metrics = extract_frame_metrics(replays_dir, dist_dir=resolve_dist_dir(dist_dir))
    report = aggregate_live_evaluation(
        frame_metrics=frame_metrics,
        boards=boards,
        trial_meta=trial_meta,
        baseline_name=base_spec.name,
        candidate_names=[c.name for c in cand_specs],
        gate_cfg=GateConfig(turn_ms=500.0, max_own_hill_hold=0.05, max_hold=0.08),
        h2h_meta=h2h_meta,
    )

    # 补充 10,000 次棋盘分层配对 Bootstrap CI
    by_match = {m["match_id"]: m for m in frame_metrics}
    cand_boot: dict[str, Any] = {}
    for c in cand_specs:
        deltas_by_map: dict[str, list[float]] = {}
        base_by_tk = {mt["trial_key"]: mt for mt in trial_meta if mt["focal_model"] == base_spec.name}
        for mt in trial_meta:
            if mt["focal_model"] != c.name:
                continue
            bmt = base_by_tk.get(mt["trial_key"])
            if bmt is None:
                continue
            c_seat = next(s for s in by_match[mt["match_id"]]["seats"] if int(s["seat"]) == int(mt["focal_seat"]))
            b_seat = next(s for s in by_match[bmt["match_id"]]["seats"] if int(s["seat"]) == int(bmt["focal_seat"]))
            diff_pp = (float(c_seat["rank_pct"]) - float(b_seat["rank_pct"])) * 100.0
            deltas_by_map.setdefault(mt["map_id"], []).append(diff_pp)
        cand_boot[c.name] = cluster_bootstrap_ci(deltas_by_map, n_boot=10_000, seed=20261441)

    report["bootstrap_10k_vs_baseline_pp"] = cand_boot
    (out_dir / "blind_eval_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="IDEA-014 阶段一诊断与阶段二 3 种子协同围攻训练评测管线")
    sub = p.add_subparsers(dest="cmd", required=True)

    for name in ("exp140", "exp141", "exp142", "exp143", "stage1"):
        sp = sub.add_parser(name)
        sp.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_ROOT)
        sp.add_argument("--dist-dir", type=Path, default=None)
        sp.add_argument("--registry", type=Path, default=None)
        sp.add_argument("--max-per-group", type=int, default=None)
        sp.add_argument("--max-forks", type=int, default=10)

    s2 = sub.add_parser("stage2")
    s2.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_ROOT)
    s2.add_argument("--models-root", type=Path, default=DEFAULT_MODELS_ROOT)
    s2.add_argument("--dist-dir", type=Path, default=None)
    s2.add_argument("--registry", type=Path, default=None)
    s2.add_argument("--seeds", type=str, default="20261401,20261402,20261403")
    s2.add_argument("--d0-samples", type=int, default=120_000)
    s2.add_argument("--samples-per-iter", type=int, default=60_000)
    s2.add_argument("--dagger-iters", type=int, default=1)
    s2.add_argument("--epochs", type=int, default=8)
    s2.add_argument("--batch-size", type=int, default=64)
    s2.add_argument("--lr", type=float, default=6e-4)
    s2.add_argument("--bc-workers", type=int, default=0)
    s2.add_argument("--eval-workers", type=int, default=2)
    s2.add_argument("--max-turns", type=int, default=500)
    s2.add_argument("--stay-logit-bias", type=float, default=-0.75)
    s2.add_argument("--sync-stay-bonus", type=float, default=1.5)
    s2.add_argument("--with-sync-gate", action="store_true")
    s2.add_argument("--init-weights", type=Path, default=None)
    s2.add_argument("--from-scratch", action="store_true")
    s2.add_argument("--cpu", action="store_true")
    s2.add_argument("--no-flock", action="store_true")
    s2.add_argument("--gpu-lock-path", type=Path, default=DEFAULT_LOCK_PATH)
    s2.add_argument("--skip-eval", action="store_true")
    s2.add_argument("--smoke", action="store_true")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    DEFAULT_OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (DEFAULT_OUT_ROOT / "tmp" / "tb_home").mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str((DEFAULT_OUT_ROOT / "tmp").resolve())
    os.environ.setdefault("TINYBRAINS_HOME", str((DEFAULT_OUT_ROOT / "tmp" / "tb_home").resolve()))

    if args.cmd == "exp140":
        res = run_exp140_audit(out_dir=args.out_dir, dist_dir=args.dist_dir, max_per_group=args.max_per_group)
    elif args.cmd == "exp141":
        res = run_exp141_lag_scan(out_dir=args.out_dir, registry_path=args.registry, dist_dir=args.dist_dir)
    elif args.cmd == "exp142":
        res = run_exp142_freeze_perturbation(out_dir=args.out_dir, registry_path=args.registry, dist_dir=args.dist_dir)
    elif args.cmd == "exp143":
        res = run_exp143_counterfactual(out_dir=args.out_dir, registry_path=args.registry, dist_dir=args.dist_dir, max_forks=args.max_forks)
    elif args.cmd == "stage1":
        res = run_stage1(out_dir=args.out_dir, max_per_group=args.max_per_group, max_forks=args.max_forks, dist_dir=args.dist_dir, registry_path=args.registry)
    elif args.cmd == "stage2":
        res = run_stage2_exp144(args)
    else:
        raise ValueError(f"未知子命令: {args.cmd}")
    print(json.dumps({"cmd": args.cmd, "status": "ok", "keys": sorted(res.keys())}, ensure_ascii=False))


if __name__ == "__main__":
    main()
