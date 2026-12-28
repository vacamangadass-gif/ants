# IDEA-016 阶段一诊断与阶段二训练评测命令行入口（EXP-160 至 EXP-164）
# 支持：exp160 / exp161 / exp162 / stage1 / exp163（T18 3 种子受控重新训练）/ exp164（1000 回合盲测 M64-M66）

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_HOST_ROOT = Path("/home/host/project/ants")
MAIN_ROOT = _HOST_ROOT if _HOST_ROOT.exists() else _REPO_ROOT
_BASELINES_SRC = _REPO_ROOT / "baselines" / "src"
_MAIN_TOOLS = MAIN_ROOT / "tools" if (MAIN_ROOT / "tools" / "metrics_m81.py").exists() else _REPO_ROOT / "tools"
for _p in (_BASELINES_SRC, _REPO_ROOT, _MAIN_TOOLS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from tb_baselines import export, nets
from tb_baselines.export import budget, classes, command
from tb_baselines.idea016_memory import (
    DEFAULT_RUNS_ROOT,
    DEFAULT_TMP_DIR,
    EXPECTED_ENGINE_DIGEST,
    MISSING,
    build_idea016_model,
    run_exp160_forensics,
    run_exp161_t17_suite,
    run_exp162_t19_probe,
)
from tb_baselines.train import bc

LOCAL_GPU_LOCK = MAIN_ROOT / "runs" / "cluster_locks" / "local_gpu.lock"
DEFAULT_MODELS_ROOT = MAIN_ROOT / "models"
DEFAULT_REPLAY_DIRS = (
    MAIN_ROOT / "runs" / "exp101" / "live76_cal_vs_100arb_replays",
    MAIN_ROOT / "runs" / "exp101" / "live76_cal_vs_085fix_replays",
)


@contextlib.contextmanager
def maybe_local_gpu_lock(use_flock: bool):
    if not use_flock:
        yield
        return
    LOCAL_GPU_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCAL_GPU_LOCK, "w", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)


def _resolve_registry() -> str:
    env_reg = os.environ.get("TINYBRAINS_REGISTRY")
    if env_reg and Path(env_reg).exists():
        return str(Path(env_reg).resolve())
    cand = MAIN_ROOT / "baselines" / "games.toml"
    if cand.exists():
        return str(cand.resolve())
    local_cand = _REPO_ROOT / "baselines" / "games.toml"
    if local_cand.exists():
        return str(local_cand.resolve())
    raise FileNotFoundError("未找到 games.toml 注册表路径")


def _resolve_eval_live_suite() -> Path:
    cand = _MAIN_TOOLS / "eval_live_suite.py"
    if cand.exists():
        return cand
    return _REPO_ROOT / "tools" / "eval_live_suite.py"


def _build_exp160_models_cfg() -> dict[str, dict[str, Any]]:
    return {
        "exp100_cal": {
            "weights_path": str(MAIN_ROOT / "runs" / "exp100" / "k4" / "best.pt"),
            "stay_detour_bias": 6.0,
            "stay_logit_bias": -0.75,
            "arbitrate_rounds": 3,
        },
        "exp101_cal": {
            "weights_path": str(MAIN_ROOT / "runs" / "exp101" / "best.pt"),
            "stay_detour_bias": 6.0,
            "stay_logit_bias": -0.60,
            "arbitrate_rounds": 3,
        },
    }


def cmd_exp160(args: argparse.Namespace) -> dict[str, Any]:
    from metrics_m81 import write_l6_fork_report

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    replay_dirs = [Path(d) for d in args.replay_dirs] if args.replay_dirs else list(DEFAULT_REPLAY_DIRS)
    report = run_exp160_forensics(
        replay_dirs=replay_dirs,
        models_cfg=_build_exp160_models_cfg(),
        dist_dir=Path(args.dist_dir) if args.dist_dir else None,
        max_matches_per_model=args.max_matches_per_model,
        window_turns=args.window_turns,
        tau_residual=args.tau_residual,
        device=args.device,
        workers=args.workers,
    )
    out_json = out_dir / "exp160_forensics.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 按 L6 反事实分叉契约输出样本记录
    l6_list = report.get("l6_fork_samples") or []
    l6_path = out_dir / "l6_t08_forks.json"
    if l6_list:
        write_l6_fork_report(l6_path, l6_list[0])
    else:
        write_l6_fork_report(
            l6_path,
            {
                "match_id": MISSING,
                "branch_turn": MISSING,
                "probe_tag": "exp160_t08_phi_ref",
                "intervention_type": "replace_phi3_with_converged_zero_init_ref",
                "fork_steps": 1,
                "action_flip_rate": 0.0,
                "outcome_delta": MISSING,
            },
        )
    print(f"[EXP-160] 取证完成 -> {out_json}")
    for lbl, m in report["models"].items():
        print(
            f"  {lbl}: matches={m['matches_audited']}, confirmed_disapp={m['confirmed_disappearances']}, "
            f"case_a_fog_anchor={m['three_way_breakdown']['case_a_anchor_still_present_in_fog_target_turns']}, "
            f"M60={m['M60_residual_nonzero_cells_mean']}, M61_mean={m['M61_residual_duration_turns_mean']} "
            f"(p95={m['M61_residual_duration_turns_p95']}), "
            f"M62_region_flip={m['M62_residual_region_flip_rate']:.4%}, "
            f"M63_cf_backtracks={m['M63_counterfactual_caused_backtracks_r6']}"
        )
    return report


def cmd_exp161(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = run_exp161_t17_suite(m_peel=args.m_peel, k_steps=args.k_steps)
    if float(report["M66_overall_max_collateral_drop"]) != 0.0:
        raise AssertionError(f"EXP-161 违反 M66 == 0 不变量: {report['M66_overall_max_collateral_drop']}")
    if int(report["M66_overall_monotonicity_violations"]) != 0:
        raise AssertionError(f"EXP-161 远端梯度单调性受损: {report['M66_overall_monotonicity_violations']}")
    out_json = out_dir / "exp161_t17_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    ss = report["single_source_64x64_clear_turns"]
    print(f"[EXP-161] T17 验证通过 (M66 == 0) -> {out_json}")
    print(
        f"  64x64 单源清除回合 (orig -> peel{args.m_peel}): "
        f"hill_foe {ss['original']['clear_turn_hill_foe']} -> {ss['backward_support_peeling']['clear_turn_hill_foe']}, "
        f"food {ss['original']['clear_turn_food']} -> {ss['backward_support_peeling']['clear_turn_food']}, "
        f"frontier {ss['original']['clear_turn_frontier']} -> {ss['backward_support_peeling']['clear_turn_frontier']}"
    )
    return report


def cmd_exp162(args: argparse.Namespace) -> dict[str, Any]:
    os.environ["TINYBRAINS_REGISTRY"] = _resolve_registry()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_model = Path(args.out_model)
    report = run_exp162_t19_probe(
        weights_path=Path(args.weights),
        out_model_dir=out_model,
        work_dir=out_dir / "tmp" / "exp162",
        stay_logit_bias=args.stay_logit_bias,
        stay_detour_bias=args.stay_detour_bias,
    )
    out_json = out_dir / "exp162_t19_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[EXP-162] 动态记忆探测与导出验证完成 -> {out_json}")
    print(
        f"  S'={report['M78_size_metric_bytes']:,} B, nodes={report['M80_nodes']}, "
        f"cell_bytes={report['M81_cell_bytes']}, bytes_at_max={report['M81_bytes_at_max']:,} B, "
        f"round_trip={report['M81_round_trip_checked']}/{report['M81_round_trip_failed']}, "
        f"infer_us_max={report['M79_infer_us_max']}, M75_parity={report['M75_three_backend_parity']}"
    )
    return report


def cmd_stage1(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.monotonic()
    r160 = cmd_exp160(args)
    r161 = cmd_exp161(args)
    r162 = cmd_exp162(args)
    summary = {
        "stage": "stage1",
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "exp160_summary": r160["models"],
        "exp161_m66": r161["M66_overall_max_collateral_drop"],
        "exp161_single_source_clear_turns": r161["single_source_64x64_clear_turns"],
        "exp162_check": {
            "S_prime": r162["M78_size_metric_bytes"],
            "nodes": r162["M80_nodes"],
            "op_not_allowed": r162["M80_op_not_allowed"],
            "bytes_at_max": r162["M81_bytes_at_max"],
            "round_trip_checked": r162["M81_round_trip_checked"],
            "round_trip_failed": r162["M81_round_trip_failed"],
            "infer_us_max": r162["M79_infer_us_max"],
            "parity": r162["M75_three_backend_parity"],
        },
    }
    out_path = Path(args.out_dir) / "stage1_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[STAGE 1] 全部阶段一零重训验证已完成 -> {out_path}")
    return summary


def _train_single_arm_seed(
    arm: str,
    seed: int,
    data_path: Path,
    run_dir: Path,
    model_dir: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    holdout: float,
    stay_detour_bias: float,
    stay_logit_bias: float,
    max_rows: int | None = None,
) -> dict[str, Any]:
    from metrics_m81 import write_l7_train_export_audit

    if batch_size > 64:
        raise ValueError(f"受限于 8 GiB 显存预算，batch_size 不得大于 64（当前为 {batch_size}）")
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    rows = bc.Rows(data_path)
    if max_rows is not None and max_rows > 0 and len(rows) > max_rows:
        rows.lines = rows.lines[:max_rows]
        rows.sizes = rows.sizes[:max_rows]
        rows.keys = rows.keys[:max_rows]

    header = rows.header
    memory_arg: bool | str = False
    if arm == "2ch_where":
        memory_arg = "where"
    elif arm in ("6ch_orig", "6ch_dynamic"):
        memory_arg = "wavefront"

    cpu_model = build_idea016_model(arm, channels=40, blocks=3, arbitrate_rounds=3, stay_detour_bias=stay_detour_bias).eval()
    if arm in ("6ch_orig", "6ch_dynamic"):
        rows.wavefront_planes = 6
        rows.wavefront_mem_zlib = bc.precompute_wavefront_memory(rows, cpu_model.step_memory_i8, 6)

    torch.manual_seed(seed)
    rng = random.Random(seed)
    aug_rng = random.Random(seed + 1337)
    dev = bc.device()
    train_idx, val_idx = bc.episode_split_indices(rows, holdout, rng)
    split_fp = f"ep_seed{seed}_n{len(train_idx)}_{len(val_idx)}"

    model = build_idea016_model(
        arm,
        channels=40,
        blocks=3,
        arbitrate_rounds=3,
        stay_detour_bias=stay_detour_bias,
    ).to(dev)
    decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": 1e-4}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=lr,
    )
    steps_per_ep = max(1, len(bc.batches(rows, train_idx, batch_size, random.Random(seed), shuffle=False)))
    total_steps = max(1, steps_per_ep * max(epochs, 1))
    warmup_steps = max(1, int(round(0.05 * total_steps))) if total_steps >= 10 else 0

    def _lr_lambda(step_idx: int) -> float:
        if warmup_steps > 0 and step_idx < warmup_steps:
            return 0.05 + 0.95 * float(step_idx + 1) / float(warmup_steps)
        prog = min(1.0, float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        return 0.05 + 0.95 * 0.5 * (1.0 + float(np.cos(np.pi * prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    ema = bc.ModelEMA(model, decay=0.999)
    val_chunks = bc.batches(rows, val_idx, batch_size, rng, shuffle=False)
    val_cache: list | None = [] if len(val_idx) <= 2048 else None

    run_dir.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    history: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        t0 = time.monotonic()
        chunks = bc.batches(rows, train_idx, batch_size, rng)
        tl, ta, n = bc.run_epoch(
            model,
            rows,
            chunks,
            dev,
            opt=opt,
            memory=memory_arg,
            sched=sched,
            ema=ema,
            augment_d4=True,
            aug_rng=aug_rng,
            board_balance="sqrt",
            mp_pool=None,
            amp=False,
        )
        with ema.average_scope(model):
            vl, va, vn = bc.run_epoch(
                model,
                rows,
                val_chunks,
                dev,
                memory=memory_arg,
                board_balance="sqrt",
                mp_pool=None,
                amp=False,
                val_cache=val_cache,
            )
        took = round(time.monotonic() - t0, 2)
        history.append({"epoch": epoch, "train_loss": tl, "train_acc": ta, "val_loss": vl, "val_acc": va, "seconds": took})
        sel = vl if vn > 0 else tl
        if sel < best_loss:
            best_loss = sel
            with ema.average_scope(model):
                ckpt_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(
                {
                    "trunk": ckpt_state,
                    "class": "micro",
                    "arm": arm,
                    "memory": memory_arg,
                    "seed": seed,
                    "engine_digest": header.get("engine_digest", EXPECTED_ENGINE_DIGEST),
                },
                run_dir / "best.pt",
            )

    (run_dir / "history.json").write_text(
        json.dumps(
            {
                "arm": arm,
                "seed": seed,
                "data": str(data_path),
                "split_fingerprint": split_fp,
                "epochs": history,
                "engine_digest": header.get("engine_digest", EXPECTED_ENGINE_DIGEST),
                "device": dev.type,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # 导出 ONNX 并执行 stay_logit_bias 校准与 tinybrains check
    export_model = build_idea016_model(
        arm,
        channels=40,
        blocks=3,
        arbitrate_rounds=3,
        stay_detour_bias=stay_detour_bias,
    ).eval()
    ckpt_loaded = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    export_model.load_state_dict(ckpt_loaded["trunk"], strict=True)
    if stay_logit_bias != 0.0:
        with torch.no_grad():
            export_model.trunk.head.bias[4] += float(stay_logit_bias)

    if model_dir.exists():
        shutil.rmtree(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    metrics = export.export(
        export_model,
        "micro",
        model_dir,
        method=f"idea016_t18_{arm}_seed{seed}: unified 3-round arbitration",
        repro=f"python tools/run_idea016.py exp163 --arms {arm} --seeds {seed}",
        memory_flat_bytes=102400,
        memory_cell_bytes=1,
    )
    mem_info = metrics.get("memory") or {}
    bytes_at_max = int(mem_info.get("bytes_at_max", 0)) if mem_info else 0
    l7_payload = {
        "exp_id": f"exp163_{arm}",
        "train_seed": seed,
        "step": epochs,
        "split_fingerprint": split_fp,
        "train_loss": history[-1]["train_loss"],
        "val_loss": history[-1]["val_loss"],
        "aux_error": MISSING,
        "size_metric_bytes": int(metrics["size_metric_bytes"]),
        "bytes_at_max": bytes_at_max,
        "three_backend_max_diff": MISSING,
    }
    write_l7_train_export_audit(run_dir / "l7_audit.json", l7_payload)
    return {
        "arm": arm,
        "seed": seed,
        "run_dir": str(run_dir),
        "model_dir": str(model_dir),
        "best_val_loss": best_loss,
        "metrics": metrics,
        "l7": l7_payload,
    }


def cmd_exp163(args: argparse.Namespace) -> dict[str, Any]:
    os.environ["TINYBRAINS_REGISTRY"] = _resolve_registry()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    models_root = Path(args.models_root)
    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"训练数据集不存在: {data_path}")
    if args.batch_size > 64:
        raise ValueError(f"batch_size 必须 <= 64（当前为 {args.batch_size}）")

    # 在 dry-run 下仅构造模型并统计参数量与预算计划，不启动 GPU 训练
    plan_arms = []
    for arm in args.arms:
        m = build_idea016_model(arm, channels=40, blocks=3, arbitrate_rounds=3, stay_detour_bias=args.stay_detour_bias)
        plan_arms.append({
            "arm": arm,
            "memory_ports": bool(getattr(m, "memory_ports", False)),
            "memory_planes": int(getattr(m, "memory_planes", 0)),
            "params": int(nets.policy_params(m)),
            "seeds": list(args.seeds),
        })

    plan = {
        "task": "EXP-163 (T18)",
        "dry_run": bool(args.dry_run),
        "smoke": bool(args.smoke),
        "data_path": str(data_path),
        "models_root": str(models_root),
        "batch_size": int(args.batch_size),
        "bc_workers": 0,
        "epochs": int(args.epochs),
        "lr": float(args.lr),
        "stay_detour_bias": float(args.stay_detour_bias),
        "stay_logit_bias": float(args.stay_logit_bias),
        "flock_lock_path": str(LOCAL_GPU_LOCK) if args.flock else MISSING,
        "historical_non_retrained_ref": {
            "name": "exp100_arb",
            "model_dir": str(models_root / "exp100_arb"),
            "memory_cell_bytes": 2,
            "note": "未重新训练的 exp085_fix 权重直接挂载 3 轮仲裁，仅作为历史参考列示，不混入 T18 独立重新训练因果对照",
        },
        "arms": plan_arms,
    }
    if args.dry_run:
        plan_path = out_dir / "exp163_t18_plan.json"
        plan_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[EXP-163] Stage 2 训练与评测计划就绪 (dry-run) -> {plan_path}")
        return plan

    runs_results: list[dict[str, Any]] = []
    with maybe_local_gpu_lock(args.flock):
        for arm in args.arms:
            for seed in args.seeds:
                rdir = out_dir / "exp163_runs" / f"{arm}_s{seed}"
                mdir = models_root / f"idea016_{arm}_s{seed}"
                res = _train_single_arm_seed(
                    arm=arm,
                    seed=int(seed),
                    data_path=data_path,
                    run_dir=rdir,
                    model_dir=mdir,
                    epochs=2 if args.smoke else int(args.epochs),
                    batch_size=int(args.batch_size),
                    lr=float(args.lr),
                    holdout=float(args.holdout),
                    stay_detour_bias=float(args.stay_detour_bias),
                    stay_logit_bias=float(args.stay_logit_bias),
                    max_rows=512 if args.smoke else args.max_rows,
                )
                runs_results.append(res)

    eval_report_path: str | Any = MISSING
    if args.eval_maps:
        cand_dirs = [Path(r["model_dir"]) for r in runs_results]
        eval_out = out_dir / "exp163_eval_report.json"
        eval_cmd = [
            sys.executable,
            str(_resolve_eval_live_suite()),
            "--candidates",
            *[str(d) for d in cand_dirs],
            "--baseline",
            str(models_root / "exp100_cal"),
            "--maps",
            str(Path(args.eval_maps).resolve()),
            "--max-turns",
            str(args.max_turns),
            "--turn-ms",
            "500",
            "--workers",
            str(args.workers),
            "--out",
            str(eval_out),
        ]
        subprocess.run(eval_cmd, check=True)
        eval_report_path = str(eval_out)

    plan["runs"] = runs_results
    plan["eval_report_path"] = eval_report_path
    out_json = out_dir / "exp163_t18_report.json"
    out_json.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[EXP-163] 训练与导出完成 -> {out_json}")
    return plan


def cmd_exp164(args: argparse.Namespace) -> dict[str, Any]:
    os.environ["TINYBRAINS_REGISTRY"] = _resolve_registry()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    maps_path = Path(args.maps)
    baseline_dir = Path(args.baseline)
    cand_dirs = [Path(p) for p in args.candidates]

    plan = {
        "task": "EXP-164 (1000-turn Blind Eval M64-M66)",
        "dry_run": bool(args.dry_run),
        "candidates": [str(p) for p in cand_dirs],
        "baseline": str(baseline_dir),
        "maps": str(maps_path),
        "max_turns": int(args.max_turns),
        "turn_ms": float(args.turn_ms),
        "workers": int(args.workers),
        "metrics_tracked": ["M01", "M11", "M12", "M13", "M35", "M36", "M40", "M64", "M65", "M66", "M68"],
    }
    if args.dry_run:
        plan_path = out_dir / "exp164_blind_plan.json"
        plan_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[EXP-164] 1000 回合盲测计划就绪 (dry-run) -> {plan_path}")
        return plan

    eval_out = out_dir / "exp164_eval_live_report.json"
    replays_dir = out_dir / "exp164_replays"
    eval_cmd = [
        sys.executable,
        str(_resolve_eval_live_suite()),
        "--candidates",
        *[str(p) for p in cand_dirs],
        "--baseline",
        str(baseline_dir),
        "--maps",
        str(maps_path),
        "--max-turns",
        str(args.max_turns),
        "--turn-ms",
        str(args.turn_ms),
        "--include-h2h",
        "--check-memory-cap",
        "--memory-flat-bytes",
        "102400",
        "--memory-cell-bytes",
        "1",
        "--workers",
        str(args.workers),
        "--replays-dir",
        str(replays_dir),
        "--out",
        str(eval_out),
    ]
    subprocess.run(eval_cmd, check=True)
    live_report = json.loads(eval_out.read_text(encoding="utf-8"))

    # 结合 M66 (T17) 检验与 1000 回合 M64 (osc2_rate) / M65 (idle3_rate) 对比汇总
    t17_check = run_exp161_t17_suite(m_peel=6, k_steps=8)
    from metrics_m81 import audit_t04_directory

    t04_audit = audit_t04_directory(replays_dir)
    blind_summary = {
        "task": "EXP-164 (1000-turn Blind Eval M64-M66)",
        "live_eval_report_path": str(eval_out),
        "M66_t17_collateral_drop": t17_check["M66_overall_max_collateral_drop"],
        "t04_active_hill_raze_audit": t04_audit["by_model"],
        "models": {
            m_name: {
                "weighted_live_rank_pct": m_rep["weighted_live_rank_pct"],
                "M64_osc2_rate": m_rep["overall"]["osc2_rate"],
                "M65_idle3_rate": m_rep["overall"]["idle3_rate"],
                "M68_hold_rate": m_rep["overall"]["hold_rate"],
                "M40_own_hill_hold_rate": m_rep["overall"]["on_own_hill_hold_rate"],
                "M35_friendly_collision_rate": m_rep["overall"]["friendly_collision_rate"],
            }
            for m_name, m_rep in live_report["models"].items()
        },
        "comparisons": live_report["comparisons"],
    }
    out_json = out_dir / "exp164_blind_report.json"
    out_json.write_text(json.dumps(blind_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[EXP-164] 1000 回合盲测报告生成完成 -> {out_json}")
    return blind_summary


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="IDEA-016 动态空间记忆与势能失效传播实验命令行")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--out-dir", type=Path, default=DEFAULT_RUNS_ROOT)

    p160 = sub.add_parser("exp160", help="执行 EXP-160 (T08) 回放反事实取证")
    _add_common(p160)
    p160.add_argument("--replay-dirs", nargs="+", default=None)
    p160.add_argument("--dist-dir", default=None)
    p160.add_argument("--max-matches-per-model", type=int, default=None)
    p160.add_argument("--window-turns", type=int, default=20)
    p160.add_argument("--tau-residual", type=int, default=0)
    p160.add_argument("--device", default="cpu")
    p160.add_argument("--workers", type=int, default=2)

    p161 = sub.add_parser("exp161", help="执行 EXP-161 (T17) 删近留远多源局部失效检验")
    _add_common(p161)
    p161.add_argument("--m-peel", type=int, default=6)
    p161.add_argument("--k-steps", type=int, default=8)

    p162 = sub.add_parser("exp162", help="执行 EXP-162 (T19) 迷雾衰减与三端一致性导出探测")
    _add_common(p162)
    p162.add_argument("--weights", type=Path, default=MAIN_ROOT / "runs" / "exp100" / "k4" / "best.pt")
    p162.add_argument("--out-model", type=Path, default=DEFAULT_MODELS_ROOT / "idea016_probe")
    p162.add_argument("--stay-detour-bias", type=float, default=6.0)
    p162.add_argument("--stay-logit-bias", type=float, default=-0.75)

    ps1 = sub.add_parser("stage1", help="顺序执行 EXP-160、EXP-161 与 EXP-162")
    _add_common(ps1)
    ps1.add_argument("--replay-dirs", nargs="+", default=None)
    ps1.add_argument("--dist-dir", default=None)
    ps1.add_argument("--max-matches-per-model", type=int, default=None)
    ps1.add_argument("--window-turns", type=int, default=20)
    ps1.add_argument("--tau-residual", type=int, default=0)
    ps1.add_argument("--device", default="cpu")
    ps1.add_argument("--workers", type=int, default=2)
    ps1.add_argument("--m-peel", type=int, default=6)
    ps1.add_argument("--k-steps", type=int, default=8)
    ps1.add_argument("--weights", type=Path, default=MAIN_ROOT / "runs" / "exp100" / "k4" / "best.pt")
    ps1.add_argument("--out-model", type=Path, default=DEFAULT_MODELS_ROOT / "idea016_probe")
    ps1.add_argument("--stay-detour-bias", type=float, default=6.0)
    ps1.add_argument("--stay-logit-bias", type=float, default=-0.75)

    p163 = sub.add_parser("exp163", help="Stage 2: T18 统一 3 轮仲裁下 0/2/6 通道 3 种子受控重新训练")
    _add_common(p163)
    p163.add_argument("--arms", nargs="+", default=["0ch", "2ch_where", "6ch_orig", "6ch_dynamic"])
    p163.add_argument("--seeds", type=int, nargs="+", default=[20261224, 20261225, 20261226])
    p163.add_argument("--data", type=Path, default=MAIN_ROOT / "data" / "exp100_agg_k4.jsonl.gz")
    p163.add_argument("--models-root", type=Path, default=DEFAULT_MODELS_ROOT)
    p163.add_argument("--epochs", type=int, default=12)
    p163.add_argument("--batch-size", type=int, default=64)
    p163.add_argument("--lr", type=float, default=6e-4)
    p163.add_argument("--holdout", type=float, default=0.05)
    p163.add_argument("--stay-detour-bias", type=float, default=6.0)
    p163.add_argument("--stay-logit-bias", type=float, default=-0.75)
    p163.add_argument("--max-rows", type=int, default=None)
    p163.add_argument("--eval-maps", type=Path, default=None)
    p163.add_argument("--max-turns", type=int, default=1000)
    p163.add_argument("--workers", type=int, default=2)
    p163.add_argument("--flock", action="store_true", help="本地 GPU 训练时加锁 local_gpu.lock")
    p163.add_argument("--smoke", action="store_true")
    p163.add_argument("--dry-run", action="store_true")

    p164 = sub.add_parser("exp164", help="Stage 2: 1000 回合留出盲测 (M64-M66)")
    _add_common(p164)
    p164.add_argument("--candidates", type=Path, nargs="+", required=True)
    p164.add_argument("--baseline", type=Path, default=DEFAULT_MODELS_ROOT / "exp100_cal")
    p164.add_argument("--maps", type=Path, required=True)
    p164.add_argument("--max-turns", type=int, default=1000)
    p164.add_argument("--turn-ms", type=float, default=500.0)
    p164.add_argument("--workers", type=int, default=2)
    p164.add_argument("--dry-run", action="store_true")

    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    tmp_dir = Path(args.out_dir) / "tmp" if hasattr(args, "out_dir") else DEFAULT_TMP_DIR
    tmp_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TMPDIR", str(tmp_dir))
    if args.cmd == "exp160":
        cmd_exp160(args)
    elif args.cmd == "exp161":
        cmd_exp161(args)
    elif args.cmd == "exp162":
        cmd_exp162(args)
    elif args.cmd == "stage1":
        cmd_stage1(args)
    elif args.cmd == "exp163":
        cmd_exp163(args)
    elif args.cmd == "exp164":
        cmd_exp164(args)


if __name__ == "__main__":
    main()
