# IDEA-018 Stage 1 (EXP-180/181) 与 Stage 2 (EXP-182 PSRO 混合训练与盲测门禁) 统一命令行入口。

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "baselines" / "src"
TOOLS_DIR = REPO_ROOT / "tools"
for _p in (str(SRC_DIR), str(REPO_ROOT), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eval_live_suite
from tb_baselines import idea018_population as pop

os.environ.setdefault("TINYBRAINS", pop.resolve_tinybrains_cli())
os.environ.setdefault("TINYBRAINS_REGISTRY", str(pop.resolve_registry_path()))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _default_models_4x4(models_root: Path) -> list[eval_live_suite.ModelSpec]:
    names = ["exp100_cal", "exp101_cal", "exp101_b6", "exp100_arb"]
    return [eval_live_suite.load_model_spec(models_root / nm, name=nm) for nm in names]


def _cmd_exp180(args: argparse.Namespace) -> None:
    pop.verify_engine_digest(pop.resolve_dist_dir())
    models_root = Path(args.models_root).resolve()
    maps_dir = Path(args.maps).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "_board_cache"

    core_4 = _default_models_4x4(models_root)
    reg_085 = eval_live_suite.load_model_spec(models_root / "exp085_fix", name="exp085_fix")
    exp033 = eval_live_suite.load_model_spec(models_root / "exp033", name="exp033")

    if args.include_085_pairs == "all":
        all_2p_models = core_4 + [reg_085]
        pairs_2p = None
    elif args.include_085_pairs == "anchor":
        all_2p_models = core_4 + [reg_085]
        import itertools

        pairs_2p = [(a.name, b.name) for a, b in itertools.combinations(core_4, 2)] + [
            ("exp100_cal", "exp085_fix"),
            ("exp101_cal", "exp085_fix"),
        ]
    else:
        all_2p_models = core_4
        pairs_2p = None

    boards_all = pop.load_board_catalog_filtered(maps_dir, cache_dir=cache_dir)
    boards_2p = [b for b in boards_all if b.players == 2]
    if args.smoke:
        boards_2p = boards_2p[:2]

    rr_rows, rr_meta = pop.build_same_seed_h2h_schedule(
        boards_2p=boards_2p,
        models=all_2p_models,
        base_seed=args.seed,
        seeds_per_map=1 if args.smoke else args.seeds_per_map,
        pairs=pairs_2p,
    )
    rr_replays = out_dir / "exp180_2p_replays"
    rr_elapsed = pop.execute_matches_capped(
        rows=rr_rows,
        replays_dir=rr_replays,
        max_turns=150 if args.smoke else args.max_turns,
        workers=args.workers,
        registry=args.registry,
    )
    rr_metrics = pop.extract_replays_with_t04(rr_replays, dist_dir=pop.resolve_dist_dir())

    ms_metrics = None
    ms_meta = None
    ms_elapsed = 0.0
    if not args.skip_multiseat:
        n_rep = 1 if args.smoke else 6
        ms_boards = pop.select_representative_multiseat_boards(boards_all, n_per_seat=n_rep)
        by_name = {m.name: m for m in (core_4 + [reg_085, exp033])}
        backgrounds_by_seat = {
            4: [
                [by_name["exp100_arb"], by_name["exp101_b6"], by_name["exp085_fix"]],
                [by_name["exp100_arb"], by_name["exp085_fix"], by_name["exp033"]],
            ],
            6: [
                [by_name["exp100_arb"], by_name["exp101_b6"], by_name["exp100_arb"], by_name["exp085_fix"], by_name["exp101_b6"]],
                [by_name["exp100_arb"], by_name["exp085_fix"], by_name["exp033"], by_name["exp101_b6"], by_name["exp085_fix"]],
            ],
        }
        ms_rows, ms_meta = pop.build_multiseat_prescreen_schedule(
            boards_by_seat=ms_boards,
            focal_models=[by_name["exp100_cal"], by_name["exp101_cal"]],
            backgrounds_by_seat=backgrounds_by_seat,
            base_seed=args.seed + 50_000,
            seeds_per_map=1 if args.smoke else 2,
        )
        ms_replays = out_dir / "exp180_ms_replays"
        ms_elapsed = pop.execute_matches_capped(
            rows=ms_rows,
            replays_dir=ms_replays,
            max_turns=150 if args.smoke else args.max_turns,
            workers=args.workers,
            registry=args.registry,
        )
        ms_metrics = pop.extract_replays_with_t04(ms_replays, dist_dir=pop.resolve_dist_dir())

    report = pop.summarize_exp180_results(
        rr_frame_metrics=rr_metrics,
        rr_meta=rr_meta,
        rr_models=[m.name for m in all_2p_models],
        core_models_4x4=[m.name for m in core_4],
        ms_frame_metrics=ms_metrics,
        ms_meta=ms_meta,
        turn_ms=500.0,
    )
    report["wall_clock_2p_seconds"] = round(rr_elapsed, 2)
    report["wall_clock_ms_seconds"] = round(ms_elapsed, 2)
    report["baseline_tinybrains_checks"] = {
        m.name: pop.run_tinybrains_check_gate(models_root / m.name, registry=args.registry)
        for m in (core_4 + [reg_085])
    }

    report_path = out_dir / "exp180_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"EXP-180 完成: 2p={report['total_2p_matches']}场 ({rr_elapsed:.1f}s), "
          f"4p/6p={len(ms_meta) if ms_meta else 0}场 ({ms_elapsed:.1f}s) -> {report_path}")


def _cmd_build_opponents(args: argparse.Namespace) -> None:
    manifest = pop.build_exp181_opponent_library(
        models_root=Path(args.models_root).resolve(),
        manifest_out=Path(args.manifest_out).resolve(),
        registry=args.registry,
    )
    print(
        f"EXP-181 对手库构建完成: compliant={len(manifest['compliant_onnx_opponents'])} "
        f"(train={len(manifest['splits']['train'])}, blind_holdout={len(manifest['splits']['blind_holdout'])}), "
        f"teacher_study_group={len(manifest['teacher_study_group'])} -> {args.manifest_out}"
    )


def _cmd_eval_opponents(args: argparse.Namespace) -> None:
    report = pop.evaluate_exp181_against_anchor(
        manifest_path=Path(args.manifest).resolve(),
        anchor_dir=Path(args.anchor).resolve(),
        maps_dir=Path(args.maps).resolve(),
        out_dir=Path(args.out).resolve(),
        max_turns=150 if args.smoke else args.max_turns,
        workers=args.workers,
        n_maps=2 if args.smoke else args.n_maps,
        teacher_eval_maps=1 if args.smoke else args.teacher_maps,
        registry=args.registry,
    )
    print(f"EXP-181 风格与强度评测完成 -> {Path(args.out).resolve() / 'exp181_evaluation_report.json'}")


def _cmd_prepare_maps(args: argparse.Namespace) -> None:
    base = Path(args.out).resolve()
    res = pop.ensure_disjoint_board_pools(
        train_maps_dir=base / "train",
        val_maps_dir=base / "val",
        blind_maps_dir=base / "blind",
        exclude_live_dir=Path(args.exclude_live).resolve(),
    )
    print(f"程序化隔离棋盘池就绪: {res} -> {base}")


def _cmd_train_psro(args: argparse.Namespace) -> None:
    maps_base = Path(args.maps_root).resolve()
    pop.ensure_disjoint_board_pools(
        train_maps_dir=maps_base / "train",
        val_maps_dir=maps_base / "val",
        blind_maps_dir=maps_base / "blind",
        exclude_live_dir=Path(args.exclude_live).resolve(),
    )
    res = pop.train_exp182_regime(
        regime=args.regime,
        seed=args.seed,
        manifest_path=Path(args.manifest).resolve(),
        train_maps_dir=maps_base / "train",
        val_maps_dir=maps_base / "val",
        out_dir=Path(args.run_dir).resolve(),
        export_dir=Path(args.export_dir).resolve(),
        init_weights=Path(args.init_weights).resolve() if args.init_weights else None,
        iters=args.iters,
        critic_warmup_iters=args.critic_warmup,
        rollout_steps=args.rollout,
        waves=args.waves,
        matches_per_wave=args.matches_per_wave,
        max_turns=args.max_turns,
        minibatch=args.minibatch,
        epochs=args.epochs,
        lr=args.lr,
        critic_lr=args.critic_lr,
        kl_coef=args.kl_coef,
        target_kl=args.target_kl,
        eps_min=args.eps_min,
        tau=args.tau,
        stay_detour_bias=args.stay_detour_bias,
        stay_logit_bias=args.stay_logit_bias,
        sync_stay_bonus=args.sync_stay_bonus,
        device_name=args.device,
        flock_gpu=args.flock_gpu,
        smoke=args.smoke,
        registry=args.registry,
        models_root=Path(args.models_root).resolve() if args.models_root else None,
    )
    summary_path = Path(args.run_dir).resolve() / "train_summary.json"
    summary_path.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"EXP-182 训练完成 ({args.regime}, seed={args.seed}) -> {summary_path}")


def _cmd_eval_blind(args: argparse.Namespace) -> None:
    report = pop.evaluate_model_on_blind_holdout(
        candidate_dirs=[Path(p).resolve() for p in args.candidates],
        manifest_path=Path(args.manifest).resolve(),
        blind_maps_dir=Path(args.blind_maps).resolve(),
        out_dir=Path(args.out).resolve(),
        max_turns=150 if args.smoke else args.max_turns,
        workers=args.workers,
        registry=args.registry,
        models_root=Path(args.models_root).resolve() if args.models_root else None,
    )
    print(f"EXP-182 盲测留出评测完成 -> {Path(args.out).resolve() / 'blind_eval_report.json'}")


def _cmd_run_stage2(args: argparse.Namespace) -> None:
    maps_base = Path(args.maps_root).resolve()
    pop.ensure_disjoint_board_pools(
        train_maps_dir=maps_base / "train",
        val_maps_dir=maps_base / "val",
        blind_maps_dir=maps_base / "blind",
        exclude_live_dir=Path(args.exclude_live).resolve(),
    )
    regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    runs_root = Path(args.runs_root).resolve()
    models_root = Path(args.models_root).resolve()

    train_summaries: list[dict[str, Any]] = []
    exported_dirs: list[Path] = [Path(args.anchor).resolve()]
    for regime in regimes:
        for seed in seeds:
            run_dir = runs_root / f"exp182_{regime}_s{seed}"
            export_dir = models_root / f"idea018_{regime}_s{seed}"
            res = pop.train_exp182_regime(
                regime=regime,
                seed=seed,
                manifest_path=Path(args.manifest).resolve(),
                train_maps_dir=maps_base / "train",
                val_maps_dir=maps_base / "val",
                out_dir=run_dir,
                export_dir=export_dir,
                init_weights=Path(args.init_weights).resolve() if args.init_weights else None,
                iters=args.iters,
                critic_warmup_iters=args.critic_warmup,
                rollout_steps=args.rollout,
                waves=args.waves,
                matches_per_wave=args.matches_per_wave,
                max_turns=args.max_turns,
                minibatch=args.minibatch,
                epochs=args.epochs,
                eps_min=args.eps_min,
                tau=args.tau,
                sync_stay_bonus=args.sync_stay_bonus,
                device_name=args.device,
                flock_gpu=args.flock_gpu,
                smoke=args.smoke,
                registry=args.registry,
                models_root=models_root,
            )
            train_summaries.append(res)
            exported_dirs.append(export_dir)

    blind_report = pop.evaluate_model_on_blind_holdout(
        candidate_dirs=exported_dirs,
        manifest_path=Path(args.manifest).resolve(),
        blind_maps_dir=maps_base / "blind",
        out_dir=runs_root / "exp182_blind_eval",
        max_turns=150 if args.smoke else args.max_turns,
        workers=args.workers,
        registry=args.registry,
        models_root=models_root,
    )
    out_summary = {
        "exp_id": "EXP-182",
        "regimes": regimes,
        "seeds": seeds,
        "train_runs": train_summaries,
        "blind_evaluation": blind_report,
    }
    summary_file = runs_root / "exp182_stage2_summary.json"
    summary_file.write_text(json.dumps(out_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"EXP-182 全流程完成 -> {summary_file}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="IDEA-018 多策略种群评估与 PSRO 对抗进化统一命令行工具")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p180 = sub.add_parser("exp180", help="运行 EXP-180 同种子 2p 交叉矩阵与 4p/6p 预筛选")
    p180.add_argument("--models-root", default=str(pop.DEFAULT_MODELS_DIR))
    p180.add_argument("--maps", default=str(pop.MAIN_REPO_ROOT / "runs" / "eval_repro_audit" / "live_season_maps"))
    p180.add_argument("--out", default=str(pop.DEFAULT_RUNS_DIR / "exp180"))
    p180.add_argument("--seed", type=int, default=20261227)
    p180.add_argument("--seeds-per-map", type=int, default=2)
    p180.add_argument("--max-turns", type=int, default=1000)
    p180.add_argument("--workers", type=int, default=2)
    p180.add_argument("--include-085-pairs", choices=["all", "anchor", "none"], default="all")
    p180.add_argument("--skip-multiseat", action="store_true")
    p180.add_argument("--smoke", action="store_true")
    p180.add_argument("--registry", default=str(pop.resolve_registry_path()))
    p180.set_defaults(func=_cmd_exp180)

    p_build = sub.add_parser("build-opponents", help="构建 EXP-181 多风格 ONNX 对手家族与隔离清单")
    p_build.add_argument("--models-root", default=str(pop.DEFAULT_MODELS_DIR))
    p_build.add_argument("--manifest-out", default=str(pop.DEFAULT_RUNS_DIR / "exp181_opponent_manifest.json"))
    p_build.add_argument("--registry", default=str(pop.resolve_registry_path()))
    p_build.set_defaults(func=_cmd_build_opponents)

    p_eval181 = sub.add_parser("eval-opponents", help="在真实对局中评估 EXP-181 对手家族风格区分度与教师研究组")
    p_eval181.add_argument("--manifest", default=str(pop.DEFAULT_RUNS_DIR / "exp181_opponent_manifest.json"))
    p_eval181.add_argument("--anchor", default=str(pop.DEFAULT_MODELS_DIR / "exp100_cal"))
    p_eval181.add_argument("--maps", default=str(pop.MAIN_REPO_ROOT / "runs" / "eval_repro_audit" / "live_season_maps"))
    p_eval181.add_argument("--out", default=str(pop.DEFAULT_RUNS_DIR / "exp181"))
    p_eval181.add_argument("--max-turns", type=int, default=1000)
    p_eval181.add_argument("--workers", type=int, default=2)
    p_eval181.add_argument("--n-maps", type=int, default=12)
    p_eval181.add_argument("--teacher-maps", type=int, default=6)
    p_eval181.add_argument("--smoke", action="store_true")
    p_eval181.add_argument("--registry", default=str(pop.resolve_registry_path()))
    p_eval181.set_defaults(func=_cmd_eval_opponents)

    p_maps = sub.add_parser("prepare-maps", help="构建与线上棋盘严格哈希隔离的训练/验证/盲测程序化棋盘池")
    p_maps.add_argument("--out", default=str(pop.DEFAULT_RUNS_DIR / "maps"))
    p_maps.add_argument("--exclude-live", default=str(pop.MAIN_REPO_ROOT / "runs" / "eval_repro_audit" / "live_season_maps"))
    p_maps.set_defaults(func=_cmd_prepare_maps)

    p_tr = sub.add_parser("train-psro", help="运行单个 EXP-182 (T27) 混合机制单种子训练与合规导出")
    p_tr.add_argument("--regime", choices=["fixed_pool", "uniform_mixture", "psro_adaptive"], required=True)
    p_tr.add_argument("--seed", type=int, default=101)
    p_tr.add_argument("--manifest", default=str(pop.DEFAULT_RUNS_DIR / "exp181_opponent_manifest.json"))
    p_tr.add_argument("--maps-root", default=str(pop.DEFAULT_RUNS_DIR / "maps"))
    p_tr.add_argument("--exclude-live", default=str(pop.MAIN_REPO_ROOT / "runs" / "eval_repro_audit" / "live_season_maps"))
    p_tr.add_argument("--run-dir", required=True)
    p_tr.add_argument("--export-dir", required=True)
    p_tr.add_argument("--init-weights", default=None)
    p_tr.add_argument("--iters", type=int, default=30)
    p_tr.add_argument("--critic-warmup", type=int, default=3)
    p_tr.add_argument("--rollout", type=int, default=64)
    p_tr.add_argument("--waves", type=int, default=2)
    p_tr.add_argument("--matches-per-wave", type=int, default=4)
    p_tr.add_argument("--max-turns", type=int, default=1000)
    p_tr.add_argument("--minibatch", type=int, default=32)
    p_tr.add_argument("--epochs", type=int, default=4)
    p_tr.add_argument("--lr", type=float, default=3e-5)
    p_tr.add_argument("--critic-lr", type=float, default=3e-4)
    p_tr.add_argument("--kl-coef", type=float, default=0.05)
    p_tr.add_argument("--target-kl", type=float, default=0.25)
    p_tr.add_argument("--eps-min", type=float, default=0.15)
    p_tr.add_argument("--tau", type=float, default=0.15)
    p_tr.add_argument("--stay-detour-bias", type=float, default=6.0)
    p_tr.add_argument("--stay-logit-bias", type=float, default=-0.75)
    p_tr.add_argument("--sync-stay-bonus", type=float, default=0.0)
    p_tr.add_argument("--device", default="auto")
    grp_tr_flock = p_tr.add_mutually_exclusive_group()
    grp_tr_flock.add_argument("--flock-gpu", dest="flock_gpu", action="store_true", help="默认开启：获取 shared local_gpu.lock")
    grp_tr_flock.add_argument("--no-flock", dest="flock_gpu", action="store_false", help="在 4090 等隔离环境中跳过 local_gpu.lock")
    p_tr.set_defaults(flock_gpu=True)
    p_tr.add_argument("--smoke", action="store_true")
    p_tr.add_argument("--models-root", default=str(pop.DEFAULT_MODELS_DIR))
    p_tr.add_argument("--registry", default=str(pop.resolve_registry_path()))
    p_tr.set_defaults(func=_cmd_train_psro)

    p_eb = sub.add_parser("eval-blind", help="在严格隔离的盲测对手家族与盲测棋盘上评测候选模型")
    p_eb.add_argument("--candidates", nargs="+", required=True)
    p_eb.add_argument("--manifest", default=str(pop.DEFAULT_RUNS_DIR / "exp181_opponent_manifest.json"))
    p_eb.add_argument("--blind-maps", default=str(pop.DEFAULT_RUNS_DIR / "maps" / "blind"))
    p_eb.add_argument("--out", default=str(pop.DEFAULT_RUNS_DIR / "exp182_blind_eval"))
    p_eb.add_argument("--max-turns", type=int, default=1000)
    p_eb.add_argument("--workers", type=int, default=2)
    p_eb.add_argument("--smoke", action="store_true")
    p_eb.add_argument("--models-root", default=str(pop.DEFAULT_MODELS_DIR))
    p_eb.add_argument("--registry", default=str(pop.resolve_registry_path()))
    p_eb.set_defaults(func=_cmd_eval_blind)

    p_s2 = sub.add_parser("run-stage2", help="执行 EXP-182 三种混合机制 x 三训练种子完整 Stage 2 训练与盲测对照")
    p_s2.add_argument("--regimes", default="fixed_pool,uniform_mixture,psro_adaptive")
    p_s2.add_argument("--seeds", default="101,202,303")
    p_s2.add_argument("--manifest", default=str(pop.DEFAULT_RUNS_DIR / "exp181_opponent_manifest.json"))
    p_s2.add_argument("--maps-root", default=str(pop.DEFAULT_RUNS_DIR / "maps"))
    p_s2.add_argument("--exclude-live", default=str(pop.MAIN_REPO_ROOT / "runs" / "eval_repro_audit" / "live_season_maps"))
    p_s2.add_argument("--runs-root", default=str(pop.DEFAULT_RUNS_DIR))
    p_s2.add_argument("--models-root", default=str(pop.DEFAULT_MODELS_DIR))
    p_s2.add_argument("--anchor", default=str(pop.DEFAULT_MODELS_DIR / "exp100_cal"))
    p_s2.add_argument("--init-weights", default=None)
    p_s2.add_argument("--iters", type=int, default=30)
    p_s2.add_argument("--critic-warmup", type=int, default=3)
    p_s2.add_argument("--rollout", type=int, default=64)
    p_s2.add_argument("--waves", type=int, default=2)
    p_s2.add_argument("--matches-per-wave", type=int, default=4)
    p_s2.add_argument("--max-turns", type=int, default=1000)
    p_s2.add_argument("--minibatch", type=int, default=32)
    p_s2.add_argument("--epochs", type=int, default=4)
    p_s2.add_argument("--eps-min", type=float, default=0.15)
    p_s2.add_argument("--tau", type=float, default=0.15)
    p_s2.add_argument("--sync-stay-bonus", type=float, default=0.0)
    p_s2.add_argument("--workers", type=int, default=2)
    p_s2.add_argument("--device", default="auto")
    grp_s2_flock = p_s2.add_mutually_exclusive_group()
    grp_s2_flock.add_argument("--flock-gpu", dest="flock_gpu", action="store_true", help="默认开启：获取 shared local_gpu.lock")
    grp_s2_flock.add_argument("--no-flock", dest="flock_gpu", action="store_false", help="在 4090 等隔离环境中跳过 local_gpu.lock")
    p_s2.set_defaults(flock_gpu=True)
    p_s2.add_argument("--smoke", action="store_true")
    p_s2.add_argument("--registry", default=str(pop.resolve_registry_path()))
    p_s2.set_defaults(func=_cmd_run_stage2)

    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
