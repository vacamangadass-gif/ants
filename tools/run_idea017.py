# IDEA-017 仲裁感知多智能体强化学习实验入口（支持本地 GPU/CPU 与 4090 远端调度）：
# - exp170: T23 四因子冻结权重执行差距分解 (M72) 与 trigger_exp173 裁决
# - exp171: T24 检查点选优审计 (final / best_train_return / best_val_match, M76)
# - exp172-collect / exp172-train: T25 冲突与交战定向 DAgger 重标注与等步数等棋盘随机对照
# - exp173-train: T26 条件激活 Plackett-Luce Gumbel-Top-K 排序空间仲裁感知 PPO
# - exp174-train: M77 千回合 3 种子缩放训练与验证对局选优
# - eval-blind: 严格隔离盲测集 10,000-Bootstrap 验收与 M78-M81 合规校验

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BASELINES_SRC = _REPO_ROOT / "baselines" / "src"
if str(_BASELINES_SRC) not in sys.path:
    sys.path.insert(0, str(_BASELINES_SRC))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from tb_baselines.idea017_marl import (
    EXPECTED_DIGEST,
    MISSING,
    audit_checkpoint_selection,
    audit_exp101_history,
    build_exp170_factorial_grid,
    collect_exp172_paired_datasets,
    decompose_exp170_m72,
    evaluate_blind_multiseed,
    evaluate_policy_vs_opponent_env,
    export_idea017_model,
    load_board_entries,
    load_wavefront_actor,
    split_heldout_val_and_blind,
    train_exp172_finetune_bc,
    train_idea017_rl,
)
from tb_baselines.train.bc import device as select_device

DEFAULT_MAIN_ROOT = (
    Path(os.environ["ANTS_MAIN_ROOT"]).resolve()
    if os.environ.get("ANTS_MAIN_ROOT")
    else (
        Path("/home/host/project/ants")
        if Path("/home/host/project/ants").exists()
        else _REPO_ROOT
    )
)


def _resolve_asset(rel: str, explicit: Path | None = None) -> Path:
    if explicit is not None:
        return explicit.resolve()
    for base in (_REPO_ROOT, DEFAULT_MAIN_ROOT):
        cand = base / rel
        if cand.exists():
            return cand.resolve()
    raise FileNotFoundError(f"未找到资产路径 '{rel}'（已检查 {_REPO_ROOT} 与 {DEFAULT_MAIN_ROOT}）")


def _resolve_optional_asset(rel: str, explicit: Path | None = None) -> Path | None:
    if explicit is not None:
        return explicit.resolve()
    for base in (_REPO_ROOT, DEFAULT_MAIN_ROOT):
        cand = base / rel
        if cand.exists():
            return cand.resolve()
    return None


def _select_exp170_boards(live_dir: Path, max_2p_maps: int | None = None, ms_per_seat: int = 4) -> list:
    all_boards = load_board_entries(live_dir)
    boards_2p = [b for b in all_boards if b.players == 2]
    if max_2p_maps is not None and len(boards_2p) > max_2p_maps:
        step = len(boards_2p) / float(max_2p_maps)
        boards_2p = [boards_2p[min(len(boards_2p) - 1, int(i * step))] for i in range(max_2p_maps)]
    picked = list(boards_2p)
    for p in (4, 6):
        group = [b for b in all_boards if b.players == p]
        if len(group) <= ms_per_seat:
            picked.extend(group)
        else:
            step = len(group) / float(ms_per_seat)
            picked.extend(group[min(len(group) - 1, int(i * step))] for i in range(ms_per_seat))
    return picked


def cmd_exp170(args: argparse.Namespace) -> dict[str, Any]:
    dev = select_device() if not args.cpu else _cpu_device()
    live_dir = _resolve_asset("runs/eval_repro_audit/live_season_maps", args.live_maps)
    exp100_pt = _resolve_asset("runs/exp100/k4/best.pt", args.exp100_pt)
    exp101_pt = _resolve_asset("runs/exp101/best.pt", args.exp101_pt)

    boards = _select_exp170_boards(live_dir, max_2p_maps=args.max_2p_maps, ms_per_seat=args.ms_per_seat)

    opp_actor, _ = load_wavefront_actor(
        exp100_pt,
        dev,
        stay_logit_bias=-0.75,
        arbitrate_rounds=3,
        stay_detour_bias=6.0,
    )

    grid = build_exp170_factorial_grid({
        "exp100_k4": (exp100_pt, -0.75),
        "exp101": (exp101_pt, -0.60),
    })

    runs_by_key: dict[tuple[str, str, bool, str, int], dict[str, Any]] = {}
    cache_dir = args.out_dir / "exp170_cells"
    cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    for idx, cfg in enumerate(grid, start=1):
        cell_file = cache_dir / f"{cfg.tag}.json"
        if args.resume and cell_file.exists():
            res = json.loads(cell_file.read_text(encoding="utf-8"))
        else:
            actor, _ = load_wavefront_actor(
                cfg.weights_path,
                dev,
                stay_logit_bias=cfg.stay_logit_bias,
                arbitrate_rounds=cfg.arbitrate_rounds,
                stay_detour_bias=cfg.stay_detour_bias,
            )
            res = evaluate_policy_vs_opponent_env(
                actor,
                opp_actor,
                boards,
                dev,
                max_turns=cfg.max_turns,
                seed_base=args.seed,
                sampling=cfg.sampling,
                arbitration=cfg.arbitration,
                arbitrate_rounds=cfg.arbitrate_rounds,
                stay_detour_bias=cfg.stay_detour_bias,
                flips_2p=(0, 1),
                rotations_ms=(0, 1),
            )
            cell_file.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
        runs_by_key[(cfg.checkpoint_name, cfg.sampling, cfg.arbitration, cfg.stay_bias_mode, cfg.max_turns)] = res
        print(
            f"[EXP-170 {idx:2d}/{len(grid)}] {cfg.tag:<44s} "
            f"w_rank={res['weighted_rank_pct']:6.2f}% "
            f"coll={res['overall']['friendly_collision_rate'] * 100:.3f}% "
            f"hold={res['overall']['hold_rate'] * 100:.2f}% "
            f"arb_flip={res['overall']['prop_vs_arb_flip_rate'] * 100:.2f}%",
            flush=True,
        )

    decomp = decompose_exp170_m72(runs_by_key, ["exp100_k4", "exp101"], seed=args.seed)
    report = {
        "experiment": "EXP-170",
        "task": "T23",
        "metric": "M72",
        "engine_digest": EXPECTED_DIGEST,
        "opponent": "exp100_cal (PyTorch eval exact mirror: forward + detour=6.0 + stay_bias=-0.75)",
        "device": dev.type,
        "seed_base": args.seed,
        "boards_evaluated": len(boards),
        "board_counts_by_seat": {
            f"{p}p": sum(1 for b in boards if b.players == p)
            for p in sorted({b.players for b in boards})
        },
        "wall_clock_seconds": round(time.monotonic() - t0, 2),
        **decomp,
    }
    out_file = args.out_dir / "exp170_m72_report.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nEXP-170 裁决: {report['trigger_exp173_verdict']}")
    for line in report["trigger_details"]:
        print(f"  - {line}")
    print(f"已写入报告: {out_file}")
    return report


def _cap_multiseat_boards(boards: list, max_4p: int | None, max_6p: int | None) -> list:
    out = [b for b in boards if b.players == 2]
    for p, cap in ((4, max_4p), (6, max_6p)):
        grp = [b for b in boards if b.players == p]
        if cap is not None and len(grp) > cap:
            step = len(grp) / float(cap)
            grp = [grp[min(len(grp) - 1, int(i * step))] for i in range(cap)]
        out.extend(grp)
    return out


def cmd_exp171(args: argparse.Namespace) -> dict[str, Any]:
    dev = select_device() if not args.cpu else _cpu_device()
    live_dir = _resolve_asset("runs/eval_repro_audit/live_season_maps", args.live_maps)
    proc_dir = _resolve_asset("data/proc_maps_60", args.proc_maps)
    ood_dir = _resolve_optional_asset("runs/eval_repro_audit/ood_maps", args.ood_maps)
    exp100_pt = _resolve_asset("runs/exp100/k4/best.pt", args.exp100_pt)
    exp101_best = _resolve_asset("runs/exp101/best.pt", args.exp101_best)
    exp101_latest = _resolve_asset("runs/exp101/latest.pt", args.exp101_latest)
    exp101_hist = _resolve_asset("runs/exp101/history.json", args.exp101_history)

    splits = split_heldout_val_and_blind(live_dir, proc_dir=proc_dir, ood_dir=ood_dir)
    val_boards = _cap_multiseat_boards(splits["val"], args.max_4p_per_split, args.max_6p_per_split)
    blind_boards = _cap_multiseat_boards(splits["blind"], args.max_4p_per_split, args.max_6p_per_split)
    if args.max_boards_per_split is not None:
        val_boards = val_boards[: args.max_boards_per_split]
        blind_boards = blind_boards[: args.max_boards_per_split]

    hist_audit = audit_exp101_history(exp101_hist)
    hist_list = json.loads(exp101_hist.read_text(encoding="utf-8"))
    by_iter = {int(h["iter"]): h for h in hist_list}

    ckpt_specs: list[dict[str, Any]] = [
        {
            "label": "exp100_k4_iter0_cal075",
            "iter": 0,
            "weights_path": str(exp100_pt),
            "stay_logit_bias": -0.75,
            "train_episodes": MISSING,
            "train_mean_return": MISSING,
            "is_final": False,
            "is_best_train_return": False,
        },
        {
            "label": "exp100_k4_iter0_cal060",
            "iter": 0,
            "weights_path": str(exp100_pt),
            "stay_logit_bias": -0.60,
            "train_episodes": MISSING,
            "train_mean_return": MISSING,
            "is_final": False,
            "is_best_train_return": False,
        },
        {
            "label": "exp101_best_train_return_iter13",
            "iter": hist_audit["best_train_return_iter"],
            "weights_path": str(exp101_best),
            "stay_logit_bias": -0.60,
            "train_episodes": hist_audit["best_train_return_episodes"],
            "train_mean_return": hist_audit["best_train_return_value"],
            "is_final": False,
            "is_best_train_return": True,
        },
        {
            "label": "exp101_final_iter33",
            "iter": hist_audit["final_iter"],
            "weights_path": str(exp101_latest),
            "stay_logit_bias": -0.60,
            "train_episodes": hist_audit["final_train_return_episodes"],
            "train_mean_return": hist_audit["final_train_return_value"],
            "is_final": True,
            "is_best_train_return": False,
        },
    ]

    if args.extra_checkpoints_dir is not None and args.extra_checkpoints_dir.exists():
        for pt in sorted(args.extra_checkpoints_dir.glob("iter_*.pt")):
            it_num = int(pt.stem.split("_")[1])
            h_rec = by_iter.get(it_num, {})
            ckpt_specs.append({
                "label": pt.stem,
                "iter": it_num,
                "weights_path": str(pt),
                "stay_logit_bias": float(args.extra_stay_logit_bias),
                "train_episodes": h_rec.get("episodes", MISSING),
                "train_mean_return": h_rec.get("mean_return", MISSING),
                "is_final": False,
                "is_best_train_return": False,
            })

    opp_dirs = [_resolve_asset(f"models/{nm.strip()}") for nm in args.exp171_opponents.split(",") if nm.strip()]
    t0 = time.monotonic()
    audit = audit_checkpoint_selection(
        ckpt_specs,
        val_boards,
        blind_boards,
        opponent_weights_path=exp100_pt,
        dev=dev,
        opponent_stay_logit_bias=-0.75,
        max_turns=args.max_turns,
        seed_val=args.seed,
        seed_blind=args.seed + 1000,
        history_audit=hist_audit,
        backend=args.backend,
        onnx_work_dir=args.out_dir / "tmp" / "exp171_onnx",
        opponent_model_dirs=opp_dirs,
    )
    audit["experiment"] = "EXP-171"
    audit["task"] = "T24"
    audit["metric"] = "M76"
    audit["engine_digest"] = EXPECTED_DIGEST
    audit["wall_clock_seconds"] = round(time.monotonic() - t0, 2)
    audit["split_manifest"] = {
        "val_maps": [b.map_id for b in val_boards],
        "blind_maps": [b.map_id for b in blind_boards],
    }

    out_file = args.out_dir / "exp171_m76_audit.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"EXP-171 选优审计完成 -> {out_file}")
    print(json.dumps({"selections": audit["selections"], "m76": audit["m76"]}, indent=2, ensure_ascii=False))
    return audit


def cmd_exp172_collect(args: argparse.Namespace) -> dict[str, Any]:
    dev = select_device() if not args.cpu else _cpu_device()
    proc_dir = _resolve_asset("data/proc_maps_60", args.proc_maps)
    exp100_pt = _resolve_asset("runs/exp100/k4/best.pt", args.student_pt)
    maps = [str(b.path) for b in load_board_entries(proc_dir)]
    out_dir = args.out_dir / "exp172_data"
    summary = collect_exp172_paired_datasets(
        exp100_pt,
        maps=maps,
        out_dir=out_dir,
        dev=dev,
        stay_logit_bias=args.stay_logit_bias,
        max_turns=args.max_turns,
        target_rows=args.target_rows,
        waves=args.waves,
        matches_per_wave=args.matches_per_wave,
        seed=args.seed,
        hill_lead=args.hill_lead,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def cmd_exp172_train(args: argparse.Namespace) -> dict[str, Any]:
    dev = select_device() if not args.cpu else _cpu_device()
    exp100_pt = _resolve_asset("runs/exp100/k4/best.pt", args.init_pt)
    live_dir = _resolve_asset("runs/eval_repro_audit/live_season_maps", args.live_maps)
    proc_dir = _resolve_asset("data/proc_maps_60", args.proc_maps)
    ood_dir = _resolve_optional_asset("runs/eval_repro_audit/ood_maps", args.ood_maps)
    blind_boards = split_heldout_val_and_blind(live_dir, proc_dir=proc_dir, ood_dir=ood_dir)["blind"]

    data_dir = args.out_dir / "exp172_data"
    tgt_data = Path(args.targeted_data or (data_dir / "exp172_targeted.jsonl.gz"))
    rnd_data = Path(args.random_data or (data_dir / "exp172_random.jsonl.gz"))
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    arm_runs: dict[str, list[tuple[int, Path]]] = {"targeted": [], "random": []}
    exported_models: dict[str, list[dict[str, Any]]] = {"targeted": [], "random": []}

    for arm, data_path in (("targeted", tgt_data), ("random", rnd_data)):
        for s in seeds:
            run_dir = args.out_dir / f"exp172_{arm}_s{s}"
            res = train_exp172_finetune_bc(
                data_path=data_path,
                init_weights_path=exp100_pt,
                out_dir=run_dir,
                dev=dev,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                seed=s,
                stay_logit_bias=0.0,
            )
            best_pt = Path(res["best_pt"])
            arm_runs[arm].append((s, best_pt))
            if args.export_models:
                m_dir = args.models_root / f"idea017_exp172_{arm}_s{s}"
                m_metrics = export_idea017_model(
                    best_pt,
                    m_dir,
                    stay_logit_bias=args.stay_logit_bias,
                    method=f"idea017_exp172_{arm} seed={s}",
                )
                exported_models[arm].append({"seed": s, "model_dir": str(m_dir), "metrics": m_metrics})

    eval_out: dict[str, Any] = {}
    for arm in ("targeted", "random"):
        eval_out[arm] = evaluate_blind_multiseed(
            arm_runs[arm],
            baseline_weights_path=exp100_pt,
            blind_boards=blind_boards,
            dev=dev,
            cand_stay_logit_bias=args.stay_logit_bias,
            base_stay_logit_bias=-0.75,
            max_turns=args.eval_max_turns,
            seed_base=args.seed + 7000,
        )

    out_report = {
        "experiment": "EXP-172",
        "task": "T25",
        "seeds": seeds,
        "arms": eval_out,
        "exported_models": exported_models,
    }
    out_file = args.out_dir / "exp172_report.json"
    out_file.write_text(json.dumps(out_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"EXP-172 完成 -> {out_file}")
    return out_report


def _check_exp173_gate(exp170_report_path: Path, override_gate: bool) -> dict[str, Any]:
    if override_gate:
        return {"triggered": True, "source": "explicit_override"}
    if not exp170_report_path.exists():
        raise FileNotFoundError(f"运行 EXP-173 前必须先完成 EXP-170 报告: {exp170_report_path}")
    rep = json.loads(exp170_report_path.read_text(encoding="utf-8"))
    if not rep.get("trigger_exp173", False):
        raise SystemExit(
            f"EXP-170 裁决 trigger_exp173=False ({rep.get('trigger_exp173_verdict')})，"
            "按提案规约不触发 EXP-173；若需对照消融请显式传入 --override-gate。"
        )
    return {"triggered": True, "source": str(exp170_report_path)}


def _run_rl_multiseed(args: argparse.Namespace, policy_space: str, exp_tag: str) -> dict[str, Any]:
    dev = select_device() if not args.cpu else _cpu_device()
    exp100_pt = _resolve_asset("runs/exp100/k4/best.pt", args.init_pt)
    proc_dir = _resolve_asset("data/proc_maps_60", args.proc_maps)
    live_dir = _resolve_asset("runs/eval_repro_audit/live_season_maps", args.live_maps)
    ood_dir = _resolve_optional_asset("runs/eval_repro_audit/ood_maps", args.ood_maps)
    models_root = _resolve_asset("models", args.models_root)

    splits = split_heldout_val_and_blind(live_dir, proc_dir=proc_dir, ood_dir=ood_dir)
    val_boards = splits["val"]
    blind_boards = splits["blind"]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    opp_specs = [s.strip() for s in args.opponents.split(",") if s.strip()]

    seed_runs: list[tuple[int, Path]] = []
    exported: list[dict[str, Any]] = []
    for s in seeds:
        run_dir = args.out_dir / f"{exp_tag}_s{s}"
        res = train_idea017_rl(
            init_weights=exp100_pt,
            maps_spec=str(proc_dir),
            val_boards=val_boards,
            out_dir=run_dir,
            dev=dev,
            policy_space=policy_space,
            anchor_weights=exp100_pt,
            opponent_specs=opp_specs,
            models_dir=models_root,
            val_opponent_weights=exp100_pt,
            train_stay_logit_bias=args.train_stay_logit_bias,
            eval_stay_logit_bias=args.eval_stay_logit_bias,
            critic_warmup_iters=args.critic_warmup_iters,
            iters=args.iters,
            rollout=args.rollout,
            waves=args.waves,
            matches_per_wave=args.matches_per_wave,
            max_turns=args.max_turns,
            epochs=args.epochs,
            minibatch=args.minibatch,
            lr=args.lr,
            critic_lr=args.critic_lr,
            kl_coef=args.kl_coef,
            target_kl=args.target_kl,
            val_interval=args.val_interval,
            seed=s,
        )
        best_pt = Path(res["best_val_match_pt"])
        seed_runs.append((s, best_pt))
        if args.export_models:
            m_dir = args.models_out_root / f"idea017_{exp_tag}_s{s}"
            m_metrics = export_idea017_model(
                best_pt,
                m_dir,
                stay_logit_bias=args.eval_stay_logit_bias,
                train_stay_logit_bias=args.train_stay_logit_bias,
                method=f"idea017_{exp_tag} ({policy_space}) seed={s}",
            )
            exported.append({"seed": s, "model_dir": str(m_dir), "metrics": m_metrics})

    rel_eval_bias = float(args.eval_stay_logit_bias) - float(args.train_stay_logit_bias)
    blind_eval = evaluate_blind_multiseed(
        seed_runs,
        baseline_weights_path=exp100_pt,
        blind_boards=blind_boards,
        dev=dev,
        cand_stay_logit_bias=rel_eval_bias,
        base_stay_logit_bias=-0.75,
        max_turns=args.max_turns,
        seed_base=args.seed + 9000,
    )
    report = {
        "experiment": exp_tag.upper(),
        "policy_space": policy_space,
        "max_turns": args.max_turns,
        "seeds": seeds,
        "exported_models": exported,
        "blind_eval": blind_eval,
    }
    out_file = args.out_dir / f"{exp_tag}_report.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{exp_tag.upper()} 完成 -> {out_file}")
    return report


def cmd_exp173_train(args: argparse.Namespace) -> dict[str, Any]:
    rep_local = args.out_dir / "exp170_m72_report.json"
    rep_main = DEFAULT_MAIN_ROOT / "runs" / "idea017" / "exp170_m72_report.json"
    gate_path = rep_local if rep_local.exists() else rep_main
    gate_info = _check_exp173_gate(gate_path, args.override_gate)
    res = _run_rl_multiseed(args, policy_space="plackett_luce_arbitrated", exp_tag="exp173")
    res["gate_info"] = gate_info
    return res


def cmd_exp174_train(args: argparse.Namespace) -> dict[str, Any]:
    return _run_rl_multiseed(args, policy_space=args.policy_space, exp_tag="exp174")


def cmd_eval_blind(args: argparse.Namespace) -> dict[str, Any]:
    dev = select_device() if not args.cpu else _cpu_device()
    exp100_pt = _resolve_asset("runs/exp100/k4/best.pt", args.baseline_pt)
    proc_dir = _resolve_asset("data/proc_maps_60", args.proc_maps)
    live_dir = _resolve_asset("runs/eval_repro_audit/live_season_maps", args.live_maps)
    ood_dir = _resolve_optional_asset("runs/eval_repro_audit/ood_maps", args.ood_maps)
    blind_boards = split_heldout_val_and_blind(live_dir, proc_dir=proc_dir, ood_dir=ood_dir)["blind"]

    cand_runs = []
    for idx, p in enumerate(args.checkpoints):
        cand_runs.append((idx + 1, Path(p).resolve()))
    report = evaluate_blind_multiseed(
        cand_runs,
        baseline_weights_path=exp100_pt,
        blind_boards=blind_boards,
        dev=dev,
        cand_stay_logit_bias=args.cand_stay_logit_bias,
        base_stay_logit_bias=-0.75,
        max_turns=args.max_turns,
        seed_base=args.seed,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"盲测报告已写入: {args.out}")
    return report


def cmd_stage1(args: argparse.Namespace) -> dict[str, Any]:
    r170 = cmd_exp170(args)
    r171 = cmd_exp171(args)
    return {"exp170": r170, "exp171": r171}


def _cpu_device():
    import torch
    return torch.device("cpu")


def _add_common_paths(p: argparse.ArgumentParser) -> None:
    p.add_argument("--out-dir", type=Path, default=DEFAULT_MAIN_ROOT / "runs" / "idea017")
    p.add_argument("--live-maps", type=Path, default=None)
    p.add_argument("--proc-maps", type=Path, default=None)
    p.add_argument("--ood-maps", type=Path, default=None)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--seed", type=int, default=20261227)


def _add_rl_args(p: argparse.ArgumentParser) -> None:
    _add_common_paths(p)
    p.add_argument("--init-pt", type=Path, default=None)
    p.add_argument("--models-root", type=Path, default=None)
    p.add_argument("--models-out-root", type=Path, default=DEFAULT_MAIN_ROOT / "models")
    p.add_argument("--opponents", default="anchor,exp100_arb,exp085_fix,tactical_v2")
    p.add_argument("--seeds", default="20261224,20261225,20261226")
    p.add_argument("--train-stay-logit-bias", type=float, default=-0.75)
    p.add_argument("--eval-stay-logit-bias", type=float, default=-0.75)
    p.add_argument("--critic-warmup-iters", type=int, default=3)
    p.add_argument("--iters", type=int, default=40)
    p.add_argument("--rollout", type=int, default=64)
    p.add_argument("--waves", type=int, default=4)
    p.add_argument("--matches-per-wave", type=int, default=4)
    p.add_argument("--max-turns", type=int, default=1000)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--critic-lr", type=float, default=3e-4)
    p.add_argument("--kl-coef", type=float, default=0.05)
    p.add_argument("--target-kl", type=float, default=0.25)
    p.add_argument("--val-interval", type=int, default=5)
    p.add_argument("--export-models", action=argparse.BooleanOptionalAction, default=True)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="IDEA-017 仲裁感知多智能体强化学习实验工具")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p170 = sub.add_parser("exp170", help="运行 EXP-170 (T23) 四因子冻结权重分解")
    _add_common_paths(p170)
    p170.add_argument("--exp100-pt", type=Path, default=None)
    p170.add_argument("--exp101-pt", type=Path, default=None)
    p170.add_argument("--ms-per-seat", type=int, default=4)
    p170.add_argument("--max-2p-maps", type=int, default=None)
    p170.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p170.set_defaults(func=cmd_exp170)

    p171 = sub.add_parser("exp171", help="运行 EXP-171 (T24) 检查点选优审计")
    _add_common_paths(p171)
    p171.add_argument("--exp100-pt", type=Path, default=None)
    p171.add_argument("--exp101-best", type=Path, default=None)
    p171.add_argument("--exp101-latest", type=Path, default=None)
    p171.add_argument("--exp101-history", type=Path, default=None)
    p171.add_argument("--extra-checkpoints-dir", type=Path, default=None)
    p171.add_argument("--extra-stay-logit-bias", type=float, default=-0.60)
    p171.add_argument("--backend", choices=["onnx", "env"], default="onnx")
    p171.add_argument("--exp171-opponents", default="exp100_arb")
    p171.add_argument("--max-turns", type=int, default=1000)
    p171.add_argument("--max-4p-per-split", type=int, default=4)
    p171.add_argument("--max-6p-per-split", type=int, default=2)
    p171.add_argument("--max-boards-per-split", type=int, default=None)
    p171.set_defaults(func=cmd_exp171)

    p172c = sub.add_parser("exp172-collect", help="采集 EXP-172 冲突与交战定向 vs 随机对照数据集")
    _add_common_paths(p172c)
    p172c.add_argument("--student-pt", type=Path, default=None)
    p172c.add_argument("--stay-logit-bias", type=float, default=-0.75)
    p172c.add_argument("--max-turns", type=int, default=500)
    p172c.add_argument("--target-rows", type=int, default=20000)
    p172c.add_argument("--waves", type=int, default=4)
    p172c.add_argument("--matches-per-wave", type=int, default=4)
    p172c.add_argument("--hill-lead", type=int, default=8)
    p172c.set_defaults(func=cmd_exp172_collect)

    p172t = sub.add_parser("exp172-train", help="执行 EXP-172 3 种子定向 vs 随机微调及盲测")
    _add_common_paths(p172t)
    p172t.add_argument("--init-pt", type=Path, default=None)
    p172t.add_argument("--targeted-data", type=Path, default=None)
    p172t.add_argument("--random-data", type=Path, default=None)
    p172t.add_argument("--models-root", type=Path, default=DEFAULT_MAIN_ROOT / "models")
    p172t.add_argument("--seeds", default="20261224,20261225,20261226")
    p172t.add_argument("--epochs", type=int, default=4)
    p172t.add_argument("--batch-size", type=int, default=64)
    p172t.add_argument("--lr", type=float, default=4e-4)
    p172t.add_argument("--stay-logit-bias", type=float, default=-0.75)
    p172t.add_argument("--eval-max-turns", type=int, default=1000)
    p172t.add_argument("--export-models", action=argparse.BooleanOptionalAction, default=True)
    p172t.set_defaults(func=cmd_exp172_train)

    p173 = sub.add_parser("exp173-train", help="条件激活 EXP-173 Plackett-Luce 排序空间仲裁感知 PPO")
    _add_rl_args(p173)
    p173.add_argument("--override-gate", action="store_true")
    p173.set_defaults(func=cmd_exp173_train)

    p174 = sub.add_parser("exp174-train", help="运行 EXP-174 (M77) 千回合 3 种子 RL 缩放与验证选优")
    _add_rl_args(p174)
    p174.add_argument(
        "--policy-space",
        choices=["plackett_luce_arbitrated", "categorical_raw"],
        default="plackett_luce_arbitrated",
    )
    p174.set_defaults(func=cmd_exp174_train)

    peval = sub.add_parser("eval-blind", help="对多粒种子检查点在严格隔离盲测集执行 10,000-Bootstrap 对比 exp100_cal")
    _add_common_paths(peval)
    peval.add_argument("--baseline-pt", type=Path, default=None)
    peval.add_argument("--checkpoints", nargs="+", required=True)
    peval.add_argument("--cand-stay-logit-bias", type=float, default=-0.75)
    peval.add_argument("--max-turns", type=int, default=1000)
    peval.add_argument("--out", type=Path, default=DEFAULT_MAIN_ROOT / "runs" / "idea017" / "blind_eval_report.json")
    peval.set_defaults(func=cmd_eval_blind)

    ps1 = sub.add_parser("stage1", help="顺序运行 Stage 1 零重训诊断 (EXP-170 + EXP-171)")
    _add_common_paths(ps1)
    ps1.add_argument("--exp100-pt", type=Path, default=None)
    ps1.add_argument("--exp101-pt", type=Path, default=None)
    ps1.add_argument("--exp101-best", type=Path, default=None)
    ps1.add_argument("--exp101-latest", type=Path, default=None)
    ps1.add_argument("--exp101-history", type=Path, default=None)
    ps1.add_argument("--extra-checkpoints-dir", type=Path, default=None)
    ps1.add_argument("--extra-stay-logit-bias", type=float, default=-0.60)
    ps1.add_argument("--backend", choices=["onnx", "env"], default="onnx")
    ps1.add_argument("--exp171-opponents", default="exp100_arb")
    ps1.add_argument("--ms-per-seat", type=int, default=4)
    ps1.add_argument("--max-2p-maps", type=int, default=None)
    ps1.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    ps1.add_argument("--max-turns", type=int, default=1000)
    ps1.add_argument("--max-4p-per-split", type=int, default=4)
    ps1.add_argument("--max-6p-per-split", type=int, default=2)
    ps1.add_argument("--max-boards-per-split", type=int, default=None)
    ps1.set_defaults(func=cmd_stage1)

    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
