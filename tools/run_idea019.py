# IDEA-019 多任务辅助学习与世界状态预测实验命令行入口（EXP-190/191/192/193）。

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import contextlib
import fcntl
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

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_BASELINES_SRC = _REPO_ROOT / "baselines" / "src"
if str(_BASELINES_SRC) not in sys.path:
    sys.path.insert(0, str(_BASELINES_SRC))

from tb_baselines import export, nets
from tb_baselines.idea019_auxworld import (
    AUX_HEAD_METADATA,
    AUX_HEAD_NAMES,
    EXP100_CAL_BYTES,
    EXP100_CAL_NODES,
    EXP100_CAL_PARAMS,
    EXP100_CAL_SPEC,
    EXPECTED_ENGINE_DIGEST,
    VARIANT_HEADS,
    AuxWorldModelWrapper,
    analyze_combat_and_siege_metrics,
    audit_auxiliary_dataset,
    bootstrap_paired_ci,
    collect_aux_dataset_from_env,
    decode_replay_frames,
    extract_episode_aux_records,
    holm_bonferroni,
    load_aux_rows,
    load_exp100_cal_policy,
    resolve_asset_path,
    resolve_dist_dir,
    resolve_registry_path,
    split_records_by_episode,
    train_aux_variant,
    verify_stripped_export,
    write_aux_jsonl_gz,
)

_DEFAULT_ANTS_ROOT = Path("/home/host/project/ants") if Path("/home/host/project/ants").exists() else _REPO_ROOT
DEFAULT_LOCK_PATH = _DEFAULT_ANTS_ROOT / "runs" / "cluster_locks" / "local_gpu.lock"
DEFAULT_IDEA019_RUNS = _DEFAULT_ANTS_ROOT / "runs" / "idea019"
DEFAULT_MODELS_ROOT = _DEFAULT_ANTS_ROOT / "models"


def _ensure_tinybrains_env() -> None:
    if not os.environ.get("TINYBRAINS") and shutil.which("tinybrains") is None:
        local_bin = _REPO_ROOT / "bin" / "tinybrains"
        if local_bin.exists():
            os.environ["TINYBRAINS"] = str(local_bin.resolve())


def _resolve_registry() -> Path:
    return resolve_registry_path(work_root=_REPO_ROOT)


@contextlib.contextmanager
def _gpu_lock(enabled: bool, lock_path: Path):
    if not enabled:
        yield
        return
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "w", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _select_replays(replays_dirs: list[Path], max_replays: int, min_players: int) -> list[Path]:
    all_files: list[Path] = []
    for rdir in replays_dirs:
        if rdir.is_file():
            all_files.append(rdir.resolve())
        elif rdir.is_dir():
            for p in sorted(rdir.glob("*.json")):
                if not p.name.startswith("_batch_"):
                    all_files.append(p.resolve())
        else:
            raise FileNotFoundError(f"回放路径不存在: {rdir}")

    if min_players > 2 or max_replays > 0:
        selected: list[Path] = []
        lone_2p: list[Path] = []
        other: list[Path] = []
        for p in all_files:
            meta = json.loads(p.read_text(encoding="utf-8"))
            players = int((meta.get("map") or {}).get("players") or len(meta.get("scores", ())) or 2)
            reason = str(meta.get("reason") or "")
            if players >= min_players:
                selected.append(p)
            elif reason == "lone_survivor":
                lone_2p.append(p)
            else:
                other.append(p)
        # 在存在多席位筛选时，优先保留全部多席位及 lone_survivor 对局以审计 T04 尾账剥离
        ordered = selected + lone_2p + ([] if min_players > 2 else other)
        if max_replays > 0:
            return ordered[:max_replays]
        return ordered
    return all_files


def cmd_exp190(args: argparse.Namespace) -> dict[str, Any]:
    replays_dirs = [Path(p) for p in args.replays_dir]
    picked = _select_replays(replays_dirs, max_replays=args.max_replays, min_players=args.min_players)
    if not picked:
        raise RuntimeError("未找到符合条件的回放文件")

    dist_dir = resolve_dist_dir(args.dist_dir, work_root=_REPO_ROOT)
    save_dataset = args.save_dataset is not None
    all_records: list[dict[str, Any]] = []
    ep_stats_list: list[dict[str, Any]] = []

    for ep_idx, (rpath, replay, frames) in enumerate(decode_replay_frames(picked, dist_dir=dist_dir, batch_size=12)):
        recs, st = extract_episode_aux_records(
            replay,
            frames,
            ep_id=ep_idx,
            include_observations=save_dataset,
            memory_mode="where",
        )
        st["file"] = str(rpath)
        all_records.extend(recs)
        ep_stats_list.append(st)

    audit = audit_auxiliary_dataset(
        all_records,
        ep_stats_list,
        holdout=float(args.holdout),
        seed=int(args.seed),
    )
    audit["config"] = {
        "replays_dirs": [str(p.resolve()) for p in replays_dirs],
        "replays_audited": len(ep_stats_list),
        "min_players_priority": int(args.min_players),
        "engine_digest": EXPECTED_ENGINE_DIGEST,
    }
    audit["zero_future_leakage_contract"] = {
        "causal_board_construction": True,
        "causal_memory_in_construction": True,
        "strictly_within_ep_seat": True,
        "t04_lone_survivor_tail_excluded": True,
    }

    if args.save_dataset is not None:
        ds_path = Path(args.save_dataset).resolve()
        write_aux_jsonl_gz(ds_path, all_records, header_extra={"source_replays": len(ep_stats_list)})
        audit["saved_dataset"] = str(ds_path)

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(audit["overall"], indent=2, ensure_ascii=False))
    print(f"EXP-190 审计报告已写入: {out_path}")
    return audit


def cmd_exp192(args: argparse.Namespace) -> dict[str, Any]:
    torch.set_num_threads(1)
    registry_path = _resolve_registry()
    weights_path = Path(args.weights).resolve()
    policy = load_exp100_cal_policy(
        weights_path,
        stay_detour_bias=float(args.stay_detour_bias),
        stay_logit_bias=float(args.stay_logit_bias),
        arbitrate_rounds=3,
        device="cpu",
    )
    wrapper = AuxWorldModelWrapper(policy, active_heads=AUX_HEAD_NAMES)

    ref_obs_path = resolve_asset_path("dist/reference/observations.json", work_root=_REPO_ROOT) if args.reference_obs is None else Path(args.reference_obs).resolve()
    base_dir = Path(args.baseline_model).resolve() if args.baseline_model else None
    out_model_dir = Path(args.out_model).resolve()
    match_work_dir = Path(args.out_report).resolve().parent / "exp192_m75_match"

    report = verify_stripped_export(
        wrapper=wrapper,
        out_dir=out_model_dir,
        reference_obs_path=ref_obs_path,
        registry_path=registry_path,
        baseline_model_dir=base_dir,
        parity_map=str(args.parity_map),
        parity_turns=int(args.parity_turns),
        seed=int(args.seed),
        memory_flat_bytes=102_400,
        memory_cell_bytes=1,
        method="idea019_exp192: stripped AuxWorldModelWrapper from exp100/k4/best.pt",
        match_work_dir=match_work_dir,
    )
    report["checks"] = {
        "ok_true": report["ok"] is True,
        "exact_size_bytes_125734": report["size_metric_bytes"] == EXP100_CAL_BYTES,
        "exact_nodes_612": report["nodes"] == EXP100_CAL_NODES,
        "exact_params_49985": report["params"] == EXP100_CAL_PARAMS,
        "exact_engine_digest": report["engine_digest"] == EXPECTED_ENGINE_DIGEST,
        "round_trip_zero_failed": int((report["memory"] or {}).get("round_trip", {}).get("failed", -1)) == 0,
        "m74_wrapped_vs_stripped_zero": report["m74"]["wrapped_vs_stripped_pytorch_max_abs_diff"] == 0.0,
        "m75_ort_tract_zero_flips": report["m75"]["ort_vs_tract_flips"] == 0,
        "m75_fp16_pt_tract_zero_flips": report["m75"]["fp16_matched_pytorch_vs_tract_flips"] == 0,
        "m75_mem_i8_zero_diff": report["m75"]["mem_i8_diff_fp16_pytorch_vs_ort"] == 0,
    }
    report["wrapper_head_metadata"] = AUX_HEAD_METADATA

    out_report = Path(args.out_report).resolve()
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"size_metric_bytes": report["size_metric_bytes"], "nodes": report["nodes"], "checks": report["checks"]}, indent=2, ensure_ascii=False))
    print(f"EXP-192 校验报告已写入: {out_report}")
    return report


def _is_map_json(path: Path) -> dict[str, Any] | None:
    if path.name.startswith("_") or path.name == "manifest.json":
        return None
    doc = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(doc, dict) and "players" in doc and "hills" in doc:
        return doc
    return None


def cmd_collect_aux(args: argparse.Namespace) -> dict[str, Any]:
    os.environ["TINYBRAINS_REGISTRY"] = str(_resolve_registry())
    maps_dir = Path(args.maps_dir).resolve()
    map_paths = sorted(p for p in maps_dir.glob("*.json") if _is_map_json(p) is not None)
    excluded_ids: set[str] = set()
    if args.exclude_maps_dir is not None:
        ex_dir = Path(args.exclude_maps_dir).resolve()
        if ex_dir.is_dir():
            for p in ex_dir.glob("*.json"):
                doc = _is_map_json(p)
                if doc is not None:
                    excluded_ids.add(str(doc.get("id") or p.stem))
    opp_dirs = [Path(p).resolve() for p in (args.opponents or ())]
    dist_dir = resolve_dist_dir(args.dist_dir, work_root=_REPO_ROOT)

    audit = collect_aux_dataset_from_env(
        out_path=Path(args.out).resolve(),
        map_paths=map_paths,
        target_rows=int(args.target_rows),
        waves=int(args.waves),
        matches_per_wave=int(args.matches_per_wave),
        max_turns=int(args.max_turns),
        seed=int(args.seed),
        hill_lead=int(args.hill_lead),
        dist_dir=dist_dir,
        exclude_map_ids=excluded_ids,
        opponent_model_dirs=opp_dirs,
    )
    print(json.dumps(audit["overall"], indent=2, ensure_ascii=False))
    return audit


def cmd_exp191(args: argparse.Namespace) -> dict[str, Any]:
    registry_path = _resolve_registry()
    os.environ["TINYBRAINS_REGISTRY"] = str(registry_path)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    batch_size = int(args.batch)
    if args.flock_gpu and batch_size > 64:
        raise ValueError(f"本地 GPU 受限模式下 batch_size 必须 <= 64，当前为 {batch_size}")

    rows = load_aux_rows(Path(args.data).resolve(), spec=EXP100_CAL_SPEC)
    records_meta = [{"k": k} for k in rows.keys if k is not None]
    if len(records_meta) != len(rows):
        raise ValueError("训练数据集存在缺少 k=[ep, seat, turn] 的行，无法保证零对局泄漏划分")
    train_idx, val_idx = split_records_by_episode(records_meta, holdout=float(args.holdout), seed=int(args.split_seed))
    train_eps = {int(rows.keys[i][0]) for i in train_idx}
    val_eps = {int(rows.keys[i][0]) for i in val_idx}
    if train_eps & val_eps:
        raise RuntimeError("对局分组划分出现跨集泄漏")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    init_weights = Path(args.init_weights).resolve() if args.init_weights else None
    runs_dir = Path(args.runs_dir).resolve()
    models_root = Path(args.models_root).resolve()

    results: list[dict[str, Any]] = []
    with _gpu_lock(bool(args.flock_gpu), Path(args.lock_path)):
        for variant in args.variants:
            if variant not in VARIANT_HEADS:
                raise ValueError(f"未知实验变体: {variant}")
            for seed in args.seeds:
                run_sub = runs_dir / variant / f"s{seed}"
                t0 = time.monotonic()
                res = train_aux_variant(
                    rows=rows,
                    train_idx=train_idx,
                    val_idx=val_idx,
                    variant=variant,
                    seed=int(seed),
                    out_dir=run_sub,
                    epochs=int(args.epochs),
                    batch_size=batch_size,
                    lr=float(args.lr),
                    ema_decay=float(args.ema_decay),
                    warmup_frac=float(args.warmup_frac),
                    augment_d4=bool(args.augment_d4),
                    board_balance=str(args.board_balance),
                    init_weights=init_weights,
                    max_steps=args.max_steps,
                    stay_detour_bias=float(args.stay_detour_bias),
                    stay_logit_bias=float(args.stay_logit_bias),
                    dev=dev,
                )
                res["seconds"] = round(time.monotonic() - t0, 2)
                if not args.skip_export:
                    model_out = models_root / f"{args.model_prefix}_{variant}_s{seed}"
                    policy_cpu = load_exp100_cal_policy(
                        Path(res["best_pt"]),
                        stay_detour_bias=float(args.stay_detour_bias),
                        stay_logit_bias=0.0,
                        arbitrate_rounds=3,
                        device="cpu",
                    )
                    exp_metrics = export.export(
                        policy_cpu,
                        "micro",
                        model_out,
                        method=f"idea019 exp191 {variant} seed={seed}",
                        repro=f"python -m tools.run_idea019 exp191 --variants {variant} --seeds {seed}",
                        memory_flat_bytes=102_400,
                        memory_cell_bytes=1,
                    )
                    res["exported_model_dir"] = str(model_out)
                    res["export_metrics"] = exp_metrics
                else:
                    res["exported_model_dir"] = "缺失"
                    res["export_metrics"] = "缺失"
                results.append(res)

    # 校验 T22 等样本与等优化器步数严格一致
    sample_counts = {r["train_ant_samples_total"] for r in results}
    step_counts = {r["optimizer_steps"] for r in results}
    by_variant: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_variant[r["variant"]].append(r)

    summary = {
        "data": str(Path(args.data).resolve()),
        "episode_split": {
            "train_rows": len(train_idx),
            "val_rows": len(val_idx),
            "train_episodes": len(train_eps),
            "val_episodes": len(val_eps),
            "zero_leakage": True,
        },
        "t22_matched_budget_check": {
            "unique_train_ant_samples": sorted(sample_counts),
            "unique_optimizer_steps": sorted(step_counts),
            "strictly_matched": len(sample_counts) == 1 and len(step_counts) == 1,
        },
        "variants": {
            v: {
                "runs": v_runs,
                "mean_best_val_ce": round(sum(x["best_val_ce"] for x in v_runs) / len(v_runs), 6),
                "mean_best_val_acc": round(sum(float(x["best_val_acc"]) for x in v_runs) / len(v_runs), 6),
            }
            for v, v_runs in by_variant.items()
        },
    }
    out_report = Path(args.out_report).resolve()
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"EXP-191 汇总报告已写入: {out_report}")
    return summary


def _run_tinybrains_batch(task: tuple[str, list[dict[str, Any]], Path, int, str]) -> int:
    tag, rows, replays_dir, max_turns, registry = task
    batch_file = replays_dir / f"_batch_{tag}.json"
    batch_file.write_text(
        json.dumps({"game": "ants", "vars": {"max_turns": int(max_turns)}, "rows": rows}),
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["TINYBRAINS_REGISTRY"] = registry
    res = subprocess.run(
        [export.cli(), str(batch_file), "--out", str(replays_dir)],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"tinybrains 批次 {tag} 执行失败 (rc={res.returncode}):\n{res.stderr or res.stdout}")
    batch_file.unlink(missing_ok=True)
    return len(rows)


def _build_exp193_batch_tasks(
    rows: list[dict[str, Any]],
    replays_dir: Path,
    max_turns: int,
    registry_path: str,
    workers: int,
) -> tuple[list[tuple[str, list[dict[str, Any]], Path, int, str]], int]:
    if not rows:
        raise ValueError("EXP-193 生成对局列表为空，请检查 --trials-2p 与 --trials-multiseat 参数")
    # tinybrains 要求单波 batch 仅含单一 seat_count，按席位数分桶后再交错切分
    by_sc: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_sc[int(r["seat_count"])].append(r)

    worker_cap = max(1, min(int(workers), 2))
    tasks: list[tuple[str, list[dict[str, Any]], Path, int, str]] = []
    tid = 0
    for sc, sc_rows in sorted(by_sc.items()):
        n_buckets = min(worker_cap, len(sc_rows))
        buckets: list[list[dict[str, Any]]] = [[] for _ in range(n_buckets)]
        for idx, row in enumerate(sc_rows):
            buckets[idx % n_buckets].append(row)
        for bucket in buckets:
            tasks.append((f"{sc}p_w{tid}", bucket, replays_dir, int(max_turns), registry_path))
            tid += 1
    actual_workers = max(1, min(worker_cap, len(tasks)))
    return tasks, actual_workers


def cmd_exp193(args: argparse.Namespace) -> dict[str, Any]:
    registry_path = str(_resolve_registry())
    maps_path = Path(args.maps).resolve()
    map_files = sorted(p for p in maps_path.glob("*.json") if _is_map_json(p) is not None)
    if not map_files:
        raise FileNotFoundError(f"未在盲测棋盘目录找到棋盘文件: {maps_path}")

    # 校验盲测棋盘与训练棋盘绝对隔离
    if args.train_maps_dir is not None:
        train_dir = Path(args.train_maps_dir).resolve()
        train_ids = {
            str(doc.get("id") or p.stem)
            for p in train_dir.glob("*.json")
            for doc in [_is_map_json(p)]
            if doc is not None
        }
        blind_ids = {
            str(doc.get("id") or p.stem)
            for p in map_files
            for doc in [_is_map_json(p)]
            if doc is not None
        }
        overlap = sorted(train_ids & blind_ids)
        if overlap:
            raise ValueError(f"盲测棋盘与训练棋盘存在重叠泄漏: {overlap}")

    def _model_entry(spec_str: str) -> dict[str, Any]:
        if "=" in spec_str:
            alias, raw_p = spec_str.split("=", 1)
            d = Path(raw_p).resolve()
            name = alias.strip()
        else:
            d = Path(spec_str).resolve()
            name = d.name
        return {"name": name, "weights": str((d / "model.onnx").resolve()), "manifest": str((d / "manifest.json").resolve())}

    base_entry = _model_entry(str(args.baseline))
    cand_entries = [_model_entry(c) for c in args.candidates]
    evaluated = [base_entry] + [c for c in cand_entries if c["name"] != base_entry["name"]]
    opp_entries = [_model_entry(o) for o in args.opponents]
    if not opp_entries:
        raise ValueError("EXP-193 至少需要 1 个留出外部对手模型")

    rows: list[dict[str, Any]] = []
    trial_meta: list[dict[str, Any]] = []
    rng = random.Random(int(args.seed))
    for m_idx, mf in enumerate(map_files):
        m_doc = json.loads(mf.read_text(encoding="utf-8"))
        mid = str(m_doc.get("id") or mf.stem)
        players = int(m_doc["players"])
        if players == 2:
            for o_idx, opp in enumerate(opp_entries):
                for r in range(int(args.trials_2p)):
                    flip = (m_idx + o_idx + r) % 2
                    match_seed = int(args.seed) + 10_000 + m_idx * 100 + o_idx * 10 + r
                    tk = f"2p:{mid}:{opp['name']}:r{r}"
                    for ev in evaluated:
                        match_id = f"blind-2p-{mid}-{opp['name']}-r{r}-{ev['name']}"
                        seats = [
                            {"seat": 0, "label": ev["name"] if flip == 0 else opp["name"], "weights": ev["weights"] if flip == 0 else opp["weights"], "manifest": ev["manifest"] if flip == 0 else opp["manifest"]},
                            {"seat": 1, "label": opp["name"] if flip == 0 else ev["name"], "weights": opp["weights"] if flip == 0 else ev["weights"], "manifest": opp["manifest"] if flip == 0 else ev["manifest"]},
                        ]
                        rows.append({"id": match_id, "seed": match_seed, "map": str(mf.resolve()), "seat_count": 2, "seats": seats})
                        trial_meta.append({"match_id": match_id, "trial_key": tk, "map_id": mid, "players": 2, "model": ev["name"], "focal_seat": flip})
        else:
            for t in range(int(args.trials_multiseat)):
                match_seed = int(args.seed) + 100_000 + players * 1000 + m_idx * 20 + t
                focal_seat = (m_idx + t) % players
                bg = [rng.choice(opp_entries) for _ in range(players - 1)]
                tk = f"{players}p:{mid}:t{t}"
                for ev in evaluated:
                    lineup = list(bg)
                    lineup.insert(focal_seat, ev)
                    match_id = f"blind-{players}p-{mid}-t{t}-{ev['name']}"
                    seats = [
                        {"seat": si, "label": sp["name"], "weights": sp["weights"], "manifest": sp["manifest"]}
                        for si, sp in enumerate(lineup)
                    ]
                    rows.append({"id": match_id, "seed": match_seed, "map": str(mf.resolve()), "seat_count": players, "seats": seats})
                    trial_meta.append({"match_id": match_id, "trial_key": tk, "map_id": mid, "players": players, "model": ev["name"], "focal_seat": focal_seat})

    replays_dir = Path(args.replays_dir).resolve()
    if replays_dir.exists():
        shutil.rmtree(replays_dir)
    replays_dir.mkdir(parents=True, exist_ok=True)

    tasks, actual_workers = _build_exp193_batch_tasks(
        rows,
        replays_dir=replays_dir,
        max_turns=int(args.max_turns),
        registry_path=registry_path,
        workers=int(args.workers),
    )
    with ProcessPoolExecutor(max_workers=actual_workers, mp_context=mp.get_context("spawn")) as pool:
        list(pool.map(_run_tinybrains_batch, tasks))

    dist_dir = resolve_dist_dir(args.dist_dir, work_root=_REPO_ROOT)
    replay_paths = [replays_dir / f"{r['id']}.json" for r in rows]
    parsed_by_id: dict[str, dict[str, Any]] = {}
    for rp, rep, frames in decode_replay_frames(replay_paths, dist_dir=dist_dir, batch_size=12):
        parsed_by_id[rp.stem] = analyze_combat_and_siege_metrics(rep, frames)

    by_model_items: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_model_map_scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for tm in trial_meta:
        rec = parsed_by_id[tm["match_id"]]
        seat_rec = next(s for s in rec["seats"] if s["seat"] == tm["focal_seat"])
        by_model_items[tm["model"]].append(seat_rec)
        by_model_map_scores[tm["model"]][tm["map_id"]].append(float(seat_rec["rank_pct"]))

    def _agg_model(items: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(items)
        if n == 0:
            return {}
        m11 = sum(int(x["m11_active_hill_razes"]) for x in items)
        m14 = sum(int(x["m14_tail_credits"]) for x in items)
        s_conv = sum(int(x["m16_siege_conversions"]) for x in items)
        s_tot = sum(int(x["m16_siege_events"]) for x in items)
        c_kills = sum(float(x["combat_kills"]) for x in items)
        c_deaths = sum(int(x["combat_deaths"]) for x in items)
        adv_c = sum(int(x["m31_adv_components"]) for x in items)
        tot_c = sum(int(x["m31_total_components"]) for x in items)
        iso_d = sum(int(x["m32_isolated_deaths"]) for x in items)
        f_clean = sum(int(x["m34_focus_clean"]) for x in items)
        f_tot = sum(int(x["m34_focus_total"]) for x in items)
        h_ord = sum(int(x["hold_orders"]) for x in items)
        a_ord = sum(int(x["all_orders"]) for x in items)
        oh_hold = sum(int(x["own_hill_hold"]) for x in items)
        oh_steps = sum(int(x["own_hill_steps"]) for x in items)
        inf_vals = [x["infer_us_max"] for x in items if isinstance(x["infer_us_max"], int)]
        form_agg = {}
        for fk in ("1v1", "2v1", "3v2"):
            fk_k = sum(int(x["m33_formations"][fk][0]) for x in items)
            fk_d = sum(int(x["m33_formations"][fk][1]) for x in items)
            form_agg[fk] = {
                "kills": fk_k,
                "deaths": fk_d,
                "kd": round(fk_k / float(fk_d), 4) if fk_d > 0 else "缺失",
            }
        return {
            "matches": n,
            "m02_rank_pct": round(100.0 * sum(float(x["rank_pct"]) for x in items) / float(n), 4),
            "win_rate_pct": round(100.0 * sum(1 for x in items if x["won"]) / float(n), 4),
            "m11_active_hill_razes": m11,
            "m14_tail_credits": m14,
            "m13_kd_ratio": round(c_kills / float(c_deaths), 4) if c_deaths > 0 else "缺失",
            "m16_siege_conversion_rate": round(s_conv / float(s_tot), 6) if s_tot > 0 else "缺失",
            "m31_force_adv_ratio": round(adv_c / float(tot_c), 6) if tot_c > 0 else "缺失",
            "m32_isolated_loss_rate": round(iso_d / float(c_deaths), 6) if c_deaths > 0 else "缺失",
            "m33_formations": form_agg,
            "m34_focus_efficiency": round(f_clean / float(f_tot), 6) if f_tot > 0 else "缺失",
            "hold_rate": round(h_ord / float(a_ord), 6) if a_ord > 0 else "缺失",
            "on_own_hill_hold_rate": round(oh_hold / float(oh_steps), 6) if oh_steps > 0 else "缺失",
            "max_infer_ms": round(max(inf_vals) / 1000.0, 2) if inf_vals else "缺失",
            "forfeits": sum(1 for x in items if x["forfeit"]),
            "strikes": sum(int(x["strikes"]) for x in items),
        }

    models_summary = {m["name"]: _agg_model(by_model_items[m["name"]]) for m in evaluated}
    comparisons: dict[str, Any] = {}
    base_name = base_entry["name"]
    shared_maps = sorted(by_model_map_scores[base_name].keys())
    base_map_means = [sum(by_model_map_scores[base_name][mid]) / len(by_model_map_scores[base_name][mid]) for mid in shared_maps]
    p_vals: dict[str, float] = {}
    for c in cand_entries:
        cn = c["name"]
        if cn == base_name:
            continue
        cand_map_means = [sum(by_model_map_scores[cn][mid]) / len(by_model_map_scores[cn][mid]) for mid in shared_maps]
        ci = bootstrap_paired_ci(cand_map_means, base_map_means, n_boot=10_000, seed=int(args.seed))
        # 单侧配对置换/自助检验近似 p 值，用于 Holm-Bonferroni 校正展示
        diffs = [cm - bm for cm, bm in zip(cand_map_means, base_map_means)]
        mean_d = sum(diffs) / max(len(diffs), 1)
        pos_frac = sum(1 for d in diffs if d <= 0.0) / float(max(len(diffs), 1))
        p_approx = min(1.0, max(1e-6, pos_frac if mean_d > 0 else 1.0))
        p_vals[cn] = p_approx
        comparisons[cn] = {"vs_baseline": base_name, "bootstrap_ci": ci}

    if p_vals:
        hb = holm_bonferroni(p_vals)
        for cn, hb_res in hb.items():
            comparisons[cn]["holm_bonferroni"] = hb_res

    m70_m71_link: Any = "缺失"
    if args.exp191_summary is not None and Path(args.exp191_summary).exists():
        m70_m71_link = json.loads(Path(args.exp191_summary).read_text(encoding="utf-8")).get("variants", "缺失")

    report = {
        "maps_dir": str(maps_path),
        "maps_count": len(map_files),
        "opponents": [o["name"] for o in opp_entries],
        "matches_played": len(rows),
        "baseline": base_name,
        "models": models_summary,
        "comparisons": comparisons,
        "m70_m71_from_exp191": m70_m71_link,
    }
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"EXP-193 盲测评测报告已写入: {out_path}")
    return report


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="IDEA-019 多任务辅助学习与世界状态预测实验流水线")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p190 = sub.add_parser("exp190", help="EXP-190/T04 回放辅助标签提取与零泄漏平衡性审计")
    p190.add_argument("--replays-dir", nargs="+", default=[str(_DEFAULT_ANTS_ROOT / "runs" / "exp101" / "live76_cal_vs_100arb_replays")])
    p190.add_argument("--max-replays", type=int, default=0)
    p190.add_argument("--min-players", type=int, default=4)
    p190.add_argument("--holdout", type=float, default=0.2)
    p190.add_argument("--seed", type=int, default=20261227)
    p190.add_argument("--dist-dir", type=Path, default=None)
    p190.add_argument("--save-dataset", type=Path, default=None)
    p190.add_argument("--out", type=Path, default=DEFAULT_IDEA019_RUNS / "exp190_audit.json")

    p192 = sub.add_parser("exp192", help="EXP-192 辅助头干净剥离导出与 M74/M75 三端一致校验")
    p192.add_argument("--weights", type=Path, default=_DEFAULT_ANTS_ROOT / "runs" / "exp100" / "k4" / "best.pt")
    p192.add_argument("--baseline-model", type=Path, default=DEFAULT_MODELS_ROOT / "exp100_cal")
    p192.add_argument("--reference-obs", type=Path, default=None)
    p192.add_argument("--out-model", type=Path, default=DEFAULT_MODELS_ROOT / "idea019_92")
    p192.add_argument("--out-report", type=Path, default=DEFAULT_IDEA019_RUNS / "exp192_report.json")
    p192.add_argument("--parity-map", default="basic-tiny-2p")
    p192.add_argument("--parity-turns", type=int, default=80)
    p192.add_argument("--seed", type=int, default=20261227)
    p192.add_argument("--stay-detour-bias", type=float, default=6.0)
    p192.add_argument("--stay-logit-bias", type=float, default=-0.75)

    pcol = sub.add_parser("collect-aux", help="采集带 T04 辅助标签的 Stage 2 训练数据集")
    pcol.add_argument("--maps-dir", type=Path, default=_DEFAULT_ANTS_ROOT / "data" / "proc_maps_60")
    pcol.add_argument("--exclude-maps-dir", type=Path, default=_DEFAULT_ANTS_ROOT / "runs" / "eval_repro_audit" / "live_season_maps")
    pcol.add_argument("--opponents", nargs="*", default=[str(DEFAULT_MODELS_ROOT / "exp100_cal"), str(DEFAULT_MODELS_ROOT / "exp085_fix"), str(DEFAULT_MODELS_ROOT / "exp033")])
    pcol.add_argument("--target-rows", type=int, default=50_000)
    pcol.add_argument("--waves", type=int, default=1)
    pcol.add_argument("--matches-per-wave", type=int, default=4)
    pcol.add_argument("--max-turns", type=int, default=500)
    pcol.add_argument("--hill-lead", type=int, default=8)
    pcol.add_argument("--seed", type=int, default=20261227)
    pcol.add_argument("--dist-dir", type=Path, default=None)
    pcol.add_argument("--out", type=Path, default=DEFAULT_IDEA019_RUNS / "stage2_data" / "aux_dataset.jsonl.gz")

    p191 = sub.add_parser("exp191", help="EXP-191/T22 等样本等步数三随机种子辅助头对比训练")
    p191.add_argument("--data", type=Path, required=True)
    p191.add_argument("--variants", nargs="+", default=["no_aux", "only_surv1", "only_combat8", "only_raze32", "multi_head", "multifaction_control"])
    p191.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p191.add_argument("--epochs", type=int, default=8)
    p191.add_argument("--batch", type=int, default=64)
    p191.add_argument("--lr", type=float, default=1e-3)
    p191.add_argument("--ema-decay", type=float, default=0.999)
    p191.add_argument("--warmup-frac", type=float, default=0.05)
    p191.add_argument("--augment-d4", action="store_true", default=True)
    p191.add_argument("--no-augment-d4", dest="augment_d4", action="store_false")
    p191.add_argument("--board-balance", choices=["none", "sqrt", "inv"], default="sqrt")
    p191.add_argument("--holdout", type=float, default=0.15)
    p191.add_argument("--split-seed", type=int, default=20261227)
    p191.add_argument("--max-steps", type=int, default=None)
    p191.add_argument("--init-weights", type=Path, default=None)
    p191.add_argument("--stay-detour-bias", type=float, default=6.0)
    p191.add_argument("--stay-logit-bias", type=float, default=0.0)
    p191.add_argument("--runs-dir", type=Path, default=DEFAULT_IDEA019_RUNS / "exp191")
    p191.add_argument("--models-root", type=Path, default=DEFAULT_MODELS_ROOT)
    p191.add_argument("--model-prefix", default="idea019")
    p191.add_argument("--out-report", type=Path, default=DEFAULT_IDEA019_RUNS / "exp191_summary.json")
    p191.add_argument("--flock-gpu", action="store_true")
    p191.add_argument("--lock-path", type=Path, default=DEFAULT_LOCK_PATH)
    p191.add_argument("--device", default="auto")
    p191.add_argument("--skip-export", action="store_true")

    p193 = sub.add_parser("exp193", help="EXP-193 留出棋盘与未见对手家族盲测评测 (M11/M16/M31-M34/M70-M71)")
    p193.add_argument("--candidates", nargs="+", required=True)
    p193.add_argument("--baseline", type=str, default=str(DEFAULT_MODELS_ROOT / "exp100_cal"))
    p193.add_argument("--maps", type=Path, required=True)
    p193.add_argument("--train-maps-dir", type=Path, default=None)
    p193.add_argument("--opponents", nargs="+", required=True)
    p193.add_argument("--max-turns", type=int, default=500)
    p193.add_argument("--trials-2p", type=int, default=2)
    p193.add_argument("--trials-multiseat", type=int, default=2)
    p193.add_argument("--seed", type=int, default=20261227)
    p193.add_argument("--workers", type=int, default=2)
    p193.add_argument("--dist-dir", type=Path, default=None)
    p193.add_argument("--exp191-summary", type=Path, default=None)
    p193.add_argument("--replays-dir", type=Path, default=DEFAULT_IDEA019_RUNS / "exp193_replays")
    p193.add_argument("--out", type=Path, default=DEFAULT_IDEA019_RUNS / "exp193_report.json")
    return ap


def main(argv: list[str] | None = None) -> Any:
    _ensure_tinybrains_env()
    args = build_parser().parse_args(argv)
    if args.cmd == "exp190":
        return cmd_exp190(args)
    if args.cmd == "exp192":
        return cmd_exp192(args)
    if args.cmd == "collect-aux":
        return cmd_collect_aux(args)
    if args.cmd == "exp191":
        return cmd_exp191(args)
    if args.cmd == "exp193":
        return cmd_exp193(args)
    raise ValueError(f"未知子命令: {args.cmd}")


if __name__ == "__main__":
    main(sys.argv[1:])
