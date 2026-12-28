# IDEA-012 实验套件执行器：EXP-120 至 EXP-125 冻结权重验证与 Stage 2 反事实优先级校准训练入口

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BASELINES_SRC = _REPO_ROOT / "baselines" / "src"
if str(_BASELINES_SRC) not in sys.path:
    sys.path.insert(0, str(_BASELINES_SRC))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tb_baselines import nets
from tb_baselines.idea012_arbitration import (
    EXPECTED_ENGINE_DIGEST,
    IDEA012_RUNS_DIR,
    IDEA012_TMP_DIR,
    MAIN_REPO_ROOT,
    MISSING_VALUE,
    Idea012WavefrontPolicy,
    OnnxSeatDriver,
    PolicySeatDriver,
    WasmBridge,
    audit_conflicts_and_t10_on_replays,
    collect_counterfactual_priority_pairs,
    evaluate_m67_m69_on_matches,
    export_and_probe_onnx,
    load_exp085_fix_model,
    load_exp100_base_model,
    map_clustered_bootstrap_ci,
    resolve_model_dir,
    resolve_registry_path,
    resolve_repo_asset,
    run_forked_rollouts_t07,
    run_wasm_match_suite,
    summarize_wasm_seat_metrics,
    train_priority_calibrator,
)

def _resolve_cli_binary() -> str:
    env_cli = os.environ.get("TINYBRAINS")
    if env_cli:
        return env_cli
    found = shutil.which("tinybrains")
    if found:
        return found
    local_bin = _REPO_ROOT / "bin" / "tinybrains"
    if local_bin.exists():
        return str(local_bin)
    return "/home/linuxbrew/.linuxbrew/bin/tinybrains"


CLI = _resolve_cli_binary()
MODELS_OUT_ROOT = MAIN_REPO_ROOT / "models"
LOCAL_GPU_LOCK_PATH = MAIN_REPO_ROOT / "runs" / "cluster_locks" / "local_gpu.lock"


@contextmanager
def _shared_gpu_lock(use_flock: bool = True, lock_path: Path = LOCAL_GPU_LOCK_PATH):
    """持有集群共享 GPU 锁并启用 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True。"""
    cur_conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "").strip()
    if "expandable_segments:True" not in cur_conf:
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = f"{cur_conf},expandable_segments:True" if cur_conf else "expandable_segments:True"
    if not use_flock:
        yield
        return
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)


def _write_json(path: Path, payload: dict[str, Any] | list[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _select_exp100_cal_replays(max_h2h: int = 36, max_multiseat: int = 12) -> list[Path]:
    replays_dir = resolve_repo_asset("runs/exp101/live76_cal_vs_100arb_replays")
    all_files = sorted(replays_dir.glob("*.json"))
    h2h_all = [p for p in all_files if p.name.startswith("h2h-2p-") and "exp100_cal" in p.name]
    priority_tags = (
        "mediumwide-cave-2p-1h-exp100_cal-vs-exp100_arb-f0",
        "mediumwide-cave-2p-2h-exp100_cal-vs-exp100_arb-f0",
        "mediumwide-cave-2p-2h-exp100_cal-vs-exp100_arb-f1",
        "tiny-cavec-2p-1h-exp100_cal-vs-exp100_arb-f1",
        "tinywide-cave-2p-1h-exp100_cal-vs-exp100_arb-f0",
        "tinywide-maze-2p-1h-exp100_cal-vs-exp100_arb-f1",
        "smallwide-cave-2p-2h-exp100_cal-vs-exp100_arb-f1",
    )
    h2h_prio = [p for p in h2h_all if any(tag in p.name for tag in priority_tags)]
    h2h_rest = [p for p in h2h_all if p not in h2h_prio]
    h2h = (h2h_prio + h2h_rest)[:max_h2h]
    ms6 = [p for p in all_files if p.name.startswith("live-6p-") and p.name.endswith("-exp100_cal.json")]
    ms4 = [p for p in all_files if p.name.startswith("live-4p-") and p.name.endswith("-exp100_cal.json")]
    # 均匀覆盖 6p 与 4p 多阵营高密度冲突样本
    picked_ms = (ms6[: max_multiseat // 2] + ms4[: max_multiseat - min(len(ms6), max_multiseat // 2)])
    return h2h + picked_ms


def _load_maps_from_dir(maps_dir: Path, players_filter: int | None = None) -> list[tuple[str, Path, int]]:
    out: list[tuple[str, Path, int]] = []
    for p in sorted(maps_dir.glob("*.json")):
        if p.name.startswith("_"):
            continue
        doc = json.loads(p.read_text(encoding="utf-8"))
        if "players" not in doc or "hills" not in doc:
            continue
        sc = int(doc["players"])
        if players_filter is not None and sc != players_filter:
            continue
        mid = str(doc.get("id") or p.stem)
        out.append((mid, p.resolve(), sc))
    return out


def _tinybrains_batch_worker(args: tuple[str, list[dict[str, Any]], Path, int, str]) -> int:
    tag, chunk_rows, out_dir, max_turns, registry = args
    batch_file = out_dir / f"_batch_{tag}.json"
    batch_file.write_text(
        json.dumps({"game": "ants", "vars": {"max_turns": int(max_turns)}, "rows": chunk_rows}),
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["TINYBRAINS_REGISTRY"] = registry
    res = subprocess.run(
        [CLI, str(batch_file), "--out", str(out_dir)],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        env=env,
    )
    batch_file.unlink(missing_ok=True)
    if res.returncode != 0:
        raise RuntimeError(f"tinybrains 批次 {tag} 执行失败:\n{res.stderr or res.stdout}")
    return len(chunk_rows)


def run_tinybrains_matches_and_decode(
    rows: list[dict[str, Any]],
    replays_dir: Path,
    max_turns: int,
    workers: int,
    bridge: WasmBridge,
    reuse_existing: bool = False,
) -> list[dict[str, Any]]:
    """使用真实 tinybrains 二进制执行 ONNX 对局（按 seat_count 分桶且并发 <= 2），并用 Wasm replay-decode 拆分 M11/M14 与三维 M35。"""
    capped_workers = max(1, min(2, int(workers)))
    registry = resolve_registry_path()
    all_present = reuse_existing and replays_dir.exists() and all((replays_dir / f"{r['id']}.json").is_file() for r in rows)
    wall_s = 0.0
    if not all_present:
        if replays_dir.exists():
            shutil.rmtree(replays_dir)
        replays_dir.mkdir(parents=True, exist_ok=True)
        by_sc: dict[int, list[dict[str, Any]]] = {}
        for row in rows:
            by_sc.setdefault(int(row["seat_count"]), []).append(row)
        tasks: list[tuple[str, list[dict[str, Any]], Path, int, str]] = []
        tid = 0
        for sc, sc_rows in sorted(by_sc.items()):
            n_b = min(capped_workers, len(sc_rows))
            buckets: list[list[dict[str, Any]]] = [[] for _ in range(n_b)]
            for idx, r in enumerate(sc_rows):
                buckets[idx % n_b].append(r)
            for b in buckets:
                tasks.append((f"{sc}p_b{tid}", b, replays_dir, max_turns, registry))
                tid += 1

        t0 = time.perf_counter()
        if len(tasks) == 1:
            _tinybrains_batch_worker(tasks[0])
        else:
            with ProcessPoolExecutor(max_workers=capped_workers) as pool:
                list(pool.map(_tinybrains_batch_worker, tasks))
        wall_s = time.perf_counter() - t0

    decoded_records: list[dict[str, Any]] = []
    for row in rows:
        rp_path = replays_dir / f"{row['id']}.json"
        replay = json.loads(rp_path.read_text(encoding="utf-8"))
        seats_meta = sorted(replay["seats"], key=lambda s: int(s["seat"]))
        n_seats = len(seats_meta)
        ranks = replay["engine_ranks"]
        scores = replay["scores"]
        turns = int(replay["turns"])

        frames = bridge.replay_decode(replay, from_turn=0, to_turn=turns)["frames"]
        active_razes = [0] * n_seats
        lone_razes = [0] * n_seats
        hills_lost = [0] * n_seats
        fc_ants = [0] * n_seats
        fc_turns = [0] * n_seats
        fc_squares = [0] * n_seats
        combat_deaths = [0] * n_seats
        combat_kills = [0.0] * n_seats
        pos_hist: dict[tuple[int, int], list[tuple[int, int]]] = {}
        osc2_steps = [0] * n_seats
        osc2_elig = [0] * n_seats
        idle3_steps = [0] * n_seats
        idle3_elig = [0] * n_seats

        for f in frames:
            ant_set = set()
            for a in f.get("ants", []):
                r, c, ow, aid = int(a[0]), int(a[1]), int(a[2]), int(a[3])
                ant_set.add((r, c, ow))
                h = pos_hist.setdefault((ow, aid), [])
                h.append((r, c))
                if len(h) > 3:
                    h.pop(0)
                if len(h) == 3 and 0 <= ow < n_seats:
                    osc2_elig[ow] += 1
                    idle3_elig[ow] += 1
                    if h[0] == h[2] and h[0] != h[1]:
                        osc2_steps[ow] += 1
                    elif h[0] == h[2] and h[0] == h[1]:
                        idle3_steps[ow] += 1

            coll_cells: dict[tuple[int, int], list[int]] = {}
            for d in f.get("deaths", []):
                ow = int(d["ant"][2])
                by_list = d.get("by", [])
                if not by_list:
                    coll_cells.setdefault((int(d["ant"][0]), int(d["ant"][1])), []).append(ow)
                else:
                    if 0 <= ow < n_seats:
                        combat_deaths[ow] += 1
                    killers = {int(k[2]) for k in by_list if int(k[2]) != ow}
                    for k in killers:
                        if 0 <= k < n_seats:
                            combat_kills[k] += 1.0 / len(killers)
            had_fc = [False] * n_seats
            for owners in coll_cells.values():
                if len(set(owners)) == 1 and 0 <= owners[0] < n_seats:
                    ow = owners[0]
                    fc_ants[ow] += len(owners)
                    fc_squares[ow] += 1
                    had_fc[ow] = True
            for s_idx in range(n_seats):
                if had_fc[s_idx]:
                    fc_turns[s_idx] += 1

            for rz in f.get("razed", []):
                rr, rc, rowner, rby = int(rz[0]), int(rz[1]), int(rz[2]), int(rz[3])
                if 0 <= rowner < n_seats:
                    hills_lost[rowner] += 1
                if 0 <= rby < n_seats:
                    if (rr, rc, rby) in ant_set:
                        active_razes[rby] += 1
                    else:
                        lone_razes[rby] += 1

        # 从动作增量与下一帧位置提取 post_arb_blocked 与 hold/own_hill_hold
        all_orders = [0] * n_seats
        hold_orders = [0] * n_seats
        post_moves = [0] * n_seats
        post_blocked = [0] * n_seats
        own_hill_steps = [0] * n_seats
        own_hill_holds = [0] * n_seats
        deltas = replay.get("deltas", [])
        for t_idx in range(min(len(deltas), max(0, len(frames) - 1))):
            f_now = frames[t_idx]
            f_nxt = frames[t_idx + 1]
            d_act = deltas[t_idx].get("a", [])
            # 注意 ant.id 仅在单座位内唯一（engine/src/state.rs），必须按 (owner, ant_id) 建立映射
            nxt_pos = {(int(a[2]), int(a[3])): (int(a[0]), int(a[1])) for a in f_nxt.get("ants", [])}
            cols_w = int(replay["map"]["cols"])
            own_hills_t = [set() for _ in range(n_seats)]
            for h in f_now.get("hills", []):
                if 0 <= int(h[2]) < n_seats:
                    own_hills_t[int(h[2])].add((int(h[0]), int(h[1])))
            for s_idx in range(n_seats):
                ords = d_act[s_idx] if s_idx < len(d_act) else ""
                my_ants = sorted(
                    [a for a in f_now.get("ants", []) if int(a[2]) == s_idx],
                    key=lambda a: (int(a[0]) * cols_w + int(a[1]), int(a[3])),
                )
                for ia, a in enumerate(my_ants):
                    ch = ords[ia] if ia < len(ords) else "-"
                    all_orders[s_idx] += 1
                    on_hill = (int(a[0]), int(a[1])) in own_hills_t[s_idx]
                    if on_hill:
                        own_hill_steps[s_idx] += 1
                    if ch == "-":
                        hold_orders[s_idx] += 1
                        if on_hill:
                            own_hill_holds[s_idx] += 1
                    else:
                        post_moves[s_idx] += 1
                        if nxt_pos.get((s_idx, int(a[3]))) == (int(a[0]), int(a[1])):
                            post_blocked[s_idx] += 1

        rank_denom = max(n_seats - 1, 1)
        seat_entries = []
        for s_idx, sm in enumerate(seats_meta):
            my_r = int(ranks[s_idx])
            better = sum(1 for r in ranks if int(r) > my_r)
            tied = max(0, sum(1 for r in ranks if int(r) == my_r) - 1)
            rank_pct = (better + 0.5 * tied) / rank_denom if n_seats > 1 else 1.0
            seat_entries.append({
                "seat": s_idx,
                "label": str(sm["label"]),
                "rank": my_r,
                "rank_pct": rank_pct,
                "score": int(scores[s_idx]),
                "active_hill_razes": active_razes[s_idx],
                "lone_survivor_razes": lone_razes[s_idx],
                "hills_lost": hills_lost[s_idx],
                "combat_kills": round(combat_kills[s_idx], 4),
                "combat_deaths": combat_deaths[s_idx],
                "friendly_coll_ants": fc_ants[s_idx],
                "friendly_coll_turns": fc_turns[s_idx],
                "friendly_coll_squares": fc_squares[s_idx],
                "all_orders": all_orders[s_idx],
                "hold_orders": hold_orders[s_idx],
                "raw_blocked": None,
                "raw_moves": None,
                "post_blocked": post_blocked[s_idx],
                "post_moves": post_moves[s_idx],
                "own_hill_holds": own_hill_holds[s_idx],
                "own_hill_steps": own_hill_steps[s_idx],
                "arb_rewrites": None,
                "osc2_steps": osc2_steps[s_idx],
                "osc2_elig": osc2_elig[s_idx],
                "idle3_steps": idle3_steps[s_idx],
                "idle3_elig": idle3_elig[s_idx],
                "infer_us_max": int(sm.get("infer_us_max", 0)),
                "strikes": int(sm.get("strikes", 0)),
                "forfeit": bool(sm.get("forfeit", False)),
            })
        decoded_records.append({
            "match_id": row["id"],
            "map_id": row.get("map_id", Path(row["map"]).stem),
            "players": n_seats,
            "seed": int(row["seed"]),
            "turns": turns,
            "reason": str(replay.get("reason", MISSING_VALUE)),
            "wall_clock_batch_s": round(wall_s, 2),
            "seats": seat_entries,
        })
    return decoded_records


def _build_same_seed_h2h_rows(
    maps_2p: list[tuple[str, Path, int]],
    cand_dir: Path,
    base_dir: Path,
    cand_label: str,
    base_label: str,
    n_seeds: int = 2,
    base_seed: int = 20261227,
) -> list[dict[str, Any]]:
    """严格保持 flip=0 与 flip=1 使用完全相同的 seed（修复 eval_live_suite.py:364 历史缺陷）。"""
    rows: list[dict[str, Any]] = []
    cand_w, cand_m = str((cand_dir / "model.onnx").resolve()), str((cand_dir / "manifest.json").resolve())
    base_w, base_m = str((base_dir / "model.onnx").resolve()), str((base_dir / "manifest.json").resolve())
    for idx_m, (mid, mpath, _) in enumerate(maps_2p):
        for s_idx in range(n_seeds):
            match_seed = base_seed + idx_m * 100 + s_idx
            for flip in (0, 1):
                s0 = {"seat": 0, "label": cand_label, "weights": cand_w, "manifest": cand_m} if flip == 0 else {
                    "seat": 0, "label": base_label, "weights": base_w, "manifest": base_m
                }
                s1 = {"seat": 1, "label": base_label, "weights": base_w, "manifest": base_m} if flip == 0 else {
                    "seat": 1, "label": cand_label, "weights": cand_w, "manifest": cand_m
                }
                rows.append({
                    "id": f"h2h-{mid}-s{s_idx}-f{flip}",
                    "map_id": mid,
                    "seed": match_seed,
                    "map": str(mpath),
                    "seat_count": 2,
                    "cand_seat": flip,
                    "seats": [s0, s1],
                })
    return rows


def _summarize_tinybrains_h2h(
    records: list[dict[str, Any]],
    cand_label: str,
    base_label: str,
) -> dict[str, Any]:
    cand_seats: list[dict[str, Any]] = []
    base_seats: list[dict[str, Any]] = []
    per_map_deltas: dict[str, list[float]] = {}
    wins = draws = losses = 0
    for rec in records:
        cs = next(s for s in rec["seats"] if s["label"] == cand_label)
        bs = next(s for s in rec["seats"] if s["label"] == base_label)
        cand_seats.append(cs)
        base_seats.append(bs)
        if cs["rank_pct"] > 0.5 + 1e-9:
            wins += 1
        elif cs["rank_pct"] < 0.5 - 1e-9:
            losses += 1
        else:
            draws += 1
        delta_pp = (float(cs["rank_pct"]) - float(bs["rank_pct"])) * 100.0
        per_map_deltas.setdefault(str(rec["map_id"]), []).append(delta_pp)

    cand_sum = summarize_wasm_seat_metrics(cand_seats)
    base_sum = summarize_wasm_seat_metrics(base_seats)
    cand_sum["m36_raw_blocked_rate"] = MISSING_VALUE
    cand_sum["m38_arb_rewrite_rate"] = MISSING_VALUE
    base_sum["m36_raw_blocked_rate"] = MISSING_VALUE
    base_sum["m38_arb_rewrite_rate"] = MISSING_VALUE
    cand_sum["max_infer_ms"] = round(max((float(s["infer_us_max"]) / 1000.0 for s in cand_seats), default=0.0), 2)
    cand_sum["strikes"] = sum(int(s["strikes"]) for s in cand_seats)
    cand_sum["forfeits"] = sum(1 for s in cand_seats if s["forfeit"])

    return {
        "matches": len(records),
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "cand_score_rate_pct": cand_sum["rank_pct"],
        "bootstrap_ci": map_clustered_bootstrap_ci(per_map_deltas, n_boot=10_000, seed=20261227),
        "candidate": cand_sum,
        "baseline": base_sum,
    }


def run_exp120(bridge: WasmBridge, max_h2h: int = 60, max_multiseat: int = 12) -> dict[str, Any]:
    """EXP-120 (T10)：审计 exp100_cal 回放冲突与常数平移敏感性 M41/M42。"""
    replays = _select_exp100_cal_replays(max_h2h=max_h2h, max_multiseat=max_multiseat)
    audit = audit_conflicts_and_t10_on_replays(bridge, replays, target_label="exp100_cal", shift_constants=(2.0, 5.0, 10.0))
    out_path = IDEA012_RUNS_DIR / "exp120_t10_audit.json"
    _write_json(out_path, audit)
    return audit


def run_exp121(exp120_audit: dict[str, Any] | None = None) -> dict[str, Any]:
    """EXP-121：离线 max_prob 对照 + ONNX Softmax 算子白名单与 S' 预算核验。"""
    base = load_exp100_base_model()
    sm_model = Idea012WavefrontPolicy(
        base,
        priority_mode="max_prob",
        arbitrate_rounds=3,
        stay_detour_bias=6.0,
    ).eval()
    out_dir = MODELS_OUT_ROOT / "idea012_exp121_softmax"
    metrics = export_and_probe_onnx(
        sm_model,
        out_dir=out_dir,
        method="EXP-121 probe: frozen exp100_cal + Softmax max-prob arbitration",
        strict_certify=False,
    )
    baseline_s_prime = 125734
    cap_bytes = 131072
    report = {
        "exp": "EXP-121",
        "model_dir": str(out_dir),
        "baseline_exp100_cal_s_prime": baseline_s_prime,
        "baseline_headroom_bytes": cap_bytes - baseline_s_prime,
        "ok": metrics["ok"],
        "reason": metrics["reason"],
        "size_metric_bytes": metrics["size_metric_bytes"],
        "delta_s_prime_bytes": int(metrics["size_metric_bytes"]) - baseline_s_prime,
        "remaining_headroom_bytes": cap_bytes - int(metrics["size_metric_bytes"]),
        "nodes": metrics["nodes"],
        "operators": metrics["operators"],
        "surface": metrics["surface"],
        "probe": metrics["probe"],
        "infer_us_max": metrics["infer_us_max"],
        "adapter_ops_max": metrics["adapter_ops_max"],
        "memory": metrics["memory"],
        "pytorch_ort_parity": metrics["pytorch_ort_parity"],
        "certify_problems": metrics["certify_problems"],
        "offline_t10_shift_comparison": exp120_audit.get("t10_shift_sensitivity_by_c", MISSING_VALUE) if exp120_audit else MISSING_VALUE,
    }
    _write_json(IDEA012_RUNS_DIR / "exp121_softmax_probe.json", report)
    return report


def _build_exp122_ood_rows(cand_dir: Path, exp100_cal_dir: Path) -> list[dict[str, Any]]:
    ood_dir = resolve_repo_asset("runs/eval_repro_audit/ood_maps")
    ood_maps = [m for m in _load_maps_from_dir(ood_dir) if m[2] in (2, 4, 6)]
    opp_pool = ["exp100_arb", "exp085_fix", "exp083", "micro-bc"]
    opp_specs = {nm: resolve_model_dir(nm) for nm in opp_pool}
    paired_rows: list[dict[str, Any]] = []
    for idx_m, (mid, mpath, sc) in enumerate(ood_maps):
        match_seed = 20262200 + idx_m * 10
        for t_idx in range(2):
            seed_t = match_seed + t_idx
            if sc == 2:
                opp_nm = opp_pool[(idx_m + t_idx) % len(opp_pool)]
                opp_d = opp_specs[opp_nm]
                focal_seat = (idx_m + t_idx) % 2
                for lbl, mdir in (("exp100_cal", exp100_cal_dir), ("idea012_exp122_margin", cand_dir)):
                    seats = [
                        {"seat": 0, "label": lbl, "weights": str(mdir / "model.onnx"), "manifest": str(mdir / "manifest.json")},
                        {"seat": 1, "label": opp_nm, "weights": str(opp_d / "model.onnx"), "manifest": str(opp_d / "manifest.json")},
                    ]
                    if focal_seat == 1:
                        seats = [
                            {"seat": 0, "label": opp_nm, "weights": str(opp_d / "model.onnx"), "manifest": str(opp_d / "manifest.json")},
                            {"seat": 1, "label": lbl, "weights": str(mdir / "model.onnx"), "manifest": str(mdir / "manifest.json")},
                        ]
                    paired_rows.append({
                        "id": f"ood-{mid}-t{t_idx}-{lbl}",
                        "map_id": mid,
                        "seed": seed_t,
                        "map": str(mpath),
                        "seat_count": sc,
                        "seats": seats,
                    })
            else:
                bg = [opp_pool[(idx_m + t_idx + k) % len(opp_pool)] for k in range(sc - 1)]
                focal_seat = (idx_m + t_idx) % sc
                for lbl, mdir in (("exp100_cal", exp100_cal_dir), ("idea012_exp122_margin", cand_dir)):
                    lineup = list(bg)
                    lineup.insert(focal_seat, lbl)
                    seats = []
                    for s_i, nm in enumerate(lineup):
                        d_p = mdir if nm == lbl else opp_specs[nm]
                        seats.append({
                            "seat": s_i,
                            "label": nm,
                            "weights": str(d_p / "model.onnx"),
                            "manifest": str(d_p / "manifest.json"),
                        })
                    paired_rows.append({
                        "id": f"ood-{mid}-t{t_idx}-{lbl}",
                        "map_id": mid,
                        "seed": seed_t,
                        "map": str(mpath),
                        "seat_count": sc,
                        "seats": seats,
                    })
    return paired_rows


def _summarize_exp122_ood_records(paired_records: list[dict[str, Any]]) -> dict[str, Any]:
    cand_ood = [next(s for s in r["seats"] if s["label"] == "idea012_exp122_margin") for r in paired_records if any(s["label"] == "idea012_exp122_margin" for s in r["seats"])]
    base_ood = [next(s for s in r["seats"] if s["label"] == "exp100_cal") for r in paired_records if any(s["label"] == "exp100_cal" for s in r["seats"])]
    ood_by_key_c = {(r["map_id"], r["seed"]): next(s for s in r["seats"] if s["label"] == "idea012_exp122_margin") for r in paired_records if any(s["label"] == "idea012_exp122_margin" for s in r["seats"])}
    ood_by_key_b = {(r["map_id"], r["seed"]): next(s for s in r["seats"] if s["label"] == "exp100_cal") for r in paired_records if any(s["label"] == "exp100_cal" for s in r["seats"])}
    ood_deltas: dict[str, list[float]] = {}
    for (mid, seed_k), cs in ood_by_key_c.items():
        bs = ood_by_key_b[(mid, seed_k)]
        ood_deltas.setdefault(mid, []).append((float(cs["rank_pct"]) - float(bs["rank_pct"])) * 100.0)
    return {
        "matches_per_model": len(cand_ood),
        "candidate": summarize_wasm_seat_metrics(cand_ood),
        "baseline": summarize_wasm_seat_metrics(base_ood),
        "bootstrap_ci": map_clustered_bootstrap_ci(ood_deltas, n_boot=10_000, seed=20261227),
    }


def run_exp122(
    bridge: WasmBridge,
    exp120_audit: dict[str, Any],
    h2h_seeds: int = 2,
    max_forks: int = 36,
    workers: int = 2,
) -> dict[str, Any]:
    """EXP-122 (T07)：冻结权重机会成本优先级 ONNX 导出、1/4/8 回合分叉演化与同种子 H2H + 留出完整对局评测。"""
    base = load_exp100_base_model()
    margin_model = Idea012WavefrontPolicy(
        base,
        priority_mode="margin",
        arbitrate_rounds=3,
        stay_detour_bias=6.0,
    ).eval()
    cand_dir = MODELS_OUT_ROOT / "idea012_exp122_margin"
    onnx_metrics = export_and_probe_onnx(
        margin_model,
        out_dir=cand_dir,
        method="EXP-122: frozen exp100_cal + per-round opportunity-cost margin arbitration",
        strict_certify=True,
    )

    # T07：1/4/8 回合分叉重演（max_l vs max_prob vs margin）
    base_raw_for_l = load_exp100_base_model()
    drv_l = PolicySeatDriver("max_l", "idea012_wavefront", model=Idea012WavefrontPolicy(base_raw_for_l, priority_mode="max_l").eval())
    drv_p = PolicySeatDriver("max_prob", "idea012_wavefront", model=Idea012WavefrontPolicy(base_raw_for_l, priority_mode="max_prob").eval())
    drv_m = PolicySeatDriver("margin", "idea012_wavefront", model=margin_model)
    opp_cache: dict[str, OnnxSeatDriver] = {}

    def _opp_factory(lbl: str) -> OnnxSeatDriver:
        if lbl not in opp_cache:
            opp_cache[lbl] = OnnxSeatDriver(lbl, name=lbl)
        return opp_cache[lbl]

    forks_file = IDEA012_RUNS_DIR / "exp122_t07_forks.json"
    if forks_file.is_file():
        forks_res = json.loads(forks_file.read_text(encoding="utf-8"))
    else:
        forks_res = run_forked_rollouts_t07(
            bridge,
            conflict_samples=exp120_audit.get("conflict_samples", []),
            candidate_drivers={"max_l": drv_l, "max_prob": drv_p, "margin": drv_m},
            opponent_driver_factory=_opp_factory,
            horizons=(1, 4, 8),
            max_forks=max_forks,
        )
        _write_json(forks_file, forks_res)

    # 完整真实 tinybrains 对局评测：1) 同种子 30 张 2p 棋盘 H2H；2) 24 张 OOD 多席位/多蚁穴配对对抗
    live_dir = resolve_repo_asset("runs/eval_repro_audit/live_season_maps")
    exp100_cal_dir = resolve_model_dir("exp100_cal")
    maps_2p = _load_maps_from_dir(live_dir, players_filter=2)
    h2h_rows = _build_same_seed_h2h_rows(
        maps_2p,
        cand_dir=cand_dir,
        base_dir=exp100_cal_dir,
        cand_label="idea012_exp122_margin",
        base_label="exp100_cal",
        n_seeds=h2h_seeds,
        base_seed=20261227,
    )
    h2h_records = run_tinybrains_matches_and_decode(
        h2h_rows,
        replays_dir=IDEA012_RUNS_DIR / "exp122_h2h_replays",
        max_turns=1000,
        workers=workers,
        bridge=bridge,
        reuse_existing=True,
    )
    h2h_summary = _summarize_tinybrains_h2h(h2h_records, "idea012_exp122_margin", "exp100_cal")

    paired_rows = _build_exp122_ood_rows(cand_dir=cand_dir, exp100_cal_dir=exp100_cal_dir)
    paired_records = run_tinybrains_matches_and_decode(
        paired_rows,
        replays_dir=IDEA012_RUNS_DIR / "exp122_ood_replays",
        max_turns=1000,
        workers=workers,
        bridge=bridge,
        reuse_existing=True,
    )

    out = {
        "exp": "EXP-122",
        "onnx_metrics": onnx_metrics,
        "t07_forks_summary": forks_res["summary"],
        "same_seed_h2h_2p": h2h_summary,
        "ood_paired_eval": _summarize_exp122_ood_records(paired_records),
    }
    _write_json(IDEA012_RUNS_DIR / "exp122_full_eval.json", out)
    return out


def run_exp123(bridge: WasmBridge) -> dict[str, Any]:
    """EXP-123：机会成本差值 + 连续等待/让路计数（ONNX 6 B/cell 位打包探针与单蚁 ID 消融）。"""
    base = load_exp100_base_model()
    packed_model = Idea012WavefrontPolicy(
        base,
        priority_mode="margin_wait",
        arbitrate_rounds=3,
        stay_detour_bias=6.0,
        pack_wait_counter=True,
        alpha_wait=1.0,
        max_wait=15,
    ).eval()
    out_dir = MODELS_OUT_ROOT / "idea012_exp123_margin_wait"
    onnx_metrics = export_and_probe_onnx(
        packed_model,
        out_dir=out_dir,
        method="EXP-123: frozen exp100_cal + margin + 6 B/cell bit-packed wait counter (alpha=1.0)",
        strict_certify=False,
    )

    # 选取包含窄道/洞穴与高拥堵测试图执行受控消融
    live_dir = resolve_repo_asset("runs/eval_repro_audit/live_season_maps")
    maps_2p = _load_maps_from_dir(live_dir, players_filter=2)
    maze_cave = [m for m in maps_2p if ("maze" in m[0] or "cave" in m[0] or "rooms" in m[0])][:6]
    bm_dir = resolve_repo_asset("benchmarks/maps_2p")
    bm_corridor = _load_maps_from_dir(bm_dir, players_filter=2)[:2]
    eval_maps = maze_cave + bm_corridor

    opp_arb = OnnxSeatDriver("exp100_arb", name="exp100_arb")
    variants: dict[str, PolicySeatDriver] = {
        "margin_alpha0": PolicySeatDriver(
            "margin_alpha0",
            "idea012_wavefront",
            model=Idea012WavefrontPolicy(load_exp100_base_model(), priority_mode="margin").eval(),
        ),
        "packed_6b_alpha05": PolicySeatDriver(
            "packed_6b_alpha05",
            "idea012_wavefront",
            model=Idea012WavefrontPolicy(load_exp100_base_model(), priority_mode="margin_wait", pack_wait_counter=True, alpha_wait=0.5).eval(),
        ),
        "packed_6b_alpha10": PolicySeatDriver(
            "packed_6b_alpha10",
            "idea012_wavefront",
            model=packed_model,
        ),
        "packed_6b_alpha20": PolicySeatDriver(
            "packed_6b_alpha20",
            "idea012_wavefront",
            model=Idea012WavefrontPolicy(load_exp100_base_model(), priority_mode="margin_wait", pack_wait_counter=True, alpha_wait=2.0).eval(),
        ),
        "per_ant_id_stay_alpha10": PolicySeatDriver(
            "per_ant_id_stay_alpha10",
            "idea012_wavefront",
            model=Idea012WavefrontPolicy(load_exp100_base_model(), priority_mode="margin_wait", alpha_wait=1.0).eval(),
            track_per_ant_yield=True,
            yield_track_mode="stay_only",
            alpha_wait=1.0,
        ),
        "per_ant_id_any_alpha10": PolicySeatDriver(
            "per_ant_id_any_alpha10",
            "idea012_wavefront",
            model=Idea012WavefrontPolicy(load_exp100_base_model(), priority_mode="margin_wait", alpha_wait=1.0).eval(),
            track_per_ant_yield=True,
            yield_track_mode="any_yield",
            alpha_wait=1.0,
        ),
    }

    ablation_summary: dict[str, Any] = {}
    per_map_scores: dict[str, dict[str, list[float]]] = {v: {} for v in variants}
    for v_name, drv in variants.items():
        print(f"[EXP-123] 正在运行变体 {v_name} ({len(eval_maps)*2} 场)...", flush=True)
        rows = []
        for idx_m, (mid, mpath, _) in enumerate(eval_maps):
            seed_m = 20263300 + idx_m * 10
            for flip in (0, 1):
                s0, s1 = (v_name, "exp100_arb") if flip == 0 else ("exp100_arb", v_name)
                rows.append({
                    "id": f"exp123-{v_name}-{mid}-f{flip}",
                    "map_id": mid,
                    "seed": seed_m,
                    "map": str(mpath),
                    "seats": [{"seat": 0, "label": s0}, {"seat": 1, "label": s1}],
                })
        recs = run_wasm_match_suite(bridge, rows, {v_name: drv, "exp100_arb": opp_arb}, max_turns=500)
        focal_items = []
        for r in recs:
            fs = next(s for s in r["seats"] if s["label"] == v_name)
            focal_items.append(fs)
            per_map_scores[v_name].setdefault(r["map_id"], []).append(float(fs["rank_pct"]) * 100.0)
        ablation_summary[v_name] = summarize_wasm_seat_metrics(focal_items)

    # 比较相对 margin_alpha0 的配对 Bootstrap CI
    for v_name in variants:
        if v_name == "margin_alpha0":
            continue
        deltas = {
            mid: [c - b for c, b in zip(per_map_scores[v_name][mid], per_map_scores["margin_alpha0"][mid])]
            for mid in per_map_scores[v_name]
        }
        ablation_summary[v_name]["vs_margin_alpha0_ci"] = map_clustered_bootstrap_ci(deltas, n_boot=10_000, seed=20261227)

    out = {
        "exp": "EXP-123",
        "onnx_probe": onnx_metrics,
        "maps_count": len(eval_maps),
        "ablation": ablation_summary,
    }
    _write_json(IDEA012_RUNS_DIR / "exp123_wait_ablation.json", out)
    return out


def run_exp124(bridge: WasmBridge, workers: int = 2, reuse_replays: bool = False) -> dict[str, Any]:
    """EXP-124 (T13)：机会成本差值 + 局部战术紧迫度 + 条件化 STAY 偏置对比全局 -0.75，汇报 M67–M69、M36、M40。"""
    raw_k4_cal = load_exp100_base_model(stay_logit_bias=-0.75)
    raw_k4_unbiased = load_exp100_base_model(stay_logit_bias=0.0)

    tactical_cond_model = Idea012WavefrontPolicy(
        raw_k4_unbiased,
        priority_mode="margin_tactical",
        arbitrate_rounds=3,
        stay_detour_bias=6.0,
        w_hill_raze=6.0,
        w_combat=1.5,
        w_food=0.5,
        conditional_stay_bias=True,
        stay_bias_open=-0.75,
        stay_bias_combat=-0.25,
    ).eval()
    out_dir = MODELS_OUT_ROOT / "idea012_exp124_tactical"
    onnx_metrics = export_and_probe_onnx(
        tactical_cond_model,
        out_dir=out_dir,
        method="EXP-124: frozen k4/best.pt + margin + tactical urgency + conditional STAY bias (-0.75 open / -0.25 combat)",
        strict_certify=False,
    )

    # 在代表性 2p 棋盘上执行 T13 M67–M69 详测（均衡混合标准对手池与强对手以检验 M36 <= 8.0% 与 M40 <= 5.0%）
    live_dir = resolve_repo_asset("runs/eval_repro_audit/live_season_maps")
    maps_2p = _load_maps_from_dir(live_dir, players_filter=2)[:8]
    t13_opp_pool = ["exp083", "micro-bc", "exp085_fix", "exp100_arb"]
    t13_opps = {nm: OnnxSeatDriver(nm, name=nm) for nm in t13_opp_pool}

    candidates = {
        "exp100_cal_global_075": PolicySeatDriver(
            "exp100_cal_global_075",
            "idea012_wavefront",
            model=Idea012WavefrontPolicy(load_exp100_base_model(stay_logit_bias=-0.75), priority_mode="max_l").eval(),
        ),
        "margin_global_075": PolicySeatDriver(
            "margin_global_075",
            "idea012_wavefront",
            model=Idea012WavefrontPolicy(load_exp100_base_model(stay_logit_bias=-0.75), priority_mode="margin").eval(),
        ),
        "margin_tactical_cond_stay": PolicySeatDriver(
            "margin_tactical_cond_stay",
            "idea012_wavefront",
            model=Idea012WavefrontPolicy(
                load_exp100_base_model(stay_logit_bias=0.0),
                priority_mode="margin_tactical",
                w_hill_raze=6.0,
                w_combat=1.5,
                w_food=0.5,
                conditional_stay_bias=True,
                stay_bias_open=-0.85,
                stay_bias_combat=0.0,
            ).eval(),
        ),
        "margin_tactical_cond_mild": PolicySeatDriver(
            "margin_tactical_cond_mild",
            "idea012_wavefront",
            model=tactical_cond_model,
        ),
    }

    t13_results: dict[str, Any] = {}
    for c_name, drv in candidates.items():
        print(f"[EXP-124] 正在运行 T13 候选 {c_name} ({len(maps_2p)*2} 场)...", flush=True)
        match_specs = []
        for idx_m, (mid, mpath, _) in enumerate(maps_2p):
            seed_m = 20264400 + idx_m * 10
            opp_nm = t13_opp_pool[idx_m % len(t13_opp_pool)]
            for flip in (0, 1):
                s0, s1 = (c_name, opp_nm) if flip == 0 else (opp_nm, c_name)
                match_specs.append({
                    "id": f"t13-{c_name}-{mid}-f{flip}",
                    "map_id": mid,
                    "seed": seed_m,
                    "map": str(mpath),
                    "max_turns": 500,
                    "seats": [{"seat": 0, "label": s0}, {"seat": 1, "label": s1}],
                })
        all_t13_drivers = dict(t13_opps)
        all_t13_drivers[c_name] = drv
        t13_stats = evaluate_m67_m69_on_matches(
            bridge,
            match_specs=match_specs,
            drivers_by_label=all_t13_drivers,
            focal_label=c_name,
            max_m67_forks_per_match=8,
            seed=20261227,
        )
        t13_stats["passes_m36_hold_le_8pct"] = bool(t13_stats["m36_hold_rate"] <= 0.08)
        t13_stats["passes_m40_own_hill_le_5pct"] = bool(t13_stats["m40_own_hill_hold_rate"] <= 0.05)
        t13_results[c_name] = t13_stats

    # 若 idea012_exp124_tactical 通过 ONNX 检查，运行真实 tinybrains 同种子 H2H 对阵 exp100_cal
    h2h_vs_cal: dict[str, Any] = {"status": MISSING_VALUE}
    if onnx_metrics["ok"] and not onnx_metrics["certify_problems"]:
        all_2p = _load_maps_from_dir(live_dir, players_filter=2)
        exp100_cal_dir = resolve_model_dir("exp100_cal")
        h2h_rows = _build_same_seed_h2h_rows(
            all_2p,
            cand_dir=out_dir,
            base_dir=exp100_cal_dir,
            cand_label="idea012_exp124_tactical",
            base_label="exp100_cal",
            n_seeds=1,
            base_seed=20264500,
        )
        h2h_recs = run_tinybrains_matches_and_decode(
            h2h_rows,
            replays_dir=IDEA012_RUNS_DIR / "exp124_h2h_replays",
            max_turns=1000,
            workers=workers,
            bridge=bridge,
            reuse_existing=reuse_replays,
        )
        h2h_vs_cal = _summarize_tinybrains_h2h(h2h_recs, "idea012_exp124_tactical", "exp100_cal")

    out = {
        "exp": "EXP-124",
        "onnx_probe": onnx_metrics,
        "t13_comparison": t13_results,
        "same_seed_h2h_vs_exp100_cal": h2h_vs_cal,
    }
    _write_json(IDEA012_RUNS_DIR / "exp124_t13_conditional_stay.json", out)
    return out


def _t09_cell_worker(task: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    torch.set_num_threads(1)
    os.environ["TINYBRAINS_REGISTRY"] = resolve_registry_path()
    fam = str(task["fam"])
    am = str(task["am"])
    cell_label = f"{fam}__{am}"
    matrix_maps = [(str(m[0]), Path(m[1]), int(m[2])) for m in task["matrix_maps"]]
    opp_pool = list(task["opp_pool"])
    opp_drivers = {nm: OnnxSeatDriver(nm, name=nm) for nm in opp_pool}

    rounds = 0 if am == "arb_off" else 3
    detour = 0.0 if am == "arb_off" else 6.0
    prio_mode = "max_l" if am != "arb_margin" else "margin"
    if fam == "greedy_wavefront":
        drv = PolicySeatDriver(cell_label, "greedy_wavefront", arbitrate_rounds=rounds, stay_detour_bias=detour, priority_mode=prio_mode)
    elif fam == "exp085_fix":
        m085, _ = load_exp085_fix_model(arbitrate_rounds=rounds, stay_detour_bias=detour, priority_mode=prio_mode)
        drv = PolicySeatDriver(cell_label, "exp085_fix", model=m085, arbitrate_rounds=rounds, stay_detour_bias=detour, priority_mode=prio_mode)
    elif fam == "exp100_cal":
        base100 = load_exp100_base_model(stay_logit_bias=-0.75, arbitrate_rounds=rounds, stay_detour_bias=detour)
        pol = Idea012WavefrontPolicy(base100, priority_mode=prio_mode, arbitrate_rounds=rounds, stay_detour_bias=detour).eval()
        drv = PolicySeatDriver(cell_label, "idea012_wavefront", model=pol, arbitrate_rounds=rounds, stay_detour_bias=detour, priority_mode=prio_mode)
    else:
        raise ValueError(f"未知的 T09 策略族: {fam}")

    rows: list[dict[str, Any]] = []
    for idx_m, (mid, mpath, sc) in enumerate(matrix_maps):
        for t_idx in range(2):
            seed_m = 20265500 + idx_m * 100 + t_idx
            focal_seat = (idx_m + t_idx) % sc
            bg = [opp_pool[(idx_m + t_idx + k) % len(opp_pool)] for k in range(sc - 1)]
            lineup = list(bg)
            lineup.insert(focal_seat, cell_label)
            rows.append({
                "id": f"t09-{cell_label}-{mid}-t{t_idx}",
                "map_id": mid,
                "seed": seed_m,
                "map": str(mpath),
                "seats": [{"seat": si, "label": lb} for si, lb in enumerate(lineup)],
            })
    all_drivers = dict(opp_drivers)
    all_drivers[cell_label] = drv
    print(f"[EXP-125] 正在运行 T09 矩阵单元 {cell_label} ({len(rows)} 场)...", flush=True)
    with WasmBridge() as bridge:
        recs = run_wasm_match_suite(bridge, rows, all_drivers, max_turns=500)
    focal_seats = [next(s for s in r["seats"] if s["label"] == cell_label) for r in recs]
    by_seat_slices: dict[str, Any] = {}
    for sc_val in (2, 4, 6):
        sub = [next(s for s in r["seats"] if s["label"] == cell_label) for r in recs if r["players"] == sc_val]
        if sub:
            by_seat_slices[f"{sc_val}p"] = summarize_wasm_seat_metrics(sub)
    cell_sum = summarize_wasm_seat_metrics(focal_seats)
    cell_sum["by_seat"] = by_seat_slices
    return fam, am, cell_sum


def run_exp125(bridge: WasmBridge, workers: int = 2) -> dict[str, Any]:
    """EXP-125 (T09)：运行 greedy_wavefront / exp085_fix / exp100_cal × {arb_off, arb_max_l, arb_margin} 解耦矩阵。"""
    _ = bridge
    ood_dir = resolve_repo_asset("runs/eval_repro_audit/ood_maps")
    ood_maps = [m for m in _load_maps_from_dir(ood_dir) if m[2] in (2, 4, 6)]
    by_sc: dict[int, list[tuple[str, Path, int]]] = {2: [], 4: [], 6: []}
    for item in ood_maps:
        by_sc[item[2]].append(item)
    matrix_maps = by_sc[2][:3] + by_sc[4][:3] + by_sc[6][:3]

    opp_pool = ["exp083", "micro-bc", "nano-bc-max-r", "exp100_arb"]
    families = ("greedy_wavefront", "exp085_fix", "exp100_cal")
    arb_modes = ("arb_off", "arb_max_l", "arb_margin")

    tasks = [
        {
            "fam": fam,
            "am": am,
            "matrix_maps": [(mid, str(mpath), sc) for mid, mpath, sc in matrix_maps],
            "opp_pool": opp_pool,
        }
        for fam in families
        for am in arb_modes
    ]
    capped = max(1, min(2, int(workers)))
    matrix_results: dict[str, dict[str, Any]] = {f: {} for f in families}
    if capped == 1:
        for t in tasks:
            fam, am, csum = _t09_cell_worker(t)
            matrix_results[fam][am] = csum
    else:
        with ProcessPoolExecutor(max_workers=capped) as pool:
            for fam, am, csum in pool.map(_t09_cell_worker, tasks):
                matrix_results[fam][am] = csum

    # 计算每个主干族的仲裁独立净增益（arb_max_l - arb_off 与 arb_margin - arb_max_l）
    decoupling_deltas: dict[str, Any] = {}
    for fam in families:
        r_off = matrix_results[fam]["arb_off"]
        r_maxl = matrix_results[fam]["arb_max_l"]
        r_mrg = matrix_results[fam]["arb_margin"]
        decoupling_deltas[fam] = {
            "arb_max_l_minus_off_rank_pp": round(r_maxl["rank_pct"] - r_off["rank_pct"], 2),
            "arb_max_l_minus_off_coll_delta": round(r_maxl["m35_friendly_coll_ants_mean"] - r_off["m35_friendly_coll_ants_mean"], 3),
            "arb_margin_minus_max_l_rank_pp": round(r_mrg["rank_pct"] - r_maxl["rank_pct"], 2),
            "arb_margin_minus_max_l_kd_delta": round(r_mrg["m13_kd_ratio"] - r_maxl["m13_kd_ratio"], 3),
        }

    out = {
        "exp": "EXP-125",
        "maps_count": len(matrix_maps),
        "matrix_3x3": matrix_results,
        "decoupling_deltas": decoupling_deltas,
        "stage2_calibration": {
            "status": MISSING_VALUE,
            "cli_ready": True,
            "note": "Stage 1 冻结权重全套完成；若存在残余冲突差距，可使用 --stage stage2-collect 与 --stage stage2-train 在 GPU 上训练 41 参数 prio_head。",
        },
    }
    _write_json(IDEA012_RUNS_DIR / "exp125_t09_matrix.json", out)
    return out


def redecode_affected_reports(bridge: WasmBridge, h2h_seeds: int = 2, workers: int = 2) -> dict[str, Any]:
    """仅用修复后的 (owner, ant_id) 解码逻辑重解已有 EXP-122/EXP-124 tinybrains 回放并刷新汇总。"""
    live_dir = resolve_repo_asset("runs/eval_repro_audit/live_season_maps")
    maps_2p = _load_maps_from_dir(live_dir, players_filter=2)
    exp100_cal_dir = resolve_model_dir("exp100_cal")

    # 1) 重解 EXP-122 H2H 与 OOD 配对回放
    cand122_dir = MODELS_OUT_ROOT / "idea012_exp122_margin"
    h2h122_rows = _build_same_seed_h2h_rows(
        maps_2p,
        cand_dir=cand122_dir,
        base_dir=exp100_cal_dir,
        cand_label="idea012_exp122_margin",
        base_label="exp100_cal",
        n_seeds=h2h_seeds,
        base_seed=20261227,
    )
    h2h122_recs = run_tinybrains_matches_and_decode(
        h2h122_rows,
        replays_dir=IDEA012_RUNS_DIR / "exp122_h2h_replays",
        max_turns=1000,
        workers=workers,
        bridge=bridge,
        reuse_existing=True,
    )
    ood122_rows = _build_exp122_ood_rows(cand_dir=cand122_dir, exp100_cal_dir=exp100_cal_dir)
    ood122_recs = run_tinybrains_matches_and_decode(
        ood122_rows,
        replays_dir=IDEA012_RUNS_DIR / "exp122_ood_replays",
        max_turns=1000,
        workers=workers,
        bridge=bridge,
        reuse_existing=True,
    )
    p122 = IDEA012_RUNS_DIR / "exp122_full_eval.json"
    d122 = json.loads(p122.read_text(encoding="utf-8"))
    d122["same_seed_h2h_2p"] = _summarize_tinybrains_h2h(h2h122_recs, "idea012_exp122_margin", "exp100_cal")
    d122["ood_paired_eval"] = _summarize_exp122_ood_records(ood122_recs)
    _write_json(p122, d122)

    # 2) 重解 EXP-124 H2H 回放
    cand124_dir = MODELS_OUT_ROOT / "idea012_exp124_tactical"
    h2h124_rows = _build_same_seed_h2h_rows(
        maps_2p,
        cand_dir=cand124_dir,
        base_dir=exp100_cal_dir,
        cand_label="idea012_exp124_tactical",
        base_label="exp100_cal",
        n_seeds=1,
        base_seed=20264500,
    )
    h2h124_recs = run_tinybrains_matches_and_decode(
        h2h124_rows,
        replays_dir=IDEA012_RUNS_DIR / "exp124_h2h_replays",
        max_turns=1000,
        workers=workers,
        bridge=bridge,
        reuse_existing=True,
    )
    p124 = IDEA012_RUNS_DIR / "exp124_t13_conditional_stay.json"
    d124 = json.loads(p124.read_text(encoding="utf-8"))
    d124["same_seed_h2h_vs_exp100_cal"] = _summarize_tinybrains_h2h(h2h124_recs, "idea012_exp124_tactical", "exp100_cal")
    _write_json(p124, d124)

    return {
        "exp122_h2h_cand_post_blocked": d122["same_seed_h2h_2p"]["candidate"]["m36_post_arb_blocked_rate"],
        "exp122_h2h_base_post_blocked": d122["same_seed_h2h_2p"]["baseline"]["m36_post_arb_blocked_rate"],
        "exp122_ood_cand_post_blocked": d122["ood_paired_eval"]["candidate"]["m36_post_arb_blocked_rate"],
        "exp122_ood_base_post_blocked": d122["ood_paired_eval"]["baseline"]["m36_post_arb_blocked_rate"],
        "exp124_h2h_cand_post_blocked": d124["same_seed_h2h_vs_exp100_cal"]["candidate"]["m36_post_arb_blocked_rate"],
        "exp124_h2h_base_post_blocked": d124["same_seed_h2h_vs_exp100_cal"]["baseline"]["m36_post_arb_blocked_rate"],
    }


def run_stage2_collect(bridge: WasmBridge, max_pairs: int = 240, horizon: int = 4) -> dict[str, Any]:
    replays = _select_exp100_cal_replays(max_h2h=60, max_multiseat=16)
    pairs = collect_counterfactual_priority_pairs(bridge, replays, target_label="exp100_cal", horizon=horizon, max_pairs=max_pairs)
    out_path = IDEA012_RUNS_DIR / "stage2_cf_pairs.json"
    _write_json(out_path, {"pairs": pairs, "count": len(pairs), "horizon": horizon})
    return {"pairs_path": str(out_path), "count": len(pairs)}


def run_stage2_train(
    pairs_path: Path,
    epochs: int = 12,
    batch_size: int = 32,
    lr: float = 1e-3,
    device: str = "auto",
    use_flock: bool = True,
    lock_path: Path = LOCAL_GPU_LOCK_PATH,
) -> dict[str, Any]:
    with _shared_gpu_lock(use_flock=use_flock, lock_path=lock_path):
        doc = json.loads(pairs_path.read_text(encoding="utf-8"))
        pairs = doc["pairs"]
        out_pt = IDEA012_RUNS_DIR / "stage2_prio_cal" / "best.pt"
        res = train_priority_calibrator(
            pairs=pairs,
            out_weights=out_pt,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            device_str=device,
        )
        if res.get("status") == "trained":
            ckpt = torch.load(out_pt, map_location="cpu", weights_only=True)
            base = load_exp100_base_model()
            pol = Idea012WavefrontPolicy(base, priority_mode="margin_calibrated", use_prio_head=True).eval()
            assert pol.prio_head is not None
            pol.prio_head.load_state_dict(ckpt["prio_head"], strict=True)
            out_dir = MODELS_OUT_ROOT / "idea012_stage2_calibrated"
            res["onnx_probe"] = export_and_probe_onnx(
                pol,
                out_dir=out_dir,
                method="EXP-125 Stage 2: counterfactual pairwise calibrated 1x1 prio_head on frozen exp100_cal",
                strict_certify=True,
            )
        _write_json(IDEA012_RUNS_DIR / "stage2_train_summary.json", res)
        return res


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="IDEA-012 冻结权重仲裁实验套件与 Stage 2 反事实校准 CLI")
    ap.add_argument(
        "--stage",
        default="all",
        choices=("all", "exp120", "exp121", "exp122", "exp123", "exp124", "exp125", "redecode", "summary", "stage2-collect", "stage2-train"),
    )
    ap.add_argument("--workers", type=int, default=2, help="CPU 子进程并行数（强制上限 <= 2）")
    ap.add_argument("--h2h-seeds", type=int, default=2, help="EXP-122 同种子 H2H 每张图随机种子数")
    ap.add_argument("--max-forks", type=int, default=36, help="EXP-122 T07 分叉样本数")
    ap.add_argument("--max-h2h-replays", type=int, default=24)
    ap.add_argument("--max-ms-replays", type=int, default=8)
    ap.add_argument("--cf-pairs", type=int, default=240)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-flock", action="store_true", help="跳过本地共享 GPU 文件锁（用于 4090 独占并发槽位）")
    ap.add_argument("--reuse-replays", action="store_true", help="复用已有 tinybrains 回放仅重做解码统计")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    torch.set_num_threads(1)
    os.environ["TINYBRAINS_REGISTRY"] = resolve_registry_path()
    IDEA012_TMP_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(IDEA012_TMP_DIR)
    if args.stage in ("stage2-train", "stage2-collect"):
        cur_conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "").strip()
        if "expandable_segments:True" not in cur_conf:
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = f"{cur_conf},expandable_segments:True" if cur_conf else "expandable_segments:True"
    workers = max(1, min(2, int(args.workers)))

    with WasmBridge() as bridge:
        if args.stage == "exp120":
            res = run_exp120(bridge, max_h2h=args.max_h2h_replays, max_multiseat=args.max_ms_replays)
            print(json.dumps({k: v for k, v in res.items() if k != "conflict_samples"}, indent=2, ensure_ascii=False))
            return
        if args.stage == "exp121":
            p120 = IDEA012_RUNS_DIR / "exp120_t10_audit.json"
            a120 = json.loads(p120.read_text(encoding="utf-8")) if p120.exists() else None
            print(json.dumps(run_exp121(a120), indent=2, ensure_ascii=False))
            return
        if args.stage == "exp122":
            p120 = IDEA012_RUNS_DIR / "exp120_t10_audit.json"
            a120 = json.loads(p120.read_text(encoding="utf-8")) if p120.exists() else run_exp120(bridge, args.max_h2h_replays, args.max_ms_replays)
            print(json.dumps(run_exp122(bridge, a120, h2h_seeds=args.h2h_seeds, max_forks=args.max_forks, workers=workers), indent=2, ensure_ascii=False))
            return
        if args.stage == "exp123":
            print(json.dumps(run_exp123(bridge), indent=2, ensure_ascii=False))
            return
        if args.stage == "exp124":
            print(json.dumps(run_exp124(bridge, workers=workers, reuse_replays=args.reuse_replays), indent=2, ensure_ascii=False))
            return
        if args.stage == "exp125":
            print(json.dumps(run_exp125(bridge, workers=workers), indent=2, ensure_ascii=False))
            return
        if args.stage == "redecode":
            print(json.dumps(redecode_affected_reports(bridge, h2h_seeds=args.h2h_seeds, workers=workers), indent=2, ensure_ascii=False))
            return
        if args.stage == "summary":
            r120 = json.loads((IDEA012_RUNS_DIR / "exp120_t10_audit.json").read_text(encoding="utf-8"))
            r121 = json.loads((IDEA012_RUNS_DIR / "exp121_softmax_probe.json").read_text(encoding="utf-8"))
            r122 = json.loads((IDEA012_RUNS_DIR / "exp122_full_eval.json").read_text(encoding="utf-8"))
            r123 = json.loads((IDEA012_RUNS_DIR / "exp123_wait_ablation.json").read_text(encoding="utf-8"))
            r124 = json.loads((IDEA012_RUNS_DIR / "exp124_t13_conditional_stay.json").read_text(encoding="utf-8"))
            r125 = json.loads((IDEA012_RUNS_DIR / "exp125_t09_matrix.json").read_text(encoding="utf-8"))
            suite_summary = {
                "engine_digest": EXPECTED_ENGINE_DIGEST,
                "exp120": {k: v for k, v in r120.items() if k != "conflict_samples"},
                "exp121": r121,
                "exp122": r122,
                "exp123": r123,
                "exp124": r124,
                "exp125": r125,
            }
            _write_json(IDEA012_RUNS_DIR / "suite_summary.json", suite_summary)
            print(f"已汇总写入: {IDEA012_RUNS_DIR / 'suite_summary.json'}")
            return
        if args.stage == "stage2-collect":
            print(json.dumps(run_stage2_collect(bridge, max_pairs=args.cf_pairs), indent=2, ensure_ascii=False))
            return
        if args.stage == "stage2-train":
            p_cf = IDEA012_RUNS_DIR / "stage2_cf_pairs.json"
            if not p_cf.exists():
                run_stage2_collect(bridge, max_pairs=args.cf_pairs)
            print(json.dumps(run_stage2_train(
                p_cf,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                device=args.device,
                use_flock=not args.no_flock,
            ), indent=2, ensure_ascii=False))
            return

        # 执行完整 Stage 1 冻结权重实验队列（EXP-120 .. EXP-125）
        t0 = time.monotonic()
        r120 = run_exp120(bridge, max_h2h=args.max_h2h_replays, max_multiseat=args.max_ms_replays)
        r121 = run_exp121(r120)
        r122 = run_exp122(bridge, r120, h2h_seeds=args.h2h_seeds, max_forks=args.max_forks, workers=workers)
        r123 = run_exp123(bridge)
        r124 = run_exp124(bridge, workers=workers)
        r125 = run_exp125(bridge, workers=workers)
        suite_summary = {
            "engine_digest": EXPECTED_ENGINE_DIGEST,
            "wall_clock_seconds": round(time.monotonic() - t0, 1),
            "exp120": {k: v for k, v in r120.items() if k != "conflict_samples"},
            "exp121": r121,
            "exp122": r122,
            "exp123": r123,
            "exp124": r124,
            "exp125": r125,
        }
        _write_json(IDEA012_RUNS_DIR / "suite_summary.json", suite_summary)
        print(f"IDEA-012 完整冻结权重实验套件完成 ({suite_summary['wall_clock_seconds']}s) -> {IDEA012_RUNS_DIR / 'suite_summary.json'}")


if __name__ == "__main__":
    main(sys.argv[1:])
