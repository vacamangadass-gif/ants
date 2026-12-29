# Phase 0 零重新训练诊断套件（T01 基线核查、T02 同种子换座 H2H、T03 6负1平配对归因、T04 主动摧毁与孤存尾账分离）。

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

TOOLS_DIR = Path(__file__).resolve().parent
ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import eval_antisat
import eval_live_suite
import metrics_m81
from tb_baselines import nets
from tb_baselines.planes import MOVES, encode

CLI = os.environ.get("TINYBRAINS") or shutil.which("tinybrains") or "/home/linuxbrew/.linuxbrew/bin/tinybrains"
DEFAULT_REGISTRY = os.environ.get("TINYBRAINS_REGISTRY") or str((ROOT / "baselines" / "games.toml").resolve())
EXPECTED_ENGINE_DIGEST = "sha256:819166e7918117a1cbbd67dc042e7368a076a2dd45cea5122683983912d591e1"


def _run_cmd(cmd: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, env=env)


def _sha256_file(path: Path) -> str:
    return f"sha256:{hashlib.sha256(path.read_bytes()).hexdigest()}"


def _tinybrains_env(registry: str = DEFAULT_REGISTRY) -> dict[str, str]:
    env = os.environ.copy()
    env["TINYBRAINS_REGISTRY"] = registry
    return env


def run_t01_baseline_manifest(
    out_path: Path = ROOT / "runs" / "phase0_diag" / "t01_baseline_manifest.json",
    registry: str = DEFAULT_REGISTRY,
) -> dict[str, Any]:
    env = _tinybrains_env(registry)

    # 1. 确定性门禁 ./tools/deny.sh
    deny_res = _run_cmd([str(ROOT / "tools" / "deny.sh")])
    if deny_res.returncode != 0:
        raise RuntimeError(f"./tools/deny.sh 执行失败:\n{deny_res.stderr or deny_res.stdout}")

    # 2. 引擎 Wasm 摘要校验
    wasm_path = ROOT / "dist" / "tb-ants.wasm"
    if not wasm_path.is_file():
        raise FileNotFoundError(f"未找到 Wasm 引擎: {wasm_path}")
    actual_digest = _sha256_file(wasm_path)
    if actual_digest != EXPECTED_ENGINE_DIGEST:
        raise RuntimeError(f"engine_digest 不匹配: 期望 {EXPECTED_ENGINE_DIGEST}, 实际 {actual_digest}")

    tb_ver = _run_cmd([CLI, "--version"], env=env)
    tb_games = _run_cmd([CLI, "games"], env=env)

    # 3. Git 分支与提交锚点
    git_branch = _run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"]).stdout.strip()
    git_commit = _run_cmd(["git", "rev-parse", "HEAD"]).stdout.strip()

    # 4. tinybrains check --json 核验四大基线构件
    baseline_models = ("exp100_cal", "exp101_cal", "exp100_arb", "exp085_fix")
    model_checks: dict[str, Any] = {}
    for m_name in baseline_models:
        m_dir = ROOT / "models" / m_name
        weights = m_dir / "model.onnx"
        manifest = m_dir / "manifest.json"
        if not weights.is_file() or not manifest.is_file():
            raise FileNotFoundError(f"模型文件缺失: {m_dir}")
        chk_res = _run_cmd(
            [
                CLI, "check", str(weights), str(manifest),
                "--memory-flat-bytes", "102400",
                "--memory-cell-bytes", "1",
                "--json",
            ],
            env=env,
        )
        if chk_res.returncode != 0 or not chk_res.stdout.strip():
            raise RuntimeError(f"tinybrains check 失败 ({m_name}):\n{chk_res.stderr or chk_res.stdout}")
        said = json.loads(chk_res.stdout)
        mem = said.get("memory") or {}
        rt = mem.get("round_trip") or {}
        rt_failed = int(rt.get("failed", 0)) if rt else 0
        probe_ms = float((said.get("probe") or {}).get("median_ms", 0.0))
        model_checks[m_name] = {
            "ok": bool(said.get("ok")),
            "reason": said.get("reason") if said.get("reason") is not None else metrics_m81.MISSING,
            "engine_digest": said.get("engine_digest"),
            "weights_hash": said.get("weights_hash"),
            "manifest_hash": said.get("manifest_hash"),
            "size_metric_bytes": int(said["size_metric_bytes"]),
            "ops_max": int(said["ops_max"]),
            "nodes": int((said.get("graph") or {}).get("nodes", 0)),
            "parameters": int((said.get("graph") or {}).get("parameters", 0)),
            "opset": int((said.get("graph") or {}).get("opset", 0)),
            "op_not_allowed": (said.get("surface") or {}).get("op_not_allowed", []),
            "probe_median_ms": round(probe_ms, 4),
            "cell_bytes": mem.get("cell_bytes", metrics_m81.MISSING),
            "bytes_at_max": mem.get("bytes_at_max", metrics_m81.MISSING),
            "memory_verdict": mem.get("verdict") if mem.get("verdict") is not None else "PASS",
            "round_trip_checked": int(rt.get("checked", 0)),
            "round_trip_failed": rt_failed,
        }
        if not model_checks[m_name]["ok"] or rt_failed != 0:
            raise RuntimeError(f"模型 {m_name} 未通过 tinybrains check 门禁: {model_checks[m_name]}")

    # 5. 76 张线上赛季棋盘完整性与引擎校验
    live_dir = ROOT / "runs" / "eval_repro_audit" / "live_season_maps"
    map_files = sorted(p for p in live_dir.glob("*.json") if not p.name.startswith("_"))
    if len(map_files) != 76:
        raise RuntimeError(f"预期 76 张线上棋盘，实际找到 {len(map_files)} 张")

    maps_chk = _run_cmd([CLI, "maps", "check", *[str(p) for p in map_files]], env=env)
    if maps_chk.returncode != 0:
        raise RuntimeError(f"tinybrains maps check 失败:\n{maps_chk.stderr or maps_chk.stdout}")

    seat_counts = Counter()
    shape_counts = Counter()
    terrain_counts = Counter()
    map_entries: list[dict[str, Any]] = []
    for p in map_files:
        obj = json.loads(p.read_text(encoding="utf-8"))
        mid = str(obj.get("id") or p.stem)
        players = int(obj["players"])
        rows, cols = int(obj["rows"]), int(obj["cols"])
        hps = len(obj["hills"]) // players
        shape = "square" if rows == cols else "rect"
        terrain = eval_live_suite.infer_terrain_family(mid)
        seat_counts[f"{players}p"] += 1
        shape_counts[shape] += 1
        terrain_counts[terrain] += 1
        map_entries.append({
            "map_id": mid,
            "players": players,
            "rows": rows,
            "cols": cols,
            "hills_per_seat": hps,
            "terrain": terrain,
            "shape": shape,
            "sha256": _sha256_file(p),
            "iso_hash": eval_antisat.topological_isomorphism_hash(obj),
        })

    manifest_out = {
        "task": "T01",
        "deny_sh": {"ok": True, "stdout": deny_res.stdout.strip()},
        "engine": {
            "wasm_path": str(wasm_path),
            "engine_digest": actual_digest,
            "expected_digest": EXPECTED_ENGINE_DIGEST,
            "match": actual_digest == EXPECTED_ENGINE_DIGEST,
        },
        "tinybrains": {
            "binary": CLI,
            "version": tb_ver.stdout.strip(),
            "games_output": tb_games.stdout.strip(),
        },
        "git": {
            "branch": git_branch,
            "commit": git_commit,
        },
        "models": model_checks,
        "live_season_maps": {
            "dir": str(live_dir),
            "count": len(map_entries),
            "by_seat": dict(sorted(seat_counts.items())),
            "by_shape": dict(sorted(shape_counts.items())),
            "by_terrain": dict(sorted(terrain_counts.items())),
            "tinybrains_maps_check_ok": True,
            "maps": map_entries,
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest_out


def run_t02_same_seed_h2h(
    out_dir: Path = ROOT / "runs" / "phase0_diag",
    workers: int = 2,
    max_turns: int = 1000,
    base_seed: int = 20261227,
    seeds_per_map: int = 2,
    registry: str = DEFAULT_REGISTRY,
) -> dict[str, Any]:
    live_dir = ROOT / "runs" / "eval_repro_audit" / "live_season_maps"
    models_root = ROOT / "models"
    cache_dir = out_dir / "tmp" / "t02_board_cache"
    boards = eval_live_suite.load_board_catalog(live_dir, cache_dir=cache_dir)
    boards_2p = [b for b in boards if b.players == 2]

    m_100_cal = eval_live_suite.load_model_spec(models_root / "exp100_cal")
    m_101_cal = eval_live_suite.load_model_spec(models_root / "exp101_cal")
    m_100_arb = eval_live_suite.load_model_spec(models_root / "exp100_arb")

    pairs = [
        ("exp101_cal_vs_exp100_cal", m_101_cal, m_100_cal),
        ("exp100_cal_vs_exp100_arb", m_100_cal, m_100_arb),
    ]

    all_rows: list[dict[str, Any]] = []
    pair_meta: list[dict[str, Any]] = []
    for p_idx, (pair_name, focal, opp) in enumerate(pairs):
        for idx_m, bm in enumerate(boards_2p):
            for s_idx in range(seeds_per_map):
                match_seed = base_seed + p_idx * 50_000 + idx_m * 100 + s_idx * 10
                for flip in (0, 1):
                    first, second = (focal, opp) if flip == 0 else (opp, focal)
                    mid = f"t02-{pair_name}-{bm.map_id}-s{s_idx}-f{flip}"
                    all_rows.append({
                        "id": mid,
                        "seed": match_seed,
                        "map": str(bm.path),
                        "seat_count": 2,
                        "seats": [first.seat(0), second.seat(1)],
                    })
                    pair_meta.append({
                        "match_id": mid,
                        "pair_name": pair_name,
                        "focal_model": focal.name,
                        "opp_model": opp.name,
                        "focal_seat": flip,
                        "opp_seat": 1 - flip,
                        "map_id": bm.map_id,
                        "terrain": bm.terrain,
                        "hills_per_seat": bm.hills_per_seat,
                        "seed_idx": s_idx,
                        "seed": match_seed,
                        "flip": flip,
                    })

    replays_dir = out_dir / "t02_replays"
    if replays_dir.exists():
        shutil.rmtree(replays_dir)
    elapsed = eval_antisat.run_matches_capped(
        all_rows,
        replays_dir=replays_dir,
        max_turns=max_turns,
        workers=workers,
        registry=registry,
    )

    replay_paths = [replays_dir / f"{r['id']}.json" for r in all_rows]
    decoded = metrics_m81.decode_replays_wasm(replay_paths, mode="full", chunk_size=40)
    analyzed_by_mid = {}
    l2_records: list[dict[str, Any]] = []
    l3_rows: list[dict[str, Any]] = []
    l4_rows: list[dict[str, Any]] = []
    l5_rows: list[dict[str, Any]] = []

    for item in decoded:
        rep, frames = item["replay"], item["frames"]
        res = metrics_m81.analyze_replay_three_stage(rep, frames, raw_traces=None)
        mid = str(rep["match_id"])
        analyzed_by_mid[mid] = res
        l2_records.append({
            "suite_id": "T02_same_seed_h2h",
            "match_id": mid,
            "map_id": res["map_id"],
            "seed": res["seed"],
            "turns": res["turns"],
            "max_turns": res["max_turns"],
            "reason": res["reason"],
            "engine_digest": res["engine_digest"],
            "ranks": rep.get("engine_ranks", []),
            "scores": rep.get("scores", []),
        })
        l3_rows.extend(res["l3_turns"])
        l4_rows.extend(res["l4_intents"])
        l5_rows.extend(res["l5_events"])

    pair_summaries: dict[str, Any] = {}
    p_vals_for_holm: dict[str, float] = {}
    for pair_name, focal, opp in pairs:
        sub = [mt for mt in pair_meta if mt["pair_name"] == pair_name]
        # 校验同种子配对不变量
        by_map_seed: dict[tuple[str, int], dict[int, int]] = defaultdict(dict)
        focal_seats: list[dict[str, Any]] = []
        opp_seats: list[dict[str, Any]] = []
        focal_by_map: dict[str, list[float]] = defaultdict(list)
        opp_by_map: dict[str, list[float]] = defaultdict(list)
        families_by_map: dict[str, str] = {}
        flip_rates: dict[int, list[float]] = {0: [], 1: []}

        wins = draws = losses = 0
        for mt in sub:
            by_map_seed[(mt["map_id"], mt["seed_idx"])][mt["flip"]] = int(mt["seed"])
            an = analyzed_by_mid[mt["match_id"]]
            fs = dict(an["per_seat"][mt["focal_seat"]])
            os_seat = dict(an["per_seat"][mt["opp_seat"]])
            fs.update({
                "map_id": mt["map_id"],
                "players": 2,
                "hills_per_seat": mt["hills_per_seat"],
                "match_turns": an["turns"],
                "is_h2h": True,
                "flip": mt["flip"],
                "score_margin": int(fs["score"]) - int(os_seat["score"]),
                "opponent_family": opp.name,
            })
            os_seat.update({
                "map_id": mt["map_id"],
                "players": 2,
                "hills_per_seat": mt["hills_per_seat"],
                "match_turns": an["turns"],
                "is_h2h": True,
                "flip": 1 - mt["flip"],
                "score_margin": int(os_seat["score"]) - int(fs["score"]),
                "opponent_family": focal.name,
            })
            focal_seats.append(fs)
            opp_seats.append(os_seat)
            focal_by_map[mt["map_id"]].append(float(fs["rank_pct"]))
            opp_by_map[mt["map_id"]].append(float(os_seat["rank_pct"]))
            families_by_map[mt["map_id"]] = mt["terrain"]
            flip_rates[mt["flip"]].append(float(fs["rank_pct"]))
            if fs["won"]:
                wins += 1
            elif fs["drawn"]:
                draws += 1
            else:
                losses += 1

        for key_ms, fl in by_map_seed.items():
            if set(fl.keys()) != {0, 1} or fl[0] != fl[1]:
                raise AssertionError(f"T02 同种子配对校验失败 {pair_name} {key_ms}: {fl}")

        boot_delta = metrics_m81.paired_map_clustered_bootstrap_ci(focal_by_map, opp_by_map, n_boot=10_000, seed=base_seed)
        lofo = metrics_m81.leave_one_family_out(
            {m: float(np.mean(focal_by_map[m])) - float(np.mean(opp_by_map[m])) for m in focal_by_map},
            families_by_map,
        )
        p_vals_for_holm[pair_name] = float(boot_delta["p_value_two_sided"])
        focal_m81 = metrics_m81.compute_m81_from_analyzed_seats(focal_seats, [])
        opp_m81 = metrics_m81.compute_m81_from_analyzed_seats(opp_seats, [])

        pair_summaries[pair_name] = {
            "focal": focal.name,
            "opponent": opp.name,
            "matches": len(sub),
            "same_seed_verified_pairs": len(by_map_seed),
            "wdl": {"wins": wins, "draws": draws, "losses": losses},
            "score_rate_pct": round(100.0 * (wins + 0.5 * draws) / max(1, len(sub)), 4),
            "flip0_score_rate_pct": round(100.0 * float(np.mean(flip_rates[0])), 4),
            "flip1_score_rate_pct": round(100.0 * float(np.mean(flip_rates[1])), 4),
            "seat_flip_asymmetry_m06_pp": round(100.0 * abs(float(np.mean(flip_rates[0])) - float(np.mean(flip_rates[1]))), 4),
            "paired_map_bootstrap_delta": boot_delta,
            "leave_one_family_out": lofo,
            "focal_active_razes_m11": focal_m81["M11"],
            "focal_lone_survivor_m14": focal_m81["M14"],
            "opp_active_razes_m11": opp_m81["M11"],
            "opp_lone_survivor_m14": opp_m81["M14"],
            "focal_m81": focal_m81,
            "opp_m81": opp_m81,
        }

    holm = metrics_m81.holm_bonferroni(p_vals_for_holm, alpha=0.05)
    telemetry_dir = out_dir / "t02_telemetry"
    metrics_m81.write_l1_suite_report(
        telemetry_dir / "suite_report.json",
        {
            "suite_id": "T02_same_seed_h2h",
            "maps_hash": _sha256_file(live_dir / "_index.json") if (live_dir / "_index.json").is_file() else metrics_m81.MISSING,
            "seat_weights": metrics_m81.LIVE_SEAT_WEIGHTS,
            "seed_base": base_seed,
            "opponents": ["exp100_cal", "exp101_cal", "exp100_arb"],
            "gate_thresholds": {"max_turns": max_turns, "bootstrap_n": 10_000},
        },
    )
    metrics_m81.write_l2_match_records(telemetry_dir / "matches_l2.json", l2_records)
    metrics_m81.write_l3_turn_telemetry_gz(telemetry_dir / "turn_telemetry.jsonl.gz", l3_rows)
    metrics_m81.write_l4_intent_traces_gz(telemetry_dir / "intent_traces.jsonl.gz", l4_rows)
    metrics_m81.write_l5_events_audit_gz(telemetry_dir / "events_audit.jsonl.gz", l5_rows)

    summary = {
        "task": "T02",
        "total_matches": len(all_rows),
        "wall_clock_seconds": round(elapsed, 2),
        "holm_bonferroni": holm,
        "pairs": pair_summaries,
    }
    out_file = out_dir / "t02_same_seed_h2h.json"
    out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def _run_whitebox_replay_trace(
    replay: dict[str, Any],
    frames: list[dict[str, Any]],
    seat: int,
    model_cal: torch.nn.Module,
    model_uncal: torch.nn.Module,
    model_no_detour: torch.nn.Module,
) -> dict[str, Any]:
    torch.set_num_threads(1)
    obs_seq = metrics_m81.reconstruct_observation_sequence(replay, frames, seat=seat)
    h, w = int(frames[0]["size"][0]), int(frames[0]["size"][1])
    mem = torch.zeros((1, 6, h, w), dtype=torch.int8)

    raw_traces: dict[tuple[int, int], list[dict[str, Any]]] = {}
    stay_bias_flips = 0
    detour_flips = 0
    arb_flips = 0
    total_decisions = 0
    ghost_hill_turns = 0
    ghost_food_turns = 0
    ghost_hill_cells_total = 0
    per_turn_wavefront: list[dict[str, Any]] = []

    deltas = replay.get("deltas") or []
    for t in range(min(len(obs_seq), len(deltas))):
        obs = obs_seq[t]
        board_np = encode(obs)
        board_t = torch.from_numpy(board_np)
        with torch.no_grad():
            raw_cal, mem_next = model_cal.forward_raw(board_t, mem)
            if obs["mine"]:
                raw_uncal = raw_cal.clone()
                raw_uncal[:, 4] += 0.75
                arb_cal = nets.arbitrate_policy_logits(raw_cal, board_t, rounds=3, stay_detour_bias=6.0)
                arb_uncal = nets.arbitrate_policy_logits(raw_uncal, board_t, rounds=3, stay_detour_bias=6.0)
                arb_nodetour = nets.arbitrate_policy_logits(raw_cal, board_t, rounds=3, stay_detour_bias=0.0)
            else:
                arb_cal = raw_cal
                arb_uncal = raw_cal
                arb_nodetour = raw_cal

        # 检查波前记忆残留（确认消失后 anchor 为 0 但 phi_hill_foe 或 phi_food 仍大于 0）
        hill_foe_anchor = mem_next[0, 1].numpy()
        food_anchor = mem_next[0, 0].numpy()
        phi_hill = mem_next[0, 3].numpy()
        phi_food = mem_next[0, 4].numpy()
        ghost_h_cells = int(((hill_foe_anchor == 0) & (phi_hill > 0)).sum())
        ghost_f_cells = int(((food_anchor == 0) & (phi_food > 0)).sum())
        if ghost_h_cells > 0:
            ghost_hill_turns += 1
            ghost_hill_cells_total += ghost_h_cells
        if ghost_f_cells > 0:
            ghost_food_turns += 1

        trace_list: list[dict[str, Any]] = []
        exec_str = deltas[t]["a"][seat] if seat < len(deltas[t]["a"]) else ""
        for idx_a, (r, c) in enumerate(obs["mine"]):
            raw_vec = raw_cal[0, :, r, c].tolist()
            raw_idx = int(np.argmax(raw_vec))
            cal_idx = int(torch.argmax(arb_cal[0, :, r, c]).item())
            uncal_idx = int(torch.argmax(arb_uncal[0, :, r, c]).item())
            nodet_idx = int(torch.argmax(arb_nodetour[0, :, r, c]).item())
            exec_ch = exec_str[idx_a] if idx_a < len(exec_str) else MOVES[cal_idx]

            total_decisions += 1
            if MOVES[raw_idx] != exec_ch:
                arb_flips += 1
            if cal_idx != uncal_idx:
                stay_bias_flips += 1
            if cal_idx != nodet_idx:
                detour_flips += 1

            trace_list.append({
                "ant_id": obs["ids"][idx_a],
                "raw_logits": [round(float(v), 5) for v in raw_vec],
                "raw_argmax": MOVES[raw_idx],
                "masked_order": MOVES[raw_idx],
                "exec_order": exec_ch,
            })
        raw_traces[(t, seat)] = trace_list
        per_turn_wavefront.append({
            "turn": t,
            "ghost_hill_cells": ghost_h_cells,
            "ghost_food_cells": ghost_f_cells,
        })
        mem = mem_next

    return {
        "raw_traces": raw_traces,
        "total_decisions": total_decisions,
        "arb_flips": arb_flips,
        "stay_bias_flips": stay_bias_flips,
        "detour_flips": detour_flips,
        "ghost_hill_turns": ghost_hill_turns,
        "ghost_food_turns": ghost_food_turns,
        "ghost_hill_cells_mean": round(ghost_hill_cells_total / max(1, len(per_turn_wavefront)), 2),
    }


def _load_exp100_cal_variants() -> tuple[torch.nn.Module, torch.nn.Module, torch.nn.Module]:
    ckpt = torch.load(ROOT / "runs" / "exp100" / "k4" / "best.pt", map_location="cpu", weights_only=True)

    def _build(detour: float, stay_bias: float) -> torch.nn.Module:
        m = nets.build(ckpt["spec"], memory="wavefront").eval()
        m.arbitrate_rounds = 3
        m.stay_detour_bias = float(detour)
        m.load_state_dict(ckpt["trunk"])
        if stay_bias != 0.0:
            with torch.no_grad():
                m.trunk.head.bias[4] += float(stay_bias)
        return m

    return _build(6.0, -0.75), _build(6.0, 0.0), _build(0.0, -0.75)


def _find_winning_counterpart(
    loss_file: Path,
    replays_dir: Path,
) -> Path:
    name = loss_file.name
    # 先寻找同图对偶席位（f0 <-> f1）中 exp100_cal 胜出的回放
    opp_flip = name.replace("-f0.json", "-f1.json") if "-f0.json" in name else name.replace("-f1.json", "-f0.json")
    cand1 = replays_dir / opp_flip
    if cand1.is_file():
        d = json.loads(cand1.read_text(encoding="utf-8"))
        cal_seat = 0 if "-f0.json" in opp_flip else 1
        if int(d["engine_ranks"][cal_seat]) == 1 and d["engine_ranks"][0] != d["engine_ranks"][1]:
            return cand1

    # 若对偶席位也非胜局（如 mediumwide-cave-2p-2h），选取同图配对或 exp101_cal 胜局对照
    map_id = json.loads(loss_file.read_text(encoding="utf-8"))["map_id"]
    for p in sorted(replays_dir.glob(f"*{map_id}*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        for idx_s, s_info in enumerate(d.get("seats") or []):
            if s_info.get("label") in ("exp100_cal", "exp101_cal") and int(d["engine_ranks"][idx_s]) == 1:
                if len(set(d["engine_ranks"])) > 1:
                    return p
    raise FileNotFoundError(f"未找到 {loss_file.name} 对应的胜方对照回放")


def run_t03_loss_draw_attribution(
    out_dir: Path = ROOT / "runs" / "phase0_diag",
    replays_dir: Path = ROOT / "runs" / "exp101" / "live76_cal_vs_100arb_replays",
) -> dict[str, Any]:
    target_files = [
        p for p in sorted(replays_dir.glob("h2h-2p-*-exp100_cal-vs-exp100_arb-*.json"))
    ]
    model_cal, model_uncal, model_no_detour = _load_exp100_cal_variants()

    non_win_cases: list[dict[str, Any]] = []
    l3_all: list[dict[str, Any]] = []
    l4_all: list[dict[str, Any]] = []
    l5_all: list[dict[str, Any]] = []
    cause_counts = Counter()
    affected_maps: set[str] = set()

    for p in target_files:
        raw_meta = json.loads(p.read_text(encoding="utf-8"))
        cal_seat = next(int(s["seat"]) for s in raw_meta["seats"] if s["label"] == "exp100_cal")
        ranks = raw_meta["engine_ranks"]
        is_draw = (ranks[0] == ranks[1])
        is_loss = (int(ranks[cal_seat]) > min(int(r) for r in ranks))
        if not (is_loss or is_draw):
            continue

        affected_maps.add(str(raw_meta["map_id"]))
        counterpart_path = _find_winning_counterpart(p, replays_dir)
        cp_meta = json.loads(counterpart_path.read_text(encoding="utf-8"))
        cp_seat = next(
            int(s["seat"]) for s in cp_meta["seats"]
            if s["label"] in ("exp100_cal", "exp101_cal")
        )

        # 解码负局/平局与胜方对照全部 Wasm 帧并叠加三段白盒追踪
        rep_loss, fr_loss = metrics_m81.decode_single_replay_wasm(p)
        rep_win, fr_win = metrics_m81.decode_single_replay_wasm(counterpart_path)

        wb_loss = _run_whitebox_replay_trace(rep_loss, fr_loss, cal_seat, model_cal, model_uncal, model_no_detour)
        wb_win = _run_whitebox_replay_trace(rep_win, fr_win, cp_seat, model_cal, model_uncal, model_no_detour)

        an_loss = metrics_m81.analyze_replay_three_stage(rep_loss, fr_loss, raw_traces=wb_loss["raw_traces"])
        an_win = metrics_m81.analyze_replay_three_stage(rep_win, fr_win, raw_traces=wb_win["raw_traces"])
        l3_all.extend(an_loss["l3_turns"])
        l4_all.extend(an_loss["l4_intents"])
        l5_all.extend(an_loss["l5_events"])

        sl = an_loss["per_seat"][cal_seat]
        sw = an_win["per_seat"][cp_seat]

        # 逐因归类：无守卫被偷家 / 早期失利(<=65回合) / 战损劣势(K/D<0.9) / 高震荡拖平 / STAY偏置与波前残余
        primary_causes: list[str] = []
        if is_draw:
            primary_causes.append("draw_stalemate_1000t")
        if sl["unguarded_hill_losses"] > 0:
            primary_causes.append("unguarded_hill_loss")
        if sl["first_active_lost_turn"] != metrics_m81.MISSING and int(sl["first_active_lost_turn"]) <= 65:
            primary_causes.append("early_rush_hill_loss")
        if sl["kd_ratio"] < 0.90:
            primary_causes.append("combat_kd_deficit")
        if sl["osc2_rate"] > 0.22:
            primary_causes.append("high_osc2_oscillation")
        if wb_loss["ghost_hill_turns"] > 0:
            primary_causes.append("wavefront_ghost_residual")
        if wb_loss["stay_bias_flips"] > 0:
            primary_causes.append("stay_bias_calibration_flip")
        if not primary_causes:
            primary_causes.append("timing_or_arbitration_drift")

        for c in primary_causes:
            cause_counts[c] += 1

        non_win_cases.append({
            "match_id": rep_loss["match_id"],
            "map_id": rep_loss["map_id"],
            "outcome": "draw" if is_draw else "loss",
            "cal_seat": cal_seat,
            "turns": rep_loss["turns"],
            "reason": rep_loss["reason"],
            "scores": rep_loss["scores"],
            "counterpart_match_id": rep_win["match_id"],
            "counterpart_label": cp_meta["seats"][cp_seat]["label"],
            "counterpart_seat": cp_seat,
            "counterpart_turns": rep_win["turns"],
            "primary_causes": primary_causes,
            "loss_metrics": {
                "active_razes_m11": sl["active_hills_razed_m11"],
                "lone_survivor_m14": sl["lone_survivor_hills_credited_m14"],
                "hills_lost_m12": sl["hills_lost_m12"],
                "unguarded_hill_losses": sl["unguarded_hill_losses"],
                "first_lost_turn": sl["first_active_lost_turn"],
                "kd_ratio": sl["kd_ratio"],
                "ants_spawned": sl["ants_spawned"],
                "peak_ants": sl["peak_ants"],
                "osc2_rate": sl["osc2_rate"],
                "hold_rate": sl["hold_rate"],
                "raw_blocked_rate": sl["raw_blocked_rate"],
                "engine_blocked_rate": sl["engine_blocked_rate"],
                "friendly_collision_ants": sl["friendly_collision_ants"],
                "arb_override_rate_m38": sl["arb_override_rate_m38"],
                "stay_bias_flip_rate": round(wb_loss["stay_bias_flips"] / max(1, wb_loss["total_decisions"]), 6),
                "detour_flip_rate": round(wb_loss["detour_flips"] / max(1, wb_loss["total_decisions"]), 6),
                "ghost_hill_turns": wb_loss["ghost_hill_turns"],
                "ghost_food_turns": wb_loss["ghost_food_turns"],
            },
            "counterpart_metrics": {
                "active_razes_m11": sw["active_hills_razed_m11"],
                "lone_survivor_m14": sw["lone_survivor_hills_credited_m14"],
                "hills_lost_m12": sw["hills_lost_m12"],
                "unguarded_hill_losses": sw["unguarded_hill_losses"],
                "first_raze_turn": sw["first_active_raze_turn"],
                "kd_ratio": sw["kd_ratio"],
                "ants_spawned": sw["ants_spawned"],
                "peak_ants": sw["peak_ants"],
                "osc2_rate": sw["osc2_rate"],
                "hold_rate": sw["hold_rate"],
                "stay_bias_flip_rate": round(wb_win["stay_bias_flips"] / max(1, wb_win["total_decisions"]), 6),
                "ghost_hill_turns": wb_win["ghost_hill_turns"],
            },
        })

    telemetry_dir = out_dir / "t03_telemetry"
    metrics_m81.write_l3_turn_telemetry_gz(telemetry_dir / "turn_telemetry.jsonl.gz", l3_all)
    metrics_m81.write_l4_intent_traces_gz(telemetry_dir / "intent_traces.jsonl.gz", l4_all)
    metrics_m81.write_l5_events_audit_gz(telemetry_dir / "events_audit.jsonl.gz", l5_all)

    report = {
        "task": "T03",
        "source_dir": str(replays_dir),
        "total_non_wins": len(non_win_cases),
        "losses_count": sum(1 for c in non_win_cases if c["outcome"] == "loss"),
        "draws_count": sum(1 for c in non_win_cases if c["outcome"] == "draw"),
        "affected_maps_count": len(affected_maps),
        "affected_maps": sorted(affected_maps),
        "cause_counts": dict(sorted(cause_counts.items())),
        "cases": non_win_cases,
    }
    out_file = out_dir / "t03_loss_draw_attribution.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def run_t04_full_raze_audit(
    out_dir: Path = ROOT / "runs" / "phase0_diag",
) -> dict[str, Any]:
    candidate_dirs = [
        ROOT / "runs" / "exp100_arb" / "live76_replays",
        ROOT / "runs" / "exp101" / "live76_cal_vs_100arb_replays",
        ROOT / "runs" / "exp101" / "live76_cal_vs_085fix_replays",
        ROOT / "runs" / "exp101" / "live76_vs_100arb_replays",
        ROOT / "runs" / "exp101" / "live76_vs_085fix_replays",
    ]
    existing_dirs = [d for d in candidate_dirs if d.is_dir()]
    if not existing_dirs:
        raise FileNotFoundError("未找到任何历史 live76 回放目录")

    by_dir: dict[str, Any] = {}
    global_by_model: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "seats_played": 0,
            "matches_with_lone_survivor_tail": 0,
            "active_hills_razed_m11": 0,
            "lone_survivor_hills_credited_m14": 0,
            "total_hills_razed": 0,
            "active_hills_lost": 0,
            "lone_survivor_hills_lost": 0,
            "total_hills_lost": 0,
        }
    )
    total_matches = 0
    total_inconsistencies = 0

    for d in existing_dirs:
        rel_name = str(d.relative_to(ROOT))
        res = metrics_m81.audit_t04_directory(d)
        total_matches += int(res["matches_scanned"])
        total_inconsistencies += int(res["reason_inconsistencies"])
        by_dir[rel_name] = {
            "matches_scanned": res["matches_scanned"],
            "reason_inconsistencies": res["reason_inconsistencies"],
            "by_model": res["by_model"],
        }
        for m_name, m_stats in res["by_model"].items():
            g = global_by_model[m_name]
            for k in (
                "seats_played",
                "matches_with_lone_survivor_tail",
                "active_hills_razed_m11",
                "lone_survivor_hills_credited_m14",
                "total_hills_razed",
                "active_hills_lost",
                "lone_survivor_hills_lost",
                "total_hills_lost",
            ):
                g[k] += int(m_stats[k])

    final_global: dict[str, Any] = {}
    for m_name, g in sorted(global_by_model.items()):
        tot = g["total_hills_razed"]
        final_global[m_name] = {
            **g,
            "lone_survivor_inflation_share": round(g["lone_survivor_hills_credited_m14"] / tot, 6) if tot > 0 else 0.0,
        }

    report = {
        "task": "T04",
        "directories_scanned": len(existing_dirs),
        "total_matches_scanned": total_matches,
        "total_reason_inconsistencies": total_inconsistencies,
        "global_by_model": final_global,
        "by_directory": by_dir,
    }
    out_file = out_dir / "t04_raze_vs_lone_survivor.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Phase 0 零重新训练诊断任务执行器（T01–T04）。")
    ap.add_argument("--task", choices=("T01", "T02", "T03", "T04", "all"), default="all")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "phase0_diag")
    ap.add_argument("--workers", type=int, default=2)
    return ap


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    out: dict[str, Any] = {}
    if args.task in ("T01", "all"):
        out["T01"] = run_t01_baseline_manifest(args.out_dir / "t01_baseline_manifest.json")
    if args.task in ("T02", "all"):
        out["T02"] = run_t02_same_seed_h2h(args.out_dir, workers=min(2, max(1, args.workers)))
    if args.task in ("T03", "all"):
        out["T03"] = run_t03_loss_draw_attribution(args.out_dir)
    if args.task in ("T04", "all"):
        out["T04"] = run_t04_full_raze_audit(args.out_dir)
    return out


if __name__ == "__main__":
    main()
