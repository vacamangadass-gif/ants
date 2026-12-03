# EXP-090 连续测地进攻势能对照训练与评测流水线：
# 顺序训练并导出 6 个 ch=28, b=3 变体（none / linear / log / inv k=0.1, 0.05, 0.2），
# 在 9 张基准地图（SEEDS 90000..90004，双向换边）上执行：
#   Track A: 宿主 Env（StudentDriver + potential_memory.py）对决 exp033 / MCMFTeacher / exp085_fix；
#   Track B: 独立 tinybrains ONNX 对决 exp033（量化 train/serve 差异）；
#   Gate 4-1: 无负载串行 tinybrains check 准入与延迟审计，输出 runs/exp090/exp090_results.json。

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import gzip
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
BASELINES_SRC = ROOT / "baselines" / "src"
if str(BASELINES_SRC) not in sys.path:
    sys.path.insert(0, str(BASELINES_SRC))

from tb_baselines.dagger import ONNXOpponentDriver, StudentDriver, TeacherOpponentDriver
from tb_baselines.env import Env
from tb_baselines.mcmf_teacher import MCMFTeacher
from tb_baselines.planes import remember
from tb_baselines.potential_memory import extract_vis_mask, update_explored

EXPECTED_DIGEST = "sha256:819166e7918117a1cbbd67dc042e7368a076a2dd45cea5122683983912d591e1"
VENV_PY = ROOT / "baselines" / ".venv" / "bin" / "python"
CLI = os.environ.get("TINYBRAINS") or shutil.which("tinybrains") or "/home/linuxbrew/.linuxbrew/bin/tinybrains"
REGISTRY = str((ROOT / "baselines" / "games.toml").resolve())
EXTRACTOR = ROOT / "benchmarks" / "extract_frames.mjs"
BENCH_MAPS_DIR = ROOT / "benchmarks" / "maps_2p"

MAP_NAMES = [
    "tiny-open-2p-1h.json",
    "tiny-corridor-2p-1h.json",
    "tiny-colonnade-2p-1h.json",
    "small-arena-2p-1h.json",
    "small-rooms-2p-1h.json",
    "small-islands-2p-1h.json",
    "medium-crossroads-2p-1h.json",
    "medium-labyrinth-2p-1h.json",
    "medium-valley-2p-1h.json",
]
DEFAULT_SEEDS = [90000, 90001, 90002, 90003, 90004]
Z_95 = 1.959963984540054

# 预注册 6 组 EXP-090 变体配置：(variant_id, potential_kind, kappa)
VARIANTS: list[tuple[str, str, float]] = [
    ("exp090_none", "none", 0.1),
    ("exp090_linear", "linear", 0.1),
    ("exp090_log", "log", 0.1),
    ("exp090_inv_k010", "inv", 0.1),
    ("exp090_inv_k005", "inv", 0.05),
    ("exp090_inv_k020", "inv", 0.2),
]

OPPONENT_NAMES = ["exp033", "MCMFTeacher", "exp085_fix"]


def _python_bin() -> str:
    return str(VENV_PY) if VENV_PY.exists() else sys.executable


def _sub_env() -> dict[str, str]:
    env = os.environ.copy()
    env["TINYBRAINS_REGISTRY"] = REGISTRY
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    old_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{BASELINES_SRC}:{old_pp}" if old_pp else str(BASELINES_SRC)
    return env


def _git_head() -> str:
    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        return "unknown"
    return r.stdout.strip()


def _wilson_ci(successes: int, total: int, z: float = Z_95) -> list[float]:
    if total <= 0:
        return [0.0, 0.0]
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    var_term = p * (1.0 - p) / total + z2 / (4.0 * total * total)
    spread = (z * math.sqrt(max(0.0, var_term))) / denom
    return [round(max(0.0, center - spread), 6), round(min(1.0, center + spread), 6)]


def _sem_ci(points_list: list[float], z: float = Z_95) -> list[float]:
    n = len(points_list)
    if n <= 1:
        val = float(points_list[0]) if n == 1 else 0.0
        return [round(val, 6), round(val, 6)]
    arr = np.asarray(points_list, dtype=np.float64)
    mean_v = float(np.mean(arr))
    sem = float(np.std(arr, ddof=1)) / math.sqrt(n)
    return [round(max(0.0, mean_v - z * sem), 6), round(min(1.0, mean_v + z * sem), 6)]


def _torus_dist2(r1: int, c1: int, r2: int, c2: int, rows: int, cols: int) -> int:
    dr = abs(r1 - r2)
    dr = min(dr, rows - dr)
    dc = abs(c1 - c2)
    dc = min(dc, cols - dc)
    return dr * dr + dc * dc


def _in_hill_zone(r: int, c: int, hills: list[list[int]], rows: int, cols: int, radius2: int = 18) -> bool:
    for hr, hc in hills:
        if _torus_dist2(r, c, int(hr), int(hc), rows, cols) <= radius2:
            return True
    return False


# ---- 1. 顺序子进程训练与模型导出 ---------------------------------------------------------

def train_and_export_variant(
    vid: str,
    kind: str,
    kappa: float,
    data_path: Path,
    run_dir: Path,
    model_dir: Path,
    epochs: int,
    batch: int,
    lr: float,
    holdout: float,
    seed: int,
    force: bool,
) -> dict[str, Any]:
    best_pt = run_dir / "best.pt"
    history_json = run_dir / "history.json"
    env = _sub_env()
    py = _python_bin()

    if force or not best_pt.exists() or not history_json.exists():
        if run_dir.exists() and force:
            shutil.rmtree(run_dir)
        cmd = [
            py,
            "-m",
            "tb_baselines.train.bc",
            "--class",
            "micro",
            "--memory",
            "--potential-memory",
            kind,
            "--potential-kappa",
            str(kappa),
            "--data",
            str(data_path),
            "--epochs",
            str(epochs),
            "--batch",
            str(batch),
            "--lr",
            str(lr),
            "--holdout",
            str(holdout),
            "--seed",
            str(seed),
            "--out",
            str(run_dir),
        ]
        print(f"[train] {vid} (kind={kind}, kappa={kappa}) -> {run_dir}", flush=True)
        res = subprocess.run(cmd, cwd=ROOT, env=env)
        if res.returncode != 0:
            raise RuntimeError(f"训练 {vid} 失败，退出码 {res.returncode}")

    history = json.loads(history_json.read_text(encoding="utf-8"))
    epochs_list = history["epochs"]
    best_epoch = min(epochs_list, key=lambda e: e["val_loss"])
    total_train_seconds = round(sum(float(e["seconds"]) for e in epochs_list), 2)

    if force or not (model_dir / "model.onnx").exists() or not (model_dir / "metrics.json").exists():
        if model_dir.exists() and force:
            shutil.rmtree(model_dir)
        exp_cmd = [
            py,
            "-m",
            "tb_baselines.export",
            "--class",
            "micro",
            "--memory",
            "where",
            "--weights",
            str(best_pt),
            "--out",
            str(model_dir),
            "--method",
            f"EXP-090: {vid} ({kind}, kappa={kappa}) BC on {data_path.name}",
        ]
        print(f"[export] {vid} -> {model_dir}", flush=True)
        res = subprocess.run(exp_cmd, cwd=ROOT, env=env)
        if res.returncode != 0:
            raise RuntimeError(f"导出 {vid} 失败，退出码 {res.returncode}")

    return {
        "potential_kind": kind,
        "kappa": float(kappa),
        "best_val_loss": round(float(best_epoch["val_loss"]), 6),
        "final_val_acc": round(float(epochs_list[-1]["val_acc"]), 6),
        "total_train_seconds": total_train_seconds,
        "epochs": epochs_list,
    }


# ---- 2. Track A: 宿主 Env 对局评测（StudentDriver + potential_memory.py） ----------------

_WORKER_CACHE: dict[str, Any] = {}


def _init_host_worker() -> None:
    os.environ["TINYBRAINS_REGISTRY"] = REGISTRY
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def _get_worker_driver(key: str, builder) -> Any:
    if key not in _WORKER_CACHE:
        _WORKER_CACHE[key] = builder()
    return _WORKER_CACHE[key]


def _run_host_match(task: tuple[str, str, float, str, str, str, int, int, int, str]) -> dict[str, Any]:
    vid, kind, kappa, run_dir_str, opp_name, map_name, seed, flip, max_turns, models_dir_str = task
    os.environ["TINYBRAINS_REGISTRY"] = REGISTRY

    run_dir = Path(run_dir_str)
    models_dir = Path(models_dir_str)
    map_path = BENCH_MAPS_DIR / map_name

    student = _get_worker_driver(
        f"student:{vid}:{run_dir}",
        lambda: StudentDriver(
            weights_path=run_dir / "best.pt",
            cls="micro",
            device="cpu",
            potential_memory=kind,
            potential_kappa=kappa,
        ),
    )

    if opp_name == "exp033":
        opponent = _get_worker_driver(
            "opp:exp033",
            lambda: ONNXOpponentDriver(models_dir / "exp033", name="exp033", memory_mode="where"),
        )
    elif opp_name == "exp085_fix":
        opponent = _get_worker_driver(
            "opp:exp085_fix",
            lambda: ONNXOpponentDriver(models_dir / "exp085_fix", name="exp085_fix", memory_mode="where"),
        )
    elif opp_name == "MCMFTeacher":
        # 每局创建独立 MCMFTeacher 或清空 stall_counters，避免跨局状态污染
        opponent = TeacherOpponentDriver(
            MCMFTeacher(hill_lead=6, max_depth=16, dynamic_congestion=True),
            name="MCMFTeacher",
            memory_mode="where",
        )
    else:
        raise ValueError(f"未知对手: {opp_name!r}")

    v_seat = 0 if flip == 0 else 1
    o_seat = 1 - v_seat
    mem_by_seat: dict[int, dict[str, Any] | None] = {0: None, 1: None}
    explored_v: np.ndarray | None = None

    first_discovery_turn: int | None = None
    first_raze_turn: int | None = None
    prev_v_score: int | None = None
    hills_razed = 0
    zone_deaths = 0
    zone_kills = 0
    prev_zone_my_ids: set[int] = set()
    prev_zone_foe_coords: list[tuple[int, int]] = []
    own_ants_sum = 0
    own_turns = 0
    ended_info = None

    with Env(
        waves=1,
        matches_per_wave=1,
        max_turns=max_turns,
        seed=seed,
        maps=str(map_path),
    ) as env:
        step = env.reset()
        while step.seats:
            if 0 in step.scores:
                cur_v_score = int(step.scores[0][v_seat])
                if prev_v_score is not None and cur_v_score - prev_v_score >= 2:
                    hills_razed += (cur_v_score - prev_v_score) // 2
                    if first_raze_turn is None:
                        first_raze_turn = int(step.seats[0].turn)
                prev_v_score = cur_v_score

            orders = [""] * len(step.seats)
            for idx, s in enumerate(step.seats):
                seat = s.seat
                obs = s.obs
                M_t = mem_by_seat[seat]
                if seat == v_seat:
                    rows, cols = int(obs["size"][0]), int(obs["size"][1])
                    vis_mask = extract_vis_mask(obs)
                    explored_v = update_explored(explored_v, obs)
                    updated_mem = remember(M_t, obs, mode="where")
                    known_hills = updated_mem["hill_foe_seen"]

                    # 敌丘首次发现回合
                    if first_discovery_turn is None and any(h[2] != 0 for h in obs.get("hills", [])):
                        first_discovery_turn = int(s.turn)

                    # 视野内发现曾记忆敌丘被摧毁
                    if M_t and M_t.get("hill_foe_seen"):
                        cur_foe_hills = {(int(h[0]), int(h[1])) for h in obs.get("hills", []) if h[2] != 0}
                        for hr, hc in M_t["hill_foe_seen"]:
                            if 0 <= hr < rows and 0 <= hc < cols and vis_mask[hr, hc] and (hr, hc) not in cur_foe_hills:
                                if first_raze_turn is None:
                                    first_raze_turn = int(s.turn)

                    # 攻丘战区伤亡追踪（先结算上一回合存活变化，再记录本回合战区集合）
                    cur_my_ids = {int(aid) for aid in obs.get("ids", [])}
                    if prev_zone_my_ids:
                        zone_deaths += len(prev_zone_my_ids - cur_my_ids)
                    if prev_zone_foe_coords:
                        cur_foe_set = {(int(f[0]), int(f[1])) for f in obs.get("foes", [])}
                        for fr, fc in prev_zone_foe_coords:
                            nbrs = [
                                (fr, fc),
                                ((fr - 1) % rows, fc),
                                ((fr + 1) % rows, fc),
                                (fr, (fc - 1) % cols),
                                (fr, (fc + 1) % cols),
                            ]
                            if all(vis_mask[nr, nc] for nr, nc in nbrs) and not any(n in cur_foe_set for n in nbrs):
                                zone_kills += 1

                    if known_hills:
                        prev_zone_my_ids = {
                            int(aid)
                            for (mr, mc), aid in zip(obs.get("mine", []), obs.get("ids", []))
                            if _in_hill_zone(int(mr), int(mc), known_hills, rows, cols)
                        }
                        prev_zone_foe_coords = [
                            (int(f[0]), int(f[1]))
                            for f in obs.get("foes", [])
                            if _in_hill_zone(int(f[0]), int(f[1]), known_hills, rows, cols)
                        ]
                    else:
                        prev_zone_my_ids = set()
                        prev_zone_foe_coords = []

                    own_ants_sum += len(obs.get("mine", []))
                    own_turns += 1

                    order_str, _ = student.act(obs, M_t, explored=explored_v)
                    orders[idx] = order_str
                    mem_by_seat[seat] = updated_mem
                else:
                    order_str, _ = opponent.act(obs, M_t)
                    orders[idx] = order_str
                    mem_by_seat[seat] = remember(M_t, obs, mode=getattr(opponent, "memory_mode", "where"))

            step = env.step(orders)
            if step.ended:
                ended_info = step.ended[0]
                break

    if ended_info is None:
        raise RuntimeError(f"对局未正常结束: {vid} vs {opp_name} on {map_name} seed={seed} flip={flip}")

    final_v_score = int(ended_info.scores[v_seat])
    if prev_v_score is not None and final_v_score - prev_v_score >= 2:
        hills_razed += (final_v_score - prev_v_score) // 2
        if first_raze_turn is None:
            first_raze_turn = int(ended_info.turns)
    elif hills_razed == 0 and final_v_score >= 2:
        hills_razed = 1
        if first_raze_turn is None:
            first_raze_turn = int(ended_info.turns)

    ranks = ended_info.ranks
    won = 1 if ranks[v_seat] < ranks[o_seat] else 0
    drawn = 1 if ranks[v_seat] == ranks[o_seat] else 0
    lost = 1 if ranks[v_seat] > ranks[o_seat] else 0
    pts = 1.0 if won else (0.5 if drawn else 0.0)

    d2r_turns = None
    if hills_razed > 0 and first_discovery_turn is not None and first_raze_turn is not None:
        d2r_turns = max(0, int(first_raze_turn) - int(first_discovery_turn))

    return {
        "variant": vid,
        "opponent": opp_name,
        "map_stem": map_path.stem,
        "seed": seed,
        "flip": flip,
        "won": won,
        "drawn": drawn,
        "lost": lost,
        "points": pts,
        "hills_razed": hills_razed,
        "discovered": 1 if first_discovery_turn is not None else 0,
        "d2r_turns": d2r_turns,
        "zone_deaths": zone_deaths,
        "zone_kills": zone_kills,
        "own_ants_sum": own_ants_sum,
        "own_turns": own_turns,
    }


def _aggregate_host_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    wins = sum(r["won"] for r in records)
    draws = sum(r["drawn"] for r in records)
    losses = sum(r["lost"] for r in records)
    pts_list = [float(r["points"]) for r in records]
    points = sum(pts_list)
    score_rate = points / n if n > 0 else 0.0
    win_rate = wins / n if n > 0 else 0.0

    razed_matches = sum(1 for r in records if r["hills_razed"] > 0)
    discovered_matches = sum(r["discovered"] for r in records)
    d2r_vals = [r["d2r_turns"] for r in records if r["d2r_turns"] is not None]

    z_deaths = sum(r["zone_deaths"] for r in records)
    z_kills = sum(r["zone_kills"] for r in records)
    if z_deaths > 0:
        exch = z_kills / z_deaths
    elif z_kills > 0:
        exch = float(z_kills)
    else:
        exch = 0.0

    ants_sum = sum(r["own_ants_sum"] for r in records)
    turns_sum = sum(r["own_turns"] for r in records)

    return {
        "matches": n,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "points": round(points, 2),
        "score_rate": round(score_rate, 6),
        "score_rate_wilson_ci95": _wilson_ci(int(round(points)), n) if draws == 0 else _sem_ci(pts_list),
        "score_rate_sem_ci95": _sem_ci(pts_list),
        "win_rate": round(win_rate, 6),
        "win_rate_wilson_ci95": _wilson_ci(wins, n),
        "enemy_hill_raze_rate": round(razed_matches / n, 6) if n > 0 else 0.0,
        "discovery_to_raze_turns": {
            "mean_turns": round(float(statistics.mean(d2r_vals)), 2) if d2r_vals else None,
            "median_turns": round(float(statistics.median(d2r_vals)), 2) if d2r_vals else None,
            "razed_matches": razed_matches,
            "discovered_matches": discovered_matches,
            "total_matches": n,
        },
        "assault_battle_loss": {
            "enemy_hill_zone_deaths": z_deaths,
            "enemy_hill_zone_kills": z_kills,
            "assault_exchange_ratio": round(float(exch), 4),
        },
        "mean_own_ants": round(ants_sum / turns_sum, 3) if turns_sum > 0 else 0.0,
    }


def evaluate_host_env(
    variant_configs: list[tuple[str, str, float]],
    runs_dir: Path,
    models_dir: Path,
    seeds: list[int],
    max_turns: int,
    workers: int,
) -> dict[str, Any]:
    tasks = []
    for vid, kind, kappa in variant_configs:
        run_dir = runs_dir / vid
        for opp_name in OPPONENT_NAMES:
            for map_name in MAP_NAMES:
                for seed in seeds:
                    for flip in (0, 1):
                        tasks.append((
                            vid,
                            kind,
                            kappa,
                            str(run_dir),
                            opp_name,
                            map_name,
                            seed,
                            flip,
                            max_turns,
                            str(models_dir),
                        ))

    print(f"[host-env] 启动 {len(tasks)} 场宿主 Env 对局评测（workers={workers}）...", flush=True)
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_host_worker) as pool:
        for i, item in enumerate(pool.map(_run_host_match, tasks, chunksize=4), start=1):
            results.append(item)
            if i % 27 == 0 or i == len(tasks):
                print(f"[host-env] 进度 {i}/{len(tasks)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    out: dict[str, Any] = {}
    for vid, _, _ in variant_configs:
        v_recs = [r for r in results if r["variant"] == vid]
        by_opp = {
            opp: _aggregate_host_records([r for r in v_recs if r["opponent"] == opp])
            for opp in OPPONENT_NAMES
        }
        by_map: dict[str, Any] = {}
        for m_name in MAP_NAMES:
            stem = Path(m_name).stem
            m_recs = [r for r in v_recs if r["map_stem"] == stem]
            agg = _aggregate_host_records(m_recs)
            by_map[stem] = {
                "matches": agg["matches"],
                "score_rate": agg["score_rate"],
                "win_rate": agg["win_rate"],
                "enemy_hill_raze_rate": agg["enemy_hill_raze_rate"],
                "mean_own_ants": agg["mean_own_ants"],
            }
        by_seed: dict[str, Any] = {}
        for s_val in seeds:
            s_recs = [r for r in v_recs if r["seed"] == s_val]
            agg = _aggregate_host_records(s_recs)
            by_seed[str(s_val)] = {
                "matches": agg["matches"],
                "score_rate": agg["score_rate"],
                "win_rate": agg["win_rate"],
            }
        out[vid] = {
            "overall": _aggregate_host_records(v_recs),
            "by_opponent": by_opp,
            "by_map": by_map,
            "by_seed": by_seed,
        }
    return out


# ---- 3. Track B: 独立 tinybrains ONNX 对局评测 -----------------------------------------

def _run_tinybrains_chunk(args: tuple[int, list[dict[str, Any]], str, int]) -> None:
    worker_id, chunk_rows, out_dir_str, max_turns = args
    out_dir = Path(out_dir_str)
    # 批处理 JSON 严格写入 replays/exp090/ 目录内，绝不读写系统临时目录
    batch_file = out_dir / f"_batch_{worker_id}.json"
    batch_file.write_text(
        json.dumps({"game": "ants", "vars": {"max_turns": max_turns}, "rows": chunk_rows}),
        encoding="utf-8",
    )
    env = _sub_env()
    res = subprocess.run(
        [CLI, str(batch_file), "--out", str(out_dir)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env=env,
    )
    batch_file.unlink(missing_ok=True)
    if res.returncode != 0:
        raise RuntimeError(f"tinybrains 批处理失败 (worker={worker_id}):\n{res.stderr or res.stdout}")


def evaluate_standalone_onnx(
    variant_configs: list[tuple[str, str, float]],
    models_dir: Path,
    replays_dir: Path,
    seeds: list[int],
    max_turns: int,
    workers: int,
) -> dict[str, Any]:
    exp033_dir = (models_dir / "exp033").resolve()
    out: dict[str, Any] = {}

    for vid, _, _ in variant_configs:
        v_dir = (models_dir / vid).resolve()
        v_replays = replays_dir / vid
        if v_replays.exists():
            shutil.rmtree(v_replays)
        v_replays.mkdir(parents=True, exist_ok=True)

        rows: list[dict[str, Any]] = []
        for map_name in MAP_NAMES:
            map_path = str((BENCH_MAPS_DIR / map_name).resolve())
            stem = Path(map_name).stem
            for seed in seeds:
                for flip in (0, 1):
                    s0 = {"seat": 0, "label": vid, "weights": str(v_dir / "model.onnx"), "manifest": str(v_dir / "manifest.json")}
                    s1 = {"seat": 1, "label": "exp033", "weights": str(exp033_dir / "model.onnx"), "manifest": str(exp033_dir / "manifest.json")}
                    if flip == 1:
                        s0["seat"], s1["seat"] = 1, 0
                        seats = [s1, s0]
                    else:
                        seats = [s0, s1]
                    mid = f"{vid}_vs_exp033_{stem}_s{seed}_f{flip}"
                    rows.append({
                        "id": mid,
                        "seed": seed,
                        "map": map_path,
                        "seat_count": 2,
                        "seats": seats,
                    })

        num_workers = min(workers, len(rows))
        chunk_size = (len(rows) + num_workers - 1) // num_workers
        chunks = [rows[i : i + chunk_size] for i in range(0, len(rows), chunk_size)]
        tasks = [(wid, chunk, str(v_replays), max_turns) for wid, chunk in enumerate(chunks)]

        print(f"[standalone-onnx] {vid} vs exp033 ({len(rows)} 局, workers={num_workers})...", flush=True)
        with ProcessPoolExecutor(max_workers=num_workers) as pool:
            list(pool.map(_run_tinybrains_chunk, tasks))

        node_res = subprocess.run(
            ["node", str(EXTRACTOR), str(v_replays.resolve())],
            cwd=ROOT / "benchmarks",
            capture_output=True,
            text=True,
        )
        if node_res.returncode != 0:
            raise RuntimeError(f"extract_frames.mjs 提取失败 ({vid}):\n{node_res.stderr or node_res.stdout}")
        frames_list = json.loads(node_res.stdout)

        wins = 0
        draws = 0
        pts_list: list[float] = []
        razed_matches = 0
        raze_turns: list[int] = []
        combat_deaths = 0
        combat_kills = 0.0
        blocked_orders = 0
        total_orders = 0
        infer_us_max = 0

        for m in frames_list:
            seats = m["seats"]
            my_s = next(s for s in seats if s["name"] == vid)
            opp_s = next(s for s in seats if s["name"] == "exp033")
            if my_s["rank"] < opp_s["rank"]:
                wins += 1
                pts_list.append(1.0)
            elif my_s["rank"] == opp_s["rank"]:
                draws += 1
                pts_list.append(0.5)
            else:
                pts_list.append(0.0)
            if int(my_s.get("hills_razed", 0)) > 0:
                razed_matches += 1
                if my_s.get("first_hill_destroy_turn") is not None:
                    raze_turns.append(int(my_s["first_hill_destroy_turn"]))
            combat_deaths += int(my_s.get("combat_deaths", 0))
            combat_kills += float(my_s.get("combat_kills", 0.0))
            blocked_orders += int(my_s.get("blocked_orders", 0))
            total_orders += int(my_s.get("total_orders", 0))
            infer_us_max = max(infer_us_max, int(my_s.get("infer_us_max", 0)))

        n = len(frames_list)
        score_rate = sum(pts_list) / n if n > 0 else 0.0
        out[vid] = {
            "matches": n,
            "score_rate": round(score_rate, 6),
            "score_rate_wilson_ci95": _sem_ci(pts_list) if draws > 0 else _wilson_ci(wins, n),
            "win_rate": round(wins / n, 6) if n > 0 else 0.0,
            "enemy_hill_raze_rate": round(razed_matches / n, 6) if n > 0 else 0.0,
            "mean_raze_turn": round(float(statistics.mean(raze_turns)), 2) if raze_turns else None,
            "combat_deaths": combat_deaths,
            "kd_ratio": round(combat_kills / combat_deaths, 4) if combat_deaths > 0 else 0.0,
            "blocked_order_rate": round(blocked_orders / total_orders, 6) if total_orders > 0 else 0.0,
            "infer_us_max": infer_us_max,
        }
    return out


# ---- 4. 无负载串行 tinybrains check Gate 4-1 审计 ----------------------------------------

def run_sequential_gate_checks(
    variant_configs: list[tuple[str, str, float]],
    models_dir: Path,
) -> dict[str, Any]:
    targets = ["exp033"] + [vid for vid, _, _ in variant_configs]
    checks: dict[str, Any] = {}
    env = _sub_env()

    for name in targets:
        mdir = models_dir / name
        onnx_path = mdir / "model.onnx"
        manifest_path = mdir / "manifest.json"
        if not onnx_path.exists() or not manifest_path.exists():
            raise FileNotFoundError(f"模型构件缺失: {mdir}")
        res = subprocess.run(
            [CLI, "check", str(onnx_path), str(manifest_path), "--json"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            env=env,
        )
        if not res.stdout.strip():
            raise RuntimeError(f"tinybrains check 无输出 ({name}):\n{res.stderr}")
        said = json.loads(res.stdout)
        g = said["graph"]
        rt = (said.get("memory") or {}).get("round_trip") or {}
        probe_ms = float(said["probe"]["median_ms"])
        contract_pass = (
            bool(said["ok"])
            and int(g["parameters"]) == 24_577
            and int(g["nodes"]) == 50
            and int(g["opset"]) == 17
            and int(said["size_metric_bytes"]) <= 131_072
            and int(said["infer_us_max"]) <= 700_000
            and int(rt.get("failed", 1)) == 0
        )
        latency_pass = probe_ms <= 30.0
        checks[name] = {
            "model_dir": str(mdir.relative_to(ROOT)),
            "ok": bool(said["ok"]),
            "params_onnx": int(g["parameters"]),
            "params_learnable": 24505,
            "nodes": int(g["nodes"]),
            "opset": int(g["opset"]),
            "operators": list(g["operators"]),
            "artifact_bytes": int(said["artifact_bytes"]),
            "manifest_bytes": int(said["manifest_bytes"]),
            "size_metric_bytes": int(said["size_metric_bytes"]),
            "probe_median_ms": round(probe_ms, 6),
            "infer_us_max": int(said["infer_us_max"]),
            "memory_round_trip": said.get("memory", {}).get("round_trip"),
            "gate4_1_contract_pass": contract_pass,
            "gate4_1_latency_pass": latency_pass,
        }
        print(
            f"[gate4-1] {name}: ok={said['ok']} params={g['parameters']} "
            f"size={said['size_metric_bytes']}B probe={probe_ms:.2f}ms "
            f"infer_max={said['infer_us_max']}us rt={rt.get('checked')}/{rt.get('failed')}",
            flush=True,
        )
    return checks


# ---- 5. 主流程与 CLI ---------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="EXP-090 连续测地进攻势能训练与评测脚本")
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "exp083_k8.jsonl.gz")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--holdout", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--max-turns", type=int, default=300)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--runs-dir", type=Path, default=ROOT / "runs" / "exp090")
    ap.add_argument("--models-dir", type=Path, default=ROOT / "models")
    ap.add_argument("--replays-dir", type=Path, default=ROOT / "replays" / "exp090")
    ap.add_argument("--variants", nargs="+", default=None, help="可选筛选部分 variant_id")
    ap.add_argument("--force", action="store_true", help="强制重新训练并导出已有权重")
    ap.add_argument("--recheck-only", action="store_true", help="仅仅在无负载主机上重跑串行 tinybrains check 并更新 exp090_results.json 的 gate4_1_checks")
    return ap


def main(argv: list[str] | None = None) -> None:
    a = build_parser().parse_args(argv)
    data_path = (a.data if a.data.is_absolute() else (ROOT / a.data)).resolve()
    runs_dir = (a.runs_dir if a.runs_dir.is_absolute() else (ROOT / a.runs_dir)).resolve()
    models_dir = (a.models_dir if a.models_dir.is_absolute() else (ROOT / a.models_dir)).resolve()
    replays_dir = (a.replays_dir if a.replays_dir.is_absolute() else (ROOT / a.replays_dir)).resolve()
    if a.recheck_only:
        out_path = runs_dir / "exp090_results.json"
        if not out_path.exists():
            raise FileNotFoundError(f"结果文件不存在，无法执行 recheck-only: {out_path}")
        selected = list(VARIANTS)
        doc = json.loads(out_path.read_text(encoding="utf-8"))
        doc["gate4_1_checks"] = run_sequential_gate_checks(selected, models_dir)
        out_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        print(f"[done] 已更新 Gate 4-1 串行检测结果: {out_path}", flush=True)
        return
    if not data_path.exists():
        raise FileNotFoundError(f"数据集文件不存在: {data_path}")
    if a.workers < 1 or a.workers > 4:
        raise ValueError(f"为控制内存占用，workers 必须在 [1, 4] 范围内，实际为 {a.workers}")

    if a.variants is not None:
        wanted = set(a.variants)
        selected = [v for v in VARIANTS if v[0] in wanted]
        if len(selected) != len(wanted):
            raise ValueError(f"包含未知 variant_id: {wanted - {v[0] for v in selected}}")
    else:
        selected = list(VARIANTS)

    runs_dir.mkdir(parents=True, exist_ok=True)
    replays_dir.mkdir(parents=True, exist_ok=True)

    # 统计数据集行数用于元数据记录
    with gzip.open(data_path, "rb") as f:
        f.readline()
        dataset_rows = sum(1 for line in f if line.endswith(b"\n"))

    # 步骤 1：顺序训练并导出各变体
    training_summaries: dict[str, Any] = {}
    for vid, kind, kappa in selected:
        training_summaries[vid] = train_and_export_variant(
            vid=vid,
            kind=kind,
            kappa=kappa,
            data_path=data_path,
            run_dir=runs_dir / vid,
            model_dir=models_dir / vid,
            epochs=a.epochs,
            batch=a.batch,
            lr=a.lr,
            holdout=a.holdout,
            seed=a.seed,
            force=a.force,
        )

    # 步骤 2：Track A 宿主 Env 对局评测
    host_env_eval = evaluate_host_env(
        variant_configs=selected,
        runs_dir=runs_dir,
        models_dir=models_dir,
        seeds=a.seeds,
        max_turns=a.max_turns,
        workers=a.workers,
    )

    # 步骤 3：Track B 独立 tinybrains ONNX 对局评测
    standalone_eval = evaluate_standalone_onnx(
        variant_configs=selected,
        models_dir=models_dir,
        replays_dir=replays_dir,
        seeds=a.seeds,
        max_turns=a.max_turns,
        workers=a.workers,
    )

    # 计算 host vs standalone 差异（pp）
    delta_vs_exp033: dict[str, Any] = {}
    for vid, _, _ in selected:
        h = host_env_eval[vid]["by_opponent"]["exp033"]
        s = standalone_eval[vid]
        delta_vs_exp033[vid] = {
            "host_score_rate": h["score_rate"],
            "standalone_score_rate": s["score_rate"],
            "score_rate_delta_pp": round((h["score_rate"] - s["score_rate"]) * 100.0, 2),
            "host_win_rate": h["win_rate"],
            "standalone_win_rate": s["win_rate"],
            "win_rate_delta_pp": round((h["win_rate"] - s["win_rate"]) * 100.0, 2),
            "host_raze_rate": h["enemy_hill_raze_rate"],
            "standalone_raze_rate": s["enemy_hill_raze_rate"],
            "raze_rate_delta_pp": round((h["enemy_hill_raze_rate"] - s["enemy_hill_raze_rate"]) * 100.0, 2),
        }

    # 步骤 4：所有进程池退出后，在无负载主机上串行执行 tinybrains check
    gate4_1_checks = run_sequential_gate_checks(selected, models_dir)

    result_doc = {
        "schema_version": "exp090.v1",
        "metadata": {
            "engine_digest": EXPECTED_DIGEST,
            "git_commit": _git_head(),
            "dataset": str(data_path.relative_to(ROOT)) if data_path.is_relative_to(ROOT) else str(data_path),
            "dataset_rows": dataset_rows,
            "hyperparameters": {
                "class": "micro",
                "channels": 28,
                "blocks": 3,
                "memory": "where",
                "epochs": a.epochs,
                "batch": a.batch,
                "lr": a.lr,
                "holdout": a.holdout,
                "seed": a.seed,
            },
            "maps": list(MAP_NAMES),
            "seeds": list(a.seeds),
            "max_turns": a.max_turns,
            "matches_per_pair": len(MAP_NAMES) * len(a.seeds) * 2,
            "opponents": list(OPPONENT_NAMES),
            "workers": a.workers,
            "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "gate4_1_checks": gate4_1_checks,
        "training_summaries": training_summaries,
        "host_env_eval": host_env_eval,
        "standalone_onnx_eval_vs_exp033": standalone_eval,
        "host_vs_standalone_delta_vs_exp033": delta_vs_exp033,
    }

    out_path = runs_dir / "exp090_results.json"
    out_path.write_text(json.dumps(result_doc, indent=2) + "\n", encoding="utf-8")
    print(f"[done] EXP-090 结果已写入: {out_path}", flush=True)


if __name__ == "__main__":
    main()
