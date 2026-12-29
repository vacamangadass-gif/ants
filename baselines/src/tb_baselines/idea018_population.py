# IDEA-018 多策略种群评估、反对称非传递性分解、多风格对手建库与 PSRO 混合训练核心模块。

from __future__ import annotations

from collections import Counter
import contextlib
from dataclasses import asdict, dataclass
import fcntl
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np
import onnx
from onnx import numpy_helper as nh
import onnxruntime as ort
import torch
import torch.nn as nn

from . import export, nets
from .collect import update_explored_from_obs
from .env import Env, orders_from_indices
from .idea014_siege import ConditionalSyncBufferGate
from .planes import N_MEMORY, N_MOVES, N_PLANES, WAVEFRONT_N_MEMORY, encode, encode_memory, remember
from .teacher import TacticalLocalTeacher, known
from .tactical_v2_teacher import TacticalV2Teacher
from .train.bc import device as select_device
from .train.mappo import (
    ActorCriticWithSeparateCritic,
    MAPPOTrajectory,
    PotentialShaping,
    RewardConfig,
    CounterfactualCreditAssigner,
    _AntIndex,
    _actor_step_raw,
    _autocast,
    _save_mappo_checkpoint,
    extract_privileged_vector,
    extract_privileged_vector_v2,
    rank_quantile_outcome,
    update_mappo,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
_HOST_ANTS_ROOT = Path("/home/host/project/ants")
MAIN_REPO_ROOT = _HOST_ANTS_ROOT if _HOST_ANTS_ROOT.exists() else REPO_ROOT
EXPECTED_ENGINE_DIGEST = "sha256:819166e7918117a1cbbd67dc042e7368a076a2dd45cea5122683983912d591e1"
LIVE_SEAT_WEIGHTS: dict[int, float] = {2: 0.522, 4: 0.370, 6: 0.108}
DEFAULT_RUNS_DIR = MAIN_REPO_ROOT / "runs" / "idea018"
DEFAULT_MODELS_DIR = MAIN_REPO_ROOT / "models"
DEFAULT_CLUSTER_LOCKS_DIR = MAIN_REPO_ROOT / "runs" / "cluster_locks"
ANT_CHECKPOINTS: tuple[int, ...] = (25, 50, 100, 150, 200, 300, 500, 750, 1000)

_TOOLS_DIR = REPO_ROOT / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import eval_live_suite
import gen_procedural_maps


def resolve_existing_path(rel_or_abs: str | Path) -> Path:
    """优先在当前工作树查找资产路径，若不存在则回退主仓库只读路径。"""
    p = Path(rel_or_abs)
    if p.is_absolute():
        if not p.exists():
            raise FileNotFoundError(f"路径不存在: {p}")
        return p.resolve()
    for base in (REPO_ROOT, MAIN_REPO_ROOT):
        cand = base / p
        if cand.exists():
            return cand.resolve()
    raise FileNotFoundError(f"未在工作树或主仓库中找到资产: {rel_or_abs}")


def resolve_tinybrains_cli() -> str:
    found = os.environ.get("TINYBRAINS") or shutil.which("tinybrains")
    if found:
        return found
    for cand in (
        REPO_ROOT / "bin" / "tinybrains",
        MAIN_REPO_ROOT / "bin" / "tinybrains",
        Path("/home/linuxbrew/.linuxbrew/bin/tinybrains"),
    ):
        if cand.exists():
            return str(cand)
    raise FileNotFoundError("未找到 tinybrains 可执行文件")


def resolve_registry_path() -> Path:
    env_reg = os.environ.get("TINYBRAINS_REGISTRY")
    if env_reg and Path(env_reg).exists():
        return Path(env_reg).resolve()
    return resolve_existing_path("baselines/games.toml")


def resolve_dist_dir() -> Path:
    if (REPO_ROOT / "dist" / "tb-ants.wasm").is_file() and (REPO_ROOT / "dist" / "viz" / "engine.js").is_file():
        return (REPO_ROOT / "dist").resolve()
    fallback = MAIN_REPO_ROOT / "dist"
    if (fallback / "tb-ants.wasm").is_file() and (fallback / "viz" / "engine.js").is_file():
        return fallback.resolve()
    raise FileNotFoundError("未找到已构建的 dist/tb-ants.wasm 与 dist/viz/engine.js")


def verify_engine_digest(dist_dir: Path | None = None) -> str:
    d = dist_dir or resolve_dist_dir()
    wasm_path = d / "tb-ants.wasm"
    if not wasm_path.is_file():
        raise FileNotFoundError(f"未找到 Wasm 构件: {wasm_path}")
    digest = f"sha256:{hashlib.sha256(wasm_path.read_bytes()).hexdigest()}"
    if digest != EXPECTED_ENGINE_DIGEST:
        raise RuntimeError(f"引擎摘要不匹配: 期望 {EXPECTED_ENGINE_DIGEST}，实际 {digest}")
    return digest


def missing_if_none(value: Any) -> Any:
    """将缺失或不可用字段显式标记为 '缺失'，严禁以 0 占位掩盖。"""
    return "缺失" if value is None else value


def run_tinybrains_check_gate(
    model_dir: Path,
    registry: str | Path | None = None,
    flat_bytes: int = 102400,
    cell_bytes: int = 1,
    max_bytes: int = 131072,
    max_ops: int = 1000000,
    max_bytes_at_max: int = 89280,
    max_turn_ms: float = 500.0,
) -> dict[str, Any]:
    """调用 tinybrains check --json 对导出构件执行完整平台准入与内存往返核验。"""
    cli = resolve_tinybrains_cli()
    reg = str(Path(registry).resolve()) if registry is not None else str(resolve_registry_path())
    weights = model_dir / "model.onnx"
    manifest = model_dir / "manifest.json"
    if not weights.is_file() or not manifest.is_file():
        raise FileNotFoundError(f"构件目录缺少 model.onnx 或 manifest.json: {model_dir}")
    env = os.environ.copy()
    env["TINYBRAINS_REGISTRY"] = reg
    res = subprocess.run(
        [
            cli,
            "check",
            str(weights.resolve()),
            str(manifest.resolve()),
            "--memory-flat-bytes",
            str(int(flat_bytes)),
            "--memory-cell-bytes",
            str(int(cell_bytes)),
            "--json",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env=env,
    )
    if not res.stdout.strip():
        raise RuntimeError(f"tinybrains check 无输出 ({model_dir}):\n{res.stderr}")
    said = json.loads(res.stdout)
    mem = said.get("memory") or {}
    rt = mem.get("round_trip") or {}
    infer_ms = float(said.get("infer_us_max", 0)) / 1000.0
    bytes_at_max = mem.get("bytes_at_max")
    rt_failed = int(rt.get("failed", 0)) if rt else 0
    checks = {
        "ok": bool(said.get("ok")),
        "engine_digest_match": said.get("engine_digest") == EXPECTED_ENGINE_DIGEST,
        "size_within_cap": int(said.get("size_metric_bytes", max_bytes + 1)) <= max_bytes,
        "ops_within_budget": int(said.get("ops_max", max_ops + 1)) <= max_ops,
        "round_trip_zero_fail": (rt.get("checked", 0) > 0) and (rt_failed == 0),
        "memory_verdict_clean": mem.get("verdict") is None,
        "bytes_at_max_within_limit": (bytes_at_max is None) or (int(bytes_at_max) <= max_bytes_at_max),
        "infer_within_turn_ms": infer_ms <= max_turn_ms,
        "surface_ok": bool((said.get("surface") or {}).get("ok", False)),
    }
    return {
        "model": model_dir.name,
        "model_dir": str(model_dir.resolve()),
        "pass": all(checks.values()),
        "checks": checks,
        "ok": bool(said.get("ok")),
        "reason": said.get("reason"),
        "engine_digest": said.get("engine_digest"),
        "size_metric_bytes": said.get("size_metric_bytes"),
        "artifact_bytes": said.get("artifact_bytes"),
        "manifest_bytes": said.get("manifest_bytes"),
        "ops_max": said.get("ops_max"),
        "infer_us_max": said.get("infer_us_max"),
        "infer_ms_max": round(infer_ms, 3),
        "probe_median_ms": (said.get("probe") or {}).get("median_ms"),
        "weights_hash": said.get("weights_hash"),
        "manifest_hash": said.get("manifest_hash"),
        "graph": said.get("graph"),
        "memory": mem,
    }


def load_board_catalog_filtered(
    maps_source: Path,
    cache_dir: Path,
    players_filter: set[int] | None = None,
) -> list[eval_live_suite.BoardMeta]:
    boards = eval_live_suite.load_board_catalog(maps_source, cache_dir=cache_dir, max_maps_per_seat=None)
    if players_filter is not None:
        boards = [b for b in boards if b.players in players_filter]
    return boards


def select_representative_multiseat_boards(
    boards: list[eval_live_suite.BoardMeta],
    n_per_seat: int = 6,
) -> dict[int, list[eval_live_suite.BoardMeta]]:
    """按席位均衡抽样代表性多席位棋盘，兼顾地形风格、蚁穴数量、长宽构型与面积分位数。"""
    picked: dict[int, list[eval_live_suite.BoardMeta]] = {}
    global_terrains: Counter[str] = Counter()
    global_sizes: Counter[str] = Counter()
    for sc in (4, 6):
        group = [b for b in boards if b.players == sc]
        if len(group) < n_per_seat:
            raise ValueError(f"{sc}p 可用棋盘不足 {n_per_seat} 张，当前仅 {len(group)} 张")
        selected = eval_live_suite._sample_seat_boards(
            group, n_per_seat, global_terrains=global_terrains, global_sizes=global_sizes
        )
        picked[sc] = sorted(selected, key=lambda b: (b.hills_per_seat, b.rows * b.cols, b.map_id))
    return picked


def build_same_seed_h2h_schedule(
    boards_2p: list[eval_live_suite.BoardMeta],
    models: list[eval_live_suite.ModelSpec],
    base_seed: int = 20261227,
    seeds_per_map: int = 2,
    pairs: list[tuple[str, str]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """构造严格同种子双向换座 2p 对抗赛程：同一配对下的 flip=0 与 flip=1 严格共用相同随机种子。"""
    if not boards_2p:
        raise ValueError("boards_2p 不能为空")
    by_name = {m.name: m for m in models}
    if pairs is None:
        pair_specs = list(itertools.combinations(models, 2))
    else:
        pair_specs = [(by_name[a], by_name[b]) for a, b in pairs]

    rows: list[dict[str, Any]] = []
    meta: list[dict[str, Any]] = []
    for m_a, m_b in pair_specs:
        pair_key = f"{m_a.name}__vs__{m_b.name}"
        for idx_m, b in enumerate(boards_2p):
            for s_idx in range(seeds_per_map):
                match_seed = int(base_seed + idx_m * 100 + s_idx)
                for flip in (0, 1):
                    seat0, seat1 = (m_a, m_b) if flip == 0 else (m_b, m_a)
                    mid = f"rr-{m_a.name}-vs-{m_b.name}-{b.map_id}-s{s_idx}-f{flip}"
                    rows.append({
                        "id": mid,
                        "seed": match_seed,
                        "map": str(b.path),
                        "seat_count": 2,
                        "seats": [seat0.seat(0), seat1.seat(1)],
                    })
                    meta.append({
                        "match_id": mid,
                        "pair_key": pair_key,
                        "model_a": m_a.name,
                        "model_b": m_b.name,
                        "map_id": b.map_id,
                        "terrain": b.terrain,
                        "hills_per_seat": b.hills_per_seat,
                        "seed_idx": s_idx,
                        "seed": match_seed,
                        "flip": flip,
                        "seat_a": flip,
                        "seat_b": 1 - flip,
                    })
    return rows, meta


def build_multiseat_prescreen_schedule(
    boards_by_seat: dict[int, list[eval_live_suite.BoardMeta]],
    focal_models: list[eval_live_suite.ModelSpec],
    backgrounds_by_seat: dict[int, list[list[eval_live_suite.ModelSpec]]],
    base_seed: int = 20261280,
    seeds_per_map: int = 2,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """构造 4p/6p 配对预筛选赛程（代表性棋盘 x 种子 x 背景阵容 x 全席位轮转 x 焦点模型对照）。"""
    rows: list[dict[str, Any]] = []
    meta: list[dict[str, Any]] = []
    for sc in sorted(boards_by_seat.keys()):
        b_list = boards_by_seat[sc]
        bg_list = backgrounds_by_seat[sc]
        for bg in bg_list:
            if len(bg) != sc - 1:
                raise ValueError(f"{sc}p 背景阵容长度应为 {sc - 1}，实际为 {len(bg)}")
        for idx_m, b in enumerate(b_list):
            for s_idx in range(seeds_per_map):
                for bg_idx, bg_specs in enumerate(bg_list):
                    match_seed = int(base_seed + sc * 100_000 + idx_m * 1000 + s_idx * 10 + bg_idx)
                    for focal_seat in range(sc):
                        trial_key = f"{sc}p:{b.map_id}:s{s_idx}:bg{bg_idx}:rot{focal_seat}"
                        for focal in focal_models:
                            lineup = list(bg_specs)
                            lineup.insert(focal_seat, focal)
                            mid = f"ms-{sc}p-{b.map_id}-s{s_idx}-bg{bg_idx}-r{focal_seat}-{focal.name}"
                            rows.append({
                                "id": mid,
                                "seed": match_seed,
                                "map": str(b.path),
                                "seat_count": sc,
                                "seats": [sp.seat(i) for i, sp in enumerate(lineup)],
                            })
                            meta.append({
                                "match_id": mid,
                                "trial_key": trial_key,
                                "players": sc,
                                "map_id": b.map_id,
                                "terrain": b.terrain,
                                "hills_per_seat": b.hills_per_seat,
                                "seed_idx": s_idx,
                                "bg_idx": bg_idx,
                                "focal_seat": focal_seat,
                                "focal_model": focal.name,
                                "seed": match_seed,
                            })
    return rows, meta


@contextlib.contextmanager
def acquire_flock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "w", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def execute_matches_capped(
    rows: list[dict[str, Any]],
    replays_dir: Path,
    max_turns: int = 1000,
    workers: int = 2,
    registry: str | Path | None = None,
    use_cpu_locks: bool = True,
) -> float:
    """以严格不超过 2 个并发进程执行 tinybrains 对局批次，保护共享工作站 CPU 预算。"""
    capped_workers = max(1, min(2, int(workers)))
    reg_str = str(Path(registry).resolve()) if registry is not None else str(resolve_registry_path())
    cli = resolve_tinybrains_cli()

    if replays_dir.exists():
        shutil.rmtree(replays_dir)
    replays_dir.mkdir(parents=True, exist_ok=True)

    by_sc: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        by_sc.setdefault(int(r["seat_count"]), []).append(r)

    tasks: list[tuple[str, list[dict[str, Any]]]] = []
    for sc, sc_rows in sorted(by_sc.items()):
        n_chunks = min(capped_workers * 2, len(sc_rows))
        buckets: list[list[dict[str, Any]]] = [[] for _ in range(n_chunks)]
        for i, row in enumerate(sc_rows):
            buckets[i % n_chunks].append(row)
        for c_idx, bucket in enumerate(buckets):
            tasks.append((f"{sc}p_{c_idx}", bucket))

    def _run_one(item: tuple[int, tuple[str, list[dict[str, Any]]]]) -> int:
        slot_id, (tag, chunk_rows) = item
        batch_file = replays_dir / f"_batch_{tag}.json"
        batch_file.write_text(
            json.dumps({"game": "ants", "vars": {"max_turns": int(max_turns)}, "rows": chunk_rows}),
            encoding="utf-8",
        )
        env = os.environ.copy()
        env["TINYBRAINS_REGISTRY"] = reg_str

        def _invoke() -> None:
            res = subprocess.run(
                [cli, str(batch_file), "--out", str(replays_dir)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                env=env,
            )
            if res.returncode != 0:
                raise RuntimeError(f"tinybrains 批次 {tag} 执行失败:\n{res.stderr or res.stdout}")

        try:
            if use_cpu_locks:
                lock_path = DEFAULT_CLUSTER_LOCKS_DIR / f"cpu_slot_{slot_id % capped_workers}.lock"
                with acquire_flock(lock_path):
                    _invoke()
            else:
                _invoke()
        finally:
            batch_file.unlink(missing_ok=True)
        return len(chunk_rows)

    from concurrent.futures import ThreadPoolExecutor

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=capped_workers) as pool:
        list(pool.map(_run_one, [(idx, t) for idx, t in enumerate(tasks)]))
    return time.perf_counter() - t0


def _write_t04_audit_helper(helper_path: Path, dist_dir: Path) -> None:
    engine_js = str((dist_dir / "viz" / "engine.js").resolve())
    code = (
        "import { readFileSync } from 'node:fs';\n"
        f"const {{ allFrames }} = await import({json.dumps('file://' + engine_js)});\n"
        "const files = process.argv.slice(2);\n"
        "const out = {};\n"
        "for (const fp of files) {\n"
        "  const replay = JSON.parse(readFileSync(fp, 'utf8'));\n"
        "  const frames = allFrames(replay);\n"
        "  const byTurn = new Map(frames.map(f => [f.turn, f]));\n"
        "  const active = {};\n"
        "  const lone = {};\n"
        "  for (const f of frames) {\n"
        "    for (const rz of (f.razed || [])) {\n"
        "      const [r, c, owner, by] = rz;\n"
        "      if (by === owner) continue;\n"
        "      const tf = byTurn.get(f.turn);\n"
        "      const stood = tf && (tf.ants || []).some(a => a[0] === r && a[1] === c && a[2] === by);\n"
        "      if (stood) active[by] = (active[by] || 0) + 1;\n"
        "      else lone[by] = (lone[by] || 0) + 1;\n"
        "    }\n"
        "  }\n"
        "  out[replay.match_id || fp] = { active, lone };\n"
        "}\n"
        "process.stdout.write(JSON.stringify(out));\n"
    )
    helper_path.parent.mkdir(parents=True, exist_ok=True)
    helper_path.write_text(code, encoding="utf-8")


def extract_replays_with_t04(replays_dir: Path, dist_dir: Path | None = None) -> list[dict[str, Any]]:
    """调用官方 Wasm 解码器提取全部回放指标，并严格区分主动摧毁蚁穴 (M11) 与孤存尾账 (M14)。"""
    d_dir = dist_dir or resolve_dist_dir()
    records = eval_live_suite.extract_frame_metrics(replays_dir, dist_dir=d_dir)

    lone_files: list[Path] = []
    for rec in records:
        if rec.get("reason") == "lone_survivor" and rec.get("razed_hills"):
            cand_file = replays_dir / f"{rec['match_id']}.json"
            if cand_file.is_file():
                lone_files.append(cand_file)

    t04_map: dict[str, dict[str, dict[str, int]]] = {}
    if lone_files:
        helper_path = DEFAULT_RUNS_DIR / "tmp" / "_t04_razing_audit.mjs"
        _write_t04_audit_helper(helper_path, d_dir)
        chunk_size = 64
        for start in range(0, len(lone_files), chunk_size):
            batch = [str(p.resolve()) for p in lone_files[start : start + chunk_size]]
            res = subprocess.run(
                ["node", str(helper_path), *batch],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
            )
            if res.returncode != 0:
                raise RuntimeError(f"T04 主动摧毁审计脚本执行失败:\n{res.stderr or res.stdout}")
            t04_map.update(json.loads(res.stdout))

    for rec in records:
        mid = rec["match_id"]
        if mid in t04_map:
            act_dict = t04_map[mid].get("active", {})
            lone_dict = t04_map[mid].get("lone", {})
            for s in rec["seats"]:
                sk = str(s["seat"])
                s["active_hills_razed"] = int(act_dict.get(sk, 0))
                s["lone_survivor_hills_credited"] = int(lone_dict.get(sk, 0))
        else:
            for s in rec["seats"]:
                s["active_hills_razed"] = int(s.get("hills_razed", 0))
                s["lone_survivor_hills_credited"] = 0
    return records


def map_clustered_bootstrap(
    map_values: dict[str, float],
    n_boot: int = 10000,
    seed: int = 20261227,
) -> dict[str, Any]:
    """按棋盘为抽样单元执行 10,000 次自助法重抽样，报告均值、标准误与 95% 置信区间。"""
    keys = sorted(map_values.keys())
    if not keys:
        return {"n_maps": 0, "mean": "缺失", "ci95": ["缺失", "缺失"], "se": "缺失"}
    arr = np.array([float(map_values[k]) for k in keys], dtype=np.float64)
    n = len(arr)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    q_lo, q_hi = np.percentile(means, [2.5, 97.5])
    return {
        "n_maps": int(n),
        "n_boot": int(n_boot),
        "mean": round(float(arr.mean()), 6),
        "se": round(float(means.std(ddof=1)), 6),
        "ci95": [round(float(q_lo), 6), round(float(q_hi), 6)],
    }


def leave_one_terrain_out(
    map_to_terrain: dict[str, str],
    map_values: dict[str, float],
) -> dict[str, dict[str, Any]]:
    """留一地形家族敏感性检查，防止单一迷宫或地形主宰统计均值。"""
    terrains = sorted({map_to_terrain[mid] for mid in map_values if mid in map_to_terrain})
    out: dict[str, dict[str, Any]] = {}
    for terr in terrains:
        rem = [v for mid, v in map_values.items() if map_to_terrain.get(mid) != terr]
        if rem:
            out[terr] = {
                "excluded_terrain": terr,
                "remaining_maps": len(rem),
                "mean": round(float(sum(rem) / len(rem)), 6),
            }
    return out


def decompose_antisymmetric_payoff(
    labels: list[str],
    win_matrix: np.ndarray,
) -> dict[str, Any]:
    """对零和支付矩阵执行 Helmholtz-Hodge 反对称分解、三元环 curl 检测、Schur 奇异值与极小极大 Nash 求解。"""
    n = len(labels)
    mat = np.asarray(win_matrix, dtype=np.float64)
    if mat.shape != (n, n):
        raise ValueError(f"胜率矩阵维度应为 ({n}, {n})，实际为 {mat.shape}")
    if not np.allclose(mat + mat.T, 1.0, atol=1e-6):
        raise ValueError("胜率矩阵必须满足零和互补约束 W + W^T = 1")

    skew = mat - 0.5
    ratings = skew.mean(axis=1)
    a_trans = ratings[:, None] - ratings[None, :]
    a_cyc = skew - a_trans

    norm_total = float(np.linalg.norm(skew, ord="fro"))
    norm_trans = float(np.linalg.norm(a_trans, ord="fro"))
    norm_cyc = float(np.linalg.norm(a_cyc, ord="fro"))
    ortho_dot = float(np.sum(a_trans * a_cyc))
    energy_total = norm_total * norm_total
    trans_energy_frac = (norm_trans * norm_trans / energy_total) if energy_total > 1e-18 else 0.0
    cyc_energy_frac = (norm_cyc * norm_cyc / energy_total) if energy_total > 1e-18 else 0.0
    cyc_norm_ratio = (norm_cyc / norm_total) if norm_total > 1e-18 else 0.0

    triples: list[dict[str, Any]] = []
    strict_rps_cycles: list[dict[str, Any]] = []
    for i, j, k in itertools.combinations(range(n), 3):
        curl = float(skew[i, j] + skew[j, k] + skew[k, i])
        fwd = mat[i, j] > 0.5 and mat[j, k] > 0.5 and mat[k, i] > 0.5
        rev = mat[j, i] > 0.5 and mat[k, j] > 0.5 and mat[i, k] > 0.5
        rec = {
            "triple": [labels[i], labels[j], labels[k]],
            "curl": round(curl, 6),
            "abs_curl": round(abs(curl), 6),
            "pairwise_win_rates": [round(float(mat[i, j]), 4), round(float(mat[j, k]), 4), round(float(mat[k, i]), 4)],
            "strict_rps_cycle": bool(fwd or rev),
            "direction": "i>j>k>i" if fwd else ("i<j<k<i" if rev else "transitive"),
        }
        triples.append(rec)
        if fwd or rev:
            strict_rps_cycles.append(rec)

    singular_values = [round(float(s), 6) for s in np.linalg.svd(skew, compute_uv=False)]
    nash_p, duality_gap = solve_symmetric_zero_sum_nash(skew)

    return {
        "labels": list(labels),
        "win_matrix": [[round(float(x), 6) for x in row] for row in mat],
        "skew_matrix": [[round(float(x), 6) for x in row] for row in skew],
        "hodge_ratings": {labels[i]: round(float(ratings[i]), 6) for i in range(n)},
        "a_transitive": [[round(float(x), 6) for x in row] for row in a_trans],
        "a_cyclic": [[round(float(x), 6) for x in row] for row in a_cyc],
        "frobenius_norm_total": round(norm_total, 6),
        "frobenius_norm_transitive": round(norm_trans, 6),
        "frobenius_norm_cyclic": round(norm_cyc, 6),
        "orthogonal_inner_product": ortho_dot,
        "transitive_energy_fraction": round(trans_energy_frac, 6),
        "cyclic_energy_fraction": round(cyc_energy_frac, 6),
        "nontransitivity_norm_ratio": round(cyc_norm_ratio, 6),
        "schur_singular_values": singular_values,
        "triples": sorted(triples, key=lambda x: -x["abs_curl"]),
        "strict_rps_cycles": strict_rps_cycles,
        "nash_mixture": {labels[i]: round(float(nash_p[i]), 6) for i in range(n)},
        "nash_duality_gap": round(float(duality_gap), 8),
    }


def solve_symmetric_zero_sum_nash(
    skew_payoff: np.ndarray,
    iters: int = 20000,
) -> tuple[np.ndarray, float]:
    """采用 Mirror-Prox 外梯度乘法权重法求解对称零和博弈极小极大 Nash 均衡混合分布。"""
    n = skew_payoff.shape[0]
    if n == 0:
        raise ValueError("支付矩阵不能为空")
    if n == 1:
        return np.array([1.0], dtype=np.float64), 0.0

    p = np.full(n, 1.0 / n, dtype=np.float64)
    scale = max(float(np.abs(skew_payoff).max()), 1e-6)
    a_norm = skew_payoff / scale
    eta = 0.5

    avg_p = np.zeros(n, dtype=np.float64)
    avg_count = 0
    best_p = p.copy()
    best_gap = float("inf")

    for t in range(1, iters + 1):
        g1 = a_norm @ p
        l1 = eta * g1
        l1 -= l1.max()
        p_mid = p * np.exp(l1)
        p_mid /= p_mid.sum()

        g2 = a_norm @ p_mid
        l2 = eta * g2
        l2 -= l2.max()
        p = p * np.exp(l2)
        p /= p.sum()

        # 舍弃前 1/4 预热迭代再作平均，加速消除初始离群点拖尾
        if t > iters // 4 or t <= 100:
            if t == (iters // 4) + 1:
                avg_p.fill(0.0)
                avg_count = 0
            avg_p += p_mid
            avg_count += 1
            cur_p = avg_p / float(avg_count)
            payoff_vec = skew_payoff @ cur_p
            # 对称零和博弈 (A^T = -A) 博弈值为 0, 纳什对偶间隙等于 2 * max_i (A p)_i
            gap = float(2.0 * max(0.0, float(payoff_vec.max())))
            if gap < best_gap:
                best_gap = gap
                best_p = cur_p.copy()
            if best_gap <= 1e-9:
                break
    return best_p / best_p.sum(), best_gap


def summarize_exp180_results(
    rr_frame_metrics: list[dict[str, Any]],
    rr_meta: list[dict[str, Any]],
    rr_models: list[str],
    core_models_4x4: list[str],
    ms_frame_metrics: list[dict[str, Any]] | None = None,
    ms_meta: list[dict[str, Any]] | None = None,
    turn_ms: float = 500.0,
) -> dict[str, Any]:
    """汇总 EXP-180 全部 2p 配对对抗、4x4/5x5 支付矩阵分解与 4p/6p 预筛选结果。"""
    by_mid = {r["match_id"]: r for r in rr_frame_metrics}
    pair_entries: dict[tuple[str, str], list[dict[str, Any]]] = {}
    map_to_terrain: dict[str, str] = {}

    for mt in rr_meta:
        mid = mt["match_id"]
        if mid not in by_mid:
            raise KeyError(f"缺少回放记录: {mid}")
        rec = by_mid[mid]
        map_to_terrain[mt["map_id"]] = mt["terrain"]
        sa = next(s for s in rec["seats"] if int(s["seat"]) == int(mt["seat_a"]))
        sb = next(s for s in rec["seats"] if int(s["seat"]) == int(mt["seat_b"]))
        key = (mt["model_a"], mt["model_b"])
        pair_entries.setdefault(key, []).append({
            "meta": mt,
            "seat_a": sa,
            "seat_b": sb,
            "reason": rec["reason"],
        })

    n_all = len(rr_models)
    idx_all = {m: i for i, m in enumerate(rr_models)}
    win_mat_all = np.full((n_all, n_all), 0.5, dtype=np.float64)
    score_diff_all = np.zeros((n_all, n_all), dtype=np.float64)
    active_raze_diff_all = np.zeros((n_all, n_all), dtype=np.float64)

    pairwise_reports: dict[str, Any] = {}
    for (ma, mb), items in sorted(pair_entries.items()):
        seats_a = [x["seat_a"] for x in items]
        seats_b = [x["seat_b"] for x in items]
        agg_a = eval_live_suite.aggregate_seat_metrics(seats_a, turn_ms=turn_ms)
        agg_b = eval_live_suite.aggregate_seat_metrics(seats_b, turn_ms=turn_ms)

        pts_a = [float(s["rank_pct"]) for s in seats_a]
        wins_a = sum(1 for p in pts_a if p > 0.5 + 1e-9)
        draws_a = sum(1 for p in pts_a if abs(p - 0.5) <= 1e-9)
        losses_a = sum(1 for p in pts_a if p < 0.5 - 1e-9)
        sr_a = sum(pts_a) / len(pts_a)
        sr_b = 1.0 - sr_a

        # 按棋盘聚合双向配对结果并执行 10,000 次自助法区间估计
        by_map_pts: dict[str, list[float]] = {}
        by_hills_items: dict[str, list[dict[str, Any]]] = {}
        flip_pts: dict[int, list[float]] = {0: [], 1: []}
        seed_check_ok = True
        pair_groups: dict[tuple[str, int], dict[int, int]] = {}
        for x in items:
            mt = x["meta"]
            sa = x["seat_a"]
            by_map_pts.setdefault(mt["map_id"], []).append(float(sa["rank_pct"]))
            by_hills_items.setdefault(f"{mt['hills_per_seat']}h", []).append(sa)
            flip_pts[int(mt["flip"])].append(float(sa["rank_pct"]))
            pair_groups.setdefault((mt["map_id"], int(mt["seed_idx"])), {})[int(mt["flip"])] = int(mt["seed"])
        for f_map in pair_groups.values():
            if len(f_map) != 2 or f_map[0] != f_map[1]:
                seed_check_ok = False

        map_sr_a = {mid_k: sum(vals) / len(vals) for mid_k, vals in by_map_pts.items()}
        boot_a = map_clustered_bootstrap(map_sr_a, n_boot=10000, seed=20261227)
        loto_a = leave_one_terrain_out(map_to_terrain, map_sr_a)

        act_raze_a = sum(int(s.get("active_hills_razed", 0)) for s in seats_a)
        lone_raze_a = sum(int(s.get("lone_survivor_hills_credited", 0)) for s in seats_a)
        act_raze_b = sum(int(s.get("active_hills_razed", 0)) for s in seats_b)
        lone_raze_b = sum(int(s.get("lone_survivor_hills_credited", 0)) for s in seats_b)

        mean_sdiff = sum(float(sa["score"]) - float(sb["score"]) for sa, sb in zip(seats_a, seats_b)) / len(items)
        mean_act_diff = (act_raze_a - act_raze_b) / float(len(items))

        ia, ib = idx_all[ma], idx_all[mb]
        win_mat_all[ia, ib] = sr_a
        win_mat_all[ib, ia] = sr_b
        score_diff_all[ia, ib] = mean_sdiff
        score_diff_all[ib, ia] = -mean_sdiff
        active_raze_diff_all[ia, ib] = mean_act_diff
        active_raze_diff_all[ib, ia] = -mean_act_diff

        f0_sr = sum(flip_pts[0]) / max(1, len(flip_pts[0]))
        f1_sr = sum(flip_pts[1]) / max(1, len(flip_pts[1]))

        by_hills_summary: dict[str, Any] = {}
        for hk, h_seats in sorted(by_hills_items.items()):
            h_pts = [float(s["rank_pct"]) for s in h_seats]
            by_hills_summary[hk] = {
                "n": len(h_seats),
                "wins": sum(1 for p in h_pts if p > 0.5 + 1e-9),
                "draws": sum(1 for p in h_pts if abs(p - 0.5) <= 1e-9),
                "losses": sum(1 for p in h_pts if p < 0.5 - 1e-9),
                "score_rate_pct": round(100.0 * sum(h_pts) / len(h_pts), 2),
                "hold_pct": round(100.0 * eval_live_suite.aggregate_seat_metrics(h_seats, turn_ms=turn_ms)["hold_rate"], 2),
            }

        pairwise_reports[f"{ma}__vs__{mb}"] = {
            "model_a": ma,
            "model_b": mb,
            "n": len(items),
            "same_seed_flip_verified": seed_check_ok,
            "wdl_a": [wins_a, draws_a, losses_a],
            "score_rate_a": round(sr_a, 6),
            "score_rate_b": round(sr_b, 6),
            "score_rate_a_pct": round(100.0 * sr_a, 2),
            "bootstrap_10k_a": boot_a,
            "leave_one_terrain_out_a": loto_a,
            "flip_symmetry_gap_m06": round(abs(f0_sr - f1_sr), 6),
            "flip0_score_rate": round(f0_sr, 6),
            "flip1_score_rate": round(f1_sr, 6),
            "mean_score_diff_a_minus_b": round(mean_sdiff, 4),
            "active_hills_razed_m11": {ma: act_raze_a, mb: act_raze_b},
            "lone_survivor_hills_m14": {ma: lone_raze_a, mb: lone_raze_b},
            "by_hills": by_hills_summary,
            "metrics_a": agg_a,
            "metrics_b": agg_b,
        }

    core_idx = [idx_all[m] for m in core_models_4x4]
    win_mat_4x4 = win_mat_all[np.ix_(core_idx, core_idx)]
    decomp_4x4 = decompose_antisymmetric_payoff(core_models_4x4, win_mat_4x4)
    decomp_all = decompose_antisymmetric_payoff(rr_models, win_mat_all)

    multiseat_summary: dict[str, Any] = {}
    if ms_frame_metrics and ms_meta:
        ms_by_mid = {r["match_id"]: r for r in ms_frame_metrics}
        per_model_by_seat: dict[str, dict[int, list[dict[str, Any]]]] = {}
        per_model_by_trial: dict[str, dict[str, dict[str, Any]]] = {}
        ms_map_to_terr: dict[str, str] = {}
        for mt in ms_meta:
            rec = ms_by_mid[mt["match_id"]]
            ms_map_to_terr[mt["map_id"]] = mt["terrain"]
            s_rec = next(s for s in rec["seats"] if int(s["seat"]) == int(mt["focal_seat"]))
            fm = mt["focal_model"]
            sc = int(mt["players"])
            per_model_by_seat.setdefault(fm, {}).setdefault(sc, []).append(s_rec)
            per_model_by_trial.setdefault(fm, {})[mt["trial_key"]] = s_rec

        models_ms: dict[str, Any] = {}
        for fm, by_sc in sorted(per_model_by_seat.items()):
            seat_agg: dict[str, Any] = {}
            all_items: list[dict[str, Any]] = []
            for sc, s_items in sorted(by_sc.items()):
                all_items.extend(s_items)
                m_dict = eval_live_suite.aggregate_seat_metrics(s_items, turn_ms=turn_ms)
                m_dict["active_hills_razed_m11"] = sum(int(x.get("active_hills_razed", 0)) for x in s_items)
                m_dict["lone_survivor_hills_m14"] = sum(int(x.get("lone_survivor_hills_credited", 0)) for x in s_items)
                seat_agg[f"{sc}p"] = m_dict
            ov = eval_live_suite.aggregate_seat_metrics(all_items, turn_ms=turn_ms)
            ov["active_hills_razed_m11"] = sum(int(x.get("active_hills_razed", 0)) for x in all_items)
            ov["lone_survivor_hills_m14"] = sum(int(x.get("lone_survivor_hills_credited", 0)) for x in all_items)
            models_ms[fm] = {"overall": ov, "by_seat": seat_agg}

        ms_models_sorted = sorted(models_ms.keys())
        paired_ms: dict[str, Any] = {}
        if len(ms_models_sorted) == 2:
            m0, m1 = ms_models_sorted[0], ms_models_sorted[1]
            # 对每个多席位棋盘内部聚合 (exp101 - exp100) 差值并执行 10,000 次自助法抽样
            by_map_diff: dict[str, list[float]] = {}
            for mt in ms_meta:
                if mt["focal_model"] != m1:
                    continue
                tk = mt["trial_key"]
                d_pp = 100.0 * (
                    float(per_model_by_trial[m1][tk]["rank_pct"])
                    - float(per_model_by_trial[m0][tk]["rank_pct"])
                )
                by_map_diff.setdefault(mt["map_id"], []).append(d_pp)
            map_diff = {mk: sum(vs) / len(vs) for mk, vs in by_map_diff.items()}
            paired_ms = {
                "comparison": f"{m1}_minus_{m0}",
                "bootstrap_10k_pp": map_clustered_bootstrap(map_diff, n_boot=10000, seed=20261280),
                "leave_one_terrain_out_pp": leave_one_terrain_out(ms_map_to_terr, map_diff),
            }

        multiseat_summary = {
            "total_matches": len(ms_meta),
            "models": models_ms,
            "paired_diff": paired_ms,
        }

    return {
        "exp_id": "EXP-180",
        "engine_digest": EXPECTED_ENGINE_DIGEST,
        "core_models_4x4": core_models_4x4,
        "all_models": rr_models,
        "total_2p_matches": len(rr_meta),
        "pairwise_2p": pairwise_reports,
        "payoff_4x4_decomposition": decomp_4x4,
        "payoff_all_decomposition": decomp_all,
        "score_diff_matrix_all": [[round(float(x), 4) for x in row] for row in score_diff_all],
        "active_raze_diff_matrix_all": [[round(float(x), 4) for x in row] for row in active_raze_diff_all],
        "multiseat_prescreen_480": multiseat_summary or "缺失",
    }


# ==============================================================================
# EXP-181: 多风格 ONNX 合规对手家族与严格留出隔离、单列教师研究对照组
# ==============================================================================


@dataclass(frozen=True)
class StyleParams:
    style: str
    hill_gain: float = 0.0
    foe_gain: float = 0.0
    intercept_gain: float = 0.0
    caution_gain: float = 0.0
    cohesion_gain: float = 0.0
    choke_gain: float = 0.0
    stay_bias: float = 0.0
    stay_detour_bias: float = 6.0
    arbitrate_rounds: int = 3


def box_sum_3x3(x: torch.Tensor) -> torch.Tensor:
    """仅使用 ONNX 白名单算子 Slice/Concat/Add 实现无参数 3x3 环面邻域求和。"""
    xh = torch.cat([x[..., -1:, :], x, x[..., :1, :]], dim=-2)
    sh = xh[..., :-2, :] + xh[..., 1:-1, :] + xh[..., 2:, :]
    xw = torch.cat([sh[..., -1:], sh, sh[..., :1]], dim=-1)
    return xw[..., :-2] + xw[..., 1:-1] + xw[..., 2:]


def plus_sum_5pt(x: torch.Tensor) -> torch.Tensor:
    """仅使用单个 4 邻域移位与加法实现紧凑 5 点环面扩散（显著节省 ONNX 节点与字节开销）。"""
    n, e, s, w = nets._shift_4nbr_outgoing(x)
    return x + n + e + s + w


def _dir_gradient_4(field: torch.Tensor) -> torch.Tensor:
    fn, fe, fs, fw = nets._shift_4nbr_outgoing(field)
    return torch.cat([fn - field, fe - field, fs - field, fw - field], dim=1)


class StyleModulatedPolicyWrapper(nn.Module):
    """纯 ONNX opset-17 白名单实现的多风格空间战术调制包装器（兼容 where 与 wavefront 记忆）。"""

    def __init__(self, base_model: nn.Module, params: StyleParams):
        super().__init__()
        if params.style not in ("rush", "defensive", "congestion"):
            raise ValueError(f"不支持的对手风格: {params.style}")
        self.base = base_model
        self.params = params
        self.trunk = getattr(base_model, "trunk", base_model)
        self.channels = int(getattr(base_model, "channels", getattr(self.trunk, "channels", 40)))
        self.memory_ports = bool(getattr(base_model, "memory_ports", False))
        self.memory_kind = getattr(base_model, "memory_kind", None)
        self.memory_planes = int(getattr(base_model, "memory_planes", N_MEMORY))

    def _compute_style_bias(self, board: torch.Tensor, mem_next: torch.Tensor) -> torch.Tensor:
        bf = board.float()
        mf = mem_next.float()
        mine = bf[:, 0:1]
        foes = bf[:, 1:2]
        water = bf[:, 3:4]
        hill_mine = bf[:, 4:5]
        hill_foe = bf[:, 5:6]
        zeros_1 = torch.zeros_like(mine)
        p = self.params

        if p.style == "rush":
            if self.memory_kind == "wavefront":
                hill_field = mf[:, 3:4] / 127.0 + 0.5 * hill_foe
            else:
                hill_field = plus_sum_5pt(plus_sum_5pt(mf[:, 1:2] + hill_foe)) * 0.25
            mine_loc = plus_sum_5pt(mine)
            foes_loc = plus_sum_5pt(foes)
            adv = (mine_loc > (foes_loc - 0.5)).float()
            foe_field = foes_loc * adv
            dir_bias = p.hill_gain * _dir_gradient_4(hill_field) + p.foe_gain * _dir_gradient_4(foe_field)
            stay_col = torch.full_like(zeros_1, float(p.stay_bias))
            return torch.cat([dir_bias, stay_col], dim=1)

        if p.style == "defensive":
            hill_zone = (plus_sum_5pt(plus_sum_5pt(hill_mine)) > 0.5).float()
            threat_field = plus_sum_5pt(foes * hill_zone)
            mine_loc = plus_sum_5pt(mine)
            foes_loc = plus_sum_5pt(foes)
            outnumbered = (foes_loc > mine_loc).float()
            danger_field = foes_loc * outnumbered
            dir_bias = p.intercept_gain * _dir_gradient_4(threat_field) - p.caution_gain * _dir_gradient_4(danger_field)
            stay_col = torch.full_like(zeros_1, float(p.stay_bias))
            return torch.cat([dir_bias, stay_col], dim=1)

        # congestion: 窄通道驻守、局部聚拢与消耗拉锯
        wn, we, ws, ww = nets._shift_4nbr_outgoing(water)
        choke = ((wn + we + ws + ww) > 1.5).float()
        ally_loc = plus_sum_5pt(mine)
        cohesion_field = ally_loc * (0.5 + choke)
        dir_bias = p.cohesion_gain * _dir_gradient_4(cohesion_field)
        stay_col = float(p.stay_bias) + float(p.choke_gain) * choke
        return torch.cat([dir_bias, stay_col], dim=1)

    def forward(self, board: torch.Tensor, memory_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.memory_kind == "wavefront":
            mem_next = self.base.step_memory_i8(board, memory_in)
            mem_in_trunk = torch.cat([mem_next[:, 0:2].float(), mem_next[:, 2:6].float() / 127.0], dim=1)
            feats = self.base.trunk.features(torch.cat([board.float(), mem_in_trunk], dim=1))
            raw_logits = self.base.trunk.head(feats)
        else:
            raw_logits, mem_next = self.base(board, memory_in)

        style_bias = self._compute_style_bias(board, mem_next)
        logits = nets.apply_board_action_masks(raw_logits + style_bias, board)
        logits = nets.arbitrate_policy_logits(
            logits,
            board,
            rounds=self.params.arbitrate_rounds,
            stay_detour_bias=self.params.stay_detour_bias,
        )
        return logits, mem_next


def load_base_model_from_checkpoint(source_path: Path, arch_hint: str | None = None) -> nn.Module:
    """从历史 .pt 检查点或 ONNX 模型恢复基座网络（用于构建互不重迭的多风格对手家族）。"""
    src = resolve_existing_path(source_path)
    if src.suffix == ".onnx":
        onnx_model = onnx.load(str(src))
        inits = {t.name: nh.to_array(t) for t in onnx_model.graph.initializer}
        spec = {"arch": arch_hint or "trunk", "channels": 40, "blocks": 3, "dilate": True}
        base = nets.build(spec, memory="where").eval()
        sd = base.state_dict()
        new_sd = {}
        for k in sd:
            if k == "sources":
                new_sd[k] = torch.from_numpy(inits["sources"].astype(np.int64))
            else:
                new_sd[k] = torch.from_numpy(inits[f"{k}_h"].astype(np.float32))
        base.load_state_dict(new_sd, strict=True)
        return base

    ckpt = torch.load(src, map_location="cpu", weights_only=True)
    budget_micro = dict(export.classes()["micro"])
    if isinstance(ckpt, dict) and isinstance(ckpt.get("spec"), dict):
        budget_micro.update(ckpt["spec"])
    elif arch_hint is not None:
        budget_micro["arch"] = arch_hint
    if budget_micro.get("arch") in ("trunk", "percell", "res_trunk"):
        budget_micro.pop("stride", None)
    mem_val = ckpt.get("memory", "where") if isinstance(ckpt, dict) else "where"
    if mem_val is True:
        mem_val = "where"
    elif mem_val is False:
        mem_val = False
    base = nets.build(budget_micro, memory=mem_val).eval()
    sd = ckpt["trunk"] if (isinstance(ckpt, dict) and "trunk" in ckpt) else ckpt
    base.load_state_dict(sd, strict=True)
    return base


@dataclass(frozen=True)
class OpponentBlueprint:
    opponent_id: str
    family: str
    split: str
    base_checkpoint: str
    arch_hint: str
    params: StyleParams
    description: str


def default_exp181_blueprints() -> list[OpponentBlueprint]:
    """定义训练池与盲测池完全隔离基座检查点与风格参数的多风格对手蓝图。"""
    return [
        # ---- 训练对手池 (严格仅使用 k3 / exp085_fix / exp085 / exp083 / exp033) ----
        OpponentBlueprint(
            opponent_id="idea018_rush_train_wf",
            family="rush",
            split="train",
            base_checkpoint="runs/exp100/k3/best.pt",
            arch_hint="res_trunk",
            params=StyleParams(
                style="rush", hill_gain=2.4, foe_gain=1.2, stay_bias=-2.2, stay_detour_bias=6.0, arbitrate_rounds=3
            ),
            description="训练池速攻家族 (PerBlockResTrunk k3 + wavefront + 前压抢攻调制)",
        ),
        OpponentBlueprint(
            opponent_id="idea018_rush_train_wh",
            family="rush",
            split="train",
            base_checkpoint="runs/exp085/best.pt",
            arch_hint="trunk",
            params=StyleParams(
                style="rush", hill_gain=2.4, foe_gain=1.2, stay_bias=-2.0, stay_detour_bias=6.0, arbitrate_rounds=3
            ),
            description="训练池速攻家族 (Trunk-28 exp085 + where + 仲裁速攻调制)",
        ),
        OpponentBlueprint(
            opponent_id="idea018_defensive_train_wh40",
            family="defensive",
            split="train",
            base_checkpoint="models/exp085_fix/model.onnx",
            arch_hint="trunk",
            params=StyleParams(
                style="defensive", intercept_gain=2.5, caution_gain=2.0, stay_bias=0.80, stay_detour_bias=6.0, arbitrate_rounds=3
            ),
            description="训练池固守家族 (Trunk-40 exp085_fix + where + 蚁穴警卫反击调制)",
        ),
        OpponentBlueprint(
            opponent_id="idea018_defensive_train_wh28",
            family="defensive",
            split="train",
            base_checkpoint="runs/exp083/best.pt",
            arch_hint="trunk",
            params=StyleParams(
                style="defensive", intercept_gain=2.5, caution_gain=2.0, stay_bias=0.90, stay_detour_bias=6.0, arbitrate_rounds=3
            ),
            description="训练池固守家族 (Trunk-28 CompoundTeacher exp083 + where + 固守反击调制)",
        ),
        OpponentBlueprint(
            opponent_id="idea018_congestion_train_wh28",
            family="congestion",
            split="train",
            base_checkpoint="runs/exp033/best.pt",
            arch_hint="trunk",
            params=StyleParams(
                style="congestion", cohesion_gain=1.4, choke_gain=0.80, stay_bias=1.30, stay_detour_bias=2.0, arbitrate_rounds=3
            ),
            description="训练池拥塞家族 (Trunk-28 exp033 + where + 走廊滞留挤压调制)",
        ),
        OpponentBlueprint(
            opponent_id="idea018_congestion_train_wf",
            family="congestion",
            split="train",
            base_checkpoint="runs/exp100/k3/best.pt",
            arch_hint="res_trunk",
            params=StyleParams(
                style="congestion", cohesion_gain=1.2, choke_gain=0.65, stay_bias=-0.35, stay_detour_bias=2.0, arbitrate_rounds=3
            ),
            description="训练池拥塞家族 (PerBlockResTrunk k3 + wavefront + 通道消耗调制)",
        ),
        # ---- 盲测留出对手池 (独立基座检查点 exp092 / exp084 / exp101，严禁泄漏至训练) ----
        OpponentBlueprint(
            opponent_id="idea018_rush_holdout_tr",
            family="rush",
            split="blind_holdout",
            base_checkpoint="runs/exp092/best.pt",
            arch_hint="trunk",
            params=StyleParams(
                style="rush", hill_gain=2.5, foe_gain=1.3, stay_bias=-2.0, stay_detour_bias=5.5, arbitrate_rounds=3
            ),
            description="盲测留出速攻家族 (ThreeRoleTeacher exp092 + where + 独立速攻调制)",
        ),
        OpponentBlueprint(
            opponent_id="idea018_defensive_holdout_rl",
            family="defensive",
            split="blind_holdout",
            base_checkpoint="runs/exp084/best.pt",
            arch_hint="trunk",
            params=StyleParams(
                style="defensive", intercept_gain=2.5, caution_gain=2.0, stay_bias=0.90, stay_detour_bias=6.0, arbitrate_rounds=3
            ),
            description="盲测留出固守家族 (MAPPO exp084 + where + 独立固守调制)",
        ),
        OpponentBlueprint(
            opponent_id="idea018_congestion_holdout_wf",
            family="congestion",
            split="blind_holdout",
            base_checkpoint="runs/exp101/best.pt",
            arch_hint="res_trunk",
            params=StyleParams(
                style="congestion", cohesion_gain=1.3, choke_gain=0.70, stay_bias=-0.25, stay_detour_bias=2.0, arbitrate_rounds=3
            ),
            description="盲测留出拥塞家族 (MAPPO PerBlockResTrunk exp101 + wavefront + 独立拥塞调制)",
        ),
    ]


def build_exp181_opponent_library(
    models_root: Path = DEFAULT_MODELS_DIR,
    manifest_out: Path = DEFAULT_RUNS_DIR / "exp181_opponent_manifest.json",
    registry: str | Path | None = None,
) -> dict[str, Any]:
    """构建并导出全部多风格 ONNX 对手家族，逐一执行 tinybrains check 并生成隔离清单与教师对照组条目。"""
    reg = str(Path(registry).resolve()) if registry is not None else str(resolve_registry_path())
    blueprints = default_exp181_blueprints()

    compliant_entries: list[dict[str, Any]] = []
    for bp in blueprints:
        base_model = load_base_model_from_checkpoint(bp.base_checkpoint, arch_hint=bp.arch_hint)
        wrapped = StyleModulatedPolicyWrapper(base_model, bp.params).eval()
        out_dir = models_root / bp.opponent_id
        metrics = export.export(
            wrapped,
            name="micro",
            out=out_dir,
            method=f"EXP-181 ({bp.family}/{bp.split}): {bp.description}",
            repro=f"python tools/run_idea018.py build-opponents --models-root {models_root}",
            summary=bp.description,
            memory_flat_bytes=102400,
            memory_cell_bytes=1,
        )
        verdict = run_tinybrains_check_gate(out_dir, registry=reg)
        if not verdict["pass"]:
            raise RuntimeError(f"EXP-181 对手 {bp.opponent_id} 未通过 tinybrains check 门禁: {verdict}")
        compliant_entries.append({
            "opponent_id": bp.opponent_id,
            "family": bp.family,
            "split": bp.split,
            "exportable": True,
            "onnx_compliant": True,
            "base_checkpoint": bp.base_checkpoint,
            "arch": metrics.get("arch"),
            "memory_kind": metrics.get("memory_kind"),
            "style_params": asdict(bp.params),
            "model_dir": str(out_dir.resolve()),
            "weights_hash": verdict["weights_hash"],
            "manifest_hash": verdict["manifest_hash"],
            "size_metric_bytes": verdict["size_metric_bytes"],
            "ops_max": verdict["ops_max"],
            "infer_ms_max": verdict["infer_ms_max"],
            "bytes_at_max": (verdict.get("memory") or {}).get("bytes_at_max"),
            "round_trip_checked": ((verdict.get("memory") or {}).get("round_trip") or {}).get("checked"),
            "round_trip_failed": ((verdict.get("memory") or {}).get("round_trip") or {}).get("failed"),
            "tinybrains_check_pass": verdict["pass"],
            "description": bp.description,
        })

    # 独立标明的不可导出教师研究对照组（严禁混入合规模型或训练/盲测 ONNX 对手列表）
    teacher_study_group = [
        {
            "opponent_id": "study_tactical_v2_teacher",
            "family": "heuristic_teacher_study",
            "split": "study_only",
            "exportable": False,
            "onnx_compliant": False,
            "study_only": True,
            "exclude_from_compliant_ranking": True,
            "teacher_class": "TacticalV2Teacher",
            "teacher_params": {"hill_lead": 8, "guard_radius": 8, "repulsion_weight": 0.45},
            "model_dir": "缺失",
            "weights_hash": "缺失",
            "manifest_hash": "缺失",
            "description": "不可导出全棋盘规则启发式教师研究对照（用于量化与规则上限差距，严禁混入合规排行）",
        },
        {
            "opponent_id": "study_tactical_local_teacher",
            "family": "heuristic_teacher_study",
            "split": "study_only",
            "exportable": False,
            "onnx_compliant": False,
            "study_only": True,
            "exclude_from_compliant_ranking": True,
            "teacher_class": "TacticalLocalTeacher",
            "teacher_params": {"hill_lead": 8, "defense_radius": 10},
            "model_dir": "缺失",
            "weights_hash": "缺失",
            "manifest_hash": "缺失",
            "description": "不可导出局部战术规则教师研究对照（用于对比历史基线教师风格，严禁混入合规排行）",
        },
    ]

    manifest = {
        "exp_id": "EXP-181",
        "engine_digest": EXPECTED_ENGINE_DIGEST,
        "compliant_onnx_opponents": compliant_entries,
        "teacher_study_group": teacher_study_group,
        "splits": {
            "train": [e["opponent_id"] for e in compliant_entries if e["split"] == "train"],
            "blind_holdout": [e["opponent_id"] for e in compliant_entries if e["split"] == "blind_holdout"],
            "study_only": [e["opponent_id"] for e in teacher_study_group],
        },
    }
    verify_manifest_isolation(manifest)
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def verify_manifest_isolation(manifest: dict[str, Any]) -> None:
    """强制核验训练对手集、盲测留出对手集与不可导出教师研究对照组之间的硬隔离不变量。"""
    compliant = manifest.get("compliant_onnx_opponents", [])
    study = manifest.get("teacher_study_group", [])
    if not compliant:
        raise ValueError("compliant_onnx_opponents 不能为空")

    train_entries = [e for e in compliant if e.get("split") == "train"]
    holdout_entries = [e for e in compliant if e.get("split") == "blind_holdout"]
    other_entries = [e for e in compliant if e.get("split") not in ("train", "blind_holdout")]
    if other_entries:
        raise ValueError(f"compliant_onnx_opponents 存在非法 split: {[e.get('split') for e in other_entries]}")
    if not train_entries or not holdout_entries:
        raise ValueError("train 与 blind_holdout 对手集均必须非空")

    for e in compliant:
        if not e.get("exportable") or not e.get("onnx_compliant"):
            raise ValueError(f"合规对手列表不得包含不可导出成员: {e.get('opponent_id')}")

    for s in study:
        if s.get("exportable") or s.get("onnx_compliant") or s.get("split") != "study_only":
            raise ValueError(f"教师研究对照组标记错误: {s.get('opponent_id')}")

    train_ids = {e["opponent_id"] for e in train_entries}
    holdout_ids = {e["opponent_id"] for e in holdout_entries}
    study_ids = {s["opponent_id"] for s in study}
    if train_ids & holdout_ids:
        raise ValueError(f"训练与盲测对手 ID 重叠: {sorted(train_ids & holdout_ids)}")
    if (train_ids | holdout_ids) & study_ids:
        raise ValueError(f"合规对手与教师研究组 ID 重叠: {sorted((train_ids | holdout_ids) & study_ids)}")

    train_ckpts = {e["base_checkpoint"] for e in train_entries}
    holdout_ckpts = {e["base_checkpoint"] for e in holdout_entries}
    if train_ckpts & holdout_ckpts:
        raise ValueError(f"训练与盲测对手禁止共享基础检查点: {sorted(train_ckpts & holdout_ckpts)}")

    train_wh = {e["weights_hash"] for e in train_entries}
    holdout_wh = {e["weights_hash"] for e in holdout_entries}
    if train_wh & holdout_wh:
        raise ValueError(f"训练与盲测对手 weights_hash 冲突: {sorted(train_wh & holdout_wh)}")

    train_fams = {e["family"] for e in train_entries}
    holdout_fams = {e["family"] for e in holdout_entries}
    if train_fams != {"rush", "defensive", "congestion"} or holdout_fams != {"rush", "defensive", "congestion"}:
        raise ValueError(f"训练与盲测对手须同时覆盖 rush/defensive/congestion 三大家族，当前 train={train_fams}, holdout={holdout_fams}")


def resolve_opponent_model_dir(entry: dict[str, Any], models_root: Path | None = None) -> Path:
    """解析对手模型目录：若清单绝对路径在跨机同步后失效，则按 models_root/opponent_id 自动重定位。"""
    raw_dir = entry.get("model_dir")
    if raw_dir and raw_dir != "缺失":
        p = Path(raw_dir)
        if (p / "model.onnx").is_file():
            return p.resolve()
    oid = str(entry["opponent_id"])
    for root in (models_root, DEFAULT_MODELS_DIR, REPO_ROOT / "models", MAIN_REPO_ROOT / "models"):
        if root is not None:
            cand = Path(root) / oid
            if (cand / "model.onnx").is_file():
                return cand.resolve()
    raise FileNotFoundError(f"无法解析对手模型目录: {oid} (manifest model_dir={raw_dir})")


def load_opponents_by_split(
    manifest_path: Path,
    split: str,
    requested_ids: list[str] | None = None,
    models_root: Path | None = None,
) -> list[dict[str, Any]]:
    """按切分严格加载对手配置；若训练路径试图访问盲测或研究教师则立即触发 ValueError。"""
    if split not in ("train", "blind_holdout"):
        raise ValueError(f"仅允许加载 train 或 blind_holdout 对手切分，收到: {split}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    verify_manifest_isolation(manifest)
    entries = {e["opponent_id"]: e for e in manifest["compliant_onnx_opponents"]}
    study_ids = {s["opponent_id"] for s in manifest.get("teacher_study_group", [])}

    if requested_ids is not None:
        selected: list[dict[str, Any]] = []
        for oid in requested_ids:
            if oid in study_ids:
                raise ValueError(f"禁止将不可导出教师研究对照组 '{oid}' 传入合规训练或评测池")
            if oid not in entries:
                raise KeyError(f"清单中未找到对手 ID: {oid}")
            if entries[oid]["split"] != split:
                raise ValueError(
                    f"对手隔离违规: 请求了 split='{entries[oid]['split']}' 的 '{oid}' 用于 '{split}' 阶段"
                )
            item = dict(entries[oid])
            if models_root is not None or not Path(str(item.get("model_dir", ""))).exists():
                if (Path(models_root or DEFAULT_MODELS_DIR) / oid / "model.onnx").is_file():
                    item["model_dir"] = str(resolve_opponent_model_dir(item, models_root=models_root))
            selected.append(item)
        return selected
    out = []
    for e in manifest["compliant_onnx_opponents"]:
        if e["split"] == split:
            item = dict(e)
            if models_root is not None or not Path(str(item.get("model_dir", ""))).exists():
                if (Path(models_root or DEFAULT_MODELS_DIR) / item["opponent_id"] / "model.onnx").is_file():
                    item["model_dir"] = str(resolve_opponent_model_dir(item, models_root=models_root))
            out.append(item)
    return out


class CompliantONNXOpponentDriver:
    """支持无记忆、2 通道 where 记忆与 6 通道 wavefront 记忆的 ONNX 策略对手驱动器。"""

    def __init__(self, model_dir: Path | str, name: str | None = None, stochastic: bool = False):
        mdir = Path(model_dir)
        onnx_path = mdir / "model.onnx" if mdir.is_dir() else mdir
        if not onnx_path.is_file():
            raise FileNotFoundError(f"未找到 ONNX 模型文件: {onnx_path}")
        self.name = name or (mdir.name if mdir.is_dir() else onnx_path.stem)
        self.stochastic = stochastic

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        in_shapes = {i.name: i.shape for i in self.session.get_inputs()}
        self.uses_memory = "memory_in" in in_shapes
        if self.uses_memory:
            c_mem = in_shapes["memory_in"][1]
            self.memory_planes = int(c_mem) if isinstance(c_mem, int) else 2
        else:
            self.memory_planes = 0
        self.output_names = [o.name for o in self.session.get_outputs()]

    def act_with_state(
        self,
        obs: dict[str, Any],
        mem_state: np.ndarray | None,
        rng: np.random.Generator,
    ) -> tuple[str, np.ndarray | None]:
        rows, cols = int(obs["size"][0]), int(obs["size"][1])
        feed: dict[str, np.ndarray] = {"board": encode(obs)}
        if self.uses_memory:
            if mem_state is None or mem_state.shape != (1, self.memory_planes, rows, cols):
                mem_in = np.zeros((1, self.memory_planes, rows, cols), dtype=np.int8)
            else:
                mem_in = mem_state
            feed["memory_in"] = mem_in

        outputs = self.session.run(self.output_names, feed)
        policy = outputs[0]
        next_mem = outputs[1].astype(np.int8) if (self.uses_memory and len(outputs) > 1) else None

        mine = obs.get("mine", [])
        if not mine:
            return "", next_mem
        pts = np.asarray(mine, dtype=np.int64).reshape(-1, 2)
        ant_logits = policy[0, :, pts[:, 0], pts[:, 1]].astype(np.float64)
        if self.stochastic:
            shifted = ant_logits - ant_logits.max(axis=1, keepdims=True)
            probs = np.exp(shifted)
            probs /= probs.sum(axis=1, keepdims=True)
            cdf = np.cumsum(probs, axis=1)
            u = rng.random(len(pts)) * cdf[:, -1]
            picks = np.minimum((cdf <= u[:, None]).sum(axis=1), N_MOVES - 1)
        else:
            picks = ant_logits.argmax(axis=1)
        return orders_from_indices(picks, [len(pts)])[0], next_mem


def evaluate_exp181_against_anchor(
    manifest_path: Path,
    anchor_dir: Path,
    maps_dir: Path,
    out_dir: Path,
    max_turns: int = 1000,
    workers: int = 2,
    n_maps: int = 12,
    teacher_eval_maps: int = 6,
    registry: str | Path | None = None,
) -> dict[str, Any]:
    """实测 EXP-181 全部 9 个多风格 ONNX 对手与基准 exp100_cal 的风格差异及非饱和胜率，并单列运行教师研究组。"""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    verify_manifest_isolation(manifest)
    anchor_spec = eval_live_suite.load_model_spec(anchor_dir)
    cache_dir = out_dir / "_board_cache"
    boards_2p = load_board_catalog_filtered(maps_dir, cache_dir=cache_dir, players_filter={2})
    if len(boards_2p) < n_maps:
        raise ValueError(f"2p 棋盘数不足 {n_maps}，实际 {len(boards_2p)}")
    # 均衡选取涵盖 1h/2h/3h 与多种地形的代表性 2p 棋盘
    stride = max(1, len(boards_2p) // n_maps)
    picked_2p = boards_2p[::stride][:n_maps]

    opp_specs = [
        eval_live_suite.ModelSpec(
            name=e["opponent_id"],
            weights=Path(e["model_dir"]) / "model.onnx",
            manifest=Path(e["model_dir"]) / "manifest.json",
        )
        for e in manifest["compliant_onnx_opponents"]
    ]
    all_specs = [anchor_spec] + opp_specs
    pairs = [(anchor_spec.name, sp.name) for sp in opp_specs]
    rows, meta = build_same_seed_h2h_schedule(
        boards_2p=picked_2p,
        models=all_specs,
        base_seed=20261300,
        seeds_per_map=1,
        pairs=pairs,
    )
    replays_dir = out_dir / "exp181_compliant_replays"
    elapsed = execute_matches_capped(
        rows=rows,
        replays_dir=replays_dir,
        max_turns=max_turns,
        workers=workers,
        registry=registry,
    )
    records = extract_replays_with_t04(replays_dir)
    by_mid = {r["match_id"]: r for r in records}

    compliant_results: dict[str, Any] = {}
    entry_by_id = {e["opponent_id"]: e for e in manifest["compliant_onnx_opponents"]}
    for sp in opp_specs:
        opp_items = [mt for mt in meta if mt["model_b"] == sp.name]
        anchor_seats = [
            next(s for s in by_mid[mt["match_id"]]["seats"] if int(s["seat"]) == int(mt["seat_a"]))
            for mt in opp_items
        ]
        opp_seats = [
            next(s for s in by_mid[mt["match_id"]]["seats"] if int(s["seat"]) == int(mt["seat_b"]))
            for mt in opp_items
        ]
        anchor_agg = eval_live_suite.aggregate_seat_metrics(anchor_seats, turn_ms=500.0)
        opp_agg = eval_live_suite.aggregate_seat_metrics(opp_seats, turn_ms=500.0)
        pts_a = [float(s["rank_pct"]) for s in anchor_seats]
        compliant_results[sp.name] = {
            "family": entry_by_id[sp.name]["family"],
            "split": entry_by_id[sp.name]["split"],
            "n": len(opp_items),
            "anchor_score_rate": round(sum(pts_a) / len(pts_a), 6),
            "opponent_score_rate": round(1.0 - sum(pts_a) / len(pts_a), 6),
            "anchor_wdl": [
                sum(1 for p in pts_a if p > 0.5 + 1e-9),
                sum(1 for p in pts_a if abs(p - 0.5) <= 1e-9),
                sum(1 for p in pts_a if p < 0.5 - 1e-9),
            ],
            "anchor_active_razed_m11": sum(int(s["active_hills_razed"]) for s in anchor_seats),
            "opponent_active_razed_m11": sum(int(s["active_hills_razed"]) for s in opp_seats),
            "opponent_style_profile": {
                "hold_rate": opp_agg["hold_rate"],
                "on_own_hill_hold_rate": opp_agg["on_own_hill_hold_rate"],
                "kd_ratio": opp_agg["kd_ratio"],
                "mean_peak_ants": opp_agg["mean_peak_ants"],
                "friendly_collision_rate": opp_agg["friendly_collision_rate"],
                "osc2_rate": opp_agg["osc2_rate"],
                "idle3_rate": opp_agg["idle3_rate"],
            },
            "anchor_metrics": anchor_agg,
        }

    # 单列不可导出教师研究对照组（使用 tinybrains env 执行同种子换边对照）
    teacher_boards = picked_2p[:teacher_eval_maps]
    teacher_study_results = run_teacher_study_matches(
        anchor_dir=anchor_dir,
        boards_2p=teacher_boards,
        max_turns=min(max_turns, 500),
        base_seed=20261400,
    )

    family_profiles: dict[str, dict[str, float]] = {}
    for fam in ("rush", "defensive", "congestion"):
        f_rows = [v for v in compliant_results.values() if v["family"] == fam]
        family_profiles[fam] = {
            "count": len(f_rows),
            "mean_anchor_score_rate": round(sum(r["anchor_score_rate"] for r in f_rows) / len(f_rows), 4),
            "mean_opp_hold_rate": round(sum(r["opponent_style_profile"]["hold_rate"] for r in f_rows) / len(f_rows), 4),
            "mean_opp_peak_ants": round(sum(r["opponent_style_profile"]["mean_peak_ants"] for r in f_rows) / len(f_rows), 2),
            "mean_opp_kd_ratio": round(sum(r["opponent_style_profile"]["kd_ratio"] for r in f_rows) / len(f_rows), 3),
        }

    report = {
        "exp_id": "EXP-181",
        "anchor": anchor_spec.name,
        "maps_evaluated": [b.map_id for b in picked_2p],
        "wall_clock_seconds": round(elapsed, 2),
        "compliant_onnx_results": compliant_results,
        "family_profiles": family_profiles,
        "teacher_study_results": teacher_study_results,
        "teacher_study_warning": "教师研究对照组不可导出为合规 ONNX 参赛构件，严禁混入合规模型排名。",
    }
    report_path = out_dir / "exp181_evaluation_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def run_teacher_study_matches(
    anchor_dir: Path,
    boards_2p: list[eval_live_suite.BoardMeta],
    max_turns: int = 500,
    base_seed: int = 20261400,
) -> dict[str, Any]:
    """在 tinybrains env 中单列评估不可导出启发式教师（TacticalV2Teacher 与 TacticalLocalTeacher）研究对照。"""
    teachers = [
        ("study_tactical_v2_teacher", TacticalV2Teacher(hill_lead=8, guard_radius=8, repulsion_weight=0.45)),
        ("study_tactical_local_teacher", TacticalLocalTeacher(hill_lead=8, defense_radius=10)),
    ]
    anchor_drv = CompliantONNXOpponentDriver(anchor_dir, name=anchor_dir.name, stochastic=False)
    rng = np.random.default_rng(base_seed)
    results: dict[str, Any] = {}

    for t_name, teacher_obj in teachers:
        wins = draws = losses = 0
        total_score_anchor = 0
        total_score_teacher = 0
        match_records: list[dict[str, Any]] = []

        for idx_m, b in enumerate(boards_2p):
            match_seed = int(base_seed + idx_m * 10)
            for flip in (0, 1):
                anchor_seat = flip
                teacher_seat = 1 - flip
                teacher_obj.reset()
                with Env(waves=1, matches_per_wave=1, max_turns=max_turns, seed=match_seed, maps=str(b.path)) as env:
                    step = env.reset()
                    anchor_mem: np.ndarray | None = None
                    teacher_mem: dict | None = None
                    teacher_explored: np.ndarray | None = None
                    while not step.ended:
                        actions = [""] * len(step.seats)
                        for i, s in enumerate(step.seats):
                            if s.seat == anchor_seat:
                                ord_s, anchor_mem = anchor_drv.act_with_state(s.obs, anchor_mem, rng)
                                actions[i] = ord_s
                            else:
                                water, seen = known(s.obs)
                                if isinstance(teacher_obj, TacticalV2Teacher):
                                    teacher_explored = update_explored_from_obs(teacher_explored, s.obs)
                                    mv = teacher_obj.orders(s.obs, water, seen, teacher_mem, explored=teacher_explored)
                                else:
                                    mv = teacher_obj.orders(s.obs, water, seen, teacher_mem)
                                teacher_mem = remember(teacher_mem, s.obs, mode="where")
                                actions[i] = orders_from_indices(mv, [len(s.obs["mine"])])[0]
                        step = env.step(actions)
                    ended = step.ended[0]
                    ra, rt = ended.ranks[anchor_seat], ended.ranks[teacher_seat]
                    sa_val, st_val = ended.scores[anchor_seat], ended.scores[teacher_seat]
                    total_score_anchor += int(sa_val)
                    total_score_teacher += int(st_val)
                    if ra < rt:
                        wins += 1
                    elif ra > rt:
                        losses += 1
                    else:
                        draws += 1
                    match_records.append({
                        "map_id": b.map_id,
                        "seed": match_seed,
                        "flip": flip,
                        "reason": ended.reason,
                        "turns": ended.turns,
                        "anchor_rank": ra,
                        "teacher_rank": rt,
                        "anchor_score": sa_val,
                        "teacher_score": st_val,
                    })

        n = len(match_records)
        sr = (wins + 0.5 * draws) / max(1, n)
        results[t_name] = {
            "exportable": False,
            "onnx_compliant": False,
            "study_only": True,
            "n": n,
            "anchor_wdl": [wins, draws, losses],
            "anchor_score_rate": round(sr, 6),
            "teacher_score_rate": round(1.0 - sr, 6),
            "mean_anchor_score": round(total_score_anchor / max(1, n), 3),
            "mean_teacher_score": round(total_score_teacher / max(1, n), 3),
            "matches": match_records,
        }
    return results


# ==============================================================================
# EXP-182 (T27): PSRO 困难度自适应混合训练与盲测尾部门禁评测
# ==============================================================================


def psro_adaptive_mixture(
    empirical_scores: np.ndarray | list[float],
    eps_min: float = 0.15,
    tau: float = 0.15,
) -> np.ndarray:
    """计算带防遗忘保底均匀混合的 PSRO 困难对手采样概率分布:
    p(pi_j) = (1 - eps_min) * softmax((0.5 - S_j) / tau) + eps_min / |Pi|
    """
    scores = np.asarray(empirical_scores, dtype=np.float64)
    if scores.ndim != 1 or scores.size == 0:
        raise ValueError("empirical_scores 必须是非空一维向量")
    if not (0.0 <= eps_min <= 1.0):
        raise ValueError(f"eps_min 必须在 [0, 1] 范围内，实际为 {eps_min}")
    if tau <= 0.0:
        raise ValueError(f"tau 必须大于 0，实际为 {tau}")

    logits = (0.5 - scores) / float(tau)
    logits -= logits.max()
    exp_l = np.exp(logits)
    softmax_p = exp_l / exp_l.sum()
    uniform_p = np.full(scores.size, 1.0 / float(scores.size), dtype=np.float64)
    probs = (1.0 - float(eps_min)) * softmax_p + float(eps_min) * uniform_p
    probs /= probs.sum()
    return probs


class MixtureOpponentScheduler:
    """支持 fixed_pool、uniform_mixture 与 psro_adaptive 三种受控对手混合调度策略。"""

    def __init__(
        self,
        opponent_ids: list[str],
        regime: str,
        eps_min: float = 0.15,
        tau: float = 0.15,
        seed: int = 1,
        ema_alpha: float = 0.35,
    ):
        if regime not in ("fixed_pool", "uniform_mixture", "psro_adaptive"):
            raise ValueError(f"未知训练混合策略 regime={regime}")
        if not opponent_ids:
            raise ValueError("opponent_ids 不能为空")
        self.opponent_ids = list(opponent_ids)
        self.regime = regime
        self.eps_min = float(eps_min)
        self.tau = float(tau)
        self.ema_alpha = float(ema_alpha)
        self.rng = np.random.default_rng(seed)
        self.empirical_scores = np.full(len(opponent_ids), 0.5, dtype=np.float64)
        self.sample_counts = np.zeros(len(opponent_ids), dtype=np.int64)
        self.match_counts = np.zeros(len(opponent_ids), dtype=np.int64)
        self._fixed_cursor = 0

    def probabilities(self) -> np.ndarray:
        n = len(self.opponent_ids)
        if self.regime in ("fixed_pool", "uniform_mixture"):
            return np.full(n, 1.0 / float(n), dtype=np.float64)
        return psro_adaptive_mixture(self.empirical_scores, eps_min=self.eps_min, tau=self.tau)

    def sample_opponent_id(self) -> str:
        if self.regime == "fixed_pool":
            idx = self._fixed_cursor % len(self.opponent_ids)
            self._fixed_cursor += 1
        elif self.regime == "uniform_mixture":
            idx = int(self.rng.integers(0, len(self.opponent_ids)))
        else:
            probs = self.probabilities()
            idx = int(self.rng.choice(len(self.opponent_ids), p=probs))
        self.sample_counts[idx] += 1
        return self.opponent_ids[idx]

    def update_scores(self, outcomes: dict[str, list[float]]) -> None:
        id_to_idx = {oid: i for i, oid in enumerate(self.opponent_ids)}
        for oid, vals in outcomes.items():
            if oid not in id_to_idx or not vals:
                continue
            idx = id_to_idx[oid]
            batch_mean = float(sum(vals) / len(vals))
            if self.match_counts[idx] == 0:
                self.empirical_scores[idx] = batch_mean
            else:
                self.empirical_scores[idx] = (
                    (1.0 - self.ema_alpha) * self.empirical_scores[idx] + self.ema_alpha * batch_mean
                )
            self.match_counts[idx] += len(vals)

    def state_dict(self) -> dict[str, Any]:
        probs = self.probabilities()
        return {
            "regime": self.regime,
            "eps_min": self.eps_min,
            "tau": self.tau,
            "opponent_ids": list(self.opponent_ids),
            "empirical_scores": {oid: round(float(s), 6) for oid, s in zip(self.opponent_ids, self.empirical_scores)},
            "probabilities": {oid: round(float(p), 6) for oid, p in zip(self.opponent_ids, probs)},
            "sample_counts": {oid: int(c) for oid, c in zip(self.opponent_ids, self.sample_counts)},
            "match_counts": {oid: int(c) for oid, c in zip(self.opponent_ids, self.match_counts)},
        }


class PopulationMAPPORunner:
    """支持多风格 ONNX 对手种群采样与 PSRO 实证胜率反馈的 MAPPO 采集器。"""

    def __init__(
        self,
        model: nn.Module,
        env: Env,
        dev: torch.device,
        reward_config: RewardConfig,
        opponent_drivers: dict[str, CompliantONNXOpponentDriver],
        scheduler: MixtureOpponentScheduler,
        seed: int = 0,
        amp: bool = False,
        max_turns: int = 1000,
        privileged_dim: int = 11,
    ):
        self.model = model
        self.env = env
        self.dev = dev
        self.reward = reward_config
        self.amp = amp
        self.max_turns = max_turns
        self.rng = np.random.default_rng(seed)
        self.opponent_drivers = dict(opponent_drivers)
        self.scheduler = scheduler
        self.step = env.reset()
        self.open: dict[tuple[int, int], MAPPOTrajectory] = {}
        self.memories: dict[tuple[int, int], np.ndarray] = {}
        self.opp_memories: dict[tuple[int, int], np.ndarray | None] = {}
        self.ep_assignments: dict[int, tuple[int, str]] = {}
        self.done: list[MAPPOTrajectory] = []
        self.returns: list[float] = []
        self.recent_outcomes: dict[str, list[float]] = {}
        self.potential_shaping = PotentialShaping(gamma=reward_config.gamma)
        self.credit_assigner = CounterfactualCreditAssigner()
        self.separate_critic = isinstance(model, ActorCriticWithSeparateCritic)
        self.privileged_dim = int(privileged_dim)
        actor = getattr(model, "actor", getattr(model, "trunk", model))
        self.memory_mode = getattr(actor, "memory_kind", "wavefront")
        self.memory_planes = int(getattr(actor, "memory_planes", WAVEFRONT_N_MEMORY))

    def _assignment_for_ep(self, ep: int, seat_count: int) -> tuple[int, str]:
        if ep not in self.ep_assignments:
            learner_seat = int(ep % max(1, seat_count))
            opp_id = self.scheduler.sample_opponent_id()
            self.ep_assignments[ep] = (learner_seat, opp_id)
        return self.ep_assignments[ep]

    def _extract_priv(self, obs: dict, scores: list[int] | None, seat: int, turn: int) -> np.ndarray:
        if self.privileged_dim == 11:
            seat_count = len(scores) if scores else 2
            return extract_privileged_vector_v2(
                obs, scores, seat, turn, max_turns=self.max_turns, seat_count=seat_count
            )
        return extract_privileged_vector(obs, scores, seat, turn, max_turns=self.max_turns)

    def _compute_rival(self, scores: list[int], seat_idx: int) -> float:
        others = [float(s) for i, s in enumerate(scores) if i != seat_idx]
        return (sum(others) / float(len(others))) if others else 0.0

    @torch.no_grad()
    def _act_step(
        self,
        boards: np.ndarray,
        privileged: np.ndarray,
        rows: _AntIndex,
        mem_in: np.ndarray,
    ):
        t_boards = torch.from_numpy(boards).to(self.dev)
        t_priv = torch.from_numpy(privileged).to(self.dev)
        t_mem = torch.from_numpy(mem_in).to(self.dev)
        with _autocast(self.dev, self.amp):
            logits, next_mem_t = self.model.step_actor_raw(t_boards, t_mem)
            values = self.model.forward_critic(t_boards, t_mem, t_priv)
        next_mem_np = next_mem_t.detach().cpu().to(torch.int8).numpy() if next_mem_t is not None else None
        per_ant = logits[rows.board, :, rows.r, rows.c].float()
        logp_all = torch.log_softmax(per_ant, dim=-1)
        probs_all = torch.softmax(per_ant, dim=-1)
        host_logp = logp_all.cpu().numpy()
        host_probs = probs_all.cpu().numpy()
        host_values = values.float().cpu().numpy()

        picks = np.zeros(rows.n, dtype=np.int64)
        ant_logp = np.zeros(rows.n, dtype=np.float32)
        ant_probs = np.zeros((rows.n, N_MOVES), dtype=np.float32)
        if rows.n > 0:
            sub_logp = host_logp[: rows.n]
            sub_probs = host_probs[: rows.n]
            cdf = np.cumsum(sub_probs, axis=1)
            u = self.rng.random(rows.n) * cdf[:, -1]
            picks = np.minimum((cdf <= u[:, None]).sum(axis=1), N_MOVES - 1)
            ant_logp = sub_logp[np.arange(rows.n), picks]
            ant_probs = sub_probs
        return picks, ant_logp, ant_probs, host_values, next_mem_np

    @torch.no_grad()
    def _compute_open_bootstraps(self) -> None:
        for group in self.step.groups:
            keys: list[tuple[int, int]] = []
            priv_list = []
            board_list = []
            mem_list = []
            rows_h, cols_w = group.size
            for k, idx in enumerate(group.indices):
                seat = self.step.seats[idx]
                key = (seat.ep, seat.seat)
                if key not in self.open or not self.open[key].obs:
                    continue
                keys.append(key)
                scores = self.step.scores.get(seat.ep)
                priv_list.append(self._extract_priv(seat.obs, scores, seat.seat, seat.turn))
                b7 = group.boards[k : k + 1]
                if key in self.memories and self.memories[key].shape[2:] == (rows_h, cols_w):
                    mem = self.memories[key]
                else:
                    mem = np.zeros((1, self.memory_planes, rows_h, cols_w), dtype=np.int8)
                board_list.append(b7)
                mem_list.append(mem)
            if not keys:
                continue
            t_boards = torch.from_numpy(np.concatenate(board_list, axis=0)).to(self.dev)
            t_priv = torch.from_numpy(np.stack(priv_list, axis=0)).to(self.dev)
            t_mem = torch.from_numpy(np.concatenate(mem_list, axis=0)).to(self.dev)
            with _autocast(self.dev, self.amp):
                v_next = self.model.forward_critic(t_boards, t_mem, t_priv)
            v_np = v_next.float().cpu().numpy()
            for j, key in enumerate(keys):
                self.open[key].bootstrap_value = float(v_np[j])

    def _close_eliminated(self, key: tuple[int, int], outcome: float) -> None:
        self.memories.pop(key, None)
        traj = self.open.pop(key, None)
        if traj is None or not traj.obs:
            return
        while len(traj.rewards) < len(traj.obs):
            traj.rewards.append(0.0)
        traj.rewards[-1] += self.reward.win * float(outcome)
        traj.finished = True
        traj.bootstrap_value = 0.0
        self.done.append(traj)
        self.returns.append(float(sum(traj.rewards)))

    def _reward_and_close(self, prev) -> None:
        next_seats = {(s.ep, s.seat): s for s in self.step.seats}
        ended_list = list(self.step.ended)
        ended_scores = {e.ep: e.scores for e in ended_list}
        ended_eps = set(ended_scores)

        for seat in prev.seats:
            key = (seat.ep, seat.seat)
            if key not in next_seats and seat.ep not in ended_eps:
                self.opp_memories.pop(key, None)
            traj = self.open.get(key)
            if traj is None or len(traj.rewards) >= len(traj.obs):
                continue
            scores = ended_scores.get(seat.ep) if seat.ep in ended_eps else self.step.scores.get(seat.ep)
            if scores is None:
                traj.rewards.append(0.0)
            else:
                mine = int(scores[seat.seat])
                rival = self._compute_rival(scores, seat.seat)
                ants = 0 if seat.ep in ended_eps else (len(next_seats[key].obs["mine"]) if key in next_seats else 0)
                if not traj.primed:
                    traj.last_score = mine
                    traj.last_rival = rival
                    traj.last_ants = len(seat.obs["mine"])
                    traj.primed = True
                r_step = (
                    self.reward.score * float(mine - traj.last_score)
                    - self.reward.rival * float(rival - traj.last_rival)
                    + self.reward.ants * float(ants - traj.last_ants)
                )
                traj.last_score = mine
                traj.last_rival = rival
                traj.last_ants = ants
                traj.rewards.append(float(r_step))
            if key not in next_seats and seat.ep not in ended_eps:
                self._close_eliminated(key, outcome=-1.0)

        for e in ended_list:
            learner_seat, opp_id = self.ep_assignments.pop(e.ep, (0, self.scheduler.opponent_ids[0]))
            my_rank = e.ranks[learner_seat]
            better = sum(1.0 for x in e.ranks if x > my_rank)
            tied = max(0.0, sum(1.0 for x in e.ranks if x == my_rank) - 1.0)
            score_rate = (better + 0.5 * tied) / max(1.0, float(e.seat_count - 1))
            self.recent_outcomes.setdefault(opp_id, []).append(score_rate)

            for seat_idx in range(e.seat_count):
                key = (e.ep, seat_idx)
                self.memories.pop(key, None)
                self.opp_memories.pop(key, None)
                traj = self.open.pop(key, None)
                if traj is not None and traj.obs:
                    while len(traj.rewards) < len(traj.obs):
                        traj.rewards.append(0.0)
                    outcome = rank_quantile_outcome(e.ranks, seat_idx)
                    traj.rewards[-1] += self.reward.win * outcome
                    traj.finished = True
                    traj.bootstrap_value = 0.0
                    self.done.append(traj)
                    self.returns.append(float(sum(traj.rewards)))

    def collect(self, steps: int) -> dict[str, Any]:
        self.done, self.returns = [], []
        self.recent_outcomes = {}
        for _ in range(steps):
            actions: list[str] = [""] * len(self.step.seats)
            for group in self.step.groups:
                learner_pos: list[int] = []
                learner_indices: list[int] = []
                for k, idx in enumerate(group.indices):
                    seat = self.step.seats[idx]
                    scores = self.step.scores.get(seat.ep)
                    seat_count = len(scores) if scores else 2
                    learner_seat, opp_id = self._assignment_for_ep(seat.ep, seat_count)
                    if seat.seat == learner_seat:
                        learner_pos.append(k)
                        learner_indices.append(idx)
                    else:
                        drv = self.opponent_drivers[opp_id]
                        key = (seat.ep, seat.seat)
                        ord_s, next_m = drv.act_with_state(seat.obs, self.opp_memories.get(key), self.rng)
                        self.opp_memories[key] = next_m
                        actions[idx] = ord_s

                if not learner_indices:
                    continue

                priv_list = []
                board_list = []
                mem_list = []
                rows_h, cols_w = group.size
                for k, idx in zip(learner_pos, learner_indices):
                    seat = self.step.seats[idx]
                    scores = self.step.scores.get(seat.ep)
                    priv_list.append(self._extract_priv(seat.obs, scores, seat.seat, seat.turn))
                    key = (seat.ep, seat.seat)
                    b7 = group.boards[k : k + 1]
                    if key not in self.memories or self.memories[key].shape[2:] != (rows_h, cols_w):
                        self.memories[key] = np.zeros((1, self.memory_planes, rows_h, cols_w), dtype=np.int8)
                    board_list.append(b7)
                    mem_list.append(self.memories[key].copy())

                group_priv = np.stack(priv_list, axis=0)
                group_boards = np.concatenate(board_list, axis=0)
                group_mem = np.concatenate(mem_list, axis=0)

                rows = _AntIndex(self.step.seats, learner_indices).to(self.dev)
                picks, ant_logp, ant_probs, values, next_mem_np = self._act_step(
                    group_boards, group_priv, rows, mem_in=group_mem
                )
                orders = orders_from_indices(picks, rows.counts)
                at = 0
                for g_i, i in enumerate(learner_indices):
                    n = rows.counts[g_i]
                    actions[i] = orders[g_i]
                    seat = self.step.seats[i]
                    key = (seat.ep, seat.seat)
                    if next_mem_np is not None:
                        self.memories[key] = next_mem_np[g_i : g_i + 1].copy()
                    traj = self.open.setdefault(key, MAPPOTrajectory())
                    if not traj.primed:
                        prev_scores = self.step.scores.get(seat.ep)
                        traj.last_score = int(prev_scores[seat.seat]) if prev_scores else 0
                        traj.last_rival = self._compute_rival(prev_scores, seat.seat) if prev_scores else 0.0
                        traj.last_ants = len(seat.obs["mine"])
                        traj.primed = True
                    traj.obs.append(seat.obs)
                    traj.boards.append(group_boards[g_i : g_i + 1])
                    traj.privileged.append(group_priv[g_i : g_i + 1])
                    traj.memories.append(group_mem[g_i : g_i + 1])
                    traj.actions.append(picks[at : at + n])
                    traj.logp.append(ant_logp[at : at + n])
                    traj.action_probs.append(ant_probs[at : at + n])
                    traj.action_values.append(np.zeros((n, N_MOVES), dtype=np.float32))
                    traj.values.append(float(values[g_i]))
                    traj.potentials.append(self.potential_shaping.compute_potential(seat.obs))
                    at += n

            prev = self.step
            self.step = self.env.step(actions)
            self._reward_and_close(prev)

        if self.open and self.step.groups:
            self._compute_open_bootstraps()

        if self.recent_outcomes:
            self.scheduler.update_scores(self.recent_outcomes)

        return {
            "episodes": len(self.done),
            "mean_return": round(float(sum(self.returns) / len(self.returns)), 4) if self.returns else 0.0,
            "scheduler": self.scheduler.state_dict(),
        }

    def harvest(self) -> list[MAPPOTrajectory]:
        batch = list(self.done)
        for key, traj in list(self.open.items()):
            if len(traj.rewards) >= len(traj.obs) and traj.obs:
                batch.append(traj)
                self.open[key] = MAPPOTrajectory(
                    last_score=traj.last_score,
                    last_rival=traj.last_rival,
                    last_ants=traj.last_ants,
                    primed=True,
                )
        return batch


def ensure_disjoint_board_pools(
    train_maps_dir: Path,
    val_maps_dir: Path,
    blind_maps_dir: Path,
    exclude_live_dir: Path | None = None,
) -> dict[str, Any]:
    """生成并验证严格按 canonical_board_hash 隔离的训练、验证与盲测程序化棋盘池。"""
    excluded = set()
    if exclude_live_dir is not None and exclude_live_dir.exists():
        excluded |= gen_procedural_maps.load_excluded_hashes(exclude_live_dir)

    if not (train_maps_dir / "manifest.json").is_file():
        gen_procedural_maps.generate_map_pool(
            out_dir=train_maps_dir,
            base_seed=20261224,
            exclude_boards=exclude_live_dir,
            validate_cli=True,
            registry_path=resolve_registry_path(),
        )
    train_hashes = gen_procedural_maps.load_excluded_hashes(train_maps_dir)

    def _build_subset(out_dir: Path, specs: list[gen_procedural_maps.MapSpec], forbidden: set[str]) -> set[str]:
        if (out_dir / "manifest.json").is_file():
            existing = gen_procedural_maps.load_excluded_hashes(out_dir)
            if not (existing & forbidden):
                return existing
        out_dir.mkdir(parents=True, exist_ok=True)
        for old in out_dir.glob("*.json"):
            old.unlink()
        hashes: set[str] = set()
        entries: list[dict[str, Any]] = []
        written: list[str] = []
        for sp in specs:
            chosen = None
            h_val = ""
            for attempt in range(64):
                cand = gen_procedural_maps.build_board(sp, seed_offset=attempt)
                h = gen_procedural_maps.canonical_board_hash(cand)
                if h not in forbidden and h not in hashes:
                    chosen = cand
                    h_val = h
                    break
            if chosen is None:
                raise RuntimeError(f"无法为 {sp.map_id} 生成哈希不碰撞棋盘")
            hashes.add(h_val)
            mf = out_dir / f"{sp.map_id}.json"
            mf.write_text(json.dumps(chosen, separators=(",", ":")), encoding="utf-8")
            written.append(str(mf.resolve()))
            entries.append({"id": sp.map_id, "path": str(mf.resolve()), "sha256": h_val, "players": sp.players, "style": sp.style})
        cli = resolve_tinybrains_cli()
        env = os.environ.copy()
        env["TINYBRAINS_REGISTRY"] = str(resolve_registry_path())
        res = subprocess.run([cli, "maps", "check", *written], cwd=str(REPO_ROOT), capture_output=True, text=True, env=env)
        if res.returncode != 0:
            raise RuntimeError(f"tinybrains maps check 失败:\n{res.stderr or res.stdout}")
        (out_dir / "manifest.json").write_text(json.dumps({"maps": entries}, indent=2), encoding="utf-8")
        return hashes

    val_specs = [
        gen_procedural_maps.MapSpec("smallva-maze-2p-1h", 36, 36, 2, 1, "maze", 12, 20270101),
        gen_procedural_maps.MapSpec("mediumvb-cave-2p-2h", 48, 48, 2, 2, "cave", 16, 20270102),
        gen_procedural_maps.MapSpec("mediumvc-rooms-2p-2h", 44, 56, 2, 2, "rooms", 16, 20270103),
        gen_procedural_maps.MapSpec("tinyvd-open-2p-1h", 32, 32, 2, 1, "open", 11, 20270104),
        gen_procedural_maps.MapSpec("mediumve-cave-4p-2h", 56, 56, 4, 2, "cave", 17, 20270105),
        gen_procedural_maps.MapSpec("largevf-maze-6p-2h", 66, 78, 6, 2, "maze", 18, 20270106),
    ]
    val_hashes = _build_subset(val_maps_dir, val_specs, excluded | train_hashes)

    blind_specs = [
        gen_procedural_maps.MapSpec("smallba-maze-2p-1h", 28, 36, 2, 1, "maze", 11, 20270201),
        gen_procedural_maps.MapSpec("mediumbb-cave-2p-1h", 40, 48, 2, 1, "cave", 13, 20270202),
        gen_procedural_maps.MapSpec("mediumbc-rooms-2p-2h", 52, 60, 2, 2, "rooms", 16, 20270203),
        gen_procedural_maps.MapSpec("mediumbd-islands-2p-2h", 48, 48, 2, 2, "islands", 15, 20270204),
        gen_procedural_maps.MapSpec("largebe-maze-2p-3h", 60, 68, 2, 3, "maze", 19, 20270205),
        gen_procedural_maps.MapSpec("largebf-cave-2p-3h", 64, 64, 2, 3, "cave", 20, 20270206),
        gen_procedural_maps.MapSpec("smallbg-open-2p-1h", 36, 36, 2, 1, "open", 12, 20270207),
        gen_procedural_maps.MapSpec("smallbh-rooms-2p-1h", 44, 44, 2, 1, "rooms", 14, 20270208),
        gen_procedural_maps.MapSpec("mediumbi-cave-4p-2h", 60, 60, 4, 2, "cave", 17, 20270209),
        gen_procedural_maps.MapSpec("mediumbj-maze-4p-2h", 56, 64, 4, 2, "maze", 17, 20270210),
        gen_procedural_maps.MapSpec("largebk-rooms-4p-3h", 72, 72, 4, 3, "rooms", 20, 20270211),
        gen_procedural_maps.MapSpec("largebl-cave-6p-2h", 72, 78, 6, 2, "cave", 19, 20270212),
    ]
    blind_hashes = _build_subset(blind_maps_dir, blind_specs, excluded | train_hashes | val_hashes)
    return {
        "train_count": len(train_hashes),
        "val_count": len(val_hashes),
        "blind_count": len(blind_hashes),
        "zero_overlap": not (train_hashes & val_hashes) and not (train_hashes & blind_hashes) and not (val_hashes & blind_hashes),
    }


def compute_tail_metrics_m07_m08(
    frame_metrics: list[dict[str, Any]],
    match_meta: list[dict[str, Any]],
    focal_model: str,
) -> dict[str, Any]:
    """计算主终点 M01、最弱对手分片 M07、最差 10% 棋盘尾部 M08 及护栏指标 M35/M36/M40。"""
    by_mid = {r["match_id"]: r for r in frame_metrics}
    by_seat: dict[int, list[dict[str, Any]]] = {}
    by_opp: dict[str, list[float]] = {}
    by_map: dict[str, list[float]] = {}
    map_to_terr: dict[str, str] = {}
    all_seats: list[dict[str, Any]] = []

    for mt in match_meta:
        if mt["focal_model"] != focal_model:
            continue
        rec = by_mid[mt["match_id"]]
        s_rec = next(s for s in rec["seats"] if int(s["seat"]) == int(mt["focal_seat"]))
        all_seats.append(s_rec)
        sc = int(mt["players"])
        by_seat.setdefault(sc, []).append(s_rec)
        by_opp.setdefault(str(mt["opponent_id"]), []).append(float(s_rec["rank_pct"]))
        by_map.setdefault(str(mt["map_id"]), []).append(float(s_rec["rank_pct"]))
        if mt.get("terrain"):
            map_to_terr[str(mt["map_id"])] = str(mt["terrain"])

    if not all_seats:
        raise ValueError(f"未找到模型 {focal_model} 的有效对局指标")

    seat_agg = {
        f"{sc}p": eval_live_suite.aggregate_seat_metrics(items, turn_ms=500.0)
        for sc, items in sorted(by_seat.items())
    }
    m01_weighted, used_weights = eval_live_suite.compute_weighted_live_rank_pct(seat_agg, seat_weights=LIVE_SEAT_WEIGHTS)
    opp_rates = {oid: round(100.0 * sum(vals) / len(vals), 2) for oid, vals in sorted(by_opp.items())}
    worst_opp_id = min(opp_rates, key=lambda k: opp_rates[k])
    m07_worst_opp = opp_rates[worst_opp_id]

    map_rates = {mid: 100.0 * sum(vals) / len(vals) for mid, vals in sorted(by_map.items())}
    sorted_maps = sorted(map_rates.items(), key=lambda kv: (kv[1], kv[0]))
    k_tail = max(1, math.ceil(0.10 * len(sorted_maps)))
    tail_maps = sorted_maps[:k_tail]
    m08_worst_10pct = round(sum(v for _, v in tail_maps) / len(tail_maps), 2)

    overall = eval_live_suite.aggregate_seat_metrics(all_seats, turn_ms=500.0)
    boot_m02 = map_clustered_bootstrap(map_rates, n_boot=10000, seed=20261500)
    loto = leave_one_terrain_out(map_to_terr, map_rates) if map_to_terr else "缺失"

    return {
        "model": focal_model,
        "matches": len(all_seats),
        "m01_weighted_rank_pct": m01_weighted,
        "seat_weights": used_weights,
        "m02_unweighted_map_mean_pct": round(sum(map_rates.values()) / len(map_rates), 2),
        "m07_worst_opponent_pct": m07_worst_opp,
        "m07_worst_opponent_id": worst_opp_id,
        "per_opponent_pct": opp_rates,
        "m08_worst_10pct_boards_pct": m08_worst_10pct,
        "m08_tail_boards": [{"map_id": mk, "rank_pct": round(mv, 2)} for mk, mv in tail_maps],
        "m35_friendly_collision_rate": overall.get("friendly_collision_rate"),
        "m36_hold_rate": overall.get("hold_rate"),
        "m40_on_own_hill_hold_rate": overall.get("on_own_hill_hold_rate"),
        "active_hills_razed_m11": sum(int(s.get("active_hills_razed", 0)) for s in all_seats),
        "lone_survivor_hills_m14": sum(int(s.get("lone_survivor_hills_credited", 0)) for s in all_seats),
        "bootstrap_10k_map_pct": boot_m02,
        "leave_one_terrain_out": loto,
        "overall": overall,
        "by_seat": seat_agg,
    }


def evaluate_model_on_blind_holdout(
    candidate_dirs: list[Path],
    manifest_path: Path,
    blind_maps_dir: Path,
    out_dir: Path,
    max_turns: int = 1000,
    workers: int = 2,
    registry: str | Path | None = None,
    models_root: Path | None = None,
) -> dict[str, Any]:
    """在严格隔离的盲测对手集与盲测棋盘上联合评测候选模型，输出 M01/M07/M08 指标报告。"""
    holdout_opps = load_opponents_by_split(manifest_path, split="blind_holdout", models_root=models_root)
    cache_dir = out_dir / "_blind_board_cache"
    boards = load_board_catalog_filtered(blind_maps_dir, cache_dir=cache_dir)
    if not boards:
        raise ValueError(f"盲测棋盘目录为空: {blind_maps_dir}")

    cand_specs = [eval_live_suite.load_model_spec(d) for d in candidate_dirs]
    opp_specs = {}
    for e in holdout_opps:
        mdir = resolve_opponent_model_dir(e, models_root=models_root)
        opp_specs[e["opponent_id"]] = eval_live_suite.ModelSpec(
            name=e["opponent_id"],
            weights=mdir / "model.onnx",
            manifest=mdir / "manifest.json",
        )

    rows: list[dict[str, Any]] = []
    meta: list[dict[str, Any]] = []
    base_seed = 20261600
    opp_ids = sorted(opp_specs.keys())

    for idx_m, b in enumerate(boards):
        for idx_o, oid in enumerate(opp_ids):
            osp = opp_specs[oid]
            if b.players == 2:
                match_seed = base_seed + idx_m * 100 + idx_o * 10
                for flip in (0, 1):
                    for cand in cand_specs:
                        s0, s1 = (cand, osp) if flip == 0 else (osp, cand)
                        mid = f"blind-2p-{b.map_id}-{oid}-f{flip}-{cand.name}"
                        rows.append({
                            "id": mid,
                            "seed": match_seed,
                            "map": str(b.path),
                            "seat_count": 2,
                            "seats": [s0.seat(0), s1.seat(1)],
                        })
                        meta.append({
                            "match_id": mid,
                            "players": 2,
                            "map_id": b.map_id,
                            "terrain": b.terrain,
                            "focal_model": cand.name,
                            "focal_seat": flip,
                            "opponent_id": oid,
                            "seed": match_seed,
                        })
            else:
                match_seed = base_seed + b.players * 10_000 + idx_m * 100 + idx_o * 10
                focal_seat = (idx_m + idx_o) % b.players
                for cand in cand_specs:
                    seats = [osp.seat(s_i) for s_i in range(b.players)]
                    seats[focal_seat] = cand.seat(focal_seat)
                    mid = f"blind-{b.players}p-{b.map_id}-{oid}-{cand.name}"
                    rows.append({
                        "id": mid,
                        "seed": match_seed,
                        "map": str(b.path),
                        "seat_count": b.players,
                        "seats": seats,
                    })
                    meta.append({
                        "match_id": mid,
                        "players": b.players,
                        "map_id": b.map_id,
                        "terrain": b.terrain,
                        "focal_model": cand.name,
                        "focal_seat": focal_seat,
                        "opponent_id": oid,
                        "seed": match_seed,
                    })

    replays_dir = out_dir / "blind_replays"
    elapsed = execute_matches_capped(rows, replays_dir=replays_dir, max_turns=max_turns, workers=workers, registry=registry)
    records = extract_replays_with_t04(replays_dir)
    models_summary = {
        cand.name: compute_tail_metrics_m07_m08(records, meta, focal_model=cand.name)
        for cand in cand_specs
    }
    report = {
        "exp_id": "EXP-182-BLIND",
        "blind_opponents": opp_ids,
        "blind_maps": [b.map_id for b in boards],
        "wall_clock_seconds": round(elapsed, 2),
        "models": models_summary,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "blind_eval_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def train_exp182_regime(
    regime: str,
    seed: int,
    manifest_path: Path,
    train_maps_dir: Path,
    val_maps_dir: Path,
    out_dir: Path,
    export_dir: Path,
    init_weights: Path | None = None,
    iters: int = 30,
    critic_warmup_iters: int = 3,
    rollout_steps: int = 64,
    waves: int = 2,
    matches_per_wave: int = 4,
    max_turns: int = 1000,
    minibatch: int = 32,
    epochs: int = 4,
    lr: float = 3e-5,
    critic_lr: float = 3e-4,
    kl_coef: float = 0.05,
    target_kl: float = 0.25,
    eps_min: float = 0.15,
    tau: float = 0.15,
    stay_detour_bias: float = 6.0,
    stay_logit_bias: float = -0.75,
    sync_stay_bonus: float = 0.0,
    device_name: str = "auto",
    flock_gpu: bool = False,
    smoke: bool = False,
    registry: str | Path | None = None,
    models_root: Path | None = None,
) -> dict[str, Any]:
    """执行单种子 EXP-182 对手混合训练、验证对局选模与合规导出。"""
    if float(sync_stay_bonus) < 0.0:
        raise ValueError(f"sync_stay_bonus 必须 >= 0.0，实际为 {sync_stay_bonus}")
    train_opps = load_opponents_by_split(manifest_path, split="train", models_root=models_root)
    opp_ids = [e["opponent_id"] for e in train_opps]
    init_pt = init_weights or resolve_existing_path("runs/exp100/k4/best.pt")

    if smoke:
        iters = min(iters, 2)
        critic_warmup_iters = min(critic_warmup_iters, 1)
        rollout_steps = min(rollout_steps, 16)
        max_turns = min(max_turns, 150)

    def _run_impl() -> dict[str, Any]:
        torch.manual_seed(seed)
        np.random.seed(seed)
        dev = select_device() if device_name == "auto" else torch.device(device_name)

        ckpt = torch.load(init_pt, map_location="cpu", weights_only=True)
        spec = dict(export.classes()["micro"])
        if isinstance(ckpt, dict) and isinstance(ckpt.get("spec"), dict):
            spec.update(ckpt["spec"])
        if spec.get("arch") in ("trunk", "percell", "res_trunk"):
            spec.pop("stride", None)
        actor = nets.build(spec, memory="wavefront").to(dev)
        sd = ckpt["trunk"] if (isinstance(ckpt, dict) and "trunk" in ckpt) else ckpt
        actor.load_state_dict(sd, strict=True)

        anchor = nets.build(spec, memory="wavefront").to(dev)
        anchor.load_state_dict(sd, strict=True)
        anchor.eval()
        for p_a in anchor.parameters():
            p_a.requires_grad_(False)

        model = ActorCriticWithSeparateCritic(actor, privileged_dim=11, critic_channels=40).to(dev)
        actor_opt = torch.optim.AdamW(list(model.actor_parameters()), lr=lr, weight_decay=0.0)
        critic_opt = torch.optim.AdamW(list(model.critic_parameters()), lr=critic_lr, weight_decay=1e-4)

        opp_drivers = {
            e["opponent_id"]: CompliantONNXOpponentDriver(
                resolve_opponent_model_dir(e, models_root=models_root),
                name=e["opponent_id"],
                stochastic=False,
            )
            for e in train_opps
        }
        scheduler = MixtureOpponentScheduler(opp_ids, regime=regime, eps_min=eps_min, tau=tau, seed=seed)
        reward_cfg = RewardConfig(score=1.0, rival=0.0, ants=0.02, win=2.0, board_balance="sqrt")

        map_files = sorted(str(p.resolve()) for p in train_maps_dir.glob("*.json") if p.name != "manifest.json")
        if not map_files:
            raise FileNotFoundError(f"训练棋盘目录为空: {train_maps_dir}")

        env = Env(waves=waves, matches_per_wave=matches_per_wave, max_turns=max_turns, maps=map_files, seed=seed)
        runner = PopulationMAPPORunner(
            model=model,
            env=env,
            dev=dev,
            reward_config=reward_cfg,
            opponent_drivers=opp_drivers,
            scheduler=scheduler,
            seed=seed,
            max_turns=max_turns,
            privileged_dim=11,
        )

        out_dir.mkdir(parents=True, exist_ok=True)
        history: list[dict[str, Any]] = []
        best_val_score = -float("inf")
        best_ckpt = out_dir / "best.pt"
        val_maps = sorted(str(p.resolve()) for p in val_maps_dir.glob("*.json") if p.name != "manifest.json")

        try:
            total_iters = critic_warmup_iters + iters
            for it in range(1, total_iters + 1):
                is_warmup = it <= critic_warmup_iters
                t0 = time.monotonic()
                stats = runner.collect(rollout_steps)
                batch = runner.harvest()
                upd = update_mappo(
                    model,
                    actor_opt,
                    batch,
                    reward_cfg,
                    dev,
                    epochs=epochs,
                    clip=0.2,
                    entropy=0.005,
                    minibatch=minibatch,
                    anchor_model=anchor,
                    kl_coef=kl_coef,
                    target_kl=target_kl,
                    critic_only=is_warmup,
                    critic_opt=critic_opt,
                    board_balance="sqrt",
                )
                dt = time.monotonic() - t0
                val_sr: float | str = "缺失"
                if not is_warmup and (it == total_iters or (it - critic_warmup_iters) % max(1, iters // 5) == 0):
                    val_sr, val_outcomes = _quick_validation_score(
                        actor,
                        val_maps,
                        opp_drivers,
                        opp_ids,
                        max_turns=min(max_turns, 300),
                        seed=seed + it,
                        n_eval=2 if smoke else len(opp_ids),
                        stay_detour_bias=stay_detour_bias,
                        stay_logit_bias=stay_logit_bias,
                        arbitrate_rounds=3,
                    )
                    if val_outcomes:
                        scheduler.update_scores(val_outcomes)
                    if isinstance(val_sr, float) and val_sr >= best_val_score:
                        best_val_score = val_sr
                        _save_mappo_checkpoint(out_dir, "best.pt", model, spec, "wavefront", {"iter": it, "val_score_rate": val_sr})

                rec = {
                    "exp_id": f"EXP-182-{regime}",
                    "train_seed": seed,
                    "step": it,
                    "warmup": is_warmup,
                    "sec": round(dt, 2),
                    "val_score_rate": val_sr,
                    **stats,
                    **upd,
                }
                history.append(rec)
                _save_mappo_checkpoint(out_dir, "latest.pt", model, spec, "wavefront", rec)
        finally:
            env.close()

        if not best_ckpt.is_file():
            _save_mappo_checkpoint(out_dir, "best.pt", model, spec, "wavefront", history[-1] if history else {})
        (out_dir / "history.json").write_text(json.dumps(history, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        best_loaded = torch.load(best_ckpt, map_location="cpu", weights_only=True)
        export_trunk = nets.build(spec, memory="wavefront").eval()
        export_trunk.load_state_dict(best_loaded["trunk"], strict=True)
        export_trunk.stay_detour_bias = float(stay_detour_bias)
        export_trunk.arbitrate_rounds = 3
        if stay_logit_bias != 0.0:
            with torch.no_grad():
                export_trunk.trunk.head.bias[4] += float(stay_logit_bias)

        export_model: nn.Module = export_trunk
        if float(sync_stay_bonus) > 0.0:
            best_loaded["sync_stay_bonus"] = float(sync_stay_bonus)
            torch.save(best_loaded, best_ckpt)
            export_model = ConditionalSyncBufferGate(
                export_trunk,
                sync_stay_bonus=float(sync_stay_bonus),
                arbitrate_rounds=3,
                stay_detour_bias=float(stay_detour_bias),
            ).eval()

        exp_metrics = export.export(
            export_model,
            name="micro",
            out=export_dir,
            method=(
                f"EXP-182 {regime} seed={seed} eps_min={eps_min} tau={tau} sync_stay_bonus={float(sync_stay_bonus):.2f}"
                if float(sync_stay_bonus) > 0.0
                else f"EXP-182 {regime} seed={seed} eps_min={eps_min} tau={tau}"
            ),
            repro=(
                f"python tools/run_idea018.py train-psro --regime {regime} --seed {seed} --sync-stay-bonus {float(sync_stay_bonus)}"
                if float(sync_stay_bonus) > 0.0
                else f"python tools/run_idea018.py train-psro --regime {regime} --seed {seed}"
            ),
            summary=f"EXP-182 ({regime}, seed={seed}) PSRO population-trained policy.",
            memory_flat_bytes=102400,
            memory_cell_bytes=1,
        )
        verdict = run_tinybrains_check_gate(export_dir, registry=registry)
        return {
            "regime": regime,
            "seed": seed,
            "train_opponents": opp_ids,
            "best_val_score_rate": best_val_score if best_val_score > -float("inf") else "缺失",
            "final_scheduler": scheduler.state_dict(),
            "sync_stay_bonus": float(sync_stay_bonus),
            "export_dir": str(export_dir.resolve()),
            "export_metrics": exp_metrics,
            "tinybrains_check": verdict,
        }

    if flock_gpu:
        with acquire_flock(DEFAULT_CLUSTER_LOCKS_DIR / "local_gpu.lock"):
            return _run_impl()
    return _run_impl()


def _quick_validation_score(
    actor: nn.Module,
    val_maps: list[str],
    opp_drivers: dict[str, CompliantONNXOpponentDriver],
    opp_ids: list[str],
    max_turns: int = 300,
    seed: int = 1,
    n_eval: int | None = None,
    stay_detour_bias: float = 0.0,
    stay_logit_bias: float = 0.0,
    arbitrate_rounds: int = 3,
) -> tuple[float, dict[str, list[float]]]:
    was_training = actor.training
    orig_detour = float(getattr(actor, "stay_detour_bias", 0.0))
    orig_rounds = int(getattr(actor, "arbitrate_rounds", 3))
    head = getattr(getattr(actor, "trunk", actor), "head", None)
    orig_stay_bias = (
        float(head.bias[4].item())
        if (head is not None and getattr(head, "bias", None) is not None and len(head.bias) > 4)
        else None
    )
    actor.eval()
    rng = np.random.default_rng(seed)
    pts: list[float] = []
    outcomes_by_opp: dict[str, list[float]] = {}
    dev = next(actor.parameters()).device
    total_matches = n_eval if n_eval is not None else len(opp_ids)
    try:
        if hasattr(actor, "stay_detour_bias"):
            actor.stay_detour_bias = float(stay_detour_bias)
        if hasattr(actor, "arbitrate_rounds"):
            actor.arbitrate_rounds = int(arbitrate_rounds)
        if orig_stay_bias is not None and stay_logit_bias != 0.0:
            with torch.no_grad():
                head.bias[4].add_(float(stay_logit_bias))

        for idx in range(total_matches):
            m_path = val_maps[idx % len(val_maps)]
            oid = opp_ids[idx % len(opp_ids)]
            drv = opp_drivers[oid]
            with Env(waves=1, matches_per_wave=1, max_turns=max_turns, seed=seed + idx, maps=m_path) as env:
                step = env.reset()
                mem_actor: torch.Tensor | None = None
                opp_memories: dict[int, np.ndarray | None] = {}
                while not step.ended:
                    actions = [""] * len(step.seats)
                    for i, s in enumerate(step.seats):
                        if s.seat == 0:
                            rows_h, cols_w = int(s.obs["size"][0]), int(s.obs["size"][1])
                            if mem_actor is None or tuple(mem_actor.shape[2:]) != (rows_h, cols_w):
                                mem_actor = torch.zeros((1, WAVEFRONT_N_MEMORY, rows_h, cols_w), dtype=torch.int8, device=dev)
                            with torch.no_grad():
                                logits, mem_actor = actor(torch.from_numpy(encode(s.obs)).to(dev), mem_actor)
                            mine = s.obs["mine"]
                            if mine:
                                rr = torch.tensor([r for r, _ in mine], dtype=torch.long, device=dev)
                                cc = torch.tensor([c for _, c in mine], dtype=torch.long, device=dev)
                                mv = logits[0, :, rr, cc].argmax(dim=0).cpu().numpy()
                                actions[i] = orders_from_indices(mv, [len(mine)])[0]
                        else:
                            s_idx = int(s.seat)
                            ord_s, opp_mem_next = drv.act_with_state(s.obs, opp_memories.get(s_idx), rng)
                            opp_memories[s_idx] = opp_mem_next
                            actions[i] = ord_s
                    step = env.step(actions)
                e = step.ended[0]
                my_rank = e.ranks[0]
                better = sum(1.0 for x in e.ranks if x > my_rank)
                tied = max(0.0, sum(1.0 for x in e.ranks if x == my_rank) - 1.0)
                sr = (better + 0.5 * tied) / max(1.0, float(e.seat_count - 1))
                pts.append(sr)
                outcomes_by_opp.setdefault(oid, []).append(sr)
    finally:
        if hasattr(actor, "stay_detour_bias"):
            actor.stay_detour_bias = orig_detour
        if hasattr(actor, "arbitrate_rounds"):
            actor.arbitrate_rounds = orig_rounds
        if orig_stay_bias is not None and stay_logit_bias != 0.0:
            with torch.no_grad():
                head.bias[4].fill_(orig_stay_bias)
        actor.train(was_training)
    return (float(sum(pts) / len(pts)) if pts else 0.0), outcomes_by_opp
