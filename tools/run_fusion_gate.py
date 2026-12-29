# 跨主线融合门禁、EXP-183/184 评测与 T30 三端一致性和规约校验工具

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TOOLS_DIR = _REPO_ROOT / "tools"
_BASELINES_SRC = _REPO_ROOT / "baselines" / "src"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))
if str(_BASELINES_SRC) not in sys.path:
    sys.path.insert(0, str(_BASELINES_SRC))

import eval_live_suite
import gen_procedural_maps
from tb_baselines import export, nets, planes
from tb_baselines.env import Env
from tb_baselines.idea014_siege import ConditionalSyncBufferGate
from tb_baselines.idea015_recurrent import apply_stay_logit_bias, build_idea015_model

EXPECTED_ENGINE_DIGEST = "sha256:819166e7918117a1cbbd67dc042e7368a076a2dd45cea5122683983912d591e1"
FUSION_RUNS_DIR = _REPO_ROOT / "runs" / "fusion_gate"
FUSION_TMP_DIR = FUSION_RUNS_DIR / "tmp"
PHASE0_STAGE1_SUMMARY_PATH = FUSION_RUNS_DIR / "phase0_stage1_summary.json"
MISSING = "缺失"

ALL_SEVEN_TERRAINS: tuple[str, ...] = (
    "maze",
    "cave",
    "rooms",
    "open",
    "islands",
    "fortress",
    "boulders",
)

D4_PERM_COUNT = 8


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _resolve_cli() -> str:
    found = os.environ.get("TINYBRAINS") or shutil.which("tinybrains")
    if found:
        return found
    brew_cli = Path("/home/linuxbrew/.linuxbrew/bin/tinybrains")
    if brew_cli.exists():
        return str(brew_cli)
    raise FileNotFoundError("未找到 tinybrains 可执行文件")


def _resolve_registry() -> str:
    env_reg = os.environ.get("TINYBRAINS_REGISTRY")
    if env_reg and Path(env_reg).exists():
        return str(Path(env_reg).resolve())
    local_reg = _REPO_ROOT / "baselines" / "games.toml"
    if local_reg.exists():
        return str(local_reg.resolve())
    raise FileNotFoundError("未找到 baselines/games.toml 注册表")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    FUSION_TMP_DIR.mkdir(parents=True, exist_ok=True)
    tmp_file = FUSION_TMP_DIR / f".{path.name}.{os.getpid()}.tmp"
    tmp_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_file, path)


def decode_water_rle(rle: list[int], rows: int, cols: int) -> np.ndarray:
    """将棋盘游程编码解码为二维 uint8 水域掩码矩阵。"""
    flat = np.zeros(rows * cols, dtype=np.uint8)
    at = 0
    for idx in range(0, len(rle) - 1, 2):
        val = int(rle[idx])
        run = int(rle[idx + 1])
        if val:
            flat[at : at + run] = 1
        at += run
    if at != rows * cols:
        raise ValueError(f"water RLE 长度 {at} 与棋盘格数 {rows * cols} 不匹配")
    return flat.reshape(rows, cols)


def _apply_d4_coords_and_grid(
    grid: np.ndarray,
    hills: np.ndarray,
    op_idx: int,
) -> tuple[np.ndarray, list[list[int]]]:
    h, w = grid.shape
    r = hills[:, 0]
    c = hills[:, 1]
    if op_idx == 0:
        g_t, rn, cn = grid, r, c
    elif op_idx == 1:
        g_t, rn, cn = np.rot90(grid, 1), (w - 1) - c, r
    elif op_idx == 2:
        g_t, rn, cn = np.rot90(grid, 2), (h - 1) - r, (w - 1) - c
    elif op_idx == 3:
        g_t, rn, cn = np.rot90(grid, 3), c, (h - 1) - r
    elif op_idx == 4:
        g_t, rn, cn = np.fliplr(grid), r, (w - 1) - c
    elif op_idx == 5:
        g_t, rn, cn = np.flipud(grid), (h - 1) - r, c
    elif op_idx == 6:
        g_t, rn, cn = grid.T, c, r
    elif op_idx == 7:
        g_t, rn, cn = np.rot90(grid, 2).T, (w - 1) - c, (h - 1) - r
    else:
        raise ValueError(f"非法 D4 编号: {op_idx}")
    sorted_hills = sorted([int(rr), int(cc)] for rr, cc in zip(rn.tolist(), cn.tolist()))
    return np.ascontiguousarray(g_t), sorted_hills


def d4_torus_canonical_hash(board: dict[str, Any]) -> str:
    """计算二维环面平移与 D4 二面体群全对称群下的精确几何同构规范 SHA-256 哈希。"""
    rows = int(board["rows"])
    cols = int(board["cols"])
    players = int(board["players"])
    water = decode_water_rle([int(x) for x in board["water"]], rows, cols)
    hills_arr = np.asarray([[int(h[0]) % rows, int(h[1]) % cols] for h in board["hills"]], dtype=np.int64)
    if len(hills_arr) == 0:
        raise ValueError("棋盘 hills 为空，无法锚定环面同构正则化")

    best_key: tuple[int, int, int, bytes, bytes] | None = None
    for anchor_idx, anchor in enumerate(hills_arr):
        ar, ac = int(anchor[0]), int(anchor[1])
        shifted_grid = np.roll(water, shift=(-ar, -ac), axis=(0, 1))
        shifted_hills = np.stack(
            [(hills_arr[:, 0] - ar) % rows, (hills_arr[:, 1] - ac) % cols],
            axis=1,
        )
        for op_idx in range(D4_PERM_COUNT):
            # 对固定 anchor 施加以 (0,0) 为不动点的环面 D4 对称群：变换后再将变换后的 anchor 平移回 (0,0)
            g_raw, _ = _apply_d4_coords_and_grid(shifted_grid, shifted_hills, op_idx)
            gh, gw = g_raw.shape
            r_raw = shifted_hills[:, 0]
            c_raw = shifted_hills[:, 1]
            if op_idx == 0:
                rn, cn = r_raw, c_raw
            elif op_idx == 1:
                rn, cn = (cols - 1) - c_raw, r_raw
            elif op_idx == 2:
                rn, cn = (rows - 1) - r_raw, (cols - 1) - c_raw
            elif op_idx == 3:
                rn, cn = c_raw, (rows - 1) - r_raw
            elif op_idx == 4:
                rn, cn = r_raw, (cols - 1) - c_raw
            elif op_idx == 5:
                rn, cn = (rows - 1) - r_raw, c_raw
            elif op_idx == 6:
                rn, cn = c_raw, r_raw
            else:
                rn, cn = (cols - 1) - c_raw, (rows - 1) - r_raw
            ar_t, ac_t = int(rn[anchor_idx]), int(cn[anchor_idx])
            g_t = np.ascontiguousarray(np.roll(g_raw, shift=(-ar_t, -ac_t), axis=(0, 1)))
            rn_c = (rn - ar_t) % gh
            cn_c = (cn - ac_t) % gw
            h_t = sorted([int(rr), int(cc)] for rr, cc in zip(rn_c.tolist(), cn_c.tolist()))
            hills_bytes = json.dumps(h_t, separators=(",", ":")).encode("utf-8")
            cand = (players, int(gh), int(gw), g_t.tobytes(), hills_bytes)
            if best_key is None or cand < best_key:
                best_key = cand

    assert best_key is not None
    h = hashlib.sha256()
    h.update(f"{best_key[0]}:{best_key[1]}x{best_key[2]}:".encode("utf-8"))
    h.update(best_key[3])
    h.update(b"|")
    h.update(best_key[4])
    return h.hexdigest()


def _load_boards_from_source(source: Path) -> list[tuple[str, dict[str, Any]]]:
    if not source.exists():
        raise FileNotFoundError(f"棋盘来源路径不存在: {source}")
    out: list[tuple[str, dict[str, Any]]] = []
    if source.is_file():
        doc = json.loads(source.read_text(encoding="utf-8"))
        entries = doc.get("maps", doc) if isinstance(doc, dict) else doc
        for item in entries:
            board = item.get("board", item) if isinstance(item, dict) else item
            if isinstance(board, dict) and "water" in board and "hills" in board:
                mid = str(item.get("map_id") or board.get("id") or source.stem)
                out.append((mid, board))
    else:
        for p in sorted(source.glob("*.json")):
            if p.name.startswith("_") or p.name == "manifest.json":
                continue
            doc = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(doc, dict) and "water" in doc and "hills" in doc:
                mid = str(doc.get("id") or p.stem)
                out.append((mid, doc))
    return out


def collect_map_fingerprints(sources: list[Path]) -> dict[str, dict[str, str]]:
    """收集棋盘集的精确哈希与 D4-环面同构规范哈希，用于训练与盲测严格留出校验。"""
    canonical: dict[str, str] = {}
    d4_torus: dict[str, str] = {}
    for src in sources:
        for mid, board in _load_boards_from_source(src):
            canonical[gen_procedural_maps.canonical_board_hash(board)] = f"{src}:{mid}"
            d4_torus[d4_torus_canonical_hash(board)] = f"{src}:{mid}"
    return {"canonical": canonical, "d4_torus": d4_torus}


def verify_blind_isolation(
    blind_maps_source: Path,
    train_map_sources: list[Path],
    blind_opponent_names: set[str],
    train_opponent_names: set[str],
    allow_anchor_regression: set[str] | None = None,
) -> dict[str, Any]:
    """校验盲测棋盘族与盲测对手家族与训练池零重叠、零同构泄漏。"""
    train_fp = collect_map_fingerprints(train_map_sources)
    blind_boards = _load_boards_from_source(blind_maps_source)
    if not blind_boards:
        raise ValueError(f"盲测棋盘目录为空: {blind_maps_source}")

    map_collisions: list[dict[str, str]] = []
    for mid, board in blind_boards:
        c_hash = gen_procedural_maps.canonical_board_hash(board)
        iso_hash = d4_torus_canonical_hash(board)
        if c_hash in train_fp["canonical"]:
            map_collisions.append({"blind_map": mid, "type": "canonical", "train_match": train_fp["canonical"][c_hash]})
        elif iso_hash in train_fp["d4_torus"]:
            map_collisions.append({"blind_map": mid, "type": "d4_torus_iso", "train_match": train_fp["d4_torus"][iso_hash]})

    allowed = allow_anchor_regression or set()
    leaked_opponents = sorted((blind_opponent_names & train_opponent_names) - allowed)
    if map_collisions or leaked_opponents:
        raise ValueError(
            f"盲测留出隔离校验失败！map_collisions={map_collisions[:5]}, leaked_opponents={leaked_opponents}"
        )
    return {
        "isolated": True,
        "blind_maps_checked": len(blind_boards),
        "train_maps_indexed": len(train_fp["d4_torus"]),
        "map_collisions": 0,
        "leaked_opponents": [],
    }


def bootstrap_ci_map_clustered(
    board_deltas: dict[str, float],
    n_boot: int = 10_000,
    seed: int = 20261227,
) -> dict[str, Any]:
    """对棋盘级聚合观测值执行 10,000 次棋盘簇配对 Bootstrap 重采样并提取 95% CI。"""
    if not board_deltas:
        return {
            "n_boards": 0,
            "n_boot": int(n_boot),
            "seed": int(seed),
            "mean": MISSING,
            "ci95_low": MISSING,
            "ci95_high": MISSING,
        }
    vals = np.asarray([float(board_deltas[k]) for k in sorted(board_deltas.keys())], dtype=np.float64)
    n = len(vals)
    mean_v = float(vals.mean())
    if n == 1:
        return {
            "n_boards": 1,
            "n_boot": int(n_boot),
            "seed": int(seed),
            "mean": round(mean_v, 4),
            "ci95_low": round(mean_v, 4),
            "ci95_high": round(mean_v, 4),
        }
    rng = np.random.default_rng(seed)
    chunk = 2000
    boot_means = np.empty(n_boot, dtype=np.float64)
    at = 0
    while at < n_boot:
        k = min(chunk, n_boot - at)
        idx = rng.integers(0, n, size=(k, n))
        boot_means[at : at + k] = vals[idx].mean(axis=1)
        at += k
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n_boards": n,
        "n_boot": int(n_boot),
        "seed": int(seed),
        "mean": round(mean_v, 4),
        "ci95_low": round(float(lo), 4),
        "ci95_high": round(float(hi), 4),
    }


def paired_permutation_p_value(
    board_deltas: dict[str, float],
    n_perm: int = 10_000,
    seed: int = 20261227,
) -> float | str:
    """计算棋盘级配对差值的双侧符号翻转置换检验 p-value。"""
    if not board_deltas:
        return MISSING
    vals = np.asarray([float(board_deltas[k]) for k in sorted(board_deltas.keys())], dtype=np.float64)
    obs = abs(float(vals.mean()))
    if obs == 0.0:
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(vals)))
    perm_means = np.abs((signs * vals).mean(axis=1))
    ge = int(np.sum(perm_means >= obs - 1e-12))
    return round((ge + 1.0) / (n_perm + 1.0), 6)


def leave_one_family_out(board_records: list[dict[str, Any]], value_key: str = "delta_pp") -> dict[str, Any]:
    """执行留一地形家族敏感性检验，防止单一极端迷宫主导全盘均值。"""
    if not board_records:
        return {"families": {}, "min_mean": MISSING, "max_mean": MISSING}
    fams = sorted({str(r.get("terrain", "unknown")) for r in board_records})
    out: dict[str, dict[str, Any]] = {}
    means: list[float] = []
    for fam in fams:
        kept = [float(r[value_key]) for r in board_records if str(r.get("terrain", "unknown")) != fam]
        if not kept:
            out[fam] = {"n_boards_remaining": 0, "mean": MISSING}
            continue
        m = sum(kept) / len(kept)
        means.append(m)
        out[fam] = {"n_boards_remaining": len(kept), "mean": round(m, 4)}
    return {
        "families": out,
        "min_mean": round(min(means), 4) if means else MISSING,
        "max_mean": round(max(means), 4) if means else MISSING,
    }


def holm_bonferroni(p_values: dict[str, float], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    """执行 Holm-Bonferroni 多重比较校正。"""
    items = sorted(p_values.items(), key=lambda kv: (float(kv[1]), kv[0]))
    m = len(items)
    if m == 0:
        return {}
    running_max = 0.0
    rejected_prefix = True
    results: dict[str, dict[str, Any]] = {}
    for rank, (name, raw_p) in enumerate(items):
        p_val = float(raw_p)
        adj = min(1.0, max(running_max, (m - rank) * p_val))
        running_max = adj
        thresh = alpha / float(m - rank)
        if p_val > thresh:
            rejected_prefix = False
        results[name] = {
            "raw_p": round(p_val, 6),
            "adjusted_p": round(adj, 6),
            "threshold": round(thresh, 6),
            "reject_null": bool(rejected_prefix),
        }
    return results


def _find_first_present(obj: Any, keys: tuple[str, ...]) -> Any:
    if isinstance(obj, dict):
        for k in keys:
            if k in obj and obj[k] is not None and obj[k] != "":
                return obj[k]
        for v in obj.values():
            found = _find_first_present(v, keys)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = _find_first_present(item, keys)
            if found is not None:
                return found
    return None


def _collect_track_reports(runs_root: Path, track_dir_name: str) -> list[Path]:
    tdir = runs_root / track_dir_name
    if not tdir.exists():
        return []
    files: list[Path] = []
    for p in sorted(tdir.rglob("*.json")):
        rel_parts = p.relative_to(tdir).parts
        if any(
            part in ("tmp", "replays", "logs", "forks", "maps", "_board_cache", "checkpoints")
            or part.endswith("replays")
            for part in rel_parts
        ):
            continue
        if p.name in ("manifest.json", "batch.json") or p.name.startswith("_batch_"):
            continue
        files.append(p)
    return files


def compile_phase0_stage1_summary(
    runs_root: Path = _REPO_ROOT / "runs",
    out_path: Path = PHASE0_STAGE1_SUMMARY_PATH,
) -> dict[str, Any]:
    """汇总 Phase 0 与 IDEA-011..019 Stage 1 归因产物，缺失项显式标注为 `"缺失"` 并生成 Stage 2 排序。"""
    tracks = ["phase0_diag"] + [f"idea0{i}" for i in range(11, 20)]
    per_track: dict[str, dict[str, Any]] = {}

    for tr in tracks:
        files = _collect_track_reports(runs_root, tr)
        merged_docs: list[dict[str, Any]] = []
        for f in files:
            loaded = json.loads(f.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                merged_docs.append(loaded)

        raw_affected_maps = _find_first_present(
            merged_docs,
            (
                "affected_maps_count",
                "affected_map_count",
                "affected_maps",
                "affected_maps_with_action_flip",
                "affected_maps_flip_count",
                "t06_affected_maps_count",
                "exp100_cal_affected_maps_hidden_congestion",
            ),
        )
        if isinstance(raw_affected_maps, list):
            affected_maps: Any = len(raw_affected_maps)
        else:
            affected_maps = raw_affected_maps

        affected_matches = _find_first_present(
            merged_docs,
            (
                "affected_matches_count",
                "affected_match_count",
                "affected_matches",
                "affected_matches_with_action_flip",
                "affected_matches_flip_count",
                "t06_affected_matches_count",
                "exp100_cal_affected_matches_hidden_congestion",
                "total_non_wins",
            ),
        )
        raze_delta = _find_first_present(
            merged_docs,
            (
                "active_hill_raze_delta",
                "active_hill_raze_delta_exp132",
                "active_raze_delta",
                "hill_raze_delta",
                "t06_1step_raze_delta",
            ),
        )
        trigger_173 = _find_first_present(merged_docs, ("trigger_exp173",))
        check_ok = _find_first_present(merged_docs, ("ok", "check_ok"))
        s_prime = _find_first_present(merged_docs, ("size_metric_bytes",))

        per_track[tr] = {
            "track": tr,
            "report_count": len(files),
            "source_files": [str(p.relative_to(_REPO_ROOT)) for p in files],
            "status": "stage1_reported" if files else "pending",
            "affected_maps": affected_maps if affected_maps is not None else MISSING,
            "affected_matches": affected_matches if affected_matches is not None else MISSING,
            "active_hill_raze_delta": raze_delta if raze_delta is not None else MISSING,
            "trigger_exp173": trigger_173 if (tr == "idea017" and trigger_173 is not None) else (MISSING if tr == "idea017" else "不适用"),
            "tinybrains_check_ok": check_ok if check_ok is not None else MISSING,
            "size_metric_bytes": s_prime if s_prime is not None else MISSING,
        }

    def _priority_key(item: dict[str, Any]) -> tuple[int, float, int, int, str]:
        has_report = 1 if item["report_count"] > 0 else 0
        rd = float(item["active_hill_raze_delta"]) if isinstance(item["active_hill_raze_delta"], (int, float)) else -1e9
        am = int(item["affected_matches"]) if isinstance(item["affected_matches"], int) else -1
        amp = int(item["affected_maps"]) if isinstance(item["affected_maps"], int) else -1
        return (-has_report, -abs(rd) if rd > -1e8 else 1e9, -am, -amp, item["track"])

    ranked_stage2 = sorted(
        [v for k, v in per_track.items() if k != "phase0_diag"],
        key=_priority_key,
    )
    payload = {
        "compiled_at": _utc_now_iso(),
        "tracks": per_track,
        "stage2_priority_order": [
            {
                "rank": idx + 1,
                "track": row["track"],
                "status": row["status"],
                "affected_maps": row["affected_maps"],
                "affected_matches": row["affected_matches"],
                "active_hill_raze_delta": row["active_hill_raze_delta"],
                "trigger_exp173": row["trigger_exp173"],
            }
            for idx, row in enumerate(ranked_stage2)
        ],
    }
    _write_json(out_path, payload)
    return payload


def generate_terrain_all7(
    style: str,
    rows: int,
    cols: int,
    dr: int,
    dc: int,
    players: int,
    rng: random.Random,
) -> list[list[int]]:
    """支持全部 7 类地形族（maze/cave/rooms/open/islands/fortress/boulders）的对称网格生成。"""
    if style in ("maze", "cave", "rooms", "open", "islands"):
        return gen_procedural_maps.generate_terrain(style, rows, cols, dr, dc, players, rng)

    grid = [[0] * cols for _ in range(rows)]
    if style == "boulders":
        n_boulders = max(6, (rows * cols) // (players * 55))
        for _ in range(n_boulders):
            cr, cc = rng.randrange(rows), rng.randrange(cols)
            rad = rng.choice([2, 2, 3, 3, 4])
            for rr in range(cr - rad, cr + rad + 1):
                for cc2 in range(cc - rad, cc + rad + 1):
                    if (rr - cr) ** 2 + (cc2 - cc) ** 2 <= rad * rad:
                        for xr, xc in gen_procedural_maps.orbit_cells(rr % rows, cc2 % cols, dr, dc, rows, cols, players):
                            grid[xr][xc] = 1
        gen_procedural_maps.symmetrize_water(grid, dr, dc, rows, cols, players)
        return grid

    if style == "fortress":
        g_dim = math.gcd(math.gcd(rows, cols), math.gcd(dr, dc))
        pitches = [q for q in (10, 12, 14, 16) if g_dim % q == 0]
        pitch = rng.choice(pitches) if pitches else (10 if min(rows, cols) >= 36 else 8)
        wall_t = 2 if min(rows, cols) >= 36 else 1
        for r in range(rows):
            for c in range(cols):
                if (r % pitch) < wall_t or (c % pitch) < wall_t:
                    grid[r][c] = 1
        gate_w = 2
        for r in range(0, rows, pitch):
            for c in range(0, cols, pitch):
                gc = (c + rng.randrange(wall_t, max(wall_t + 1, pitch - gate_w))) % cols
                for w_off in range(wall_t):
                    for off in range(gate_w):
                        for xr, xc in gen_procedural_maps.orbit_cells((r + w_off) % rows, (gc + off) % cols, dr, dc, rows, cols, players):
                            grid[xr][xc] = 0
                gr = (r + rng.randrange(wall_t, max(wall_t + 1, pitch - gate_w))) % rows
                for w_off in range(wall_t):
                    for off in range(gate_w):
                        for xr, xc in gen_procedural_maps.orbit_cells((gr + off) % rows, (c + w_off) % cols, dr, dc, rows, cols, players):
                            grid[xr][xc] = 0
        gen_procedural_maps.symmetrize_water(grid, dr, dc, rows, cols, players)
        return grid

    raise ValueError(f"未知地形风格: {style}")


def _build_board_all7(spec: gen_procedural_maps.MapSpec, seed_offset: int = 0) -> dict[str, Any]:
    if spec.style in ("maze", "cave", "rooms", "open", "islands"):
        return gen_procedural_maps.build_board(spec, seed_offset=seed_offset)
    # 复用 gen_procedural_maps 的蚁丘安置、BFS 连通性与对称食物逻辑，替换为 7 地形入口
    orig_gen = gen_procedural_maps.generate_terrain
    gen_procedural_maps.generate_terrain = generate_terrain_all7
    try:
        return gen_procedural_maps.build_board(spec, seed_offset=seed_offset)
    finally:
        gen_procedural_maps.generate_terrain = orig_gen


def envelope_map_specs(base_seed: int = 20261227, compact: bool = False) -> list[gen_procedural_maps.MapSpec]:
    """构造覆盖 2p/4p/6p/8p x 1h/2h/3h x 24x24..120x124 x 7 地形族的完整包络测试棋盘规格。"""
    specs_raw: list[tuple[int, int, int, int, str, int]] = []
    # 覆盖全部 7 类地形、4 类席位、3 类蚁穴与 24x24..120x124 尺寸边界
    seat_dims: dict[int, list[tuple[int, int]]] = {
        2: [(24, 24), (36, 48), (64, 64), (96, 96), (120, 124)],
        4: [(36, 48), (48, 64), (64, 64), (96, 96), (120, 124)],
        6: [(60, 72), (72, 84), (80, 96), (96, 96), (120, 120)],
        8: [(80, 96), (96, 96), (120, 124)],
    }
    if compact:
        # 紧凑全覆盖抽样：保证每个 (seat, hill) 与每个 (terrain) 与极值尺寸 (24x24, 120x124) 均至少出现一次
        grid_cells = [
            (24, 24, 2, 1, "maze"),
            (36, 48, 2, 2, "fortress"),
            (64, 64, 2, 3, "boulders"),
            (48, 64, 4, 1, "cave"),
            (64, 64, 4, 2, "rooms"),
            (96, 96, 4, 3, "islands"),
            (60, 72, 6, 1, "open"),
            (80, 96, 6, 2, "fortress"),
            (96, 96, 6, 3, "boulders"),
            (80, 96, 8, 1, "open"),
            (96, 96, 8, 2, "cave"),
            (120, 124, 8, 3, "rooms"),
            (120, 124, 2, 2, "islands"),
            (120, 124, 4, 1, "maze"),
        ]
        for idx, (r, c, p, h, st) in enumerate(grid_cells, start=1):
            specs_raw.append((r, c, p, h, st, 8 + p * h))
    else:
        idx = 0
        for p in (2, 4, 6, 8):
            dims = seat_dims[p]
            for h in (1, 2, 3):
                for t_idx, st in enumerate(ALL_SEVEN_TERRAINS):
                    r, c = dims[(idx + t_idx) % len(dims)]
                    if p == 2 and h == 1 and t_idx == 0:
                        r, c = 24, 24
                    elif p == 8 and h == 3 and t_idx == 0:
                        r, c = 120, 124
                    elif h == 3 and max(r, c) < 48:
                        r, c = 64, 64
                    elif p == 2 and h == 2 and t_idx == 1:
                        r, c = 120, 124
                    specs_raw.append((r, c, p, h, st, 8 + p * h))
                    idx += 1

    out: list[gen_procedural_maps.MapSpec] = []
    for idx, (r, c, p, h, st, food_ps) in enumerate(specs_raw, start=1):
        prefix = gen_procedural_maps._size_bucket_prefix(r, c)
        tag = gen_procedural_maps._alpha_tag(idx)
        out.append(
            gen_procedural_maps.MapSpec(
                map_id=f"{prefix}env{tag}-{st}-{p}p-{h}h",
                rows=r,
                cols=c,
                players=p,
                hills_per_seat=h,
                style=st,
                food_per_seat=food_ps,
                seed=base_seed + idx * 103,
                shift_pick=0,
            )
        )
    return out


def build_full_envelope_boards(
    out_dir: Path,
    base_seed: int = 20261227,
    compact: bool = False,
    exclude_sources: list[Path] | None = None,
    validate_cli: bool = True,
) -> dict[str, Any]:
    """生成并通过引擎校验覆盖全席位/全蚁穴/全尺寸/7 地形族的包络评测棋盘。"""
    excluded_d4: set[str] = set()
    if exclude_sources:
        excluded_d4 = set(collect_map_fingerprints(exclude_sources)["d4_torus"].keys())

    specs = envelope_map_specs(base_seed=base_seed, compact=compact)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.json"):
        old.unlink()

    written: list[str] = []
    entries: list[dict[str, Any]] = []
    seen_d4: set[str] = set()

    for spec in specs:
        chosen: dict[str, Any] | None = None
        iso_hash = ""
        for attempt in range(24):
            cand = _build_board_all7(spec, seed_offset=attempt)
            ih = d4_torus_canonical_hash(cand)
            if ih not in excluded_d4 and ih not in seen_d4:
                chosen = cand
                iso_hash = ih
                break
        if chosen is None:
            raise RuntimeError(f"无法生成无碰撞包络棋盘: {spec.map_id}")
        seen_d4.add(iso_hash)
        mf = out_dir / f"{spec.map_id}.json"
        mf.write_text(json.dumps(chosen, separators=(",", ":")), encoding="utf-8")
        written.append(str(mf.resolve()))
        entries.append(
            {
                "id": spec.map_id,
                "path": str(mf.resolve()),
                "rows": spec.rows,
                "cols": spec.cols,
                "players": spec.players,
                "hills_per_seat": spec.hills_per_seat,
                "terrain": spec.style,
                "d4_torus_sha256": iso_hash,
            }
        )

    if validate_cli:
        cli = _resolve_cli()
        env = os.environ.copy()
        env["TINYBRAINS_REGISTRY"] = _resolve_registry()
        for start in range(0, len(written), 32):
            chunk = written[start : start + 32]
            proc = subprocess.run(
                [cli, "maps", "check", *chunk],
                cwd=str(_REPO_ROOT),
                capture_output=True,
                text=True,
                env=env,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"tinybrains maps check 拒绝包络棋盘:\n{proc.stdout}\n{proc.stderr}")

    manifest = {
        "count": len(entries),
        "compact": compact,
        "terrains": sorted({e["terrain"] for e in entries}),
        "seats": sorted({e["players"] for e in entries}),
        "hills_per_seat": sorted({e["hills_per_seat"] for e in entries}),
        "validated_by_engine": validate_cli,
        "maps": entries,
    }
    _write_json(out_dir / "manifest.json", manifest)
    return manifest


def split_active_and_lone_razes_node(replays_dir: Path, dist_dir: Path | None = None) -> dict[str, dict[int, dict[str, int]]]:
    """调用官方 dist/viz/engine.js 解码全部回放帧，按 turn.rs:384-410 口径拆分 M11 主动摧毁与 M14 孤存尾账。"""
    resolved_dist = (dist_dir or (_REPO_ROOT / "dist")).resolve()
    engine_js = resolved_dist / "viz" / "engine.js"
    if not engine_js.is_file():
        raise FileNotFoundError(f"未找到官方回放解码器 {engine_js}，无法拆分主动摧毁与尾账")

    FUSION_TMP_DIR.mkdir(parents=True, exist_ok=True)
    helper_mjs = FUSION_TMP_DIR / f"split_razes_{os.getpid()}.mjs"
    helper_mjs.write_text(
        "\n".join(
            [
                "import { readdirSync, readFileSync } from 'node:fs';",
                "import { join, resolve } from 'node:path';",
                "import { pathToFileURL } from 'node:url';",
                f"const {{ allFrames }} = await import({json.dumps(engine_js.as_uri())});",
                "const dir = resolve(process.argv[2]);",
                "const out = {};",
                "for (const fn of readdirSync(dir).sort()) {",
                "  if (!fn.endsWith('.json') || fn.startsWith('_batch_')) continue;",
                "  const rep = JSON.parse(readFileSync(join(dir, fn), 'utf8'));",
                "  const frames = allFrames(rep);",
                "  const seats = {};",
                "  for (const f of frames) {",
                "    const onCell = new Set();",
                "    for (const a of f.ants || []) onCell.add(`${a[0]},${a[1]},${a[2]}`);",
                "    for (const rz of f.razed || []) {",
                "      const [r, c, own, by] = rz;",
                "      if (by === own || by === undefined || by === null) continue;",
                "      if (!seats[by]) seats[by] = { active_razes: 0, lone_survivor_razes: 0 };",
                "      if (onCell.has(`${r},${c},${by}`)) seats[by].active_razes += 1;",
                "      else seats[by].lone_survivor_razes += 1;",
                "    }",
                "  }",
                "  out[rep.match_id || fn.replace(/\\.json$/, '')] = seats;",
                "}",
                "console.log(JSON.stringify(out));",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    try:
        proc = subprocess.run(
            ["node", str(helper_mjs), str(replays_dir.resolve())],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        raw = json.loads(proc.stdout)
        return {
            mid: {int(s): v for s, v in seats.items()}
            for mid, seats in raw.items()
        }
    finally:
        helper_mjs.unlink(missing_ok=True)


def _board_weighted_arm_scores(
    arm_records: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], float]:
    """将对局级记录按 (map_id) 聚合为棋盘级独立观测单元，并计算席位加权得分。"""
    by_board: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in arm_records:
        by_board[str(r["map_id"])].append(r)

    board_summary: dict[str, dict[str, Any]] = {}
    by_seat_vals: dict[int, list[float]] = defaultdict(list)
    for mid, recs in sorted(by_board.items()):
        mean_rp = 100.0 * sum(float(x["rank_pct"]) for x in recs) / len(recs)
        players = int(recs[0]["players"])
        terrain = str(recs[0].get("terrain", "unknown"))
        board_summary[mid] = {
            "map_id": mid,
            "players": players,
            "terrain": terrain,
            "rank_pct": round(mean_rp, 4),
            "n_matches": len(recs),
        }
        by_seat_vals[players].append(mean_rp)

    present = sorted(by_seat_vals.keys())
    norm_w = eval_live_suite._normalize_seat_weights(present, seat_weights=eval_live_suite.LIVE_SEAT_WEIGHTS)
    weighted = sum((sum(by_seat_vals[sc]) / len(by_seat_vals[sc])) * w for sc, w in norm_w.items()) if norm_w else 0.0
    return board_summary, round(weighted, 4)


def compute_2x2_factorial_analysis(
    arm_records: dict[str, list[dict[str, Any]]],
    n_boot: int = 10_000,
    seed: int = 20261227,
) -> dict[str, Any]:
    """对 Baseline / A-only / B-only / A+B 四臂执行 2x2 析因拆解、10,000-Bootstrap CI、LOFO 与 Holm-Bonferroni 检验。"""
    required_arms = ("baseline", "a_only", "b_only", "ab")
    for arm in required_arms:
        if arm not in arm_records or not arm_records[arm]:
            raise ValueError(f"2x2 析因分析缺少策略臂 '{arm}' 的评测记录")

    board_maps: dict[str, dict[str, dict[str, Any]]] = {}
    weighted_scores: dict[str, float] = {}
    for arm in required_arms:
        bsum, w_score = _board_weighted_arm_scores(arm_records[arm])
        board_maps[arm] = bsum
        weighted_scores[arm] = w_score

    shared_boards = sorted(
        set(board_maps["baseline"])
        & set(board_maps["a_only"])
        & set(board_maps["b_only"])
        & set(board_maps["ab"])
    )
    if not shared_boards:
        raise ValueError("四个析因策略臂之间没有共同棋盘")

    def _paired_arm_stats(cand_arm: str, ref_arm: str, boot_seed: int) -> dict[str, Any]:
        deltas = {
            mid: board_maps[cand_arm][mid]["rank_pct"] - board_maps[ref_arm][mid]["rank_pct"]
            for mid in shared_boards
        }
        lofo_rows = [
            {
                "map_id": mid,
                "terrain": board_maps[cand_arm][mid]["terrain"],
                "delta_pp": deltas[mid],
            }
            for mid in shared_boards
        ]
        boot = bootstrap_ci_map_clustered(deltas, n_boot=n_boot, seed=boot_seed)
        pval = paired_permutation_p_value(deltas, n_perm=n_boot, seed=boot_seed + 1)
        lofo = leave_one_family_out(lofo_rows, value_key="delta_pp")
        return {
            "bootstrap_ci95": boot,
            "raw_p": pval,
            "leave_one_family_out": lofo,
        }

    eff_a = _paired_arm_stats("a_only", "baseline", seed + 10)
    eff_b = _paired_arm_stats("b_only", "baseline", seed + 20)
    eff_ab = _paired_arm_stats("ab", "baseline", seed + 30)
    best_single_arm = "a_only" if weighted_scores["a_only"] >= weighted_scores["b_only"] else "b_only"
    eff_ab_vs_single = _paired_arm_stats("ab", best_single_arm, seed + 40)

    interaction_deltas = {
        mid: (
            (board_maps["ab"][mid]["rank_pct"] - board_maps["b_only"][mid]["rank_pct"])
            - (board_maps["a_only"][mid]["rank_pct"] - board_maps["baseline"][mid]["rank_pct"])
        )
        for mid in shared_boards
    }
    interaction_boot = bootstrap_ci_map_clustered(interaction_deltas, n_boot=n_boot, seed=seed + 50)

    raw_p_map: dict[str, float] = {}
    for k, st in (("a_vs_base", eff_a), ("b_vs_base", eff_b), ("ab_vs_base", eff_ab), ("ab_vs_best_single", eff_ab_vs_single)):
        if isinstance(st["raw_p"], (int, float)):
            raw_p_map[k] = float(st["raw_p"])
    holm = holm_bonferroni(raw_p_map)

    ab_ci_lo = eff_ab["bootstrap_ci95"]["ci95_low"]
    ab_mean_delta = eff_ab["bootstrap_ci95"]["mean"]
    single_delta = eff_ab_vs_single["bootstrap_ci95"]["mean"]

    # 护栏统计（M08 最差 10% 棋盘尾部，M36 HOLD，M40 己方蚁穴 HOLD）
    ab_board_scores = sorted(board_maps["ab"][mid]["rank_pct"] for mid in shared_boards)
    tail_k = max(1, int(math.ceil(0.10 * len(ab_board_scores))))
    ab_worst_10_pct = round(sum(ab_board_scores[:tail_k]) / tail_k, 4)

    ab_all_orders = sum(int(x.get("all_orders", 0)) for x in arm_records["ab"])
    ab_hold_orders = sum(int(x.get("hold_orders", 0)) for x in arm_records["ab"])
    ab_hill_steps = sum(int(x.get("on_own_hill_steps", 0)) for x in arm_records["ab"])
    ab_hill_holds = sum(int(x.get("on_own_hill_hold_orders", 0)) for x in arm_records["ab"])
    ab_hold_rate = ab_hold_orders / max(ab_all_orders, 1)
    ab_own_hill_hold = (ab_hill_holds / ab_hill_steps) if ab_hill_steps > 0 else 0.0

    promote_ab = (
        isinstance(ab_mean_delta, (int, float))
        and isinstance(ab_ci_lo, (int, float))
        and ab_mean_delta >= 2.0
        and ab_ci_lo > 0.0
        and isinstance(single_delta, (int, float))
        and single_delta >= 0.0
        and ab_hold_rate <= 0.08
        and ab_own_hill_hold <= 0.05
    )

    return {
        "shared_boards": len(shared_boards),
        "weighted_scores": weighted_scores,
        "best_single_arm": best_single_arm,
        "effects": {
            "a_vs_base": eff_a,
            "b_vs_base": eff_b,
            "ab_vs_base": eff_ab,
            "ab_vs_best_single": eff_ab_vs_single,
            "interaction_ab": interaction_boot,
        },
        "holm_bonferroni": holm,
        "ab_guardrails": {
            "worst_10_pct_boards_m08": ab_worst_10_pct,
            "hold_rate_m36": round(ab_hold_rate, 6),
            "on_own_hill_hold_rate_m40": round(ab_own_hill_hold, 6),
        },
        "verdict": "PROMOTE_AB" if promote_ab else "HOLD_OR_KEEP_SINGLE",
    }


def run_exp183_factorial(
    baseline_dir: Path,
    a_only_dir: Path,
    b_only_dir: Path,
    ab_dir: Path,
    blind_maps_source: Path,
    blind_opponents: list[str],
    train_map_sources: list[Path],
    train_opponent_names: set[str],
    out_dir: Path = FUSION_RUNS_DIR / "exp183",
    max_turns: int = 1000,
    turn_ms: float = 500.0,
    workers: int = 4,
    seed: int = 20261227,
) -> dict[str, Any]:
    """执行 EXP-183 (T28) 跨主线 2x2 析因盲测评测并输出完整统计与 L1-L7 报告。"""
    arm_specs = [
        eval_live_suite.load_model_spec(baseline_dir, name="baseline"),
        eval_live_suite.load_model_spec(a_only_dir, name="a_only"),
        eval_live_suite.load_model_spec(b_only_dir, name="b_only"),
        eval_live_suite.load_model_spec(ab_dir, name="ab"),
    ]
    opponents = eval_live_suite.resolve_opponents(
        opponent_names=[],
        models_root=_REPO_ROOT / "models",
        starter_root=None,
        explicit_specs=blind_opponents,
    )
    isolation = verify_blind_isolation(
        blind_maps_source=blind_maps_source,
        train_map_sources=train_map_sources,
        blind_opponent_names=set(opponents.keys()),
        train_opponent_names=train_opponent_names,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    boards = eval_live_suite.load_board_catalog(blind_maps_source, cache_dir=out_dir / "_board_cache")
    board_by_id = {b.map_id: b for b in boards}
    rows, trial_meta, _ = eval_live_suite.build_paired_live_schedule(
        boards=boards,
        evaluated_models=arm_specs,
        opponents=opponents,
        seed=seed,
        trials_2p_per_opp=1,
        trials_multiseat=2,
        include_h2h=False,
    )
    replays_dir = out_dir / "replays"
    elapsed = eval_live_suite.execute_match_rows(
        rows=rows,
        replays_dir=replays_dir,
        max_turns=max_turns,
        workers=workers,
        registry=_resolve_registry(),
    )
    frame_metrics = eval_live_suite.extract_frame_metrics(replays_dir)
    raze_split = split_active_and_lone_razes_node(replays_dir)
    by_mid = {r["match_id"]: r for r in frame_metrics}

    arm_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_arm_opp: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for mt in trial_meta:
        mid = mt["match_id"]
        rec = by_mid[mid]
        bm = board_by_id[mt["map_id"]]
        seat_idx = int(mt["focal_seat"])
        seat_rec = dict(next(s for s in rec["seats"] if int(s["seat"]) == seat_idx))
        razes = (raze_split.get(mid) or {}).get(seat_idx) or {"active_razes": 0, "lone_survivor_razes": 0}
        seat_rec["map_id"] = bm.map_id
        seat_rec["players"] = bm.players
        seat_rec["terrain"] = bm.terrain
        seat_rec["active_razes_m11"] = razes["active_razes"]
        seat_rec["lone_survivor_razes_m14"] = razes["lone_survivor_razes"]
        arm = mt["focal_model"]
        arm_records[arm].append(seat_rec)
        if mt.get("opp_2p"):
            by_arm_opp[arm][str(mt["opp_2p"])].append(float(seat_rec["rank_pct"]) * 100.0)

    factorial = compute_2x2_factorial_analysis(arm_records, n_boot=10_000, seed=seed)
    opp_m07 = {}
    for arm, opp_map in by_arm_opp.items():
        if opp_map:
            opp_means = {o: round(sum(vs) / len(vs), 4) for o, vs in opp_map.items()}
            opp_m07[arm] = {"by_opponent": opp_means, "worst_opponent_m07": min(opp_means.values())}
        else:
            opp_m07[arm] = MISSING

    raze_summary = {
        arm: {
            "active_razes_m11": sum(int(r["active_razes_m11"]) for r in recs),
            "lone_survivor_razes_m14": sum(int(r["lone_survivor_razes_m14"]) for r in recs),
            "forfeits": sum(1 for r in recs if r.get("forfeit")),
            "strikes": sum(int(r.get("strikes", 0)) for r in recs),
            "max_infer_ms": round(max(float(r.get("infer_us_max", 0)) / 1000.0 for r in recs), 2),
        }
        for arm, recs in arm_records.items()
    }

    report = {
        "exp_id": "EXP-183",
        "task_id": "T28",
        "created_at": _utc_now_iso(),
        "wall_clock_seconds": round(elapsed, 2),
        "blind_isolation": isolation,
        "total_matches": len(rows),
        "turn_ms_limit": turn_ms,
        "factorial": factorial,
        "worst_opponent_m07": opp_m07,
        "raze_and_safety_summary": raze_summary,
    }
    _write_json(out_dir / "suite_report.json", report)
    return report


def evaluate_envelope_slices(
    frame_metrics: list[dict[str, Any]],
    boards: list[eval_live_suite.BoardMeta],
    trial_meta: list[dict[str, Any]],
    candidate_name: str,
    baseline_name: str,
    turn_ms: float = 500.0,
) -> dict[str, Any]:
    """统计 EXP-184 (T29) 全包络 2p/4p/6p/8p x 1h/2h/3h x 24x24..120x124 x 7 地形族分片与最坏切片指标。"""
    by_mid = {r["match_id"]: r for r in frame_metrics}
    board_by_id = {b.map_id: b for b in boards}
    models = [baseline_name, candidate_name] if candidate_name != baseline_name else [candidate_name]

    out_models: dict[str, Any] = {}
    for model_name in models:
        all_items: list[dict[str, Any]] = []
        by_seat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_hills: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_seat_hills: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_terrain: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_size: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_board: dict[str, list[float]] = defaultdict(list)

        for mt in trial_meta:
            if mt["focal_model"] != model_name:
                continue
            rec = by_mid[mt["match_id"]]
            bm = board_by_id[mt["map_id"]]
            seat_rec = next(s for s in rec["seats"] if int(s["seat"]) == int(mt["focal_seat"]))
            all_items.append(seat_rec)
            by_seat[f"{bm.players}p"].append(seat_rec)
            by_hills[f"{bm.hills_per_seat}h"].append(seat_rec)
            by_seat_hills[f"{bm.players}p-{bm.hills_per_seat}h"].append(seat_rec)
            by_terrain[bm.terrain].append(seat_rec)
            by_size[bm.size_label].append(seat_rec)
            by_board[bm.map_id].append(float(seat_rec["rank_pct"]) * 100.0)

        # 按协议仅对 2p/4p/6p 应用线上权重，8p 单列为扩展压力切片
        live_seat_metrics = {
            k: eval_live_suite.aggregate_seat_metrics(v, turn_ms=turn_ms)
            for k, v in sorted(by_seat.items())
            if k in ("2p", "4p", "6p")
        }
        weighted_m01, seat_w = eval_live_suite.compute_weighted_live_rank_pct(live_seat_metrics)
        board_means = sorted(sum(vs) / len(vs) for vs in by_board.values())
        tail_k = max(1, int(math.ceil(0.10 * len(board_means)))) if board_means else 0
        m08_worst10 = round(sum(board_means[:tail_k]) / tail_k, 4) if tail_k > 0 else MISSING

        seat_hills_agg = {k: eval_live_suite.aggregate_seat_metrics(v, turn_ms=turn_ms) for k, v in sorted(by_seat_hills.items())}
        terrain_agg = {k: eval_live_suite.aggregate_seat_metrics(v, turn_ms=turn_ms) for k, v in sorted(by_terrain.items())}
        size_agg = {k: eval_live_suite.aggregate_seat_metrics(v, turn_ms=turn_ms) for k, v in sorted(by_size.items())}

        worst_sh = min(((k, v["rank_pct"]) for k, v in seat_hills_agg.items()), key=lambda kv: kv[1], default=(MISSING, MISSING))
        worst_tr = min(((k, v["rank_pct"]) for k, v in terrain_agg.items()), key=lambda kv: kv[1], default=(MISSING, MISSING))
        worst_sz = min(((k, v["rank_pct"]) for k, v in size_agg.items()), key=lambda kv: kv[1], default=(MISSING, MISSING))

        overall = eval_live_suite.aggregate_seat_metrics(all_items, turn_ms=turn_ms)
        out_models[model_name] = {
            "weighted_live_rank_pct_m01": weighted_m01,
            "seat_weights_used": seat_w,
            "unweighted_board_mean_m02": round(sum(board_means) / len(board_means), 4) if board_means else MISSING,
            "worst_10_pct_boards_m08": m08_worst10,
            "worst_seat_hills_m09": {"slice": worst_sh[0], "rank_pct": worst_sh[1]},
            "worst_terrain_slice": {"slice": worst_tr[0], "rank_pct": worst_tr[1]},
            "worst_size_slice": {"slice": worst_sz[0], "rank_pct": worst_sz[1]},
            "overall": overall,
            "by_seat": {k: eval_live_suite.aggregate_seat_metrics(v, turn_ms=turn_ms) for k, v in sorted(by_seat.items())},
            "stress_8p": eval_live_suite.aggregate_seat_metrics(by_seat["8p"], turn_ms=turn_ms) if "8p" in by_seat else MISSING,
            "by_hills": {k: eval_live_suite.aggregate_seat_metrics(v, turn_ms=turn_ms) for k, v in sorted(by_hills.items())},
            "by_seat_hills": seat_hills_agg,
            "by_terrain": terrain_agg,
            "by_size": size_agg,
        }

    return out_models


def run_exp184_envelope_sweep(
    candidate_dir: Path,
    baseline_dir: Path,
    opponents: list[str] | None = None,
    out_dir: Path = FUSION_RUNS_DIR / "exp184",
    compact: bool = False,
    max_turns: int = 1000,
    turn_ms: float = 500.0,
    workers: int = 4,
    seed: int = 20261227,
) -> dict[str, Any]:
    """执行 EXP-184 (T29) 全包络最坏切片压力横扫。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    maps_dir = out_dir / "envelope_maps"
    manifest = build_full_envelope_boards(maps_dir, base_seed=seed, compact=compact, validate_cli=True)

    cand_spec = eval_live_suite.load_model_spec(candidate_dir, name="candidate")
    base_spec = eval_live_suite.load_model_spec(baseline_dir, name="baseline")
    eval_models = [base_spec] if candidate_dir.resolve() == baseline_dir.resolve() else [base_spec, cand_spec]

    opp_dict = eval_live_suite.resolve_opponents(
        opponent_names=eval_live_suite.DEFAULT_OPPONENTS if not opponents else [],
        models_root=_REPO_ROOT / "models",
        starter_root=Path("/home/host/project/ants-starter/models"),
        explicit_specs=opponents,
    )
    boards = eval_live_suite.load_board_catalog(maps_dir, cache_dir=out_dir / "_board_cache")
    rows, trial_meta, _ = eval_live_suite.build_paired_live_schedule(
        boards=boards,
        evaluated_models=eval_models,
        opponents=opp_dict,
        seed=seed,
        trials_2p_per_opp=1,
        trials_multiseat=1,
        include_h2h=False,
    )
    replays_dir = out_dir / "replays"
    elapsed = eval_live_suite.execute_match_rows(
        rows=rows,
        replays_dir=replays_dir,
        max_turns=max_turns,
        workers=workers,
        registry=_resolve_registry(),
    )
    frame_metrics = eval_live_suite.extract_frame_metrics(replays_dir)
    cand_key = "candidate" if candidate_dir.resolve() != baseline_dir.resolve() else "baseline"
    slices = evaluate_envelope_slices(
        frame_metrics=frame_metrics,
        boards=boards,
        trial_meta=trial_meta,
        candidate_name=cand_key,
        baseline_name="baseline",
        turn_ms=turn_ms,
    )
    cand_ov = slices[cand_key]["overall"]
    gate_pass = (
        cand_ov["forfeits"] == 0
        and cand_ov["strikes"] == 0
        and cand_ov["max_infer_ms"] <= turn_ms
        and cand_ov["hold_rate"] <= 0.08
        and cand_ov["on_own_hill_hold_rate"] <= 0.05
    )
    report = {
        "exp_id": "EXP-184",
        "task_id": "T29",
        "created_at": _utc_now_iso(),
        "wall_clock_seconds": round(elapsed, 2),
        "envelope_manifest": {
            "count": manifest["count"],
            "terrains": manifest["terrains"],
            "seats": manifest["seats"],
            "hills_per_seat": manifest["hills_per_seat"],
        },
        "total_matches": len(rows),
        "candidate_verdict": "PASS" if gate_pass else "FAIL",
        "models": slices,
    }
    _write_json(out_dir / "exp184_envelope_report.json", report)
    return report


def run_deny_sh_check() -> dict[str, Any]:
    """执行 ./tools/deny.sh 核验引擎游戏逻辑纯整数确定性约束。"""
    proc = subprocess.run(
        ["sh", str(_REPO_ROOT / "tools" / "deny.sh")],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
    )
    return {
        "pass": proc.returncode == 0,
        "returncode": proc.returncode,
        "stdout": proc.stdout.strip() or MISSING,
        "stderr": proc.stderr.strip() or MISSING,
    }


def run_tinybrains_check(
    model_dir: Path,
    weight_class: str = "micro",
    flat_bytes: int = 102_400,
    cell_bytes: int = 1,
    expect_zero_memory: bool = False,
) -> dict[str, Any]:
    """运行官方 tinybrains check --json 并校验 M78–M81（体积、延迟、算子白名单、记忆预算与 202/202 往返）。"""
    spec = eval_live_suite.load_model_spec(model_dir)
    manifest_doc = json.loads(spec.manifest.read_text(encoding="utf-8"))
    input_names = [i["name"] for i in manifest_doc.get("inputs", [])]
    output_names = [o["name"] for o in manifest_doc.get("outputs", [])]

    cli = _resolve_cli()
    env = os.environ.copy()
    env["TINYBRAINS_REGISTRY"] = _resolve_registry()
    cmd = [
        cli,
        "check",
        str(spec.weights),
        str(spec.manifest),
        "--memory-flat-bytes",
        str(flat_bytes),
        "--memory-cell-bytes",
        str(cell_bytes),
        "--json",
    ]
    proc = subprocess.run(cmd, cwd=str(_REPO_ROOT), capture_output=True, text=True, env=env)
    if not proc.stdout.strip():
        raise RuntimeError(f"tinybrains check 无输出 ({model_dir}): {proc.stderr}")
    said = json.loads(proc.stdout)

    cls_budget = export.budget(weight_class)
    max_bytes = int(cls_budget["max_bytes"])
    s_prime = int(said.get("size_metric_bytes", 0))
    infer_us_max = int(said.get("infer_us_max", 0))
    ops_max = int(said.get("ops_max", 0))
    ops_budget = int(said.get("budget_ops", 1_000_000))
    surface = said.get("surface") or {}
    op_not_allowed = surface.get("op_not_allowed") or []
    mem = said.get("memory")

    issues: list[str] = []
    if not said.get("ok"):
        issues.append(f"check_not_ok:{said.get('reason')}")
    if said.get("engine_digest") != EXPECTED_ENGINE_DIGEST:
        issues.append(f"engine_digest_mismatch:{said.get('engine_digest')}")
    if s_prime > max_bytes:
        issues.append(f"s_prime_exceeds_max:{s_prime}>{max_bytes}")
    if infer_us_max > 500_000:
        issues.append(f"infer_us_max_exceeds_500ms:{infer_us_max}")
    if not surface.get("ok") or op_not_allowed:
        issues.append(f"surface_violation:{op_not_allowed}")
    if ops_max > ops_budget:
        issues.append(f"adapter_ops_exceeded:{ops_max}>{ops_budget}")

    if expect_zero_memory:
        if "memory_in" in input_names or "memory" in output_names or mem is not None:
            issues.append("zero_memory_model_unexpectedly_exposes_memory_ports")
    else:
        if mem is None:
            issues.append("expected_memory_report_missing")
        else:
            rt = mem.get("round_trip") or {}
            if mem.get("verdict") is not None:
                issues.append(f"memory_verdict:{mem.get('verdict')}")
            if int(rt.get("failed", 0)) != 0:
                issues.append(f"round_trip_failed:{rt.get('failed')}")

    return {
        "pass": len(issues) == 0,
        "issues": issues,
        "model_dir": str(model_dir.resolve()),
        "weight_class": weight_class,
        "m78_size_metric_bytes": s_prime,
        "m78_class_max_bytes": max_bytes,
        "m78_fill_ratio": round(s_prime / max_bytes, 4),
        "m79_infer_us_max": infer_us_max,
        "m79_probe_median_ms": (said.get("probe") or {}).get("median_ms", MISSING),
        "m80_nodes": (said.get("graph") or {}).get("nodes", MISSING),
        "m80_ops_max": ops_max,
        "m80_op_not_allowed": op_not_allowed,
        "m81_memory": mem if mem is not None else MISSING,
        "engine_digest": said.get("engine_digest", MISSING),
        "raw_check": said,
    }


def _detect_onnx_sync_gate(model_dir: Path) -> bool:
    onnx_model = onnx.load(str((model_dir / "model.onnx").resolve()))
    return any(init.name.startswith("base.") for init in onnx_model.graph.initializer)


def load_pytorch_model_from_checkpoint(
    pt_path: Path,
    arch: str | None = None,
    channels: int | None = None,
    blocks: int | None = None,
    memory_mode: str | bool | None = None,
    stay_detour_bias: float = 0.0,
    stay_logit_bias: float = 0.0,
    arbitrate_rounds: int | None = None,
    with_sync_gate: bool | None = None,
    sync_stay_bonus: float | None = None,
    cfg: dict[str, Any] | None = None,
) -> torch.nn.Module:
    """按照 export.py、idea014 与 idea015 完全等价的方式从 .pt 检查点加载并校准 PyTorch 模型。"""
    state = torch.load(pt_path, map_location="cpu", weights_only=True)
    sd = state.get("trunk", state) if isinstance(state, dict) else state
    has_wrapped_keys = isinstance(sd, dict) and (
        "sync_kernel" in sd or any(k.startswith("base.") for k in sd)
    )
    mem_cfg = memory_mode if memory_mode is not None else (
        state.get("memory", False) if isinstance(state, dict) else False
    )

    resolved_cfg = dict(cfg) if cfg is not None else (
        dict(state["cfg"]) if isinstance(state, dict) and isinstance(state.get("cfg"), dict) else None
    )
    resolved_rounds = (
        int(arbitrate_rounds)
        if arbitrate_rounds is not None
        else int(state.get("arbitrate_rounds", 3) if isinstance(state, dict) else 3)
    )

    if resolved_cfg is not None or arch == "recurrent":
        if resolved_cfg is None:
            resolved_cfg = {"arch": "recurrent"}
        if arch:
            resolved_cfg["arch"] = arch
        if channels is not None:
            resolved_cfg["channels"] = int(channels)
        base_model = build_idea015_model(
            resolved_cfg,
            memory=mem_cfg,
            arbitrate_rounds=resolved_rounds,
            stay_detour_bias=float(stay_detour_bias),
        ).eval()
    else:
        spec = dict(state.get("spec") or {}) if isinstance(state, dict) else {}
        if arch:
            spec["arch"] = arch
        if channels is not None:
            spec["channels"] = int(channels)
        if blocks is not None:
            spec["blocks"] = int(blocks)
        if not spec:
            raise ValueError(f"检查点 {pt_path} 未包含 spec/cfg 且命令行未指定网络规格")
        ants_cfg = state.get("ants", False) if isinstance(state, dict) else False
        base_model = nets.build(spec, memory=mem_cfg, ants=ants_cfg).eval()
        if stay_detour_bias and hasattr(base_model, "stay_detour_bias"):
            base_model.stay_detour_bias = float(stay_detour_bias)
        if arbitrate_rounds is not None and hasattr(base_model, "arbitrate_rounds"):
            base_model.arbitrate_rounds = int(arbitrate_rounds)

    use_sync_gate = (
        bool(with_sync_gate)
        if with_sync_gate is not None
        else (
            bool(state.get("with_sync_gate", False))
            or (float(state.get("sync_stay_bonus") or 0.0) > 0.0)
            or has_wrapped_keys
            if isinstance(state, dict)
            else has_wrapped_keys
        )
    )
    raw_bonus = state.get("sync_stay_bonus") if isinstance(state, dict) else None
    resolved_sync_bonus = (
        float(sync_stay_bonus)
        if sync_stay_bonus is not None
        else float(raw_bonus if raw_bonus is not None else 1.5)
    )

    if use_sync_gate and has_wrapped_keys:
        wrapped = ConditionalSyncBufferGate(
            base_model,
            sync_stay_bonus=resolved_sync_bonus,
            arbitrate_rounds=resolved_rounds,
            stay_detour_bias=float(stay_detour_bias),
        ).eval()
        wrapped.load_state_dict(sd, strict=True)
        apply_stay_logit_bias(wrapped.base, stay_logit_bias)
        return wrapped.eval()

    if has_wrapped_keys and not use_sync_gate:
        raise ValueError(f"检查点 {pt_path} 包含 ConditionalSyncBufferGate 参数但显式禁用了 sync_gate")

    base_model.load_state_dict(sd, strict=True)
    apply_stay_logit_bias(base_model, stay_logit_bias)
    if use_sync_gate:
        return ConditionalSyncBufferGate(
            base_model,
            sync_stay_bonus=resolved_sync_bonus,
            arbitrate_rounds=resolved_rounds,
            stay_detour_bias=float(stay_detour_bias),
        ).eval()
    return base_model.eval()


def run_three_backend_parity_check(
    model_dir: Path,
    pt_checkpoint: Path | None = None,
    stay_detour_bias: float = 0.0,
    stay_logit_bias: float = 0.0,
    arbitrate_rounds: int | None = None,
    with_sync_gate: bool | None = None,
    sync_stay_bonus: float | None = None,
    cfg: dict[str, Any] | None = None,
    map_path: Path | None = None,
    max_turns: int = 30,
    seed: int = 20261227,
    out_dir: Path = FUSION_TMP_DIR / "parity_check",
) -> dict[str, Any]:
    """在真实对局观测轨迹上核验 PyTorch == ORT == tract 三端逐格动作与 int8 记忆完全一致。"""
    spec = eval_live_suite.load_model_spec(model_dir)
    manifest_doc = json.loads(spec.manifest.read_text(encoding="utf-8"))
    in_names = [i["name"] for i in manifest_doc.get("inputs", [])]
    has_mem = "memory_in" in in_names
    mem_shape = next((i["shape"] for i in manifest_doc["inputs"] if i["name"] == "memory_in"), None)
    mem_planes = int(mem_shape[1]) if mem_shape else 0

    chosen_map = (map_path or (_REPO_ROOT / "maps" / "basic-tiny-2p.json")).resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. 运行真实 tinybrains (tract) 对局生成标准回放并校验 conform
    cli = _resolve_cli()
    env_vars = os.environ.copy()
    env_vars["TINYBRAINS_REGISTRY"] = _resolve_registry()
    batch_file = out_dir / "parity_match.json"
    match_id = "parity-tract-check"
    batch_file.write_text(
        json.dumps(
            {
                "game": "ants",
                "vars": {"max_turns": max_turns},
                "rows": [
                    {
                        "id": match_id,
                        "seed": seed,
                        "map": str(chosen_map),
                        "seat_count": 2,
                        "seats": [spec.seat(0), spec.seat(1)],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    run_proc = subprocess.run([cli, str(batch_file), "--out", str(out_dir)], cwd=str(_REPO_ROOT), capture_output=True, text=True, env=env_vars)
    if run_proc.returncode != 0:
        raise RuntimeError(f"tinybrains tract 对局执行失败: {run_proc.stderr or run_proc.stdout}")
    replay_path = out_dir / f"{match_id}.json"
    conform_proc = subprocess.run([cli, "conform", str(replay_path)], cwd=str(_REPO_ROOT), capture_output=True, text=True, env=env_vars)
    if conform_proc.returncode != 0:
        raise RuntimeError(f"tinybrains conform 失败: {conform_proc.stderr or conform_proc.stdout}")

    replay = json.loads(replay_path.read_text(encoding="utf-8"))
    deltas = replay.get("deltas") or []

    # 2. 在完全一致的 seed 与 map 上回放 deltas，同帧对比 ORT 与 PyTorch
    sess = ort.InferenceSession(str(spec.weights), providers=["CPUExecutionProvider"])
    resolved_sync_gate = with_sync_gate if with_sync_gate is not None else _detect_onnx_sync_gate(model_dir)
    pt_model = (
        load_pytorch_model_from_checkpoint(
            pt_checkpoint,
            stay_detour_bias=stay_detour_bias,
            stay_logit_bias=stay_logit_bias,
            arbitrate_rounds=arbitrate_rounds,
            with_sync_gate=resolved_sync_gate,
            sync_stay_bonus=sync_stay_bonus,
            cfg=cfg,
        )
        if pt_checkpoint is not None
        else None
    )

    ort_mem: np.ndarray | None = None
    pt_mem: torch.Tensor | None = None
    ant_steps_checked = 0
    ort_vs_tract_flips = 0
    pt_vs_ort_flips = 0 if pt_model is not None else MISSING
    pt_vs_tract_flips = 0 if pt_model is not None else MISSING
    mem_max_abs_diff = 0 if (has_mem and pt_model is not None) else MISSING

    os.environ["TINYBRAINS_REGISTRY"] = env_vars["TINYBRAINS_REGISTRY"]
    with Env(waves=1, matches_per_wave=1, max_turns=max_turns, seed=seed, maps=str(chosen_map)) as game_env:
        step = game_env.reset()
        for t_idx, delta in enumerate(deltas):
            if not step.seats:
                break
            seat0 = next((s for s in step.seats if s.seat == 0), None)
            if seat0 is not None:
                obs = seat0.obs
                rows_n, cols_n = int(obs["size"][0]), int(obs["size"][1])
                b_np = planes.encode(obs)
                mine = obs.get("mine") or []
                tract_orders = str((delta.get("a") or ["", ""])[0])
                feed: dict[str, Any] = {"board": b_np}
                if has_mem:
                    if ort_mem is None:
                        ort_mem = np.zeros((1, mem_planes, rows_n, cols_n), dtype=np.int8)
                    feed["memory_in"] = ort_mem
                ort_outs = sess.run(None, feed)
                ort_pol = ort_outs[0]
                if has_mem:
                    ort_mem = ort_outs[1]

                if mine:
                    rr = np.asarray([p[0] for p in mine], dtype=np.int64)
                    cc = np.asarray([p[1] for p in mine], dtype=np.int64)
                    ort_idx = ort_pol[0, :, rr, cc].argmax(axis=1).tolist()
                    ort_orders = "".join(planes.MOVES[i] for i in ort_idx)
                else:
                    ort_orders = ""

                if len(ort_orders) != len(tract_orders):
                    raise RuntimeError(f"回合 {t_idx} 蚂蚁数对齐异常: ort={len(ort_orders)} vs tract={len(tract_orders)}")
                for c_o, c_t in zip(ort_orders, tract_orders):
                    ant_steps_checked += 1
                    if c_o != c_t:
                        ort_vs_tract_flips += 1

                if pt_model is not None:
                    with torch.no_grad():
                        if has_mem:
                            if pt_mem is None:
                                pt_mem = torch.zeros((1, mem_planes, rows_n, cols_n), dtype=torch.int8)
                            pt_pol, pt_mem = pt_model(torch.from_numpy(b_np), pt_mem)
                            diff = int(np.max(np.abs(pt_mem.numpy().astype(np.int32) - ort_mem.astype(np.int32))))
                            if isinstance(mem_max_abs_diff, int) and diff > mem_max_abs_diff:
                                mem_max_abs_diff = diff
                        else:
                            pt_pol = pt_model(torch.from_numpy(b_np))
                    if mine:
                        pt_idx = pt_pol.numpy()[0, :, rr, cc].argmax(axis=1).tolist()
                        pt_orders = "".join(planes.MOVES[i] for i in pt_idx)
                    else:
                        pt_orders = ""
                    for c_p, c_o, c_t in zip(pt_orders, ort_orders, tract_orders):
                        if c_p != c_o:
                            pt_vs_ort_flips += 1
                        if c_p != c_t:
                            pt_vs_tract_flips += 1

            orders = [str((delta.get("a") or [])[s.seat]) for s in step.seats]
            step = game_env.step(orders)
            if step.ended:
                break

    passed = (
        ant_steps_checked > 0
        and ort_vs_tract_flips == 0
        and (pt_vs_ort_flips in (0, MISSING))
        and (pt_vs_tract_flips in (0, MISSING))
        and (mem_max_abs_diff in (0, MISSING))
    )
    return {
        "pass": passed,
        "conform_ok": conform_proc.returncode == 0,
        "turns_checked": len(deltas),
        "ant_steps_checked": ant_steps_checked,
        "ort_vs_tract_action_flips": ort_vs_tract_flips,
        "pt_vs_ort_action_flips": pt_vs_ort_flips,
        "pt_vs_tract_action_flips": pt_vs_tract_flips,
        "pt_vs_ort_int8_mem_max_abs_diff": mem_max_abs_diff,
    }


def run_t30_gate(
    model_dir: Path,
    pt_checkpoint: Path | None = None,
    weight_class: str = "micro",
    flat_bytes: int = 102_400,
    cell_bytes: int = 1,
    expect_zero_memory: bool = False,
    stay_detour_bias: float = 0.0,
    stay_logit_bias: float = 0.0,
    arbitrate_rounds: int | None = None,
    with_sync_gate: bool | None = None,
    sync_stay_bonus: float | None = None,
    cfg: dict[str, Any] | None = None,
    run_regression_76: bool = False,
    baseline_dir: Path | None = None,
    workers: int = 4,
    out_path: Path = FUSION_RUNS_DIR / "t30_compliance_report.json",
) -> dict[str, Any]:
    """执行 T30 (M78–M81) 终局合规、三端一致与 76 图回归门禁验收。"""
    deny_res = run_deny_sh_check()
    check_res = run_tinybrains_check(
        model_dir=model_dir,
        weight_class=weight_class,
        flat_bytes=flat_bytes,
        cell_bytes=cell_bytes,
        expect_zero_memory=expect_zero_memory,
    )
    parity_res = run_three_backend_parity_check(
        model_dir=model_dir,
        pt_checkpoint=pt_checkpoint,
        stay_detour_bias=stay_detour_bias,
        stay_logit_bias=stay_logit_bias,
        arbitrate_rounds=arbitrate_rounds,
        with_sync_gate=with_sync_gate,
        sync_stay_bonus=sync_stay_bonus,
        cfg=cfg,
    )

    reg76: dict[str, Any] | str = MISSING
    reg76_ok = True
    if run_regression_76:
        live_maps = _REPO_ROOT / "runs" / "eval_repro_audit" / "live_season_maps"
        base_d = baseline_dir or (_REPO_ROOT / "models" / "exp100_cal")
        reg_out = FUSION_RUNS_DIR / "t30_regression76" / "report.json"
        cand_name = model_dir.resolve().name
        eval_base_d = base_d
        if cand_name == base_d.resolve().name:
            # eval_live_suite forbids identical candidate and baseline names; pair against a prior anchor when self-evaluating
            alt_name = "exp085_fix" if cand_name != "exp085_fix" else "exp033"
            eval_base_d = _REPO_ROOT / "models" / alt_name
        reg_argv = [
            "--candidates",
            str(model_dir),
            "--baseline",
            str(eval_base_d),
            "--maps",
            str(live_maps),
            "--workers",
            str(workers),
            "--replays-dir",
            str(FUSION_RUNS_DIR / "t30_regression76" / "replays"),
            "--out",
            str(reg_out),
        ]
        reg_report = eval_live_suite.main(reg_argv)
        if cand_name == base_d.resolve().name:
            mrep = reg_report["models"][cand_name]
            ov = mrep["overall"]
            reg76_ok = (
                ov["forfeits"] == 0
                and ov["strikes"] == 0
                and ov["max_infer_ms"] <= 500.0
                and ov["hold_rate"] <= 0.08
                and ov["on_own_hill_hold_rate"] <= 0.05
            )
            reg76 = {
                "verdict": "PASS" if reg76_ok else "FAIL",
                "weighted_live_rank_pct": mrep["weighted_live_rank_pct"],
                "hold_rate": ov["hold_rate"],
                "on_own_hill_hold_rate": ov["on_own_hill_hold_rate"],
                "forfeits": ov["forfeits"],
                "strikes": ov["strikes"],
                "max_infer_ms": ov["max_infer_ms"],
                "eval_baseline_anchor": eval_base_d.name,
            }
        else:
            comp = reg_report["comparisons"][cand_name]["acceptance"]
            reg76_ok = comp["verdict"] == "PASS"
            reg76 = comp

    overall_pass = bool(deny_res["pass"] and check_res["pass"] and parity_res["pass"] and reg76_ok)
    report = {
        "task_id": "T30",
        "evaluated_at": _utc_now_iso(),
        "overall_pass": overall_pass,
        "deny_sh": deny_res,
        "tinybrains_check": {k: v for k, v in check_res.items() if k != "raw_check"},
        "three_backend_parity_m75": parity_res,
        "regression_76_maps": reg76,
    }
    _write_json(out_path, report)
    return report


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="融合门禁、EXP-183 2x2 析因盲测、EXP-184 全包络扫描与 T30 校验工具")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_sum = sub.add_parser("compile-summary", help="汇总 Phase 0 与 Stage 1 各轨道报告并排出 Stage 2 优先级")
    p_sum.add_argument("--out", type=Path, default=PHASE0_STAGE1_SUMMARY_PATH)

    p_183 = sub.add_parser("exp183", help="运行 EXP-183 (T28) 2x2 析因盲测")
    p_183.add_argument("--baseline", type=Path, required=True)
    p_183.add_argument("--a-only", type=Path, required=True)
    p_183.add_argument("--b-only", type=Path, required=True)
    p_183.add_argument("--ab", type=Path, required=True)
    p_183.add_argument("--blind-maps", type=Path, required=True)
    p_183.add_argument("--blind-opponents", nargs="+", required=True)
    p_183.add_argument("--train-maps", type=Path, nargs="+", default=[_REPO_ROOT / "data" / "proc_maps_60", _REPO_ROOT / "maps"])
    p_183.add_argument("--train-opponents", nargs="*", default=[])
    p_183.add_argument("--workers", type=int, default=4)
    p_183.add_argument("--max-turns", type=int, default=1000)
    p_183.add_argument("--seed", type=int, default=20261227)
    p_183.add_argument("--out-dir", type=Path, default=FUSION_RUNS_DIR / "exp183")

    p_184 = sub.add_parser("exp184", help="运行 EXP-184 (T29) 全包络最坏切片压力横扫")
    p_184.add_argument("--candidate", type=Path, required=True)
    p_184.add_argument("--baseline", type=Path, default=_REPO_ROOT / "models" / "exp100_cal")
    p_184.add_argument("--opponents", nargs="*", default=None)
    p_184.add_argument("--compact", action="store_true")
    p_184.add_argument("--workers", type=int, default=4)
    p_184.add_argument("--max-turns", type=int, default=1000)
    p_184.add_argument("--seed", type=int, default=20261227)
    p_184.add_argument("--out-dir", type=Path, default=FUSION_RUNS_DIR / "exp184")

    p_t30 = sub.add_parser("t30", help="运行 T30 (M78-M81) 合规、三端一致与回归门禁")
    p_t30.add_argument("--model", type=Path, required=True)
    p_t30.add_argument("--pt-checkpoint", type=Path, default=None)
    p_t30.add_argument("--weight-class", default="micro")
    p_t30.add_argument("--flat-bytes", type=int, default=102_400)
    p_t30.add_argument("--cell-bytes", type=int, default=1)
    p_t30.add_argument("--zero-memory", action="store_true")
    p_t30.add_argument("--stay-detour-bias", type=float, default=0.0)
    p_t30.add_argument("--stay-logit-bias", type=float, default=0.0)
    p_t30.add_argument("--arbitrate-rounds", type=int, default=None)
    p_t30.add_argument("--with-sync-gate", action=argparse.BooleanOptionalAction, default=None)
    p_t30.add_argument("--sync-stay-bonus", type=float, default=None)
    p_t30.add_argument("--regression-76", action="store_true")
    p_t30.add_argument("--baseline", type=Path, default=_REPO_ROOT / "models" / "exp100_cal")
    p_t30.add_argument("--workers", type=int, default=4)
    p_t30.add_argument("--out", type=Path, default=FUSION_RUNS_DIR / "t30_compliance_report.json")

    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "compile-summary":
        res = compile_phase0_stage1_summary(out_path=args.out)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "exp183":
        res = run_exp183_factorial(
            baseline_dir=args.baseline,
            a_only_dir=args.a_only,
            b_only_dir=args.b_only,
            ab_dir=args.ab,
            blind_maps_source=args.blind_maps,
            blind_opponents=args.blind_opponents,
            train_map_sources=args.train_maps,
            train_opponent_names=set(args.train_opponents),
            out_dir=args.out_dir,
            max_turns=args.max_turns,
            workers=args.workers,
            seed=args.seed,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "exp184":
        res = run_exp184_envelope_sweep(
            candidate_dir=args.candidate,
            baseline_dir=args.baseline,
            opponents=args.opponents,
            out_dir=args.out_dir,
            compact=bool(args.compact),
            max_turns=args.max_turns,
            workers=args.workers,
            seed=args.seed,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["candidate_verdict"] == "PASS" else 1
    if args.cmd == "t30":
        res = run_t30_gate(
            model_dir=args.model,
            pt_checkpoint=args.pt_checkpoint,
            weight_class=args.weight_class,
            flat_bytes=args.flat_bytes,
            cell_bytes=args.cell_bytes,
            expect_zero_memory=bool(args.zero_memory),
            stay_detour_bias=args.stay_detour_bias,
            stay_logit_bias=args.stay_logit_bias,
            arbitrate_rounds=args.arbitrate_rounds,
            with_sync_gate=args.with_sync_gate,
            sync_stay_bonus=args.sync_stay_bonus,
            run_regression_76=bool(args.regression_76),
            baseline_dir=args.baseline,
            workers=args.workers,
            out_path=args.out,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["overall_pass"] else 1
    raise ValueError(f"未知子命令: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
