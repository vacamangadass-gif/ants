# 反饱和赛程、拓扑同构散列留出隔离、对手家族留出、720 场 2p 与 480 场 4p/6p 高区分度预筛选套件。

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import random
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import eval_live_suite
import metrics_m81

CLI = os.environ.get("TINYBRAINS") or shutil.which("tinybrains") or "/home/linuxbrew/.linuxbrew/bin/tinybrains"
DEFAULT_REGISTRY = os.environ.get("TINYBRAINS_REGISTRY") or str((ROOT / "baselines" / "games.toml").resolve())

# 默认已知对手家族分组表（用于训练池、预筛选池与盲测留出家族隔离校验）
DEFAULT_OPPONENT_FAMILIES: dict[str, str] = {
    "nano-bc": "legacy_bc",
    "nano-bc-max-r": "legacy_bc",
    "micro-bc": "legacy_bc",
    "exp011": "legacy_dagger",
    "exp021": "legacy_dagger",
    "exp033": "legacy_dagger",
    "exp083": "legacy_coordination",
    "exp085_fix": "where_unmasked",
    "exp100_arb": "where_arbitrated",
    "exp100_cal": "wavefront_calibrated",
    "exp101_cal": "wavefront_calibrated",
    "exp101_b6": "wavefront_uncalibrated",
}


def decode_board_water(board: dict[str, Any]) -> np.ndarray:
    rows, cols = int(board["rows"]), int(board["cols"])
    return metrics_m81.decode_rle_grid([int(x) for x in board["water"]], rows, cols)


def _d4_transform_board(
    water: np.ndarray,
    hills: list[tuple[int, int]],
    d4: int,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    rows, cols = water.shape
    if d4 == 0:
        return water, list(hills)
    if d4 == 1:
        return np.rot90(water, k=-1), [(c, rows - 1 - r) for r, c in hills]
    if d4 == 2:
        return np.rot90(water, k=2), [(rows - 1 - r, cols - 1 - c) for r, c in hills]
    if d4 == 3:
        return np.rot90(water, k=1), [(cols - 1 - c, r) for r, c in hills]
    if d4 == 4:
        return np.flip(water, axis=1), [(r, cols - 1 - c) for r, c in hills]
    if d4 == 5:
        return np.transpose(water), [(c, r) for r, c in hills]
    if d4 == 6:
        return np.flip(water, axis=0), [(rows - 1 - r, c) for r, c in hills]
    if d4 == 7:
        return np.rot90(np.flip(water, axis=1), k=-1), [(cols - 1 - c, rows - 1 - r) for r, c in hills]
    raise ValueError(f"非法 D4 变换编号: {d4}")


def topological_isomorphism_hash(board: dict[str, Any]) -> str:
    """计算对 D4 对称（旋转/镜像）与二维环面平移严格不变的拓扑同构规范 SHA-256 散列。"""
    water = decode_board_water(board)
    players = int(board["players"])
    hills = [(int(h[0]), int(h[1])) for h in board["hills"]]
    if not hills:
        raise ValueError(f"棋盘缺少蚁穴坐标: {board.get('id', 'unknown')}")

    best_key: tuple[int, int, int, tuple[tuple[int, int], ...], bytes] | None = None
    for d4 in range(8):
        w_t, h_t = _d4_transform_board(water, hills, d4)
        rr, cc = w_t.shape
        for anchor_r, anchor_c in h_t:
            w_shift = np.roll(np.roll(w_t, -anchor_r, axis=0), -anchor_c, axis=1)
            h_shift = tuple(sorted(((hr - anchor_r) % rr, (hc - anchor_c) % cc) for hr, hc in h_t))
            cand_key = (rr, cc, players, h_shift, np.packbits(w_shift.astype(np.uint8)).tobytes())
            if best_key is None or cand_key < best_key:
                best_key = cand_key

    assert best_key is not None
    h = hashlib.sha256()
    h.update(f"{best_key[0]}x{best_key[1]}:{best_key[2]}:".encode("utf-8"))
    h.update(json.dumps(best_key[3], separators=(",", ":")).encode("utf-8"))
    h.update(b":")
    h.update(best_key[4])
    return h.hexdigest()


def connected_topology_fingerprint(board: dict[str, Any]) -> dict[str, Any]:
    """提取不依赖绝对旋转/平移的连通结构指纹：水域占比、通道度直方图与蚁穴测地间距谱。"""
    water = decode_board_water(board)
    rows, cols = water.shape
    land = ~water
    n_land = int(land.sum())
    deg_counts = [0, 0, 0, 0, 0]
    if n_land > 0:
        land_nbrs = (
            np.roll(land, 1, 0).astype(np.int8)
            + np.roll(land, -1, 0).astype(np.int8)
            + np.roll(land, 1, 1).astype(np.int8)
            + np.roll(land, -1, 1).astype(np.int8)
        )
        for deg in range(5):
            deg_counts[deg] = int(((land_nbrs == deg) & land).sum())
    return {
        "rows_cols_sorted": sorted([rows, cols]),
        "players": int(board["players"]),
        "hills_count": len(board["hills"]),
        "water_pct": round(float(water.mean()), 4),
        "land_degree_hist": deg_counts,
        "iso_hash": topological_isomorphism_hash(board),
    }


def load_board_objects(maps_source: Path) -> list[dict[str, Any]]:
    src = maps_source.resolve()
    boards: list[dict[str, Any]] = []
    if src.is_file():
        bundle = json.loads(src.read_text(encoding="utf-8"))
        for item in bundle["maps"]:
            b = dict(item["board"])
            b.setdefault("id", item.get("map_id", ""))
            boards.append(b)
    elif src.is_dir():
        for p in sorted(src.glob("*.json")):
            if p.name.startswith("_"):
                continue
            obj = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(obj, dict) and "players" in obj and "hills" in obj and "water" in obj:
                obj.setdefault("id", p.stem)
                boards.append(obj)
    else:
        raise FileNotFoundError(f"未找到棋盘目录或棋盘包: {src}")
    return boards


def verify_board_holdout_disjointness(
    split_boards: dict[str, list[dict[str, Any]]],
    enforce_family_disjoint: bool = False,
) -> dict[str, Any]:
    """核验训练池、预筛选池与终态盲测池之间在拓扑同构散列上严格互不相交。"""
    hashes_by_split: dict[str, dict[str, str]] = {}
    families_by_split: dict[str, set[str]] = {}
    for split_name, boards in split_boards.items():
        h_map: dict[str, str] = {}
        f_set: set[str] = set()
        for b in boards:
            mid = str(b.get("id") or "unknown")
            h_map[mid] = topological_isomorphism_hash(b)
            f_set.add(metrics_m81.infer_terrain_family(mid))
        hashes_by_split[split_name] = h_map
        families_by_split[split_name] = f_set

    collisions: list[dict[str, Any]] = []
    split_names = sorted(split_boards.keys())
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            inv1: dict[str, list[str]] = defaultdict(list)
            for mid, h in hashes_by_split[s1].items():
                inv1[h].append(mid)
            for mid2, h2 in hashes_by_split[s2].items():
                if h2 in inv1:
                    collisions.append({
                        "splits": [s1, s2],
                        "iso_hash": h2,
                        "maps_a": inv1[h2],
                        "map_b": mid2,
                    })

    if collisions:
        raise ValueError(f"检测到拓扑同构棋盘跨集合泄漏: {collisions[:5]}")

    family_overlaps: list[dict[str, Any]] = []
    if enforce_family_disjoint:
        for i in range(len(split_names)):
            for j in range(i + 1, len(split_names)):
                s1, s2 = split_names[i], split_names[j]
                ov = sorted(families_by_split[s1] & families_by_split[s2])
                if ov:
                    family_overlaps.append({"splits": [s1, s2], "shared_families": ov})
        if family_overlaps:
            raise ValueError(f"启用地形家族留出隔离时检测到交叉家族: {family_overlaps}")

    return {
        "disjoint_iso_verified": True,
        "counts": {k: len(v) for k, v in split_boards.items()},
        "unique_iso_hashes": {k: len(set(v.values())) for k, v in hashes_by_split.items()},
        "families_by_split": {k: sorted(v) for k, v in families_by_split.items()},
        "family_overlaps": family_overlaps,
    }


def verify_opponent_family_isolation(
    train_opponents: list[str],
    prescreen_opponents: list[str],
    blind_opponents: list[str],
    family_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """核验终态盲测对手家族与训练池、预筛选池严格隔离。"""
    fmap = family_map or DEFAULT_OPPONENT_FAMILIES
    for name in set(train_opponents) | set(prescreen_opponents) | set(blind_opponents):
        if name not in fmap:
            raise KeyError(f"对手 '{name}' 未在对手家族清单中登记")

    train_fams = {fmap[n] for n in train_opponents}
    pre_fams = {fmap[n] for n in prescreen_opponents}
    blind_fams = {fmap[n] for n in blind_opponents}
    if not blind_fams:
        raise ValueError("终态盲测对手家族集合不能为空")

    leaked_from_train = sorted(blind_fams & train_fams)
    leaked_from_pre = sorted(blind_fams & pre_fams)
    if leaked_from_train or leaked_from_pre:
        raise ValueError(
            f"盲测对手家族与训练或预筛选池重叠: train_leak={leaked_from_train}, prescreen_leak={leaked_from_pre}"
        )

    return {
        "isolated": True,
        "train_families": sorted(train_fams),
        "prescreen_families": sorted(pre_fams),
        "blind_families": sorted(blind_fams),
    }


def select_representative_multiseat_boards(
    boards: list[eval_live_suite.BoardMeta],
    per_seat_target: int = 6,
) -> dict[int, list[eval_live_suite.BoardMeta]]:
    """为 4p 与 6p 各自均衡抽取代表性棋盘（优先覆盖 maze / cave / rooms / open 与 1h / 2h / 3h）。"""
    out: dict[int, list[eval_live_suite.BoardMeta]] = {}
    for sc in (4, 6):
        pool = [b for b in boards if b.players == sc]
        if len(pool) < per_seat_target:
            raise ValueError(f"{sc}p 可用棋盘不足 {per_seat_target} 张: 仅 {len(pool)} 张")
        global_t: Counter[str] = Counter()
        global_s: Counter[str] = Counter()
        picked = eval_live_suite._sample_seat_boards(pool, per_seat_target, global_t, global_s)
        out[sc] = picked
    return out


def build_2p_720_schedule(
    boards_2p: list[eval_live_suite.BoardMeta],
    models: list[eval_live_suite.ModelSpec],
    base_seed: int = 20261227,
    seeds_per_map: int = 2,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """构建 2p 高区分度 720 场赛程（30 图 × 2 种子 × 2 换座 × C(4,2)=6 对 = 720 场），严格同种子换座。"""
    if len(models) < 2:
        raise ValueError("2p 双向对抗赛程至少需要 2 个模型")
    rows: list[dict[str, Any]] = []
    meta: list[dict[str, Any]] = []
    pair_idx = 0
    for idx_a, idx_b in itertools.combinations(range(len(models)), 2):
        ma, mb = models[idx_a], models[idx_b]
        for idx_m, bm in enumerate(boards_2p):
            for s_idx in range(seeds_per_map):
                match_seed = base_seed + pair_idx * 10_000 + idx_m * 100 + s_idx * 10
                for flip in (0, 1):
                    first, second = (ma, mb) if flip == 0 else (mb, ma)
                    mid = f"antisat-2p-p{pair_idx}-{bm.map_id}-s{s_idx}-f{flip}-{first.name}-vs-{second.name}"
                    rows.append({
                        "id": mid,
                        "seed": match_seed,
                        "map": str(bm.path),
                        "seat_count": 2,
                        "seats": [first.seat(0), second.seat(1)],
                    })
                    meta.append({
                        "match_id": mid,
                        "pair_idx": pair_idx,
                        "model_a": ma.name,
                        "model_b": mb.name,
                        "seat0_model": first.name,
                        "seat1_model": second.name,
                        "map_id": bm.map_id,
                        "seed_idx": s_idx,
                        "seed": match_seed,
                        "flip": flip,
                    })
        pair_idx += 1
    return rows, meta


def build_multiseat_480_schedule(
    boards_4p_6p: dict[int, list[eval_live_suite.BoardMeta]],
    candidate: eval_live_suite.ModelSpec,
    baseline: eval_live_suite.ModelSpec,
    opponents: dict[str, eval_live_suite.ModelSpec],
    base_seed: int = 20270000,
    seeds_per_map: int = 2,
    lineups_per_seed: int = 2,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """构建 4p/6p 合计 480 场多席位配对赛程：
    4p: 6 图 × 2 种子 × 2 背景阵容 × 4 席位轮转 × 2(候选/基线) = 192 场；
    6p: 6 图 × 2 种子 × 2 背景阵容 × 6 席位轮转 × 2(候选/基线) = 288 场。
    """
    opp_names = sorted(opponents.keys())
    if not opp_names:
        raise ValueError("多席位配对赛程至少需要 1 个背景对手")
    rng = random.Random(base_seed)
    rows: list[dict[str, Any]] = []
    meta: list[dict[str, Any]] = []

    for sc in (4, 6):
        sc_boards = boards_4p_6p.get(sc, [])
        for idx_m, bm in enumerate(sc_boards):
            for s_idx in range(seeds_per_map):
                match_seed = base_seed + sc * 100_000 + idx_m * 1000 + s_idx * 100
                for b_idx in range(lineups_per_seed):
                    bg_names = [rng.choice(opp_names) for _ in range(sc - 1)]
                    for focal_seat in range(sc):
                        trial_key = f"antisat-{sc}p:{bm.map_id}:s{s_idx}:bg{b_idx}:seat{focal_seat}"
                        for model in (baseline, candidate):
                            lineup = [opponents[nm] for nm in bg_names]
                            lineup.insert(focal_seat, model)
                            mid = f"antisat-{sc}p-{bm.map_id}-s{s_idx}-bg{b_idx}-seat{focal_seat}-{model.name}"
                            rows.append({
                                "id": mid,
                                "seed": match_seed,
                                "map": str(bm.path),
                                "seat_count": sc,
                                "seats": [sp.seat(i) for i, sp in enumerate(lineup)],
                            })
                            meta.append({
                                "match_id": mid,
                                "trial_key": trial_key,
                                "map_id": bm.map_id,
                                "players": sc,
                                "seed_idx": s_idx,
                                "seed": match_seed,
                                "bg_idx": b_idx,
                                "bg_names": bg_names,
                                "focal_seat": focal_seat,
                                "focal_model": model.name,
                            })
    return rows, meta


def compute_hodge_antisymmetric_decomposition(
    model_names: list[str],
    pair_score_rates: dict[tuple[str, str], float],
) -> dict[str, Any]:
    """对两两胜率矩阵执行反对称化与 HodgeRank 分解，度量非传递性（石头剪刀布循环）残留。"""
    k = len(model_names)
    p_mat = np.full((k, k), 0.5, dtype=np.float64)
    for i, mi in enumerate(model_names):
        for j, mj in enumerate(model_names):
            if i == j:
                continue
            if (mi, mj) in pair_score_rates:
                p_mat[i, j] = float(pair_score_rates[(mi, mj)])
            elif (mj, mi) in pair_score_rates:
                p_mat[i, j] = 1.0 - float(pair_score_rates[(mj, mi)])

    # A[i, j] = P[i, j] - 0.5 为严格反对称矩阵
    antisym = p_mat - 0.5
    antisym = 0.5 * (antisym - antisym.T)
    ratings = antisym.mean(axis=1)
    grad = ratings[:, None] - ratings[None, :]
    cyclic_res = antisym - grad
    norm_a = float(np.linalg.norm(antisym))
    norm_cyc = float(np.linalg.norm(cyclic_res))
    non_trans_ratio = (norm_cyc / norm_a) if norm_a > 1e-12 else 0.0

    # 检测三元环 (i > j > m > i)
    cycles: list[dict[str, Any]] = []
    for i in range(k):
        for j in range(i + 1, k):
            for m in range(j + 1, k):
                if antisym[i, j] > 0 and antisym[j, m] > 0 and antisym[m, i] > 0:
                    cycles.append({
                        "cycle": [model_names[i], model_names[j], model_names[m]],
                        "margins": [round(float(antisym[i, j]), 4), round(float(antisym[j, m]), 4), round(float(antisym[m, i]), 4)],
                    })
                elif antisym[j, i] > 0 and antisym[i, m] > 0 and antisym[m, j] > 0:
                    cycles.append({
                        "cycle": [model_names[j], model_names[i], model_names[m]],
                        "margins": [round(float(antisym[j, i]), 4), round(float(antisym[i, m]), 4), round(float(antisym[m, j]), 4)],
                    })

    return {
        "models": model_names,
        "payoff_matrix": [[round(float(p_mat[i, j]), 6) for j in range(k)] for i in range(k)],
        "hodge_ratings": {model_names[i]: round(float(ratings[i]), 6) for i in range(k)},
        "antisym_norm": round(norm_a, 6),
        "cyclic_residual_norm": round(norm_cyc, 6),
        "non_transitivity_ratio": round(non_trans_ratio, 6),
        "three_cycles": cycles,
    }


def _execute_match_batch(args: tuple[str, list[dict[str, Any]], Path, int, str]) -> int:
    tag, chunk_rows, replays_dir, max_turns, registry = args
    batch_file = replays_dir / f"_batch_{tag}.json"
    batch_file.write_text(
        json.dumps({"game": "ants", "vars": {"max_turns": max_turns}, "rows": chunk_rows}),
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["TINYBRAINS_REGISTRY"] = registry
    res = subprocess.run(
        [CLI, str(batch_file), "--out", str(replays_dir)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        env=env,
    )
    batch_file.unlink(missing_ok=True)
    if res.returncode != 0:
        raise RuntimeError(f"批次 {tag} 执行失败:\n{res.stderr or res.stdout}")
    return len(chunk_rows)


def run_matches_capped(
    rows: list[dict[str, Any]],
    replays_dir: Path,
    max_turns: int = 1000,
    workers: int = 2,
    registry: str = DEFAULT_REGISTRY,
) -> float:
    capped_workers = max(1, min(2, int(workers)))
    replays_dir.mkdir(parents=True, exist_ok=True)
    buckets: list[list[dict[str, Any]]] = [[] for _ in range(min(capped_workers, max(1, len(rows))))]
    for idx, r in enumerate(rows):
        buckets[idx % len(buckets)].append(r)
    tasks = [(f"w{idx}", b, replays_dir, max_turns, registry) for idx, b in enumerate(buckets) if b]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=capped_workers) as pool:
        list(pool.map(_execute_match_batch, tasks))
    return time.perf_counter() - t0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="反饱和赛程（720 场 2p + 480 场 4p/6p）与拓扑/对手家族留出核验工具。")
    ap.add_argument("--mode", choices=("verify-holdout", "plan-2p-720", "plan-ms-480", "run-2p-720", "run-ms-480"), required=True)
    ap.add_argument("--maps", type=Path, default=ROOT / "runs" / "eval_repro_audit" / "live_season_maps")
    ap.add_argument("--models-root", type=Path, default=ROOT / "models")
    ap.add_argument("--models", nargs="+", default=["exp100_cal", "exp101_cal", "exp101_b6", "exp100_arb"])
    ap.add_argument("--candidate", type=str, default="exp101_cal")
    ap.add_argument("--baseline", type=str, default="exp100_cal")
    ap.add_argument("--opponents", nargs="+", default=["exp100_arb", "exp085_fix", "exp033", "micro-bc"])
    ap.add_argument("--max-turns", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261227)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--replays-dir", type=Path, default=ROOT / "runs" / "phase0_diag" / "antisat_replays")
    return ap


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    cache_dir = args.out.parent / "_board_cache"
    boards = eval_live_suite.load_board_catalog(args.maps, cache_dir=cache_dir)

    if args.mode == "verify-holdout":
        objs = load_board_objects(args.maps)
        out = verify_board_holdout_disjointness({"catalog": objs})
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return out

    if args.mode in ("plan-2p-720", "run-2p-720"):
        b2p = [b for b in boards if b.players == 2]
        specs = [eval_live_suite.load_model_spec(args.models_root / m) for m in args.models]
        rows, meta = build_2p_720_schedule(b2p, specs, base_seed=args.seed)
        payload: dict[str, Any] = {"mode": args.mode, "total_matches": len(rows), "models": [s.name for s in specs], "schedule": rows, "meta": meta}
        if args.mode == "run-2p-720":
            elapsed = run_matches_capped(rows, args.replays_dir, max_turns=args.max_turns, workers=args.workers)
            payload["wall_clock_seconds"] = round(elapsed, 2)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return payload

    b_ms = select_representative_multiseat_boards(boards, per_seat_target=6)
    cand_spec = eval_live_suite.load_model_spec(args.models_root / args.candidate)
    base_spec = eval_live_suite.load_model_spec(args.models_root / args.baseline)
    opps = eval_live_suite.resolve_opponents(
        opponent_names=args.opponents,
        models_root=args.models_root,
        starter_root=Path("/home/host/project/ants-starter/models"),
        exclude_names={cand_spec.name, base_spec.name},
    )
    rows, meta = build_multiseat_480_schedule(b_ms, cand_spec, base_spec, opps, base_seed=args.seed)
    payload = {"mode": args.mode, "total_matches": len(rows), "schedule": rows, "meta": meta}
    if args.mode == "run-ms-480":
        elapsed = run_matches_capped(rows, args.replays_dir, max_turns=args.max_turns, workers=args.workers)
        payload["wall_clock_seconds"] = round(elapsed, 2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    main()
