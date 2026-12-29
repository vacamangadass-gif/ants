from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time
from typing import Any

import numpy as np
import trueskill

import eval_live_suite

REPO_ROOT = Path(__file__).resolve().parents[1]
STARTER_MODELS_ROOT = Path("/home/host/project/ants-starter/models")
DEFAULT_OUT_DIR = REPO_ROOT / "runs" / "trueskill_arena"
DEFAULT_REGISTRY = os.environ.get("TINYBRAINS_REGISTRY") or str((REPO_ROOT / "baselines" / "games.toml").resolve())
TINYBRAINS_CLI = eval_live_suite.CLI

# Soma 线上已校准 TrueSkill 常量（backend=None 与 Match A / Match B 误差 < 1e-14）
SOMA_MU = 25.0
SOMA_SIGMA = 25.0 / 3.0
SOMA_BETA = 25.0 / 6.0
SOMA_TAU = 25.0 / 300.0
SOMA_DRAW_PROBABILITY = 0.10
SOMA_ROUND_RESET_SIGMA_FLOOR = 5.0
SOMA_ROUND_RESET_MU_SHRINK = 0.0
SOMA_PROVISIONAL_SIGMA_THRESHOLD = 3.0
SOMA_PROVISIONAL_MIN_MATCHES = 8
SOMA_STRIKE_LIMIT = 5
SOMA_TURN_MS_LIMIT = 500.0
SOMA_MEMORY_FLAT_BYTES = 102400
SOMA_MEMORY_CELL_BYTES = 1

WEIGHT_CLASSES: tuple[tuple[str, int], ...] = (
    ("nano", 16384),
    ("micro", 131072),
    ("mini", 1048576),
    ("small", 8388608),
    ("large", 67108864),
)

ARENA_ROSTER_24: tuple[str, ...] = (
    "nano-bc",
    "nano-bc-max-r",
    "exp011",
    "micro-bc",
    "exp021",
    "exp033",
    "exp085_fix",
    "exp092",
    "exp100_cal",
    "exp101_cal",
    "idea011_D_s20261228",
    "idea012_stage2_calibrated",
    "idea013_s20261303",
    "idea014_seed20261403",
    "idea015_exp151_gppn_k4_matched_byte_s2",
    "idea015_exp151_gppn_k2_matched_lat_s0",
    "idea015_exp154_hybrid_wf_gppn_dual_k4_s0",
    "idea015_exp155_wf_6b_gppn_k4_ref_s1",
    "idea015_exp155_zero_mem_gppn_k6_s2",
    "idea016_6ch_dynamic_s20261224",
    "idea017_exp174_s20261225",
    "idea018_fixed_pool_s202",
    "idea018_psro_adaptive_s303",
    "idea019_multi_head_s2",
)

# Round 1 与 Round 2 各波次精确席位数量配额（总计每阶段 166 场，每模型 24 场: 6*2p + 2*3p + 8*4p + 6*6p + 2*8p）
WAVE_QUOTAS: dict[str, dict[int, int]] = {
    "1a": {2: 36, 3: 8, 4: 24, 6: 12, 8: 3},
    "1b": {2: 36, 3: 8, 4: 24, 6: 12, 8: 3},
    "2a": {2: 24, 3: 8, 4: 12, 6: 4},
    "2b": {2: 12, 4: 12, 6: 8, 8: 3},
    "2c": {2: 24, 3: 8, 4: 12, 6: 4},
    "2d": {2: 12, 4: 12, 6: 8, 8: 3},
}


@dataclass(frozen=True)
class ModelEntry:
    model_id: str
    weight_class: str
    size_metric_bytes: int
    weights: Path
    manifest: Path
    check_raw: dict[str, Any]

    def to_seat_spec(self, seat_index: int) -> dict[str, Any]:
        return {
            "seat": seat_index,
            "label": self.model_id,
            "weights": str(self.weights.resolve()),
            "manifest": str(self.manifest.resolve()),
        }


@dataclass
class RatingState:
    model_id: str
    weight_class: str
    size_metric_bytes: int
    mu: float = SOMA_MU
    sigma: float = SOMA_SIGMA
    matches: int = 0
    round_matches: int = 0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    forfeits: int = 0
    strikes: int = 0

    @property
    def conservative_rating(self) -> float:
        return self.mu - 3.0 * self.sigma

    @property
    def provisional(self) -> bool:
        return (self.sigma > SOMA_PROVISIONAL_SIGMA_THRESHOLD) or (self.matches < SOMA_PROVISIONAL_MIN_MATCHES)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "class": self.weight_class,
            "size_metric_bytes": self.size_metric_bytes,
            "mu": self.mu,
            "sigma": self.sigma,
            "rating": self.conservative_rating,
            "provisional": self.provisional,
            "matches": self.matches,
            "round_matches": self.round_matches,
            "wins": self.wins,
            "draws": self.draws,
            "losses": self.losses,
            "forfeits": self.forfeits,
            "strikes": self.strikes,
        }


def make_soma_trueskill_env() -> trueskill.TrueSkill:
    # 使用 backend=None（float64 Chebyshev erfc）以精确复现 Soma 线上 Match A/B 至 < 1e-14
    return trueskill.TrueSkill(
        mu=SOMA_MU,
        sigma=SOMA_SIGMA,
        beta=SOMA_BETA,
        tau=SOMA_TAU,
        draw_probability=SOMA_DRAW_PROBABILITY,
        backend=None,
    )


def classify_weight_class(size_metric_bytes: int) -> str:
    for cls_name, max_bytes in WEIGHT_CLASSES:
        if size_metric_bytes <= max_bytes:
            return cls_name
    raise ValueError(f"模型大小 {size_metric_bytes} B 超出最大量级 large 上限 {WEIGHT_CLASSES[-1][1]} B")


def run_tinybrains_check_entry(
    model_id: str,
    model_dir: Path,
    registry: str = DEFAULT_REGISTRY,
    flat_bytes: int = SOMA_MEMORY_FLAT_BYTES,
    cell_bytes: int = SOMA_MEMORY_CELL_BYTES,
) -> ModelEntry:
    weights = (model_dir / "model.onnx").resolve()
    manifest = (model_dir / "manifest.json").resolve()
    if not weights.is_file() or not manifest.is_file():
        raise FileNotFoundError(f"模型文件不完整: {model_dir}")
    env = os.environ.copy()
    env["TINYBRAINS_REGISTRY"] = registry
    res = subprocess.run(
        [
            TINYBRAINS_CLI,
            "check",
            str(weights),
            str(manifest),
            "--memory-flat-bytes",
            str(flat_bytes),
            "--memory-cell-bytes",
            str(cell_bytes),
            "--json",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env=env,
    )
    if not res.stdout.strip():
        raise RuntimeError(f"tinybrains check 无输出 ({model_id}): {res.stderr}")
    raw = json.loads(res.stdout)
    if not raw.get("ok"):
        raise RuntimeError(f"模型准入失败 ({model_id}): reason={raw.get('reason')}, raw={raw}")
    size_bytes = int(raw["size_metric_bytes"])
    return ModelEntry(
        model_id=model_id,
        weight_class=classify_weight_class(size_bytes),
        size_metric_bytes=size_bytes,
        weights=weights,
        manifest=manifest,
        check_raw=raw,
    )


def resolve_roster(
    model_ids: tuple[str, ...] = ARENA_ROSTER_24,
    models_root: Path = REPO_ROOT / "models",
    starter_root: Path | None = STARTER_MODELS_ROOT,
    registry: str = DEFAULT_REGISTRY,
) -> dict[str, ModelEntry]:
    if len(set(model_ids)) != len(model_ids):
        raise ValueError("选手列表存在重复 model_id")
    search_roots = [models_root.resolve()]
    if starter_root is not None and starter_root.exists():
        search_roots.append(starter_root.resolve())
    roster: dict[str, ModelEntry] = {}
    for mid in model_ids:
        found: Path | None = None
        for root in search_roots:
            cand = root / mid
            if (cand / "model.onnx").is_file() and (cand / "manifest.json").is_file():
                found = cand
                break
        if found is None:
            raise FileNotFoundError(f"未在 {[str(r) for r in search_roots]} 找到模型 {mid}")
        roster[mid] = run_tinybrains_check_entry(mid, found, registry=registry)
    return roster


def load_arena_map_pool(
    live_maps_dir: Path = REPO_ROOT / "runs" / "eval_repro_audit" / "live_season_maps",
    ood_maps_dir: Path = REPO_ROOT / "runs" / "eval_repro_audit" / "ood_maps",
    cache_dir: Path | None = None,
) -> dict[int, list[eval_live_suite.BoardMeta]]:
    live_cache = (cache_dir / "live") if cache_dir is not None else (live_maps_dir / "_cache")
    ood_cache = (cache_dir / "ood") if cache_dir is not None else (ood_maps_dir / "_cache")
    live_boards = eval_live_suite.load_board_catalog(live_maps_dir, cache_dir=live_cache)
    ood_boards = eval_live_suite.load_board_catalog(ood_maps_dir, cache_dir=ood_cache)

    by_seat: dict[int, list[eval_live_suite.BoardMeta]] = defaultdict(list)
    for b in live_boards:
        if b.players in (2, 4, 6):
            by_seat[b.players].append(b)
    for sc in (3, 8):
        picked = sorted([b for b in ood_boards if b.players == sc], key=lambda x: x.map_id)
        if len(picked) < 4:
            raise RuntimeError(f"{ood_maps_dir} 中 {sc}p 棋盘不足 4 张: 实际 {len(picked)}")
        by_seat[sc].extend(picked[:4])

    expected_counts = {2: 30, 3: 4, 4: 34, 6: 12, 8: 4}
    for sc, exp_n in expected_counts.items():
        if len(by_seat[sc]) != exp_n:
            raise RuntimeError(f"{sc}p 棋盘数异常: 期望 {exp_n}，实际 {len(by_seat[sc])}")
    return dict(by_seat)


def compute_effective_ranks(
    engine_ranks: list[int],
    seat_records: list[dict[str, Any]],
    strike_limit: int = SOMA_STRIKE_LIMIT,
) -> tuple[list[int], list[bool]]:
    if len(engine_ranks) != len(seat_records):
        raise ValueError("engine_ranks 与 seats 长度不一致")
    n = len(engine_ranks)
    forfeits = [
        bool(s.get("forfeit", False)) or (int(s.get("strikes", 0)) >= strike_limit)
        for s in seat_records
    ]
    if not any(forfeits):
        return [int(r) for r in engine_ranks], forfeits

    # 非弃权席位按 engine_ranks 保留平局并重排为 1..k_ok；全部弃权席位严格排在其后
    active_idx = [i for i in range(n) if not forfeits[i]]
    forfeit_idx = [i for i in range(n) if forfeits[i]]
    eff = [0] * n
    for i in active_idx:
        better = sum(1 for j in active_idx if int(engine_ranks[j]) < int(engine_ranks[i]))
        eff[i] = 1 + better
    base_forfeit = 1 + len(active_idx)
    for i in forfeit_idx:
        better = sum(1 for j in forfeit_idx if int(engine_ranks[j]) < int(engine_ranks[i]))
        eff[i] = base_forfeit + better
    return eff, forfeits


def verify_trueskill_calibration(env: trueskill.TrueSkill, tol: float = 1e-12) -> float:
    a_in = [
        env.create_rating(33.21513102165561, 0.7288208030379023),
        env.create_rating(30.458326544644795, 0.708497207725253),
        env.create_rating(27.330914407139527, 0.659779932430203),
        env.create_rating(25.358435638010587, 0.6575379365326606),
    ]
    a_exp = [
        (33.290624169063356, 0.7290341357788497),
        (30.37176803655648, 0.7071410983836676),
        (27.41306545874762, 0.6599823993566358),
        (25.28992247751398, 0.6592919955028994),
    ]
    a_out = env.rate([(r,) for r in a_in], ranks=[1, 3, 2, 4])

    b_in = [
        env.create_rating(33.290624169063356, 0.7290341357788497),
        env.create_rating(30.37176803655648, 0.7071410983836676),
        env.create_rating(27.41306545874762, 0.6599823993566358),
        env.create_rating(25.28992247751398, 0.6592919955028994),
        env.create_rating(33.71725050030511, 0.6897034406630979),
        env.create_rating(32.767003109622266, 0.6815015597554304),
    ]
    b_exp = [
        (33.09452678674862, 0.7258688227081604),
        (30.411982085981784, 0.7045257943501763),
        (27.4563473316086, 0.6590666554719888),
        (25.214204152588454, 0.6605439696998331),
        (33.74505678862536, 0.6881172140831988),
        (32.90885275521268, 0.6813444757478866),
    ]
    b_out = env.rate([(r,) for r in b_in], ranks=[5, 3, 4, 6, 2, 1])

    max_err = 0.0
    for got_groups, exp_list in ((a_out, a_exp), (b_out, b_exp)):
        for (g,), (emu, esig) in zip(got_groups, exp_list):
            max_err = max(max_err, abs(float(g.mu) - emu), abs(float(g.sigma) - esig))
    if max_err >= tol:
        raise AssertionError(f"TrueSkill 校准误差 {max_err:.3e} 超出容限 {tol:.3e}")
    return max_err


def apply_official_round_reset(ratings: dict[str, RatingState]) -> None:
    # 官方 Round Reset 规则: sigma 上抬至 5.0（不收缩 mu），清零 round_matches，保留累计胜负与总场次
    for st in ratings.values():
        st.sigma = max(st.sigma, SOMA_ROUND_RESET_SIGMA_FLOOR)
        st.round_matches = 0


def sort_leaderboard(ratings: dict[str, RatingState]) -> list[dict[str, Any]]:
    ordered = sorted(ratings.values(), key=lambda s: (-s.conservative_rating, s.model_id))
    rows: list[dict[str, Any]] = []
    for idx, st in enumerate(ordered, start=1):
        row = st.to_dict()
        row["open_rank"] = idx
        rows.append(row)
    return rows


def build_class_leaderboards(open_rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    # Weight Class 仅作为 Open 榜单视图过滤，严格保留 Open 相对名次
    by_cls: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in open_rows:
        cls_name = row["class"]
        item = dict(row)
        item["class_rank"] = len(by_cls[cls_name]) + 1
        by_cls[cls_name].append(item)
    return dict(by_cls)


def _match_pair_cost(
    groups: list[list[str]],
    ratings: dict[str, RatingState],
    roster: dict[str, ModelEntry],
    mode: str,
    recent_2p_pairs: set[frozenset[str]],
    rng: random.Random,
) -> float:
    # 对波次内已生成的匹配分组评估配对成本，支持 2-swap 优化
    n = len(groups)
    n_cross = max(1, round(n * 0.20)) if mode == "adaptive" else max(1, round(n * 0.30))
    scores: list[tuple[int, float, int]] = []
    for idx, grp in enumerate(groups):
        mus = [ratings[m].conservative_rating for m in grp]
        spread = (max(mus) - min(mus)) if mus else 0.0
        has_diff_cls = len({roster[m].weight_class for m in grp}) > 1
        scores.append((idx, spread, 1 if has_diff_cls else 0))

    total = 0.0
    if mode == "stratified_random":
        # Wave 1a: 仅惩罚同组重复与保证存在跨量级连接，保持分层随机探索
        for grp in groups:
            if len(grp) == 2 and frozenset(grp) in recent_2p_pairs:
                total += 50.0
            if len({roster[m].weight_class for m in grp}) > 1:
                total -= 0.5
        return total

    # 80% 最接近分段的组计算组内分差，20% 组作为跨分段/跨量级桥接不惩罚分差但奖励跨量级
    ordered_by_spread = sorted(scores, key=lambda x: (-x[1], -x[2], x[0]))
    cross_indices = {item[0] for item in ordered_by_spread[:n_cross]}
    for idx, grp in enumerate(groups):
        if len(grp) == 2 and frozenset(grp) in recent_2p_pairs:
            total += 80.0
        if idx in cross_indices:
            if len({roster[m].weight_class for m in grp}) > 1:
                total -= 5.0
        else:
            rs = [ratings[m].conservative_rating for m in grp]
            total += (max(rs) - min(rs)) * 2.0
    return total


def _generate_seat_matches_for_wave(
    model_ids: list[str],
    seat_count: int,
    num_matches: int,
    ratings: dict[str, RatingState],
    roster: dict[str, ModelEntry],
    mode: str,
    recent_2p_pairs: set[frozenset[str]],
    rng: random.Random,
) -> list[list[str]]:
    n_models = len(model_ids)
    total_seats = seat_count * num_matches
    if total_seats % n_models != 0:
        raise ValueError(f"{seat_count}p x {num_matches} 场总席位 {total_seats} 无法均分给 {n_models} 个模型")
    deg = total_seats // n_models

    # 从 deg 轮独立全排列切分构造可行初始解：零镜像冲突且每模型严格出场 deg 次
    groups: list[list[str]] = []
    for _ in range(deg):
        perm = list(model_ids)
        rng.shuffle(perm)
        for i in range(0, n_models, seat_count):
            groups.append(perm[i : i + seat_count])
    if len(groups) != num_matches:
        raise RuntimeError(f"分组数量不匹配: {len(groups)} != {num_matches}")

    # 通过合法 2-swap 迭代降低 80% 同段配对分差并保留 20% 跨段/跨量级连接（同时保持零同池重边与严格度平衡）
    if num_matches >= 2:
        n_iters = 1200 if mode == "adaptive" else 400
        # 计算组成本的快捷评估（仅涉及两个变更组时快速增量 + 定期全量校验）
        pair_seen: Counter[frozenset[str]] = Counter()
        for grp in groups:
            for a, b in itertools.combinations(grp, 2):
                pair_seen[frozenset((a, b))] += 1

        def full_cost(gs: list[list[str]], ps: Counter[frozenset[str]]) -> float:
            rep_pen = sum((cnt - 1) * 40.0 for cnt in ps.values() if cnt > 1)
            return rep_pen + _match_pair_cost(gs, ratings, roster, mode, recent_2p_pairs, rng)

        cur_cost = full_cost(groups, pair_seen)
        for step in range(n_iters):
            g1, g2 = rng.sample(range(num_matches), 2)
            p1 = rng.randrange(seat_count)
            p2 = rng.randrange(seat_count)
            m1 = groups[g1][p1]
            m2 = groups[g2][p2]
            if m1 == m2 or m2 in groups[g1] or m1 in groups[g2]:
                continue
            old1, old2 = list(groups[g1]), list(groups[g2])
            for x in old1:
                if x != m1:
                    pair_seen[frozenset((m1, x))] -= 1
            for x in old2:
                if x != m2:
                    pair_seen[frozenset((m2, x))] -= 1
            groups[g1][p1] = m2
            groups[g2][p2] = m1
            for x in groups[g1]:
                if x != m2:
                    pair_seen[frozenset((m2, x))] += 1
            for x in groups[g2]:
                if x != m1:
                    pair_seen[frozenset((m1, x))] += 1

            new_cost = full_cost(groups, pair_seen)
            accept = (new_cost <= cur_cost) or (
                step < n_iters // 2 and rng.random() < math.exp(-(new_cost - cur_cost) / 8.0)
            )
            if accept:
                cur_cost = new_cost
            else:
                for x in groups[g1]:
                    if x != m2:
                        pair_seen[frozenset((m2, x))] -= 1
                for x in groups[g2]:
                    if x != m1:
                        pair_seen[frozenset((m1, x))] -= 1
                groups[g1] = old1
                groups[g2] = old2
                for x in old1:
                    if x != m1:
                        pair_seen[frozenset((m1, x))] += 1
                for x in old2:
                    if x != m2:
                        pair_seen[frozenset((m2, x))] += 1

    for grp in groups:
        if len(set(grp)) != seat_count:
            raise AssertionError(f"检测到镜像对局席位: {grp}")
    return groups


def _pick_least_played_map(
    seats: list[str],
    boards: list[eval_live_suite.BoardMeta],
    model_map_plays: dict[str, Counter[str]],
    global_map_plays: Counter[str],
    rng: random.Random,
) -> eval_live_suite.BoardMeta:
    # 官方最少出场棋盘优先策略: 先使每位选手少玩的棋盘先出场，并兼顾全局均衡
    scored: list[tuple[int, int, int, float, eval_live_suite.BoardMeta]] = []
    for b in boards:
        max_p = max(model_map_plays[m][b.map_id] for m in seats)
        sum_p = sum(model_map_plays[m][b.map_id] for m in seats)
        glob_p = global_map_plays[b.map_id]
        scored.append((max_p, sum_p, glob_p, rng.random(), b))
    scored.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    chosen = scored[0][4]
    for m in seats:
        model_map_plays[m][chosen.map_id] += 1
    global_map_plays[chosen.map_id] += 1
    return chosen


def schedule_wave(
    wave_id: str,
    stage: str,
    quotas: dict[int, int],
    ratings: dict[str, RatingState],
    roster: dict[str, ModelEntry],
    map_pool: dict[int, list[eval_live_suite.BoardMeta]],
    model_map_plays: dict[str, Counter[str]],
    global_map_plays: Counter[str],
    recent_2p_pairs: set[frozenset[str]],
    mode: str,
    seed_counter: int,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], int]:
    model_ids = sorted(roster.keys())
    rows: list[dict[str, Any]] = []
    match_idx = 0
    for sc, count in sorted(quotas.items()):
        groups = _generate_seat_matches_for_wave(
            model_ids=model_ids,
            seat_count=sc,
            num_matches=count,
            ratings=ratings,
            roster=roster,
            mode=mode,
            recent_2p_pairs=recent_2p_pairs,
            rng=rng,
        )
        for grp in groups:
            if sc == 2:
                recent_2p_pairs.add(frozenset(grp))
            board = _pick_least_played_map(grp, map_pool[sc], model_map_plays, global_map_plays, rng)
            perm = list(grp)
            rng.shuffle(perm)
            mid = f"{wave_id}_{sc}p_{match_idx:03d}_{board.map_id}"
            match_seed = seed_counter
            seed_counter += 1
            match_idx += 1
            rows.append({
                "id": mid,
                "stage": stage,
                "wave": wave_id,
                "seed": match_seed,
                "map": str(board.path),
                "map_id": board.map_id,
                "seat_count": sc,
                "seats": [roster[m].to_seat_spec(i) for i, m in enumerate(perm)],
            })
    return rows, seed_counter


def _build_top8_4p_pods(top8: list[str], rng: random.Random) -> list[list[str]]:
    # 使用 (8, 4, 3) Hadamard 3-design（14 个四元组: 每人 7 场、每对精确共现 3 次）加 1 组互补对分（每人 +1 场）
    # 总计 16 场 4p 对局：每人精确 8 场，每对共现 3 或 4 次，零镜像席位
    order = list(top8)
    rng.shuffle(order)
    # Paley/Sylvester 7 个二次剩余区块 over Z_7 + 无穷元 7
    blocks_idx: list[list[int]] = []
    qr = {1, 2, 4}
    nqr = {0, 3, 5, 6}
    for shift in range(7):
        b1 = [((x + shift) % 7) for x in qr] + [7]
        b2 = [((x + shift) % 7) for x in nqr]
        blocks_idx.append(sorted(b1))
        blocks_idx.append(sorted(b2))
    blocks_idx.append([0, 1, 2, 3])
    blocks_idx.append([4, 5, 6, 7])
    return [[order[idx] for idx in blk] for blk in blocks_idx]


def schedule_round3_showcase(
    top8_ids: list[str],
    roster: dict[str, ModelEntry],
    map_pool: dict[int, list[eval_live_suite.BoardMeta]],
    model_map_plays: dict[str, Counter[str]],
    global_map_plays: Counter[str],
    seed_counter: int,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], int]:
    if len(top8_ids) != 8:
        raise ValueError(f"Round 3 须为精确 8 名选手，实际 {len(top8_ids)}")
    rows: list[dict[str, Any]] = []

    # 1. 56 场直接 2p 双循环: C(8,2) = 28 对各换座 2 场，跨 2p 多样棋盘且同对同子镜像对照
    pairs = list(itertools.combinations(top8_ids, 2))
    rng.shuffle(pairs)
    for pair_idx, (a, b) in enumerate(pairs):
        board = _pick_least_played_map([a, b], map_pool[2], model_map_plays, global_map_plays, rng)
        pair_seed = seed_counter
        seed_counter += 1
        for flip, (s0, s1) in enumerate(((a, b), (b, a))):
            rows.append({
                "id": f"3_2p_{pair_idx:02d}_f{flip}_{board.map_id}",
                "stage": "round3_showcase",
                "wave": "3_2p",
                "seed": pair_seed,
                "map": str(board.path),
                "map_id": board.map_id,
                "seat_count": 2,
                "seats": [roster[s0].to_seat_spec(0), roster[s1].to_seat_spec(1)],
            })

    # 2. 16 场均衡 4p 对局（每人 8 场），轮换席位使 0..3 席位尽量均等
    pods_4p = _build_top8_4p_pods(top8_ids, rng)
    seat_hist_4p: dict[str, Counter[int]] = defaultdict(Counter)
    for pod_idx, grp in enumerate(pods_4p):
        board = _pick_least_played_map(grp, map_pool[4], model_map_plays, global_map_plays, rng)
        # 选择令各选手席位 0..3 最均衡的 4! 排列
        best_perm = min(
            itertools.permutations(grp),
            key=lambda p: (sum(seat_hist_4p[m][pos] for pos, m in enumerate(p)), rng.random()),
        )
        for pos, m in enumerate(best_perm):
            seat_hist_4p[m][pos] += 1
        rows.append({
            "id": f"3_4p_{pod_idx:02d}_{board.map_id}",
            "stage": "round3_showcase",
            "wave": "3_4p",
            "seed": seed_counter,
            "map": str(board.path),
            "map_id": board.map_id,
            "seat_count": 4,
            "seats": [roster[m].to_seat_spec(i) for i, m in enumerate(best_perm)],
        })
        seed_counter += 1

    # 3. 8 场 8p 同台决战: 8x8 拉丁方席位轮换，4 张 8p 棋盘各 2 场
    order8 = list(top8_ids)
    rng.shuffle(order8)
    boards_8p = sorted(map_pool[8], key=lambda b: b.map_id)
    for clash_idx in range(8):
        board = boards_8p[clash_idx % len(boards_8p)]
        lineup = [order8[(clash_idx + s) % 8] for s in range(8)]
        rows.append({
            "id": f"3_8p_{clash_idx:02d}_{board.map_id}",
            "stage": "round3_showcase",
            "wave": "3_8p",
            "seed": seed_counter,
            "map": str(board.path),
            "map_id": board.map_id,
            "seat_count": 8,
            "seats": [roster[m].to_seat_spec(i) for i, m in enumerate(lineup)],
        })
        seed_counter += 1

    return rows, seed_counter


def _execute_missing_wave_rows(
    wave_rows: list[dict[str, Any]],
    replays_dir: Path,
    workers: int,
    registry: str,
    max_turns: int = 1000,
) -> dict[str, dict[str, Any]]:
    replays_dir.mkdir(parents=True, exist_ok=True)
    missing: list[dict[str, Any]] = []
    loaded: dict[str, dict[str, Any]] = {}

    for row in wave_rows:
        rp = replays_dir / f"{row['id']}.json"
        if rp.is_file() and rp.stat().st_size > 0:
            loaded[row["id"]] = json.loads(rp.read_text(encoding="utf-8"))
        else:
            missing.append({
                "id": row["id"],
                "seed": row["seed"],
                "map": row["map"],
                "seat_count": row["seat_count"],
                "seats": row["seats"],
            })

    if missing:
        by_sc: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for r in missing:
            by_sc[int(r["seat_count"])].append(r)

        tasks: list[tuple[str, list[dict[str, Any]], Path, int, str]] = []
        tid = 0
        for sc, sc_rows in sorted(by_sc.items()):
            n_buckets = min(max(1, workers), len(sc_rows))
            buckets: list[list[dict[str, Any]]] = [[] for _ in range(n_buckets)]
            for idx, r in enumerate(sc_rows):
                buckets[idx % n_buckets].append(r)
            for bucket in buckets:
                tasks.append((f"{sc}p_{tid}", bucket, replays_dir, max_turns, registry))
                tid += 1

        actual_workers = min(max(1, workers), len(tasks), max(os.cpu_count() or 1, 1))
        with ProcessPoolExecutor(max_workers=actual_workers) as pool:
            list(pool.map(eval_live_suite._execute_batch, tasks))

        for r in missing:
            rp = replays_dir / f"{r['id']}.json"
            if not rp.is_file():
                raise FileNotFoundError(f"对局执行后缺少回放文件: {rp}")
            loaded[r["id"]] = json.loads(rp.read_text(encoding="utf-8"))

    return loaded


def rate_and_record_matches(
    wave_rows: list[dict[str, Any]],
    replays: dict[str, dict[str, Any]],
    ratings: dict[str, RatingState],
    env: trueskill.TrueSkill,
    strike_limit: int = SOMA_STRIKE_LIMIT,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in wave_rows:
        mid = row["id"]
        rep = replays[mid]
        rep_seats = sorted(rep["seats"], key=lambda s: int(s["seat"]))
        eng_ranks = [int(x) for x in rep["engine_ranks"]]
        eff_ranks, forfeits = compute_effective_ranks(eng_ranks, rep_seats, strike_limit=strike_limit)
        labels = [str(s["label"]) for s in rep_seats]
        if len(set(labels)) != len(labels):
            raise AssertionError(f"回放 {mid} 包含重复席位标签: {labels}")

        before_objs = [env.create_rating(ratings[m].mu, ratings[m].sigma) for m in labels]
        after_groups = env.rate([(r,) for r in before_objs], ranks=eff_ranks)
        min_eff = min(eff_ranks)
        n_winners = sum(1 for r in eff_ranks if r == min_eff)

        seat_entries: list[dict[str, Any]] = []
        for idx, m in enumerate(labels):
            st = ratings[m]
            mu_b, sig_b = st.mu, st.sigma
            rat_b = st.conservative_rating
            mu_a = float(after_groups[idx][0].mu)
            sig_a = float(after_groups[idx][0].sigma)
            st.mu = mu_a
            st.sigma = sig_a
            st.matches += 1
            st.round_matches += 1
            strikes = int(rep_seats[idx].get("strikes", 0))
            st.strikes += strikes
            if forfeits[idx]:
                st.forfeits += 1
            if eff_ranks[idx] == min_eff:
                if n_winners > 1:
                    st.draws += 1
                else:
                    st.wins += 1
            else:
                st.losses += 1

            seat_entries.append({
                "seat": int(rep_seats[idx]["seat"]),
                "model": m,
                "class": st.weight_class,
                "score": int(rep["scores"][idx]),
                "engine_rank": eng_ranks[idx],
                "effective_rank": eff_ranks[idx],
                "strikes": strikes,
                "forfeit": forfeits[idx],
                "infer_us_max": int(rep_seats[idx].get("infer_us_max", 0)),
                "rating_change": {
                    "open": {
                        "mu_before": mu_b,
                        "sigma_before": sig_b,
                        "mu_after": mu_a,
                        "sigma_after": sig_a,
                        "rating_before": rat_b,
                        "rating_after": st.conservative_rating,
                    }
                },
            })

        records.append({
            "id": mid,
            "stage": row["stage"],
            "wave": row["wave"],
            "map": row["map_id"],
            "seed": int(row["seed"]),
            "seat_count": int(row["seat_count"]),
            "turns": int(rep["turns"]),
            "reason": str(rep.get("reason", "")),
            "status": "rated",
            "engine_digest": str(rep.get("engine_digest", "")),
            "strike_limit": strike_limit,
            "seats": seat_entries,
        })
    return records


def _expand_tie_groups_canonical(
    models: list[str],
    ranks: list[int],
) -> list[tuple[float, tuple[str, ...]]]:
    # 顺序无关 Plackett-Luce 平局展开: 同秩组内部先按 model_id 规范排序再对全部/平衡排列均摊权重
    by_rank: dict[int, list[str]] = defaultdict(list)
    for m, r in zip(models, ranks):
        by_rank[int(r)].append(m)
    groups = [sorted(by_rank[r]) for r in sorted(by_rank.keys())]
    prod_fac = 1
    for g in groups:
        prod_fac *= math.factorial(len(g))
        if prod_fac > 720:
            break

    if prod_fac <= 720:
        per_group_perms = [list(itertools.permutations(g)) for g in groups]
        w = 1.0 / prod_fac
        out: list[tuple[float, tuple[str, ...]]] = []
        for combo in itertools.product(*per_group_perms):
            flat: list[str] = []
            for seg in combo:
                flat.extend(seg)
            out.append((w, tuple(flat)))
        return out

    # 极端全平局（如 6p/8p 全平）按固定确定性对称轮换与逆序采样 120 种排列保证严格模型标签顺序无关
    h_seed = int(hashlib.sha256("|".join(",".join(g) for g in groups).encode()).hexdigest()[:12], 16)
    sub_rng = random.Random(h_seed)
    n_samples = 120
    w = 1.0 / n_samples
    out_sampled: list[tuple[float, tuple[str, ...]]] = []
    for _ in range(n_samples):
        flat = []
        for g in groups:
            cp = list(g)
            sub_rng.shuffle(cp)
            flat.extend(cp)
        out_sampled.append((w, tuple(flat)))
    return out_sampled


def fit_plackett_luce_mm(
    match_records: list[dict[str, Any]],
    model_ids: list[str],
    max_iter: int = 1000,
    tol: float = 1e-10,
    prior_strength: float = 1e-4,
) -> dict[str, Any]:
    """采用 Hunter (2004) MM 算法拟合全局顺序无关 Plackett-Luce 实力参数。"""
    ordered_ids = sorted(model_ids)
    idx_of = {m: i for i, m in enumerate(ordered_ids)}
    n_models = len(ordered_ids)

    # 先对对局按唯一规范签名排序，确保输入 match_records 顺序和席位顺序改变时结果完全相同
    canonical_matches: list[tuple[str, list[tuple[float, tuple[int, ...]]]]] = []
    for rec in match_records:
        seats = rec["seats"]
        ms = [str(s["model"]) for s in seats]
        rs = [int(s["effective_rank"]) for s in seats]
        sig_pairs = sorted((r, m) for m, r in zip(ms, rs))
        sig = f"{rec['id']}|" + ",".join(f"{r}:{m}" for r, m in sig_pairs)
        expanded = _expand_tie_groups_canonical(ms, rs)
        idx_expanded = [(w, tuple(idx_of[m] for m in perm)) for w, perm in expanded]
        canonical_matches.append((sig, idx_expanded))
    canonical_matches.sort(key=lambda x: x[0])

    wins = np.full(n_models, prior_strength, dtype=np.float64)
    # 预先累加每个选手在非末位获胜次数 W_i（仅依赖比赛名次）
    for _, idx_expanded in canonical_matches:
        for w, perm in idx_expanded:
            for pos in range(len(perm) - 1):
                wins[perm[pos]] += w

    gamma = np.ones(n_models, dtype=np.float64)
    last_diff = math.inf
    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        denom = np.full(n_models, prior_strength, dtype=np.float64)
        for _, idx_expanded in canonical_matches:
            for w, perm in idx_expanded:
                k = len(perm)
                # 从后向前累积剩余集合 R_s 的 gamma 和
                suffix_sum = 0.0
                inv_prefix = np.zeros(k, dtype=np.float64)
                for s in range(k - 1, -1, -1):
                    suffix_sum += gamma[perm[s]]
                    if s < k - 1:
                        inv_prefix[s] = w / suffix_sum
                # 选手 perm[pos] 属于集合 R_0 .. R_{min(pos, k-2)}
                run_acc = 0.0
                for pos in range(k):
                    if pos < k - 1:
                        run_acc += inv_prefix[pos]
                    denom[perm[pos]] += run_acc

        new_gamma = wins / denom
        # 几何均值归一化为 1.0（即 log-strength theta 均值为 0）
        log_mean = float(np.mean(np.log(new_gamma)))
        new_gamma = new_gamma / math.exp(log_mean)
        last_diff = float(np.max(np.abs(np.log(new_gamma) - np.log(gamma))))
        gamma = new_gamma
        if last_diff < tol:
            break

    thetas = np.log(gamma)
    ranked = sorted(
        (
            {
                "model_id": ordered_ids[i],
                "theta": float(thetas[i]),
                "gamma": float(gamma[i]),
                "weighted_wins": float(wins[i] - prior_strength),
            }
            for i in range(n_models)
        ),
        key=lambda x: (-x["theta"], x["model_id"]),
    )
    for r_idx, row in enumerate(ranked, start=1):
        row["pl_rank"] = r_idx
    return {
        "n_matches": len(canonical_matches),
        "iterations": iters,
        "max_log_diff": last_diff,
        "converged": last_diff < tol,
        "rankings": ranked,
    }


def _average_ranks(values: list[float]) -> list[float]:
    n = len(values)
    indexed = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and values[indexed[j]] == values[indexed[i]]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        for k in range(i, j):
            ranks[indexed[k]] = avg_r
        i = j
    return ranks


def spearman_correlation(xs: list[float], ys: list[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    rx = np.asarray(_average_ranks(xs), dtype=np.float64)
    ry = np.asarray(_average_ranks(ys), dtype=np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    if denom <= 0.0:
        return 0.0
    return float(np.sum(rx * ry) / denom)


def compute_pairwise_dominance_diagnostics(
    top8_ids: list[str],
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    wins: dict[str, dict[str, float]] = {a: {b: 0.0 for b in top8_ids} for a in top8_ids}
    totals: dict[str, dict[str, int]] = {a: {b: 0 for b in top8_ids} for a in top8_ids}
    wdl: dict[str, dict[str, list[int]]] = {a: {b: [0, 0, 0] for b in top8_ids} for a in top8_ids}
    top8_set = set(top8_ids)

    for rec in records:
        seats = [s for s in rec["seats"] if s["model"] in top8_set]
        for a, b in itertools.combinations(seats, 2):
            ma, ra = str(a["model"]), int(a["effective_rank"])
            mb, rb = str(b["model"]), int(b["effective_rank"])
            totals[ma][mb] += 1
            totals[mb][ma] += 1
            if ra < rb:
                wins[ma][mb] += 1.0
                wdl[ma][mb][0] += 1
                wdl[mb][ma][2] += 1
            elif ra > rb:
                wins[mb][ma] += 1.0
                wdl[mb][ma][0] += 1
                wdl[ma][mb][2] += 1
            else:
                wins[ma][mb] += 0.5
                wins[mb][ma] += 0.5
                wdl[ma][mb][1] += 1
                wdl[mb][ma][1] += 1

    matrix: dict[str, dict[str, float | None]] = {a: {} for a in top8_ids}
    wdl_str: dict[str, dict[str, str]] = {a: {} for a in top8_ids}
    copeland: dict[str, float] = {}
    worst_opp: dict[str, dict[str, Any]] = {}
    condorcet_winners: list[str] = []

    for a in top8_ids:
        score = 0.0
        opp_rates: list[tuple[float, str]] = []
        all_beaten = True
        for b in top8_ids:
            if a == b:
                matrix[a][b] = None
                wdl_str[a][b] = "-"
                continue
            tot = totals[a][b]
            rate = (wins[a][b] / tot) if tot > 0 else 0.5
            matrix[a][b] = round(rate, 4)
            w, d, l = wdl[a][b]
            wdl_str[a][b] = f"{w}-{d}-{l}"
            opp_rates.append((rate, b))
            if rate > 0.5:
                score += 1.0
            elif rate == 0.5:
                score += 0.5
                all_beaten = False
            else:
                all_beaten = False
        if all_beaten:
            condorcet_winners.append(a)
        copeland[a] = score
        min_rate, worst_id = min(opp_rates, key=lambda x: (x[0], x[1]))
        worst_opp[a] = {"opponent": worst_id, "win_rate": round(min_rate, 4)}

    rps_cycles: list[list[str]] = []
    for a, b, c in itertools.combinations(top8_ids, 3):
        ab = 0.5 if matrix[a][b] is None else float(matrix[a][b])
        bc = 0.5 if matrix[b][c] is None else float(matrix[b][c])
        ca = 0.5 if matrix[c][a] is None else float(matrix[c][a])
        ba = 0.5 if matrix[b][a] is None else float(matrix[b][a])
        cb = 0.5 if matrix[c][b] is None else float(matrix[c][b])
        ac = 0.5 if matrix[a][c] is None else float(matrix[a][c])
        if ab > 0.5 and bc > 0.5 and ca > 0.5:
            rps_cycles.append([a, b, c])
        elif ac > 0.5 and cb > 0.5 and ba > 0.5:
            rps_cycles.append([a, c, b])

    return {
        "order": top8_ids,
        "win_rate_matrix": matrix,
        "wdl_matrix": wdl_str,
        "copeland_scores": copeland,
        "condorcet_winner": condorcet_winners[0] if len(condorcet_winners) == 1 else None,
        "rps_cycles_3": rps_cycles,
        "rps_cycle_count": len(rps_cycles),
        "worst_opponent": worst_opp,
    }


def compute_per_seat_model_stats(
    model_ids: list[str],
    records: list[dict[str, Any]],
    turn_ms_limit: float = SOMA_TURN_MS_LIMIT,
) -> dict[str, dict[str, Any]]:
    buckets: dict[str, dict[str, list[dict[str, Any]]]] = {m: defaultdict(list) for m in model_ids}
    for rec in records:
        sc = int(rec["seat_count"])
        seats = rec["seats"]
        rank_counts = Counter(int(s["effective_rank"]) for s in seats)
        for s in seats:
            m = str(s["model"])
            er = int(s["effective_rank"])
            infer_ms = float(s.get("infer_us_max", 0)) / 1000.0
            entry = {
                "rank": er,
                "rank_pct": 100.0 * (sc - er) / max(sc - 1, 1),
                "first_place": 1 if er == 1 else 0,
                "tied": 1 if rank_counts[er] > 1 else 0,
                "forfeit": 1 if s["forfeit"] else 0,
                "strikes": int(s["strikes"]),
                "infer_ms": infer_ms,
                "over_limit": 1 if infer_ms > turn_ms_limit else 0,
            }
            buckets[m][f"{sc}p"].append(entry)
            buckets[m]["overall"].append(entry)

    out: dict[str, dict[str, Any]] = {}
    for m in sorted(model_ids):
        out[m] = {}
        for key, items in sorted(buckets[m].items()):
            n = len(items)
            out[m][key] = {
                "matches": n,
                "rank_pct": round(sum(x["rank_pct"] for x in items) / n, 2),
                "mean_rank": round(sum(x["rank"] for x in items) / n, 3),
                "first_place_rate": round(100.0 * sum(x["first_place"] for x in items) / n, 2),
                "tie_rate": round(100.0 * sum(x["tied"] for x in items) / n, 2),
                "forfeits": sum(x["forfeit"] for x in items),
                "strikes": sum(x["strikes"] for x in items),
                "max_infer_ms": round(max(x["infer_ms"] for x in items), 2),
                "over_500ms_seats": sum(x["over_limit"] for x in items),
            }
    return out


def run_finals_permutation_stability(
    post_reset_snapshot: list[dict[str, Any]],
    finals_records: list[dict[str, Any]],
    actual_finals_rows: list[dict[str, Any]],
    n_perms: int = 1000,
    seed: int = 20261229,
) -> dict[str, Any]:
    """对 Round 2 Finals 的 166 场对局执行 1,000 次随机排列，量化顺序敏感度。"""
    env = make_soma_trueskill_env()
    rng = random.Random(seed)
    base_map = {r["model_id"]: (float(r["mu"]), float(r["sigma"])) for r in post_reset_snapshot}
    actual_rating_map = {r["model_id"]: float(r["rating"]) for r in actual_finals_rows}
    actual_rank_map = {r["model_id"]: int(r["open_rank"]) for r in actual_finals_rows}
    model_ids = sorted(base_map.keys())

    # 预提取每场对局参赛标签与有效名次，加速 1,000 次重放
    match_tuples: list[tuple[list[str], list[int]]] = [
        ([str(s["model"]) for s in rec["seats"]], [int(s["effective_rank"]) for s in rec["seats"]])
        for rec in finals_records
    ]

    rating_samples: dict[str, list[float]] = {m: [] for m in model_ids}
    rank_samples: dict[str, list[int]] = {m: [] for m in model_ids}
    spearman_vs_actual: list[float] = []

    indices = list(range(len(match_tuples)))
    actual_ratings_vec = [actual_rating_map[m] for m in model_ids]

    for _ in range(n_perms):
        rng.shuffle(indices)
        cur = {m: env.create_rating(mu, sig) for m, (mu, sig) in base_map.items()}
        for idx in indices:
            labels, ranks = match_tuples[idx]
            groups = [(cur[m],) for m in labels]
            updated = env.rate(groups, ranks=ranks)
            for m, (r_new,) in zip(labels, updated):
                cur[m] = r_new

        cons = {m: float(cur[m].mu) - 3.0 * float(cur[m].sigma) for m in model_ids}
        ordered = sorted(model_ids, key=lambda m: (-cons[m], m))
        for r_pos, m in enumerate(ordered, start=1):
            rating_samples[m].append(cons[m])
            rank_samples[m].append(r_pos)
        spearman_vs_actual.append(spearman_correlation(actual_ratings_vec, [cons[m] for m in model_ids]))

    per_model: dict[str, dict[str, Any]] = {}
    for m in model_ids:
        rs = np.asarray(rating_samples[m], dtype=np.float64)
        rks = np.asarray(rank_samples[m], dtype=np.float64)
        per_model[m] = {
            "actual_finals_rank": actual_rank_map[m],
            "actual_finals_rating": round(actual_rating_map[m], 4),
            "mean_rating": round(float(np.mean(rs)), 4),
            "std_rating": round(float(np.std(rs)), 4),
            "p05_rating": round(float(np.percentile(rs, 5)), 4),
            "p95_rating": round(float(np.percentile(rs, 95)), 4),
            "min_rating": round(float(np.min(rs)), 4),
            "max_rating": round(float(np.max(rs)), 4),
            "mean_rank": round(float(np.mean(rks)), 3),
            "p05_rank": round(float(np.percentile(rks, 5)), 2),
            "p95_rank": round(float(np.percentile(rks, 95)), 2),
            "top1_prob": round(float(np.mean(rks <= 1.0)), 4),
            "top8_prob": round(float(np.mean(rks <= 8.0)), 4),
        }

    sp_arr = np.asarray(spearman_vs_actual, dtype=np.float64)
    return {
        "n_permutations": n_perms,
        "n_finals_matches": len(finals_records),
        "spearman_vs_actual_mean": round(float(np.mean(sp_arr)), 6),
        "spearman_vs_actual_min": round(float(np.min(sp_arr)), 6),
        "spearman_vs_actual_p05": round(float(np.percentile(sp_arr, 5)), 6),
        "per_model": per_model,
    }


def verify_round_quotas(records: list[dict[str, Any]], model_ids: list[str], expected_by_seat: dict[int, int]) -> None:
    counts: dict[str, Counter[int]] = {m: Counter() for m in model_ids}
    for rec in records:
        sc = int(rec["seat_count"])
        for s in rec["seats"]:
            counts[str(s["model"])][sc] += 1
    for m in model_ids:
        for sc, exp_n in expected_by_seat.items():
            if counts[m][sc] != exp_n:
                raise AssertionError(f"模型 {m} 在 {sc}p 配额异常: 期望 {exp_n}, 实际 {counts[m][sc]}")


def run_arena(
    out_dir: Path = DEFAULT_OUT_DIR,
    workers: int = 8,
    seed: int = 20261229,
    registry: str = DEFAULT_REGISTRY,
    max_turns: int = 1000,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(tmp_dir)

    env = make_soma_trueskill_env()
    cal_err = verify_trueskill_calibration(env)
    roster = resolve_roster(registry=registry)
    map_pool = load_arena_map_pool(cache_dir=out_dir / "_board_cache")
    model_ids = sorted(roster.keys())

    ratings = {
        mid: RatingState(
            model_id=mid,
            weight_class=entry.weight_class,
            size_metric_bytes=entry.size_metric_bytes,
        )
        for mid, entry in roster.items()
    }
    model_map_plays: dict[str, Counter[str]] = {mid: Counter() for mid in model_ids}
    global_map_plays: Counter[str] = Counter()
    recent_2p_pairs: set[frozenset[str]] = set()
    rng = random.Random(seed)
    seed_counter = seed + 100_000

    ckpt_dir = out_dir / "checkpoints"
    replays_root = out_dir / "replays"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    all_records: list[dict[str, Any]] = []
    wave_summaries: dict[str, Any] = {}

    def run_or_resume_wave(wave_id: str, stage: str, schedule_fn) -> list[dict[str, Any]]:
        nonlocal seed_counter
        wave_t0 = time.perf_counter()
        ckpt_path = ckpt_dir / f"wave_{wave_id}.json"
        if ckpt_path.is_file():
            doc = json.loads(ckpt_path.read_text(encoding="utf-8"))
            wave_rows = doc["rows"]
            seed_counter = int(doc["next_seed_counter"])
            rs = doc.get("rng_state")
            if rs is not None:
                rng.setstate((int(rs[0]), tuple(int(x) for x in rs[1]), rs[2]))
            for row in wave_rows:
                board_id = str(row["map_id"])
                global_map_plays[board_id] += 1
                labels = [str(s["label"]) for s in row["seats"]]
                for m in labels:
                    model_map_plays[m][board_id] += 1
                if int(row["seat_count"]) == 2:
                    recent_2p_pairs.add(frozenset(labels))
        else:
            wave_rows, seed_counter = schedule_fn()
            rs_raw = rng.getstate()
            ckpt_path.write_text(
                json.dumps(
                    {
                        "wave": wave_id,
                        "stage": stage,
                        "rows": wave_rows,
                        "next_seed_counter": seed_counter,
                        "rng_state": [rs_raw[0], list(rs_raw[1]), rs_raw[2]],
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        print(f"[arena] starting wave {wave_id} ({stage}, {len(wave_rows)} matches)", flush=True)
        replays = _execute_missing_wave_rows(
            wave_rows=wave_rows,
            replays_dir=replays_root / wave_id,
            workers=workers,
            registry=registry,
            max_turns=max_turns,
        )
        recs = rate_and_record_matches(wave_rows, replays, ratings, env)
        all_records.extend(recs)
        top5 = [r["model_id"] for r in sort_leaderboard(ratings)[:5]]
        wave_summaries[wave_id] = {
            "stage": stage,
            "matches": len(recs),
            "elapsed_seconds": round(time.perf_counter() - wave_t0, 2),
            "top5": top5,
        }
        print(
            f"[arena] finished wave {wave_id}: {len(recs)} matches in {wave_summaries[wave_id]['elapsed_seconds']:.1f}s | top5={top5}",
            flush=True,
        )
        return recs

    # Round 1: Seeding (Wave 1a 分层随机, Wave 1b 混合邻近分与跨量级)
    t0 = time.perf_counter()
    r1a = run_or_resume_wave(
        "1a",
        "round1_seeding",
        lambda: schedule_wave(
            "1a",
            "round1_seeding",
            WAVE_QUOTAS["1a"],
            ratings,
            roster,
            map_pool,
            model_map_plays,
            global_map_plays,
            recent_2p_pairs,
            "stratified_random",
            seed_counter,
            rng,
        ),
    )
    r1b = run_or_resume_wave(
        "1b",
        "round1_seeding",
        lambda: schedule_wave(
            "1b",
            "round1_seeding",
            WAVE_QUOTAS["1b"],
            ratings,
            roster,
            map_pool,
            model_map_plays,
            global_map_plays,
            recent_2p_pairs,
            "adaptive",
            seed_counter,
            rng,
        ),
    )
    r1_records = r1a + r1b
    verify_round_quotas(r1_records, model_ids, {2: 6, 3: 2, 4: 8, 6: 6, 8: 2})
    post_r1_open = sort_leaderboard(ratings)

    # 官方 Round Reset (sigma_floor=5.0, mu_shrink=0.0)
    apply_official_round_reset(ratings)
    post_reset_open = sort_leaderboard(ratings)

    # Round 2: Official Finals (2a -> 2b -> 2c -> 2d 逐波自适应更新)
    r2_records: list[dict[str, Any]] = []
    for wid in ("2a", "2b", "2c", "2d"):
        wrecs = run_or_resume_wave(
            wid,
            "round2_finals",
            lambda _w=wid: schedule_wave(
                _w,
                "round2_finals",
                WAVE_QUOTAS[_w],
                ratings,
                roster,
                map_pool,
                model_map_plays,
                global_map_plays,
                recent_2p_pairs,
                "adaptive",
                seed_counter,
                rng,
            ),
        )
        r2_records.extend(wrecs)

    verify_round_quotas(r2_records, model_ids, {2: 6, 3: 2, 4: 8, 6: 6, 8: 2})
    # 在 Round 2 结束时严格锁定官方 Finals Open 与各量级榜单
    official_open_finals = sort_leaderboard(ratings)
    official_class_finals = build_class_leaderboards(official_open_finals)
    top8_ids = [row["model_id"] for row in official_open_finals[:8]]

    # Round 3: Top-8 Direct All-vs-All Anti-Exploit Showcase (56 2p + 16 4p + 8 8p = 80 场)
    r3_records = run_or_resume_wave(
        "3_showcase",
        "round3_showcase",
        lambda: schedule_round3_showcase(
            top8_ids=top8_ids,
            roster=roster,
            map_pool=map_pool,
            model_map_plays=model_map_plays,
            global_map_plays=global_map_plays,
            seed_counter=seed_counter,
            rng=rng,
        ),
    )
    post_r3_open = sort_leaderboard(ratings)

    # 写出官方格式审计日志 runs/trueskill_arena/matches.jsonl
    matches_jsonl_path = out_dir / "matches.jsonl"
    matches_jsonl_path.write_text(
        "\n".join(json.dumps(rec, ensure_ascii=False) for rec in all_records) + "\n",
        encoding="utf-8",
    )

    # 构造全套诊断指标
    r12_records = r1_records + r2_records
    r3_2p_records = [r for r in r3_records if int(r["seat_count"]) == 2]

    pl_332 = fit_plackett_luce_mm(r12_records, model_ids)
    pl_412 = fit_plackett_luce_mm(all_records, model_ids)

    ts_finals_map = {r["model_id"]: float(r["rating"]) for r in official_open_finals}
    pl332_map = {r["model_id"]: float(r["theta"]) for r in pl_332["rankings"]}
    pl412_map = {r["model_id"]: float(r["theta"]) for r in pl_412["rankings"]}
    ts_r3_map = {r["model_id"]: float(r["rating"]) for r in post_r3_open}

    pl_332["spearman_vs_trueskill_finals"] = round(
        spearman_correlation([ts_finals_map[m] for m in model_ids], [pl332_map[m] for m in model_ids]), 6
    )
    pl_412["spearman_vs_trueskill_finals"] = round(
        spearman_correlation([ts_finals_map[m] for m in model_ids], [pl412_map[m] for m in model_ids]), 6
    )
    pl_412["spearman_vs_trueskill_post_r3"] = round(
        spearman_correlation([ts_r3_map[m] for m in model_ids], [pl412_map[m] for m in model_ids]), 6
    )

    report = {
        "arena_id": "trueskill_24_model_arena",
        "wall_clock_seconds": round(time.perf_counter() - t0, 2),
        "trueskill_config": {
            "mu": SOMA_MU,
            "sigma": SOMA_SIGMA,
            "beta": SOMA_BETA,
            "tau": SOMA_TAU,
            "draw_probability": SOMA_DRAW_PROBABILITY,
            "backend": None,
            "calibration_max_abs_err": cal_err,
            "round_reset_sigma_floor": SOMA_ROUND_RESET_SIGMA_FLOOR,
            "round_reset_mu_shrink": SOMA_ROUND_RESET_MU_SHRINK,
            "provisional_sigma_threshold": SOMA_PROVISIONAL_SIGMA_THRESHOLD,
            "provisional_min_matches": SOMA_PROVISIONAL_MIN_MATCHES,
            "strike_limit": SOMA_STRIKE_LIMIT,
            "turn_ms_limit": SOMA_TURN_MS_LIMIT,
        },
        "roster": {
            mid: {
                "class": roster[mid].weight_class,
                "size_metric_bytes": roster[mid].size_metric_bytes,
                "tinybrains_check_ok": bool(roster[mid].check_raw["ok"]),
            }
            for mid in model_ids
        },
        "map_pool_counts": {f"{k}p": len(v) for k, v in sorted(map_pool.items())},
        "match_counts": {
            "round1_seeding": len(r1_records),
            "round2_finals": len(r2_records),
            "round3_showcase": len(r3_records),
            "total": len(all_records),
        },
        "wave_summaries": wave_summaries,
        "post_round1_seeding_open": post_r1_open,
        "post_round_reset_open": post_reset_open,
        "official_finals_open_leaderboard": official_open_finals,
        "official_finals_class_leaderboards": official_class_finals,
        "top8_selected": top8_ids,
        "post_round3_showcase_open": post_r3_open,
        "top8_round3_2p_matrix": compute_pairwise_dominance_diagnostics(top8_ids, r3_2p_records),
        "top8_round3_all_seats_matrix": compute_pairwise_dominance_diagnostics(top8_ids, r3_records),
        "per_seat_stats_rounds1_and_2": compute_per_seat_model_stats(model_ids, r12_records),
        "per_seat_stats_all_412": compute_per_seat_model_stats(model_ids, all_records),
        "plackett_luce_332": pl_332,
        "plackett_luce_412": pl_412,
        "finals_1000_perm_stability": run_finals_permutation_stability(
            post_reset_snapshot=post_reset_open,
            finals_records=r2_records,
            actual_finals_rows=official_open_finals,
            n_perms=1000,
            seed=seed + 999,
        ),
    }

    report_path = out_dir / "arena_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="TinyBrains 官方 TrueSkill 多模型全席位竞技场与稳定性诊断工具")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--max-turns", type=int, default=1000)
    ap.add_argument("--registry", type=str, default=DEFAULT_REGISTRY)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_arena(
        out_dir=args.out_dir,
        workers=args.workers,
        seed=args.seed,
        registry=args.registry,
        max_turns=args.max_turns,
    )
    top5 = [
        f"#{r['open_rank']} {r['model_id']} ({r['class']}, rating={r['rating']:.3f}, mu={r['mu']:.3f}, sigma={r['sigma']:.3f})"
        for r in report["official_finals_open_leaderboard"][:5]
    ]
    print(json.dumps({"total_matches": report["match_counts"], "official_top5": top5}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
