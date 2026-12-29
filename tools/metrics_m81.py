# 公共评测指标引擎（M01–M81）、T04 主动摧毁与孤存尾账分离、三段遥测、10,000 次地图聚类 Bootstrap、
# 留一地形家族验证、Holm-Bonferroni 多重比较校正，以及 L1–L7 采集输出器。

from __future__ import annotations

import gzip
import json
import math
import os
import subprocess
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np

from tb_baselines.planes import Board, MOVES, VIEW_RADIUS2

ROOT = Path(__file__).resolve().parents[1]
MISSING = "缺失"
LIVE_SEAT_WEIGHTS: dict[int, float] = {2: 0.522, 4: 0.370, 6: 0.108}
ANT_CHECKPOINTS: tuple[int, ...] = (25, 50, 100, 150, 200, 300, 500, 750, 1000)
ATTACK_RADIUS2 = 5
DELTAS: tuple[tuple[int, int], ...] = ((-1, 0), (0, 1), (1, 0), (0, -1))
MOVE_TO_DELTA: dict[str, tuple[int, int]] = {
    "N": (-1, 0),
    "E": (0, 1),
    "S": (1, 0),
    "W": (0, -1),
}
M_CODES: tuple[str, ...] = tuple(f"M{i:02d}" for i in range(1, 82))

_WASM_FRAME_BRIDGE_JS = (
    "import { readFileSync } from 'node:fs';\n"
    "import { join, resolve } from 'node:path';\n"
    "import { pathToFileURL } from 'node:url';\n"
    "const args = JSON.parse(readFileSync(0, 'utf8'));\n"
    "const enginePath = join(resolve(args.dist_dir), 'viz', 'engine.js');\n"
    "const { allFrames } = await import(pathToFileURL(enginePath).href);\n"
    "for (const p of args.paths) {\n"
    "  const replay = JSON.parse(readFileSync(p, 'utf8'));\n"
    "  const frames = allFrames(replay);\n"
    "  if (args.mode === 'razings_only') {\n"
    "    const hit = [];\n"
    "    for (const f of frames) {\n"
    "      if (f.razed && f.razed.length > 0) {\n"
    "        hit.push({ turn: f.turn, done: Boolean(f.done), razed: f.razed, ants: f.ants });\n"
    "      }\n"
    "    }\n"
    "    process.stdout.write(JSON.stringify({\n"
    "      path: p,\n"
    "      match_id: replay.match_id || '',\n"
    "      map_id: replay.map_id || (replay.map && replay.map.id) || '',\n"
    "      turns: Number(replay.turns ?? 0),\n"
    "      reason: replay.reason ?? null,\n"
    "      players: Number((replay.map && replay.map.players) || (replay.seats && replay.seats.length) || 0),\n"
    "      seats: replay.seats || [],\n"
    "      ranks: replay.engine_ranks || [],\n"
    "      scores: replay.scores || [],\n"
    "      razing_frames: hit,\n"
    "    }) + '\\n');\n"
    "  } else {\n"
    "    process.stdout.write(JSON.stringify({ path: p, replay, frames }) + '\\n');\n"
    "  }\n"
    "}\n"
)


def resolve_dist_dir(dist_dir: Path | None = None) -> Path:
    if dist_dir is not None:
        resolved = dist_dir.resolve()
        if not (resolved / "viz" / "engine.js").is_file():
            raise FileNotFoundError(f"未找到 Wasm 引擎解码器: {resolved / 'viz' / 'engine.js'}")
        return resolved
    local = ROOT / "dist"
    if (local / "viz" / "engine.js").is_file():
        return local.resolve()
    fallback = Path("/home/host/project/ants/dist")
    if (fallback / "viz" / "engine.js").is_file():
        return fallback.resolve()
    raise FileNotFoundError("未找到 dist/viz/engine.js，请先构建 ./build.sh && viz/build.sh")


def value_or_missing(val: Any) -> Any:
    if val is None:
        return MISSING
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return MISSING
    return val


def sanitize_missing_record(record: dict[str, Any], expected_keys: list[str] | tuple[str, ...]) -> dict[str, Any]:
    out = dict(record)
    for k in expected_keys:
        if k not in out or out[k] is None:
            out[k] = MISSING
        elif isinstance(out[k], float) and (math.isnan(out[k]) or math.isinf(out[k])):
            out[k] = MISSING
    return out


def validate_no_silent_zero_missing(
    record: dict[str, Any],
    unavailable_keys: list[str] | tuple[str, ...],
) -> None:
    for k in unavailable_keys:
        if record.get(k) != MISSING:
            raise AssertionError(f"不可用字段 '{k}' 必须显式标注为 '{MISSING}'，实际为 {record.get(k)!r}")


def decode_rle_grid(runs: list[int], rows: int, cols: int) -> np.ndarray:
    flat = np.zeros(rows * cols, dtype=bool)
    at = 0
    for i in range(0, len(runs) - 1, 2):
        v, n = int(runs[i]), int(runs[i + 1])
        if v:
            flat[at : at + n] = True
        at += n
    return flat.reshape(rows, cols)


def torus_delta(r1: int, c1: int, r2: int, c2: int, rows: int, cols: int) -> tuple[int, int]:
    dr = abs(int(r1) - int(r2))
    if dr > rows - dr:
        dr = rows - dr
    dc = abs(int(c1) - int(c2))
    if dc > cols - dc:
        dc = cols - dc
    return dr, dc


def torus_manhattan(r1: int, c1: int, r2: int, c2: int, rows: int, cols: int) -> int:
    dr, dc = torus_delta(r1, c1, r2, c2, rows, cols)
    return dr + dc


def torus_dist2(r1: int, c1: int, r2: int, c2: int, rows: int, cols: int) -> int:
    dr, dc = torus_delta(r1, c1, r2, c2, rows, cols)
    return dr * dr + dc * dc


def infer_terrain_family(map_id: str, explicit_terrain: str | None = None) -> str:
    raw = (explicit_terrain or "").strip().lower()
    if not raw:
        parts = map_id.lower().split("-")
        raw = parts[1] if len(parts) >= 4 else (parts[0] if parts else "unknown")
    for fam in ("maze", "cave", "rooms", "open", "islands", "fortress", "boulders", "valley", "colonnade", "corridor", "arena", "crossroads", "labyrinth"):
        if raw.startswith(fam):
            return fam
    return raw or "unknown"


def decode_replays_wasm(
    replay_paths: list[Path],
    dist_dir: Path | None = None,
    mode: str = "full",
    chunk_size: int = 80,
) -> list[dict[str, Any]]:
    resolved_dist = resolve_dist_dir(dist_dir)
    if mode not in ("full", "razings_only"):
        raise ValueError(f"不支持的 Wasm 解码模式: {mode}")
    if not replay_paths:
        return []

    results: list[dict[str, Any]] = []
    for start in range(0, len(replay_paths), chunk_size):
        chunk = [str(p.resolve()) for p in replay_paths[start : start + chunk_size]]
        payload = json.dumps({"dist_dir": str(resolved_dist), "paths": chunk, "mode": mode})
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", _WASM_FRAME_BRIDGE_JS],
            cwd=str(ROOT),
            input=payload,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Wasm 回放解码失败:\n{proc.stderr or proc.stdout}")
        for line in proc.stdout.splitlines():
            line_s = line.strip()
            if line_s:
                results.append(json.loads(line_s))
    return results


def decode_single_replay_wasm(replay_path: Path, dist_dir: Path | None = None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    items = decode_replays_wasm([replay_path], dist_dir=dist_dir, mode="full", chunk_size=1)
    if len(items) != 1:
        raise RuntimeError(f"解码回放文件数量异常: {replay_path}")
    return items[0]["replay"], items[0]["frames"]


# ---- 观测重建（从 Wasm 帧序列逐回合严格还原各席位观测字典） ----

def reconstruct_observation_sequence(
    replay: dict[str, Any],
    frames: list[dict[str, Any]],
    seat: int,
) -> list[dict[str, Any]]:
    if not frames:
        return []
    rows, cols = int(frames[0]["size"][0]), int(frames[0]["size"][1])
    full_water = decode_rle_grid(frames[0]["water"]["rle"], rows, cols)
    board_helper = Board(rows, cols)
    players = int(replay.get("map", {}).get("players") or len(replay.get("seats") or []) or len(frames[0].get("score") or []))
    known_mask = np.zeros((rows, cols), dtype=bool)
    obs_list: list[dict[str, Any]] = []

    def to_rle(mask: np.ndarray) -> dict[str, list[int]]:
        flat = mask.astype(np.uint8).ravel()
        if flat.size == 0:
            return {"rle": []}
        diffs = np.diff(flat)
        chg = np.where(diffs != 0)[0] + 1
        starts = np.insert(chg, 0, 0)
        ends = np.append(chg, flat.size)
        runs: list[int] = []
        for s_idx, e_idx in zip(starts, ends):
            runs.extend([int(flat[s_idx]), int(e_idx - s_idx)])
        return {"rle": runs}

    for f in frames:
        disc_seats = f.get("discovered") or []
        if seat < len(disc_seats):
            for r, c in disc_seats[seat]:
                known_mask[int(r), int(c)] = True

        ants_raw = f.get("ants") or []
        my_ants = sorted(
            [(int(a[0]), int(a[1]), int(a[3])) for a in ants_raw if int(a[2]) == seat],
            key=lambda item: (item[0] * cols + item[1], item[2]),
        )
        mine = [[r, c] for r, c, _ in my_ants]
        ids = [aid for _, _, aid in my_ants]

        mine_mask = np.zeros((rows, cols), dtype=np.int8)
        for r, c, _ in my_ants:
            mine_mask[r, c] = 1
        vis_mask = board_helper.dilate(mine_mask, VIEW_RADIUS2) != 0
        seen_water = full_water & known_mask

        foes = [
            [int(a[0]), int(a[1]), (int(a[2]) + players - seat) % players]
            for a in ants_raw
            if int(a[2]) != seat and vis_mask[int(a[0]), int(a[1])]
        ]
        food = [
            [int(fd[0]), int(fd[1])]
            for fd in (f.get("food") or [])
            if vis_mask[int(fd[0]), int(fd[1])]
        ]
        hills = [
            [int(h[0]), int(h[1]), (int(h[2]) + players - seat) % players]
            for h in (f.get("hills") or [])
            if vis_mask[int(h[0]), int(h[1])]
        ]

        obs_list.append({
            "size": [rows, cols],
            "mine": mine,
            "ids": ids,
            "foes": foes,
            "food": food,
            "hills": hills,
            "water": to_rle(seen_water),
            "vis": to_rle(vis_mask),
        })
    return obs_list


# ---- T04: 主动摧毁敌方蚁穴（M11）与终局唯一幸存者尾账（M14）分离重算 ----

def classify_replay_razings(
    replay_meta: dict[str, Any],
    razing_frames: list[dict[str, Any]],
) -> dict[str, Any]:
    reason = replay_meta.get("reason")
    seats_raw = replay_meta.get("seats") or []
    seat_ids = sorted(
        {int(s["seat"]) if isinstance(s, dict) and "seat" in s else idx for idx, s in enumerate(seats_raw)}
        or set(range(int(replay_meta.get("players") or len(replay_meta.get("ranks") or []))))
    )
    seat_labels = {
        (int(s["seat"]) if isinstance(s, dict) and "seat" in s else idx): (
            s.get("label", f"seat_{idx}") if isinstance(s, dict) else f"seat_{idx}"
        )
        for idx, s in enumerate(seats_raw)
    }

    active_razed = Counter()
    lone_survivor_credited = Counter()
    active_lost = Counter()
    lone_survivor_lost = Counter()
    first_active_raze_turn: dict[int, int] = {}
    first_active_lost_turn: dict[int, int] = {}
    events: list[dict[str, Any]] = []

    for f in razing_frames:
        turn = int(f["turn"])
        done = bool(f.get("done", False))
        ant_set = {(int(a[0]), int(a[1]), int(a[2])) for a in (f.get("ants") or [])}
        for rz in (f.get("razed") or []):
            r, c, owner, by = int(rz[0]), int(rz[1]), int(rz[2]), int(rz[3])
            if owner == by:
                continue
            is_active = (r, c, by) in ant_set
            kind = "active_raze" if is_active else "lone_survivor"
            if is_active:
                active_razed[by] += 1
                active_lost[owner] += 1
                if by not in first_active_raze_turn:
                    first_active_raze_turn[by] = turn
                if owner not in first_active_lost_turn:
                    first_active_lost_turn[owner] = turn
            else:
                lone_survivor_credited[by] += 1
                lone_survivor_lost[owner] += 1

            events.append({
                "turn": turn,
                "pos": [r, c],
                "owner": owner,
                "by": by,
                "kind": kind,
                "frame_done": done,
                "match_reason": reason if reason is not None else MISSING,
                "lone_survivor_reason_consistent": (True if is_active else (done and reason == "lone_survivor")),
            })

    per_seat: dict[int, dict[str, Any]] = {}
    for s in seat_ids:
        m11 = int(active_razed[s])
        m14 = int(lone_survivor_credited[s])
        per_seat[s] = {
            "seat": s,
            "label": seat_labels.get(s, f"seat_{s}"),
            "active_hills_razed_m11": m11,
            "lone_survivor_hills_credited_m14": m14,
            "total_hills_razed": m11 + m14,
            "active_hills_lost": int(active_lost[s]),
            "lone_survivor_hills_lost": int(lone_survivor_lost[s]),
            "total_hills_lost": int(active_lost[s] + lone_survivor_lost[s]),
            "first_active_raze_turn": first_active_raze_turn.get(s, MISSING),
            "first_active_lost_turn": first_active_lost_turn.get(s, MISSING),
        }

    return {
        "match_id": replay_meta.get("match_id") or MISSING,
        "map_id": replay_meta.get("map_id") or (replay_meta.get("map", {}) or {}).get("id") or MISSING,
        "turns": int(replay_meta.get("turns", 0)),
        "reason": reason if reason is not None else MISSING,
        "players": len(seat_ids),
        "per_seat": per_seat,
        "events": events,
    }


def audit_t04_directory(
    replay_dir: Path,
    dist_dir: Path | None = None,
) -> dict[str, Any]:
    files = sorted(
        p for p in replay_dir.glob("*.json")
        if not p.name.startswith("_batch_")
    )
    decoded = decode_replays_wasm(files, dist_dir=dist_dir, mode="razings_only")
    by_label: dict[str, dict[str, Any]] = defaultdict(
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
    match_records: list[dict[str, Any]] = []
    reason_inconsistencies = 0

    for item in decoded:
        rec = classify_replay_razings(item, item["razing_frames"])
        match_records.append(rec)
        for ev in rec["events"]:
            if not ev["lone_survivor_reason_consistent"]:
                reason_inconsistencies += 1
        for s_info in rec["per_seat"].values():
            lbl = s_info["label"]
            agg = by_label[lbl]
            agg["seats_played"] += 1
            if s_info["lone_survivor_hills_credited_m14"] > 0:
                agg["matches_with_lone_survivor_tail"] += 1
            agg["active_hills_razed_m11"] += s_info["active_hills_razed_m11"]
            agg["lone_survivor_hills_credited_m14"] += s_info["lone_survivor_hills_credited_m14"]
            agg["total_hills_razed"] += s_info["total_hills_razed"]
            agg["active_hills_lost"] += s_info["active_hills_lost"]
            agg["lone_survivor_hills_lost"] += s_info["lone_survivor_hills_lost"]
            agg["total_hills_lost"] += s_info["total_hills_lost"]

    for agg in by_label.values():
        tot = agg["total_hills_razed"]
        agg["lone_survivor_inflation_share"] = round(agg["lone_survivor_hills_credited_m14"] / tot, 6) if tot > 0 else 0.0

    return {
        "replay_dir": str(replay_dir.resolve()),
        "matches_scanned": len(match_records),
        "reason_inconsistencies": reason_inconsistencies,
        "by_model": dict(sorted(by_label.items())),
        "matches": match_records,
    }


# ---- 聚焦战斗与 <= 2 回合连通战斗分量分析（M23–M34, M48–M54） ----

def compute_focus_battle_outcomes(
    ants: list[list[int]],
    rows: int,
    cols: int,
    merge_foes_for_seat: int | None = None,
) -> dict[tuple[int, int], dict[str, Any]]:
    n = len(ants)
    eff_owners = [
        (0 if int(a[2]) == merge_foes_for_seat else 1) if merge_foes_for_seat is not None else int(a[2])
        for a in ants
    ]
    facing: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        ri, ci = int(ants[i][0]), int(ants[i][1])
        oi = eff_owners[i]
        for j in range(i + 1, n):
            if oi != eff_owners[j] and torus_dist2(ri, ci, int(ants[j][0]), int(ants[j][1]), rows, cols) <= ATTACK_RADIUS2:
                facing[i].append(j)
                facing[j].append(i)
    focus = [len(f) for f in facing]
    out: dict[tuple[int, int], dict[str, Any]] = {}
    for i in range(n):
        owner = int(ants[i][2])
        aid = int(ants[i][3]) if len(ants[i]) >= 4 else i
        dies = any(focus[j] <= focus[i] for j in facing[i])
        out[(owner, aid)] = {
            "idx": i,
            "owner": owner,
            "ant_id": aid,
            "eff_owner": eff_owners[i],
            "focus": focus[i],
            "dies": dies,
            "in_combat": len(facing[i]) > 0,
        }
    return out


def _two_step_reach(r: int, c: int, water_mask: np.ndarray, rows: int, cols: int) -> set[tuple[int, int]]:
    step0 = {(r, c)}
    step1: set[tuple[int, int]] = set(step0)
    for dr, dc in DELTAS:
        nr, nc = (r + dr) % rows, (c + dc) % cols
        if not water_mask[nr, nc]:
            step1.add((nr, nc))
    step2: set[tuple[int, int]] = set(step1)
    for rr, cc in step1:
        for dr, dc in DELTAS:
            nr, nc = (rr + dr) % rows, (cc + dc) % cols
            if not water_mask[nr, nc]:
                step2.add((nr, nc))
    return step2


def extract_combat_components(
    ants: list[list[int]],
    water_mask: np.ndarray,
    rows: int,
    cols: int,
) -> list[dict[str, Any]]:
    n = len(ants)
    if n < 2:
        return []

    reach_sets: list[set[tuple[int, int]] | None] = [None] * n
    adj: list[list[int]] = [[] for _ in range(n)]
    direct_adj: list[list[int]] = [[] for _ in range(n)]

    for i in range(n):
        ri, ci, oi = int(ants[i][0]), int(ants[i][1]), int(ants[i][2])
        for j in range(i + 1, n):
            rj, cj, oj = int(ants[j][0]), int(ants[j][1]), int(ants[j][2])
            if oi == oj:
                continue
            md = torus_manhattan(ri, ci, rj, cj, rows, cols)
            if md > 7:
                continue
            d2 = torus_dist2(ri, ci, rj, cj, rows, cols)
            if d2 <= ATTACK_RADIUS2:
                direct_adj[i].append(j)
                direct_adj[j].append(i)
                adj[i].append(j)
                adj[j].append(i)
                continue
            # 惰性计算 <= 2 回合合法 4 邻域可达集合，仅对局部近距异阵营蚂蚁对计算交战重叠
            ri_set = reach_sets[i]
            if ri_set is None:
                ri_set = _two_step_reach(ri, ci, water_mask, rows, cols)
                reach_sets[i] = ri_set
            rj_set = reach_sets[j]
            if rj_set is None:
                rj_set = _two_step_reach(rj, cj, water_mask, rows, cols)
                reach_sets[j] = rj_set
            overlap = False
            for ur, uc in ri_set:
                for vr, vc in rj_set:
                    if torus_dist2(ur, uc, vr, vc, rows, cols) <= ATTACK_RADIUS2:
                        overlap = True
                        break
                if overlap:
                    break
            if overlap:
                adj[i].append(j)
                adj[j].append(i)

    visited = [False] * n
    components: list[dict[str, Any]] = []
    comp_id = 0
    for start in range(n):
        if visited[start] or not adj[start]:
            continue
        q = deque([start])
        visited[start] = True
        members: list[int] = []
        while q:
            u = q.popleft()
            members.append(u)
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    q.append(v)
        members.sort()
        owners = Counter(int(ants[idx][2]) for idx in members)
        comp_ants = [ants[idx] for idx in members]
        true_focus = compute_focus_battle_outcomes(comp_ants, rows, cols, merge_foes_for_seat=None)
        has_direct = any(direct_adj[idx] for idx in members)

        # 对每个参战席位计算单阵营合并反事实（M25）
        seat_stats: dict[int, dict[str, Any]] = {}
        for s in sorted(owners.keys()):
            merged_focus = compute_focus_battle_outcomes(comp_ants, rows, cols, merge_foes_for_seat=s)
            flips = 0
            combat_ants = 0
            for a_idx, a in enumerate(comp_ants):
                owner_a = int(a[2])
                aid = int(a[3]) if len(a) >= 4 else a_idx
                key = (owner_a, aid)
                if true_focus[key]["in_combat"] or merged_focus[key]["in_combat"]:
                    combat_ants += 1
                    if true_focus[key]["dies"] != merged_focus[key]["dies"]:
                        flips += 1
            enemy_owners = [o for o in owners if o != s]
            max_enemy = max((owners[o] for o in enemy_owners), default=0)
            seat_stats[s] = {
                "ally_count": owners[s],
                "enemy_owners": enemy_owners,
                "is_multifaction": len(enemy_owners) >= 2,
                "numerical_advantage": owners[s] > max_enemy,
                "formation": f"{owners[s]}v{max_enemy}",
                "survival_flips_m25": flips,
                "combat_ants": combat_ants,
            }

        components.append({
            "component_id": comp_id,
            "size": len(members),
            "has_direct_combat": has_direct,
            "owners_count": dict(sorted(owners.items())),
            "distinct_owners": len(owners),
            "member_ids": [[int(ants[idx][2]), int(ants[idx][3]) if len(ants[idx]) >= 4 else idx] for idx in members],
            "seat_stats": seat_stats,
        })
        comp_id += 1
    return components


# ---- 三段遥测（raw -> arb -> engine）与回放帧分析 ----

def analyze_replay_three_stage(
    replay: dict[str, Any],
    frames: list[dict[str, Any]],
    raw_traces: dict[tuple[int, int], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    if not frames:
        raise ValueError("回放帧序列为空")
    rows, cols = int(frames[0]["size"][0]), int(frames[0]["size"][1])
    full_water = decode_rle_grid(frames[0]["water"]["rle"], rows, cols)
    seats_meta = replay.get("seats") or []
    ranks = replay.get("engine_ranks") or []
    scores = replay.get("scores") or []
    players = int(replay.get("map", {}).get("players") or len(seats_meta) or len(ranks))
    seat_ids = sorted(
        {int(s["seat"]) if isinstance(s, dict) and "seat" in s else idx for idx, s in enumerate(seats_meta)}
        or set(range(players))
    )

    razing_info = classify_replay_razings(
        {
            "match_id": replay.get("match_id", ""),
            "map_id": replay.get("map_id") or (replay.get("map") or {}).get("id", ""),
            "turns": replay.get("turns", len(frames) - 1),
            "reason": replay.get("reason"),
            "players": players,
            "seats": seats_meta,
            "ranks": ranks,
        },
        [f for f in frames if f.get("razed")],
    )

    delta_by_turn: dict[int, dict[str, Any]] = {}
    for idx, d in enumerate(replay.get("deltas") or []):
        if isinstance(d, dict) and "a" in d:
            delta_by_turn[int(d.get("t", idx))] = d

    # 按 (owner, ant_id) 累积状态统计，避免不同席位复用相同局部 ant_id 发生键冲突
    pos_hist: dict[tuple[int, int], deque[tuple[int, int]]] = defaultdict(lambda: deque(maxlen=3))
    ant_ids_seen: dict[int, set[int]] = defaultdict(set)
    initial_ants = Counter()
    initial_hills = Counter()
    for a in frames[0].get("ants") or []:
        initial_ants[int(a[2])] += 1
    for h in frames[0].get("hills") or []:
        initial_hills[int(h[2])] += 1

    peak_ants = Counter()
    final_ants = Counter()
    ants_at_turns: dict[int, dict[int, int]] = defaultdict(dict)
    combat_deaths = Counter()
    combat_kills = Counter()
    friendly_col_ants = Counter()
    friendly_col_turns = Counter()
    friendly_col_squares = Counter()
    hostile_col_ants = Counter()
    isolated_deaths = Counter()
    unguarded_losses = Counter()
    guarded_losses = Counter()
    osc2_steps = Counter()
    osc2_elig = Counter()
    idle3_steps = Counter()
    idle3_elig = Counter()

    exec_all_orders = Counter()
    exec_move_orders = Counter()
    exec_hold_orders = Counter()
    engine_blocked_orders = Counter()
    on_own_hill_steps = Counter()
    on_own_hill_holds = Counter()
    own_hill_fully_occupied_turns = Counter()
    swap_attempts = Counter()
    swap_successes = Counter()
    stage_orders = {s: Counter() for s in seat_ids}
    stage_holds = {s: Counter() for s in seat_ids}
    duplicate_food_targeted = Counter()
    duplicate_food_total = Counter()

    raw_orders_total = Counter()
    raw_blocked_total = Counter()
    raw_hold_total = Counter()
    raw_self_conflict_total = Counter()
    arb_override_total = Counter()
    raw_available_turns = Counter()

    turn_rows: list[dict[str, Any]] = []
    intent_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []

    multifaction_skirmish_turns = Counter()
    multifaction_components_total = Counter()
    multifaction_flips_total = Counter()
    multifaction_combat_ants_total = Counter()
    num_adv_components = Counter()
    total_combat_components = Counter()
    enemy_hill_pressure_turns = Counter()
    cohesion_nn_dists: dict[int, list[int]] = defaultdict(list)

    for t_idx, f in enumerate(frames):
        turn = int(f["turn"])
        ants_f = f.get("ants") or []
        hills_f = f.get("hills") or []
        food_f = f.get("food") or []
        counts_t = Counter()

        ants_by_seat: dict[int, list[list[int]]] = defaultdict(list)
        for a in ants_f:
            r, c, owner, aid = int(a[0]), int(a[1]), int(a[2]), int(a[3])
            ants_by_seat[owner].append([r, c, owner, aid])
            ant_ids_seen[owner].add(aid)
            counts_t[owner] += 1
            hist = pos_hist[(owner, aid)]
            hist.append((r, c))
            if len(hist) == 3:
                osc2_elig[owner] += 1
                idle3_elig[owner] += 1
                if hist[0] == hist[2] and hist[1] != hist[0]:
                    osc2_steps[owner] += 1
                elif hist[0] == hist[1] == hist[2]:
                    idle3_steps[owner] += 1

        for s in seat_ids:
            if counts_t[s] > peak_ants[s]:
                peak_ants[s] = counts_t[s]
            if turn in ANT_CHECKPOINTS:
                ants_at_turns[s][turn] = counts_t[s]
            if t_idx == len(frames) - 1:
                final_ants[s] = counts_t[s]
            # 空间凝聚度：最近邻环面格距均值（抽样或全量蚂蚁）
            my_coords = ants_by_seat.get(s, [])
            if len(my_coords) >= 2:
                for i_a, a1 in enumerate(my_coords):
                    best_d = min(
                        torus_manhattan(a1[0], a1[1], a2[0], a2[1], rows, cols)
                        for j_a, a2 in enumerate(my_coords)
                        if i_a != j_a
                    )
                    cohesion_nn_dists[s].append(best_d)
            # 敌方蚁穴压制回合覆盖率（d_geo <= 5 或环面曼哈顿 <= 5 近距）
            foe_hills = [(int(h[0]), int(h[1])) for h in hills_f if int(h[2]) != s]
            if foe_hills and my_coords:
                if any(
                    torus_manhattan(a[0], a[1], hr, hc, rows, cols) <= 5
                    for a in my_coords
                    for hr, hc in foe_hills
                ):
                    enemy_hill_pressure_turns[s] += 1

        # 死亡、碰撞三维拆分（蚂蚁数 / 回合数 / 碰撞格数）与孤军死亡（M32）
        col_cells_owners: dict[tuple[int, int], list[int]] = defaultdict(list)
        for d in (f.get("deaths") or []):
            ant_d = d["ant"]
            dr, dc, owner, _ = int(ant_d[0]), int(ant_d[1]), int(ant_d[2]), int(ant_d[3])
            by_list = d.get("by") or []
            if not by_list:
                col_cells_owners[(dr, dc)].append(owner)
            else:
                combat_deaths[owner] += 1
                # 检查孤军阵亡：半径 d2 <= 10 内无友军（检查死亡发生前/当帧同席位蚂蚁）
                has_ally_near = any(
                    torus_dist2(dr, dc, a[0], a[1], rows, cols) <= 10
                    for a in ants_by_seat.get(owner, [])
                )
                if not has_ally_near:
                    isolated_deaths[owner] += 1
                killers = {int(k[2]) for k in by_list if int(k[2]) != owner}
                if killers:
                    share = 1.0 / len(killers)
                    for k in killers:
                        combat_kills[k] += share

        turns_with_friendly_col: set[int] = set()
        for (cr, cc), owners_list in col_cells_owners.items():
            distinct = set(owners_list)
            if len(distinct) == 1:
                only_owner = next(iter(distinct))
                friendly_col_ants[only_owner] += len(owners_list)
                friendly_col_squares[only_owner] += 1
                turns_with_friendly_col.add(only_owner)
                event_rows.append({
                    "match_id": replay.get("match_id", MISSING),
                    "turn": turn,
                    "component_id": f"col_f_{cr}_{cc}",
                    "event_type": "friendly_collision",
                    "pos": [cr, cc],
                    "owner": only_owner,
                    "ants_lost": len(owners_list),
                })
            else:
                for ow in owners_list:
                    hostile_col_ants[ow] += 1
                event_rows.append({
                    "match_id": replay.get("match_id", MISSING),
                    "turn": turn,
                    "component_id": f"col_h_{cr}_{cc}",
                    "event_type": "hostile_collision",
                    "pos": [cr, cc],
                    "owners": sorted(distinct),
                    "ants_lost": len(owners_list),
                })
        for ow in turns_with_friendly_col:
            friendly_col_turns[ow] += 1

        # 无守卫偷袭失守蚁穴（M20）：对本帧主动或被动失守蚁穴检查前一帧 d2 <= 25 内守卫数
        if t_idx > 0 and f.get("razed"):
            prev_ants = frames[t_idx - 1].get("ants") or []
            for rz in f["razed"]:
                rr, rc, r_owner, r_by = int(rz[0]), int(rz[1]), int(rz[2]), int(rz[3])
                if r_owner == r_by:
                    continue
                defenders = sum(
                    1 for pa in prev_ants
                    if int(pa[2]) == r_owner and torus_dist2(rr, rc, int(pa[0]), int(pa[1]), rows, cols) <= 25
                )
                if defenders <= 1:
                    unguarded_losses[r_owner] += 1
                else:
                    guarded_losses[r_owner] += 1

        # 连通战斗分量与多阵营交互（仅在有不同席位接近时计算）
        if len({int(a[2]) for a in ants_f}) >= 2:
            comps = extract_combat_components(ants_f, full_water, rows, cols)
            turn_multifaction_seats: set[int] = set()
            for comp in comps:
                for s, st in comp["seat_stats"].items():
                    total_combat_components[s] += 1
                    if st["numerical_advantage"]:
                        num_adv_components[s] += 1
                    if st["is_multifaction"]:
                        turn_multifaction_seats.add(s)
                        multifaction_components_total[s] += 1
                        multifaction_flips_total[s] += st["survival_flips_m25"]
                        multifaction_combat_ants_total[s] += st["combat_ants"]
                event_rows.append({
                    "match_id": replay.get("match_id", MISSING),
                    "turn": turn,
                    "component_id": f"combat_{comp['component_id']}",
                    "event_type": "combat_component",
                    "size": comp["size"],
                    "distinct_owners": comp["distinct_owners"],
                    "owners_count": comp["owners_count"],
                    "has_direct_combat": comp["has_direct_combat"],
                })
            for s in turn_multifaction_seats:
                multifaction_skirmish_turns[s] += 1

        # 三段动作遥测（raw -> arb -> engine）
        if t_idx < len(frames) - 1 and turn in delta_by_turn:
            delta = delta_by_turn[turn]
            f_next = frames[t_idx + 1]
            next_pos: dict[tuple[int, int], tuple[int, int]] = {
                (int(a[2]), int(a[3])): (int(a[0]), int(a[1])) for a in (f_next.get("ants") or [])
            }
            next_death_by_key: dict[tuple[int, int], dict[str, Any]] = {
                (int(d["ant"][2]), int(d["ant"][3])): d for d in (f_next.get("deaths") or [])
            }
            food_set = {(int(fd[0]), int(fd[1])) for fd in food_f}
            own_hills_now: dict[int, set[tuple[int, int]]] = defaultdict(set)
            for h in hills_f:
                own_hills_now[int(h[2])].add((int(h[0]), int(h[1])))
            stage_bucket = "early_0_100" if turn <= 100 else ("mid_101_400" if turn <= 400 else "late_gt400")

            for s in seat_ids:
                orders_str = delta["a"][s] if s < len(delta["a"]) else ""
                my_ants = sorted(
                    ants_by_seat.get(s, []),
                    key=lambda a: (a[0] * cols + a[1], a[3]),
                )
                own_hill_set = own_hills_now.get(s, set())
                occupied_hills_count = sum(1 for a in my_ants if (a[0], a[1]) in own_hill_set)
                if own_hill_set and occupied_hills_count == len(own_hill_set):
                    own_hill_fully_occupied_turns[s] += 1

                raw_list_s = raw_traces.get((turn, s)) if raw_traces is not None else None
                if raw_list_s is not None and len(raw_list_s) == len(my_ants):
                    raw_available_turns[s] += 1
                    raw_dest_counts: Counter[tuple[int, int]] = Counter()
                    for a, rt in zip(my_ants, raw_list_s):
                        raw_ord = str(rt.get("raw_argmax", MISSING))
                        if raw_ord in MOVE_TO_DELTA:
                            dr, dc = MOVE_TO_DELTA[raw_ord]
                            nr, nc = (a[0] + dr) % rows, (a[1] + dc) % cols
                            raw_dest_counts[(nr, nc)] += 1
                            if full_water[nr, nc] or (nr, nc) in food_set:
                                raw_blocked_total[s] += 1
                        elif raw_ord == "-":
                            raw_hold_total[s] += 1
                            raw_dest_counts[(a[0], a[1])] += 1
                        raw_orders_total[s] += 1
                    for _, cnt in raw_dest_counts.items():
                        if cnt > 1:
                            raw_self_conflict_total[s] += cnt

                # 统计执行动作、阻塞、对向换位及食物扎堆（M55）
                move_intents: dict[int, tuple[tuple[int, int], tuple[int, int]]] = {}
                food_target_counts: Counter[tuple[int, int]] = Counter()
                for idx_a, a in enumerate(my_ants):
                    ar, ac, _, aid = a
                    ant_key = (s, aid)
                    exec_ord = orders_str[idx_a] if idx_a < len(orders_str) else "-"
                    exec_all_orders[s] += 1
                    stage_orders[s][stage_bucket] += 1
                    on_own = (ar, ac) in own_hill_set
                    if on_own:
                        on_own_hill_steps[s] += 1
                    if exec_ord == "-":
                        exec_hold_orders[s] += 1
                        stage_holds[s][stage_bucket] += 1
                        if on_own:
                            on_own_hill_holds[s] += 1
                        engine_outcome = "held" if ant_key in next_pos else (
                            "combat_died" if next_death_by_key.get(ant_key, {}).get("by") else "collision_died"
                        )
                    elif exec_ord in MOVE_TO_DELTA:
                        exec_move_orders[s] += 1
                        dr, dc = MOVE_TO_DELTA[exec_ord]
                        tr, tc = (ar + dr) % rows, (ac + dc) % cols
                        move_intents[aid] = ((ar, ac), (tr, tc))
                        # 若目标格邻近可见食物，记录经济扎堆（M55）
                        for fd_r, fd_c in food_set:
                            if torus_manhattan(tr, tc, fd_r, fd_c, rows, cols) == 1:
                                food_target_counts[(fd_r, fd_c)] += 1
                        if ant_key in next_pos:
                            nr, nc = next_pos[ant_key]
                            if (nr, nc) == (ar, ac):
                                engine_blocked_orders[s] += 1
                                engine_outcome = "engine_blocked"
                            else:
                                engine_outcome = "moved"
                        else:
                            d_rec = next_death_by_key.get(ant_key)
                            if d_rec and d_rec.get("by"):
                                engine_outcome = "combat_died"
                            else:
                                engine_outcome = "collision_died"
                    else:
                        engine_outcome = "unknown"

                    rt_item = raw_list_s[idx_a] if (raw_list_s is not None and idx_a < len(raw_list_s)) else None
                    if rt_item is not None:
                        raw_ord_val = str(rt_item.get("raw_argmax", MISSING))
                        if raw_ord_val != MISSING and raw_ord_val != exec_ord:
                            arb_override_total[s] += 1
                        intent_rows.append({
                            "match_id": replay.get("match_id", MISSING),
                            "turn": turn,
                            "seat": s,
                            "ant_id": aid,
                            "pos": [ar, ac],
                            "raw_logits": rt_item.get("raw_logits", MISSING),
                            "raw_argmax": raw_ord_val,
                            "masked_order": rt_item.get("masked_order", MISSING),
                            "exec_order": exec_ord,
                            "engine_outcome": engine_outcome,
                        })
                    else:
                        intent_rows.append({
                            "match_id": replay.get("match_id", MISSING),
                            "turn": turn,
                            "seat": s,
                            "ant_id": aid,
                            "pos": [ar, ac],
                            "raw_logits": MISSING,
                            "raw_argmax": MISSING,
                            "masked_order": MISSING,
                            "exec_order": exec_ord,
                            "engine_outcome": engine_outcome,
                        })

                for f_pos, f_cnt in food_target_counts.items():
                    duplicate_food_total[s] += 1
                    if f_cnt >= 2:
                        duplicate_food_targeted[s] += 1

                # 对向换位机动检测（M53）
                checked_pairs: set[tuple[int, int]] = set()
                for aid1, (src1, dst1) in move_intents.items():
                    for aid2, (src2, dst2) in move_intents.items():
                        if aid1 >= aid2 or (aid1, aid2) in checked_pairs:
                            continue
                        if src1 == dst2 and src2 == dst1:
                            checked_pairs.add((aid1, aid2))
                            swap_attempts[s] += 1
                            if next_pos.get((s, aid1)) == dst1 and next_pos.get((s, aid2)) == dst2:
                                swap_successes[s] += 1

        # L3 回合层遥测
        razed_here = [rz for rz in (f.get("razed") or [])]
        ant_set_turn = {(int(a[0]), int(a[1]), int(a[2])) for a in ants_f}
        for s in seat_ids:
            active_here = sum(1 for rz in razed_here if int(rz[3]) == s and int(rz[2]) != s and (int(rz[0]), int(rz[1]), s) in ant_set_turn)
            lone_here = sum(1 for rz in razed_here if int(rz[3]) == s and int(rz[2]) != s and (int(rz[0]), int(rz[1]), s) not in ant_set_turn)
            seat_meta_s = next((sm for sm in seats_meta if int(sm.get("seat", -1)) == s), {})
            turn_rows.append({
                "match_id": replay.get("match_id", MISSING),
                "turn": turn,
                "seat": s,
                "live_ants": counts_t[s],
                "own_hills_standing": sum(1 for h in hills_f if int(h[2]) == s),
                "foe_hills_standing": sum(1 for h in hills_f if int(h[2]) != s),
                "hive": MISSING,
                "active_razes_turn": active_here,
                "lone_survivor_razes_turn": lone_here,
                "infer_us_seat_total": seat_meta_s.get("infer_us_total", MISSING),
            })

    rank_pool = [int(r) for r in ranks] if ranks else []
    best_rank = min(rank_pool) if rank_pool else 1
    winners_count = sum(1 for r in rank_pool if r == best_rank)
    rank_denom = max(1, len(rank_pool) - 1)
    total_turns = int(replay.get("turns", len(frames) - 1))

    per_seat_out: dict[int, dict[str, Any]] = {}
    for s in seat_ids:
        my_rank = int(ranks[s]) if s < len(ranks) else 1
        better_cnt = sum(1 for r in rank_pool if r > my_rank)
        tied_cnt = max(0, sum(1 for r in rank_pool if r == my_rank) - 1)
        rank_pct = (better_cnt + 0.5 * tied_cnt) / rank_denom if len(rank_pool) > 1 else 1.0
        raz_s = razing_info["per_seat"][s]
        seat_meta_s = next((sm for sm in seats_meta if int(sm.get("seat", -1)) == s), {})
        ants_spawned = max(0, len(ant_ids_seen[s]) - initial_ants[s])
        total_orders_s = exec_all_orders[s]
        move_orders_s = exec_move_orders[s]
        kd_val = (combat_kills[s] / combat_deaths[s]) if combat_deaths[s] > 0 else (float(combat_kills[s]) if combat_kills[s] > 0 else 0.0)
        has_raw = raw_available_turns[s] > 0

        stage_stay_rates = {
            k: (round(stage_holds[s][k] / stage_orders[s][k], 6) if stage_orders[s][k] > 0 else MISSING)
            for k in ("early_0_100", "mid_101_400", "late_gt400")
        }

        per_seat_out[s] = {
            "seat": s,
            "label": seat_meta_s.get("label", f"seat_{s}"),
            "rank": my_rank,
            "rank_pct": rank_pct,
            "score": int(scores[s]) if s < len(scores) else 0,
            "won": (my_rank == best_rank and winners_count == 1),
            "drawn": (my_rank == best_rank and winners_count > 1),
            "lost": (my_rank > best_rank),
            "active_hills_razed_m11": raz_s["active_hills_razed_m11"],
            "lone_survivor_hills_credited_m14": raz_s["lone_survivor_hills_credited_m14"],
            "total_hills_razed": raz_s["total_hills_razed"],
            "hills_lost_m12": raz_s["total_hills_lost"],
            "first_active_raze_turn": raz_s["first_active_raze_turn"],
            "first_active_lost_turn": raz_s["first_active_lost_turn"],
            "combat_kills": round(float(combat_kills[s]), 4),
            "combat_deaths": int(combat_deaths[s]),
            "kd_ratio": round(kd_val, 4),
            "isolated_deaths": int(isolated_deaths[s]),
            "unguarded_hill_losses": int(unguarded_losses[s]),
            "guarded_hill_losses": int(guarded_losses[s]),
            "ants_spawned": ants_spawned,
            "food_per_100_turns": round(ants_spawned / max(1, total_turns) * 100.0, 4),
            "peak_ants": int(peak_ants[s]),
            "final_ants": int(final_ants[s]),
            "ants_at_turns": dict(sorted(ants_at_turns[s].items())),
            "friendly_collision_ants": int(friendly_col_ants[s]),
            "friendly_collision_turns": int(friendly_col_turns[s]),
            "friendly_collision_squares": int(friendly_col_squares[s]),
            "friendly_collision_rate": round(friendly_col_ants[s] / max(1, total_orders_s), 6),
            "hostile_collision_ants": int(hostile_col_ants[s]),
            "hostile_collision_rate": round(hostile_col_ants[s] / max(1, total_orders_s), 6),
            "exec_all_orders": int(total_orders_s),
            "exec_move_orders": int(move_orders_s),
            "exec_hold_orders": int(exec_hold_orders[s]),
            "hold_rate": round(exec_hold_orders[s] / max(1, total_orders_s), 6),
            "engine_blocked_orders": int(engine_blocked_orders[s]),
            "engine_blocked_rate": round(engine_blocked_orders[s] / max(1, move_orders_s), 6),
            "on_own_hill_steps": int(on_own_hill_steps[s]),
            "on_own_hill_holds": int(on_own_hill_holds[s]),
            "on_own_hill_hold_rate": round(on_own_hill_holds[s] / on_own_hill_steps[s], 6) if on_own_hill_steps[s] > 0 else 0.0,
            "own_hill_fully_occupied_turns": int(own_hill_fully_occupied_turns[s]),
            "stage_stay_rates_m68": stage_stay_rates,
            "raw_orders_total": int(raw_orders_total[s]) if has_raw else MISSING,
            "raw_blocked_total": int(raw_blocked_total[s]) if has_raw else MISSING,
            "raw_blocked_rate": round(raw_blocked_total[s] / max(1, raw_orders_total[s] - raw_hold_total[s]), 6) if has_raw else MISSING,
            "raw_hold_rate": round(raw_hold_total[s] / max(1, raw_orders_total[s]), 6) if has_raw else MISSING,
            "raw_self_conflict_rate": round(raw_self_conflict_total[s] / max(1, raw_orders_total[s]), 6) if has_raw else MISSING,
            "arb_override_rate_m38": round(arb_override_total[s] / max(1, raw_orders_total[s]), 6) if has_raw else MISSING,
            "osc2_steps": int(osc2_steps[s]),
            "osc2_eligible": int(osc2_elig[s]),
            "osc2_rate": round(osc2_steps[s] / max(1, osc2_elig[s]), 6),
            "idle3_steps": int(idle3_steps[s]),
            "idle3_eligible": int(idle3_elig[s]),
            "idle3_rate": round(idle3_steps[s] / max(1, idle3_elig[s]), 6),
            "swap_attempts": int(swap_attempts[s]),
            "swap_successes": int(swap_successes[s]),
            "duplicate_food_targeted": int(duplicate_food_targeted[s]),
            "duplicate_food_total": int(duplicate_food_total[s]),
            "multifaction_skirmish_turns": int(multifaction_skirmish_turns[s]) if players >= 3 else MISSING,
            "multifaction_components": int(multifaction_components_total[s]) if players >= 3 else MISSING,
            "multifaction_flips_m25": int(multifaction_flips_total[s]) if players >= 3 else MISSING,
            "multifaction_combat_ants": int(multifaction_combat_ants_total[s]) if players >= 3 else MISSING,
            "num_adv_components": int(num_adv_components[s]),
            "total_combat_components": int(total_combat_components[s]),
            "enemy_hill_pressure_turns": int(enemy_hill_pressure_turns[s]),
            "cohesion_nn_mean": round(float(np.mean(cohesion_nn_dists[s])), 4) if cohesion_nn_dists[s] else MISSING,
            "infer_us_total": seat_meta_s.get("infer_us_total", MISSING),
            "infer_us_max": seat_meta_s.get("infer_us_max", MISSING),
            "strikes": int(seat_meta_s.get("strikes", 0)),
            "forfeit": bool(seat_meta_s.get("forfeit", False)),
        }

    return {
        "match_id": replay.get("match_id", MISSING),
        "map_id": replay.get("map_id") or (replay.get("map") or {}).get("id", MISSING),
        "players": players,
        "hills_per_seat": int(initial_hills[seat_ids[0]]) if seat_ids else 0,
        "rows": rows,
        "cols": cols,
        "seed": replay.get("seed", MISSING),
        "turns": total_turns,
        "max_turns": replay.get("max_turns", MISSING),
        "reason": replay.get("reason", MISSING),
        "engine_digest": replay.get("engine_digest", MISSING),
        "per_seat": per_seat_out,
        "razing_events": razing_info["events"],
        "l3_turns": turn_rows,
        "l4_intents": intent_rows,
        "l5_events": event_rows,
    }


# ---- 统计检验模块：10,000 次地图聚类 Bootstrap、留一地形家族与 Holm-Bonferroni ----

def map_clustered_bootstrap_ci(
    values_by_map: dict[str, list[float]] | dict[str, float],
    n_boot: int = 10_000,
    ci_level: float = 0.95,
    seed: int = 20261227,
) -> dict[str, Any]:
    if not values_by_map:
        return {
            "n_maps": 0,
            "n_boot": n_boot,
            "mean": MISSING,
            "ci95": [MISSING, MISSING],
            "std_boot": MISSING,
            "p_value_two_sided": MISSING,
            "p_greater_zero": MISSING,
        }
    map_ids = sorted(values_by_map.keys())
    map_means = np.array(
        [
            float(np.mean(values_by_map[m])) if isinstance(values_by_map[m], (list, tuple)) else float(values_by_map[m])
            for m in map_ids
        ],
        dtype=np.float64,
    )
    k = len(map_means)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(n_boot, k))
    boot_means = map_means[idx].mean(axis=1)
    alpha = 1.0 - ci_level
    lo = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    p_gt = float(np.mean(boot_means > 0.0))
    p_lt = float(np.mean(boot_means < 0.0))
    p_two = float(min(1.0, 2.0 * min(p_gt, p_lt)))
    return {
        "n_maps": k,
        "n_boot": n_boot,
        "mean": round(float(np.mean(map_means)), 6),
        "ci95": [round(lo, 6), round(hi, 6)],
        "std_boot": round(float(np.std(boot_means, ddof=1)), 6) if n_boot > 1 else 0.0,
        "p_value_two_sided": round(p_two, 6),
        "p_greater_zero": round(p_gt, 6),
    }


def paired_map_clustered_bootstrap_ci(
    cand_by_map: dict[str, list[float]],
    base_by_map: dict[str, list[float]],
    n_boot: int = 10_000,
    seed: int = 20261227,
) -> dict[str, Any]:
    shared = sorted(set(cand_by_map.keys()) & set(base_by_map.keys()))
    if not shared:
        return map_clustered_bootstrap_ci({}, n_boot=n_boot, seed=seed)
    deltas = {
        m: float(np.mean(cand_by_map[m])) - float(np.mean(base_by_map[m]))
        for m in shared
    }
    return map_clustered_bootstrap_ci(deltas, n_boot=n_boot, seed=seed)


def stratified_seat_weighted_bootstrap_ci(
    deltas_by_seat_map: dict[int, dict[str, float]],
    seat_weights: dict[int, float] | None = None,
    n_boot: int = 10_000,
    seed: int = 20261227,
) -> dict[str, Any]:
    w_src = seat_weights or LIVE_SEAT_WEIGHTS
    present = sorted(s for s, mdict in deltas_by_seat_map.items() if mdict)
    if not present:
        return {"n_boot": n_boot, "weighted_mean": MISSING, "ci95": [MISSING, MISSING], "weights": {}}
    active_w = {s: w_src[s] for s in present if s in w_src}
    if not active_w:
        norm_w = {s: 1.0 / len(present) for s in present}
    else:
        w_sum = sum(active_w.values())
        norm_w = {s: w / w_sum for s, w in active_w.items()}

    rng = np.random.default_rng(seed)
    boot_total = np.zeros(n_boot, dtype=np.float64)
    point_mean = 0.0
    for s in sorted(norm_w.keys()):
        vals = np.array([deltas_by_seat_map[s][m] for m in sorted(deltas_by_seat_map[s].keys())], dtype=np.float64)
        k = len(vals)
        point_mean += norm_w[s] * float(np.mean(vals))
        idx = rng.integers(0, k, size=(n_boot, k))
        boot_total += norm_w[s] * vals[idx].mean(axis=1)

    lo = float(np.percentile(boot_total, 2.5))
    hi = float(np.percentile(boot_total, 97.5))
    p_gt = float(np.mean(boot_total > 0.0))
    p_lt = float(np.mean(boot_total < 0.0))
    return {
        "n_boot": n_boot,
        "weighted_mean": round(point_mean, 6),
        "ci95": [round(lo, 6), round(hi, 6)],
        "p_value_two_sided": round(float(min(1.0, 2.0 * min(p_gt, p_lt))), 6),
        "weights": {f"{s}p": round(w, 4) for s, w in sorted(norm_w.items())},
    }


def leave_one_family_out(
    values_by_map: dict[str, list[float]] | dict[str, float],
    families_by_map: dict[str, str],
) -> dict[str, Any]:
    if not values_by_map:
        return {"full_mean": MISSING, "min_lofo_mean": MISSING, "max_lofo_mean": MISSING, "sign_consistent": MISSING, "by_excluded_family": {}}
    map_means = {
        m: (float(np.mean(v)) if isinstance(v, (list, tuple)) else float(v))
        for m, v in values_by_map.items()
    }
    full_mean = float(np.mean(list(map_means.values())))
    families = sorted({families_by_map.get(m, "unknown") for m in map_means})
    by_excluded: dict[str, dict[str, Any]] = {}
    lofo_means: list[float] = []
    for fam in families:
        rem = [val for m, val in map_means.items() if families_by_map.get(m, "unknown") != fam]
        if not rem:
            continue
        m_val = float(np.mean(rem))
        lofo_means.append(m_val)
        by_excluded[fam] = {
            "remaining_maps": len(rem),
            "mean": round(m_val, 6),
            "delta_from_full": round(m_val - full_mean, 6),
        }
    if not lofo_means:
        sign_ok = True
        min_v = full_mean
        max_v = full_mean
    else:
        min_v = min(lofo_means)
        max_v = max(lofo_means)
        if abs(full_mean) <= 1e-12:
            sign_ok = all(abs(x) <= 1e-12 for x in lofo_means)
        elif full_mean > 0:
            sign_ok = all(x > 0 for x in lofo_means)
        else:
            sign_ok = all(x < 0 for x in lofo_means)
    return {
        "full_mean": round(full_mean, 6),
        "min_lofo_mean": round(min_v, 6),
        "max_lofo_mean": round(max_v, 6),
        "sign_consistent": sign_ok,
        "by_excluded_family": by_excluded,
    }


def holm_bonferroni(
    p_values: dict[str, float] | list[float],
    alpha: float = 0.05,
) -> dict[str, Any]:
    if isinstance(p_values, list):
        named = [(f"h{i}", float(p)) for i, p in enumerate(p_values)]
    else:
        named = [(str(k), float(v)) for k, v in p_values.items()]
    m = len(named)
    if m == 0:
        return {"alpha": alpha, "adjusted_p_values": {}, "rejected": {}}
    order = sorted(range(m), key=lambda i: named[i][1])
    adj = [0.0] * m
    running_max = 0.0
    for rank_idx, orig_idx in enumerate(order):
        scaled = (m - rank_idx) * named[orig_idx][1]
        running_max = max(running_max, scaled)
        adj[orig_idx] = min(1.0, running_max)
    adj_map = {named[i][0]: round(adj[i], 6) for i in range(m)}
    rej_map = {named[i][0]: (adj[i] <= alpha) for i in range(m)}
    return {
        "alpha": alpha,
        "adjusted_p_values": adj_map,
        "rejected": rej_map,
    }


# ---- M01–M81 指标全集汇总与 L1–L7 写入器 ----

def build_empty_m81_skeleton() -> dict[str, Any]:
    return {code: MISSING for code in M_CODES}


def compute_m81_from_analyzed_seats(
    seat_records: list[dict[str, Any]],
    match_records: list[dict[str, Any]],
    check_report: dict[str, Any] | None = None,
    extra_probes: dict[str, Any] | None = None,
    turn_ms_limit: float = 500.0,
) -> dict[str, Any]:
    m81 = build_empty_m81_skeleton()
    if not seat_records:
        return m81

    by_seat_rp: dict[int, list[float]] = defaultdict(list)
    by_map_rp: dict[str, list[float]] = defaultdict(list)
    by_slice_rp: dict[str, list[float]] = defaultdict(list)
    by_opp_rp: dict[str, list[float]] = defaultdict(list)
    by_flip_rp: dict[int, list[float]] = defaultdict(list)
    families_by_map: dict[str, str] = {}

    n = len(seat_records)
    strict_wins = sum(1 for r in seat_records if r.get("won"))
    draws = sum(1 for r in seat_records if r.get("drawn"))
    zero_scores = sum(1 for r in seat_records if not r.get("won") and int(r.get("score", 0)) <= 0)
    scores = [float(r.get("score", 0)) for r in seat_records]
    score_margins = [float(r["score_margin"]) for r in seat_records if "score_margin" in r and r["score_margin"] != MISSING]

    for r in seat_records:
        sc = int(r["players"])
        mid = str(r["map_id"])
        hps = int(r.get("hills_per_seat", 1))
        rp = float(r["rank_pct"])
        by_seat_rp[sc].append(rp)
        by_map_rp[mid].append(rp)
        by_slice_rp[f"{sc}p-{hps}h"].append(rp)
        families_by_map[mid] = infer_terrain_family(mid)
        if r.get("opponent_family") and r["opponent_family"] != MISSING:
            by_opp_rp[str(r["opponent_family"])].append(rp)
        if r.get("flip") in (0, 1):
            by_flip_rp[int(r["flip"])].append(rp)

    # 维度一 M01–M10
    present_seats = sorted(by_seat_rp.keys())
    active_w = {s: LIVE_SEAT_WEIGHTS[s] for s in present_seats if s in LIVE_SEAT_WEIGHTS}
    if active_w:
        w_sum = sum(active_w.values())
        norm_w = {s: w / w_sum for s, w in active_w.items()}
        m01 = round(100.0 * sum(norm_w[s] * float(np.mean(by_seat_rp[s])) for s in norm_w), 4)
        m81["M01"] = m01
    m02 = round(100.0 * float(np.mean([float(np.mean(v)) for v in by_map_rp.values()])), 4)
    m81["M02"] = m02
    m81["M03"] = round(100.0 * strict_wins / n, 4)
    m81["M04"] = {"draw_rate_pct": round(100.0 * draws / n, 4), "zero_score_rate_pct": round(100.0 * zero_scores / n, 4)}
    h2h_2p = [float(r["rank_pct"]) for r in seat_records if int(r["players"]) == 2 and r.get("is_h2h")]
    if h2h_2p:
        m81["M05"] = round(100.0 * float(np.mean(h2h_2p)), 4)
    if 0 in by_flip_rp and 1 in by_flip_rp:
        m81["M06"] = round(100.0 * abs(float(np.mean(by_flip_rp[0])) - float(np.mean(by_flip_rp[1]))), 4)
    if by_opp_rp:
        m81["M07"] = round(100.0 * min(float(np.mean(v)) for v in by_opp_rp.values()), 4)
    sorted_map_means = sorted(float(np.mean(v)) for v in by_map_rp.values())
    tail_k = max(1, math.ceil(0.10 * len(sorted_map_means)))
    m81["M08"] = round(100.0 * float(np.mean(sorted_map_means[:tail_k])), 4)
    if by_slice_rp:
        m81["M09"] = round(100.0 * min(float(np.mean(v)) for v in by_slice_rp.values()), 4)
    m81["M10"] = {
        "mean_score": round(float(np.mean(scores)), 4),
        "mean_score_margin": round(float(np.mean(score_margins)), 4) if score_margins else MISSING,
    }

    # 维度二 M11–M22
    m11_sum = sum(int(r["active_hills_razed_m11"]) for r in seat_records)
    m14_sum = sum(int(r["lone_survivor_hills_credited_m14"]) for r in seat_records)
    m12_sum = sum(int(r["hills_lost_m12"]) for r in seat_records)
    kills_sum = sum(float(r["combat_kills"]) for r in seat_records)
    deaths_sum = sum(int(r["combat_deaths"]) for r in seat_records)
    raze_turns = [int(r["first_active_raze_turn"]) for r in seat_records if r.get("first_active_raze_turn") != MISSING]
    lost_turns = [int(r["first_active_lost_turn"]) for r in seat_records if r.get("first_active_lost_turn") != MISSING]
    unguarded = sum(int(r["unguarded_hill_losses"]) for r in seat_records)
    total_lost_checked = unguarded + sum(int(r["guarded_hill_losses"]) for r in seat_records)
    pressure_turns = sum(int(r["enemy_hill_pressure_turns"]) for r in seat_records)
    total_turns_sum = sum(int(r.get("match_turns", 0)) for r in seat_records)

    m81["M11"] = m11_sum
    m81["M12"] = m12_sum
    m81["M13"] = round(kills_sum / max(1, deaths_sum), 4)
    m81["M14"] = m14_sum
    m81["M15"] = {
        "first_active_raze_turn_median": float(np.median(raze_turns)) if raze_turns else MISSING,
        "first_active_lost_turn_median": float(np.median(lost_turns)) if lost_turns else MISSING,
    }
    m81["M18"] = {"combat_kills_mean": round(kills_sum / n, 4), "combat_deaths_mean": round(deaths_sum / n, 4)}
    if total_turns_sum > 0:
        m81["M19"] = round(pressure_turns / total_turns_sum, 6)
    if total_lost_checked > 0:
        m81["M20"] = round(unguarded / total_lost_checked, 6)

    # 维度三 M23–M34
    ms_recs = [r for r in seat_records if int(r["players"]) >= 3]
    if ms_recs:
        ms_turns = sum(int(r.get("match_turns", 0)) for r in ms_recs)
        mf_turns = sum(int(r["multifaction_skirmish_turns"]) for r in ms_recs if r.get("multifaction_skirmish_turns") != MISSING)
        mf_comps = sum(int(r["multifaction_components"]) for r in ms_recs if r.get("multifaction_components") != MISSING)
        mf_flips = sum(int(r["multifaction_flips_m25"]) for r in ms_recs if r.get("multifaction_flips_m25") != MISSING)
        mf_ants = sum(int(r["multifaction_combat_ants"]) for r in ms_recs if r.get("multifaction_combat_ants") != MISSING)
        tot_comps_ms = sum(int(r["total_combat_components"]) for r in ms_recs)
        if ms_turns > 0:
            m81["M23"] = round(mf_turns / ms_turns, 6)
        if tot_comps_ms > 0:
            m81["M24"] = round(mf_comps / tot_comps_ms, 6)
        if mf_ants > 0:
            m81["M25"] = round(mf_flips / mf_ants, 6)

    tot_comps = sum(int(r["total_combat_components"]) for r in seat_records)
    adv_comps = sum(int(r["num_adv_components"]) for r in seat_records)
    iso_deaths = sum(int(r["isolated_deaths"]) for r in seat_records)
    if tot_comps > 0:
        m81["M31"] = round(adv_comps / tot_comps, 6)
    if deaths_sum > 0:
        m81["M32"] = round(iso_deaths / deaths_sum, 6)

    # 维度四 M35–M47
    all_orders = sum(int(r["exec_all_orders"]) for r in seat_records)
    move_orders = sum(int(r["exec_move_orders"]) for r in seat_records)
    hold_orders = sum(int(r["exec_hold_orders"]) for r in seat_records)
    eng_blocked = sum(int(r["engine_blocked_orders"]) for r in seat_records)
    fcol_ants = sum(int(r["friendly_collision_ants"]) for r in seat_records)
    fcol_turns = sum(int(r["friendly_collision_turns"]) for r in seat_records)
    fcol_squares = sum(int(r["friendly_collision_squares"]) for r in seat_records)
    hcol_ants = sum(int(r["hostile_collision_ants"]) for r in seat_records)
    own_hill_steps = sum(int(r["on_own_hill_steps"]) for r in seat_records)
    own_hill_holds = sum(int(r["on_own_hill_holds"]) for r in seat_records)

    raw_recs = [r for r in seat_records if r.get("raw_orders_total") != MISSING]
    raw_blk_rate: Any = MISSING
    if raw_recs:
        r_tot = sum(int(r["raw_orders_total"]) for r in raw_recs)
        r_blk = sum(int(r["raw_blocked_total"]) for r in raw_recs)
        r_ovr = sum(float(r["arb_override_rate_m38"]) * int(r["raw_orders_total"]) for r in raw_recs if r.get("arb_override_rate_m38") != MISSING)
        raw_blk_rate = round(r_blk / max(1, r_tot), 6)
        m81["M38"] = round(r_ovr / max(1, r_tot), 6)

    m81["M35"] = {
        "friendly_collision_rate": round(fcol_ants / max(1, all_orders), 6),
        "friendly_collision_ants_mean": round(fcol_ants / n, 4),
        "friendly_collision_turns_mean": round(fcol_turns / n, 4),
        "friendly_collision_squares_mean": round(fcol_squares / n, 4),
    }
    m81["M36"] = {
        "raw_blocked_rate": raw_blk_rate,
        "engine_blocked_rate": round(eng_blocked / max(1, move_orders), 6),
        "hold_rate": round(hold_orders / max(1, all_orders), 6),
    }
    m81["M37"] = {
        "hostile_collision_ants_mean": round(hcol_ants / n, 4),
        "hostile_collision_rate": round(hcol_ants / max(1, all_orders), 6),
    }
    m81["M40"] = round(own_hill_holds / own_hill_steps, 6) if own_hill_steps > 0 else 0.0

    # 维度五 M48–M59
    swap_att = sum(int(r["swap_attempts"]) for r in seat_records)
    swap_suc = sum(int(r["swap_successes"]) for r in seat_records)
    dup_food_tgt = sum(int(r["duplicate_food_targeted"]) for r in seat_records)
    dup_food_tot = sum(int(r["duplicate_food_total"]) for r in seat_records)
    ants_spawned_sum = sum(int(r["ants_spawned"]) for r in seat_records)
    peak_ants_sum = sum(int(r["peak_ants"]) for r in seat_records)
    cohesion_vals = [float(r["cohesion_nn_mean"]) for r in seat_records if r.get("cohesion_nn_mean") != MISSING]

    if swap_att > 0:
        m81["M53"] = {"attempts": swap_att, "successes": swap_suc, "success_rate": round(swap_suc / swap_att, 6)}
    if dup_food_tot > 0:
        m81["M55"] = round(dup_food_tgt / dup_food_tot, 6)
    if total_turns_sum > 0:
        m81["M56"] = round(ants_spawned_sum / total_turns_sum * 100.0, 4)

    curve: dict[str, Any] = {}
    for cp in ANT_CHECKPOINTS:
        vals_cp = [
            float(r["ants_at_turns"][cp]) if cp in r["ants_at_turns"] else float(r["ants_at_turns"][str(cp)])
            for r in seat_records
            if isinstance(r.get("ants_at_turns"), dict) and (cp in r["ants_at_turns"] or str(cp) in r["ants_at_turns"])
        ]
        curve[str(cp)] = round(float(np.mean(vals_cp)), 2) if vals_cp else MISSING
    m81["M57"] = {"ants_curve": curve, "peak_ants_mean": round(peak_ants_sum / n, 2)}
    if cohesion_vals:
        m81["M58"] = round(float(np.mean(cohesion_vals)), 4)

    # 维度六 M60–M71
    osc2_s = sum(int(r["osc2_steps"]) for r in seat_records)
    osc2_e = sum(int(r["osc2_eligible"]) for r in seat_records)
    idle3_s = sum(int(r["idle3_steps"]) for r in seat_records)
    idle3_e = sum(int(r["idle3_eligible"]) for r in seat_records)
    m81["M64"] = round(osc2_s / max(1, osc2_e), 6) if osc2_e > 0 else MISSING
    m81["M65"] = round(idle3_s / max(1, idle3_e), 6) if idle3_e > 0 else MISSING
    stage_rates: dict[str, Any] = {}
    for k in ("early_0_100", "mid_101_400", "late_gt400"):
        vals_k = [float(r["stage_stay_rates_m68"][k]) for r in seat_records if r["stage_stay_rates_m68"][k] != MISSING]
        stage_rates[k] = round(float(np.mean(vals_k)), 6) if vals_k else MISSING
    m81["M68"] = {"global_hold_rate": round(hold_orders / max(1, all_orders), 6), **stage_rates}

    # 维度七 M72–M81（延迟与 check 构件）
    infer_max_ms = [float(r["infer_us_max"]) / 1000.0 for r in seat_records if r.get("infer_us_max") != MISSING]
    if infer_max_ms:
        m81["M79"] = {
            "probe_median_ms": check_report.get("probe_median_ms", MISSING) if check_report else MISSING,
            "concurrent_max_infer_ms": round(max(infer_max_ms), 4),
            "over_turn_ms_seats": sum(1 for v in infer_max_ms if v > turn_ms_limit),
        }

    if check_report is not None:
        m81["M78"] = {
            "size_metric_bytes": check_report.get("size_metric_bytes", MISSING),
            "class_max_bytes": check_report.get("class_max_bytes", MISSING),
            "fill_of_cap": check_report.get("fill_of_cap", MISSING),
        }
        if isinstance(m81["M79"], dict):
            m81["M79"]["probe_median_ms"] = check_report.get("probe_median_ms", MISSING)
        else:
            m81["M79"] = {
                "probe_median_ms": check_report.get("probe_median_ms", MISSING),
                "concurrent_max_infer_ms": MISSING,
                "over_turn_ms_seats": MISSING,
            }
        m81["M80"] = {
            "op_not_allowed_count": len(check_report.get("op_not_allowed", [])) if "op_not_allowed" in check_report else MISSING,
            "nodes": check_report.get("nodes", MISSING),
            "adapter_ops_max": check_report.get("adapter_ops_max", MISSING),
        }
        m81["M81"] = {
            "bytes_at_max": check_report.get("bytes_at_max", MISSING),
            "cell_bytes": check_report.get("cell_bytes", MISSING),
            "round_trip_failed": check_report.get("round_trip_failed", MISSING),
        }

    if extra_probes:
        for code, val in extra_probes.items():
            if code in m81 and val is not None:
                m81[code] = val

    return m81


def write_l1_suite_report(path: Path, payload: dict[str, Any]) -> None:
    required = ["suite_id", "maps_hash", "seat_weights", "seed_base", "opponents", "gate_thresholds"]
    clean = sanitize_missing_record(payload, required)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_l2_match_records(path: Path, records: list[dict[str, Any]]) -> None:
    required = ["suite_id", "match_id", "map_id", "seed", "turns", "max_turns", "reason", "engine_digest", "ranks", "scores"]
    cleaned = [sanitize_missing_record(r, required) for r in records]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cleaned, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl_gz(path: Path, rows: list[dict[str, Any]], required_keys: list[str] | tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in rows:
            clean = sanitize_missing_record(r, required_keys)
            f.write(json.dumps(clean, separators=(",", ":"), ensure_ascii=False) + "\n")


def write_l3_turn_telemetry_gz(path: Path, rows: list[dict[str, Any]]) -> None:
    write_jsonl_gz(
        path,
        rows,
        ["match_id", "turn", "seat", "live_ants", "own_hills_standing", "foe_hills_standing", "hive", "active_razes_turn", "lone_survivor_razes_turn", "infer_us_seat_total"],
    )


def write_l4_intent_traces_gz(path: Path, rows: list[dict[str, Any]]) -> None:
    write_jsonl_gz(
        path,
        rows,
        ["match_id", "turn", "seat", "ant_id", "pos", "raw_logits", "raw_argmax", "masked_order", "exec_order", "engine_outcome"],
    )


def write_l5_events_audit_gz(path: Path, rows: list[dict[str, Any]]) -> None:
    write_jsonl_gz(path, rows, ["match_id", "turn", "component_id", "event_type"])


def write_l6_fork_report(path: Path, payload: dict[str, Any]) -> None:
    clean = sanitize_missing_record(
        payload,
        ["match_id", "branch_turn", "probe_tag", "intervention_type", "fork_steps", "action_flip_rate", "outcome_delta"],
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_l7_train_export_audit(path: Path, payload: dict[str, Any]) -> None:
    clean = sanitize_missing_record(
        payload,
        ["exp_id", "train_seed", "step", "split_fingerprint", "train_loss", "val_loss", "aux_error", "size_metric_bytes", "bytes_at_max", "three_backend_max_diff"],
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
