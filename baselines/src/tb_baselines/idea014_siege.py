# IDEA-014 时序同步与协同围攻模块：
# 包含 Wasm 回放批量解码、跨 <= 2 回合连通战斗分量重构与 EXP-140 审计、
# 严格局部 31x31 与 D4 等变的 TemporalSyncTacticalV2Teacher 时序同步教师、
# ONNX 白名单条件增援等待门控 ConditionalSyncBufferGate，
# 以及 EXP-141 (T15)、EXP-142 (T16)、EXP-143 (T13) 真实引擎微场景与反事实测试。

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import gzip
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import nets
from .collect import update_explored_from_obs
from .env import Env, orders_from_indices
from .planes import Board, MOVES, N_PLANES, encode, remember
from .tactical_v2_teacher import ATTACK_RADIUS2, LOCAL_RF_RADIUS, TacticalV2Teacher
from .teacher import DELTAS, FAR, HOLD, TaskState, arbitrate_orders, compute_geodesic_potential_field, known

EXPECTED_ENGINE_DIGEST = "sha256:819166e7918117a1cbbd67dc042e7368a076a2dd45cea5122683983912d591e1"
REPO_ROOT = Path(__file__).resolve().parents[3]
_HOST_MAIN_REPO = Path("/home/host/project/ants")
MAIN_REPO = _HOST_MAIN_REPO if _HOST_MAIN_REPO.is_dir() else REPO_ROOT
DEFAULT_SCRATCH_DIR = MAIN_REPO / "runs" / "idea014" / "tmp"

STRONG_OPPONENTS = frozenset({"exp100_arb", "exp085_fix", "exp083", "exp100_cal", "exp101_cal"})
MULTI_ENTRANCE_TERRAINS = frozenset({"cave", "rooms", "maze"})

_D4_TRANSFORMS_PERM: tuple[tuple[int, int, int, int, int], ...] = (
    (0, 1, 2, 3, 4),
    (3, 0, 1, 2, 4),
    (2, 3, 0, 1, 4),
    (1, 2, 3, 0, 4),
    (0, 3, 2, 1, 4),
    (3, 2, 1, 0, 4),
    (2, 1, 0, 3, 4),
    (1, 0, 3, 2, 4),
)


def resolve_dist_dir(dist_dir: Path | None = None) -> Path:
    if dist_dir is not None and (dist_dir / "viz" / "engine.js").is_file():
        return dist_dir.resolve()
    for cand in (REPO_ROOT / "dist", MAIN_REPO / "dist"):
        if (cand / "viz" / "engine.js").is_file():
            return cand.resolve()
    raise FileNotFoundError("未找到 dist/viz/engine.js，请先运行 ./build.sh && viz/build.sh")


def resolve_tinybrains_cli() -> str:
    found = os.environ.get("TINYBRAINS") or shutil.which("tinybrains")
    if found:
        return found
    for cand in (
        MAIN_REPO / "bin" / "tinybrains",
        REPO_ROOT / "bin" / "tinybrains",
        Path("/home/linuxbrew/.linuxbrew/bin/tinybrains"),
    ):
        if cand.is_file():
            return str(cand)
    raise FileNotFoundError("未找到 tinybrains 可执行文件")


def resolve_registry(registry_path: Path | None = None) -> Path:
    if registry_path is not None and registry_path.is_file():
        return registry_path.resolve()
    env_reg = os.environ.get("TINYBRAINS_REGISTRY")
    if env_reg and Path(env_reg).is_file():
        return Path(env_reg).resolve()
    for cand in (REPO_ROOT / "baselines" / "games.toml", MAIN_REPO / "baselines" / "games.toml"):
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError("未找到 games.toml 注册表")


def _torus_diff(a: int, b: int, span: int) -> int:
    d = abs(a - b)
    return d if d <= span - d else span - d


def torus_dist2(a: tuple[int, int], b: tuple[int, int], rows: int, cols: int) -> int:
    dr = _torus_diff(a[0], b[0], rows)
    dc = _torus_diff(a[1], b[1], cols)
    return dr * dr + dc * dc


def torus_manhattan(a: tuple[int, int], b: tuple[int, int], rows: int, cols: int) -> int:
    return _torus_diff(a[0], b[0], rows) + _torus_diff(a[1], b[1], cols)


def infer_terrain_family(map_id: str) -> str:
    parts = map_id.lower().split("-")
    raw = parts[1] if len(parts) >= 4 else (parts[0] if parts else "unknown")
    for fam in ("maze", "cave", "rooms", "open", "islands", "fortress", "boulders"):
        if raw.startswith(fam):
            return fam
    return raw or "unknown"


def rle_to_mask(rle: list[int], rows: int, cols: int) -> np.ndarray:
    return Board(rows, cols).rle(rle).astype(bool)


def mask_to_rle(mask: np.ndarray) -> list[int]:
    flat = np.asarray(mask, dtype=np.int8).ravel()
    if flat.size == 0:
        return []
    diffs = np.diff(flat)
    idx = np.where(diffs != 0)[0] + 1
    pts = [0] + idx.tolist() + [flat.size]
    out: list[int] = []
    for s, e in zip(pts[:-1], pts[1:]):
        out.extend([int(flat[s]), int(e - s)])
    return out


def decode_replays_wasm(
    replay_paths: list[Path],
    dist_dir: Path | None = None,
    batch_size: int = 32,
) -> dict[str, dict[str, Any]]:
    resolved_dist = resolve_dist_dir(dist_dir)
    engine_js = (resolved_dist / "viz" / "engine.js").as_uri()
    js_stmt = (
        "import {readFileSync} from 'node:fs';"
        "import * as rl from 'node:readline';"
        f"import {{allFrames}} from '{engine_js}';"
        "const iface=rl.createInterface({input:process.stdin,crlfDelay:Infinity});"
        "for await (const line of iface){"
        "const p=line.trim(); if(!p) continue;"
        "const r=JSON.parse(readFileSync(p,'utf8'));"
        "process.stdout.write(JSON.stringify({file:p,frames:allFrames(r)})+'\\n');"
        "}"
    )
    decoded: dict[str, dict[str, Any]] = {}
    for start in range(0, len(replay_paths), batch_size):
        chunk = replay_paths[start : start + batch_size]
        stdin_payload = "\n".join(str(p.resolve()) for p in chunk) + "\n"
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", js_stmt],
            input=stdin_payload,
            capture_output=True,
            text=True,
            check=True,
        )
        frames_by_path: dict[str, list[dict[str, Any]]] = {}
        for raw_line in proc.stdout.splitlines():
            if not raw_line.strip():
                continue
            item = json.loads(raw_line)
            frames_by_path[item["file"]] = item["frames"]
        for p in chunk:
            rp = str(p.resolve())
            replay_raw = json.loads(p.read_text(encoding="utf-8"))
            decoded[rp] = {
                "replay": replay_raw,
                "frames": frames_by_path[rp],
            }
    return decoded


def classify_map_entrances(
    water_mask: np.ndarray,
    hills: list[tuple[int, int, int]],
    map_id: str,
) -> dict[str, Any]:
    rows, cols = water_mask.shape
    passable = ~water_mask
    players = len({int(h[2]) for h in hills}) if hills else 0
    hills_per_seat = max(1, len(hills) // max(players, 1)) if players > 0 else 0

    hill_entrances: list[int] = []
    for hr, hc, _owner in hills:
        if not passable[hr, hc]:
            hill_entrances.append(0)
            continue
        dist = np.full((rows, cols), FAR, dtype=np.int32)
        dist[hr, hc] = 0
        q: deque[tuple[int, int]] = deque([(hr, hc)])
        shell_cells: list[tuple[int, int]] = []
        while q:
            cr, cc = q.popleft()
            cd = int(dist[cr, cc])
            if 3 <= cd <= 6:
                shell_cells.append((cr, cc))
            if cd >= 6:
                continue
            for dr, dc in DELTAS:
                nr, nc = (cr + dr) % rows, (cc + dc) % cols
                if passable[nr, nc] and dist[nr, nc] == FAR:
                    dist[nr, nc] = cd + 1
                    q.append((nr, nc))
        # 在半径 3..6 环形外围统计彼此不直接连通的独立通路入口分量数
        shell_set = set(shell_cells)
        visited: set[tuple[int, int]] = set()
        comp_cnt = 0
        for sc in shell_cells:
            if sc in visited:
                continue
            comp_cnt += 1
            sq: deque[tuple[int, int]] = deque([sc])
            visited.add(sc)
            while sq:
                xr, xc = sq.popleft()
                for dr, dc in DELTAS:
                    yr, yc = (xr + dr) % rows, (xc + dc) % cols
                    if (yr, yc) in shell_set and (yr, yc) not in visited:
                        visited.add((yr, yc))
                        sq.append((yr, yc))
        # 若环形外围全连通，进一步检查在 4 格环绕壳上是否存在 >= 2 个方向象限通行通道
        if comp_cnt == 1 and shell_cells:
            quads = set()
            for sr, sc in shell_cells:
                dr_s = (sr - hr + rows // 2) % rows - rows // 2
                dc_s = (sc - hc + cols // 2) % cols - cols // 2
                if abs(dr_s) >= abs(dc_s):
                    quads.add("S" if dr_s > 0 else "N")
                else:
                    quads.add("E" if dc_s > 0 else "W")
            if len(quads) >= 2:
                comp_cnt = len(quads)
        hill_entrances.append(comp_cnt)

    max_ent = max(hill_entrances, default=0)
    min_ent = min(hill_entrances, default=0)
    terrain = infer_terrain_family(map_id)
    is_multi = bool(max_ent >= 2 or hills_per_seat >= 2 or terrain in MULTI_ENTRANCE_TERRAINS)
    return {
        "map_id": map_id,
        "terrain": terrain,
        "hills_per_seat": hills_per_seat,
        "max_hill_entrances": max_ent,
        "min_hill_entrances": min_ent,
        "is_multi_entrance": is_multi,
    }


def _two_turn_reach_set(
    pos: tuple[int, int],
    passable: np.ndarray,
    rows: int,
    cols: int,
) -> tuple[tuple[int, int], ...]:
    r0, c0 = pos
    seen = {(r0, c0)}
    frontier = [(r0, c0, 0)]
    out = [(r0, c0)]
    idx = 0
    while idx < len(frontier):
        cr, cc, d = frontier[idx]
        idx += 1
        if d >= 2:
            continue
        for dr, dc in DELTAS:
            nr, nc = (cr + dr) % rows, (cc + dc) % cols
            if passable[nr, nc] and (nr, nc) not in seen:
                seen.add((nr, nc))
                out.append((nr, nc))
                frontier.append((nr, nc, d + 1))
    return tuple(out)


def _min_geodesic_to_set(
    src: tuple[int, int],
    targets: list[tuple[int, int]],
    passable: np.ndarray,
    rows: int,
    cols: int,
    max_depth: int = 12,
) -> int:
    if not targets:
        return int(FAR)
    tgt_set = set(targets)
    if src in tgt_set:
        return 0
    q: deque[tuple[int, int, int]] = deque([(src[0], src[1], 0)])
    visited = {src}
    while q:
        cr, cc, cd = q.popleft()
        if cd >= max_depth:
            continue
        nd = cd + 1
        for dr, dc in DELTAS:
            nr, nc = (cr + dr) % rows, (cc + dc) % cols
            if (nr, nc) in tgt_set:
                return nd
            if passable[nr, nc] and (nr, nc) not in visited:
                visited.add((nr, nc))
                q.append((nr, nc, nd))
    return int(FAR)


def _extract_razed_events_t04(frames: list[dict[str, Any]]) -> tuple[dict[int, list[dict[str, Any]]], dict[int, list[dict[str, Any]]]]:
    # 依据 engine/src/turn.rs:384-410 与 replay.rs:111-137 严格区分主动摧毁与 lone_survivor 尾账
    active_by_seat: dict[int, list[dict[str, Any]]] = {}
    tail_by_seat: dict[int, list[dict[str, Any]]] = {}
    for f in frames:
        razed = f.get("razed") or []
        if not razed:
            continue
        living_ants = {(int(a[0]), int(a[1]), int(a[2])) for a in (f.get("ants") or [])}
        turn = int(f["turn"])
        for z in razed:
            hr, hc, owner, by = int(z[0]), int(z[1]), int(z[2]), int(z[3])
            ev = {"turn": turn, "row": hr, "col": hc, "owner": owner, "by": by}
            if (hr, hc, by) in living_ants:
                active_by_seat.setdefault(by, []).append(ev)
            else:
                tail_by_seat.setdefault(by, []).append(ev)
    return active_by_seat, tail_by_seat


def _classify_formation(n_f: int, m_e: int) -> str:
    if n_f == 1 and m_e == 1:
        return "1v1"
    if n_f == 1 and m_e >= 2:
        return "1vN"
    if n_f == 2 and m_e == 1:
        return "2v1"
    if n_f == 3 and m_e == 2:
        return "3v2"
    if n_f > m_e:
        return "other_adv"
    return "other_disadv"


def analyze_replay_siege_components(
    decoded_item: dict[str, Any],
    focal_seat: int,
    match_id: str,
) -> dict[str, Any]:
    replay = decoded_item["replay"]
    frames = decoded_item["frames"]
    if not frames:
        raise ValueError(f"回放 {match_id} 无可用帧数据")

    f0 = frames[0]
    rows, cols = int(f0["size"][0]), int(f0["size"][1])
    water = rle_to_mask(f0["water"]["rle"], rows, cols)
    passable = ~water
    map_id = str(replay.get("map_id") or (replay.get("map") or {}).get("id") or "缺失")
    initial_hills = [(int(h[0]), int(h[1]), int(h[2])) for h in (f0.get("hills") or [])]
    topo_info = classify_map_entrances(water, initial_hills, map_id)

    deltas_by_turn: dict[int, list[str]] = {}
    for idx_d, d in enumerate(replay.get("deltas") or []):
        if isinstance(d, dict) and "a" in d:
            deltas_by_turn[int(d.get("t", idx_d))] = list(d["a"])

    active_razes_map, tail_razes_map = _extract_razed_events_t04(frames)
    focal_active_razes = active_razes_map.get(focal_seat, [])
    focal_tail_razes = tail_razes_map.get(focal_seat, [])
    active_raze_coords_by_turn: dict[int, set[tuple[int, int]]] = {}
    for ev in focal_active_razes:
        active_raze_coords_by_turn.setdefault(int(ev["turn"]), set()).add((int(ev["row"]), int(ev["col"])))

    # 统计 M35/M36/M40 与 M53 对向换位、M54 同步等待转化
    all_orders = 0
    hold_orders = 0
    own_hill_steps = 0
    own_hill_holds = 0
    friendly_collisions = 0
    swap_attempts = 0
    swap_successes = 0
    sync_wait_events = 0
    sync_wait_conversions = 0
    pending_sync_waits: list[tuple[int, int]] = []  # (ant_id, wait_turn)

    # 统计 M18 / M19 / M32 / M33 / M34 / M51 / M52
    combat_deaths = 0
    combat_kills = 0.0
    isolated_combat_deaths = 0
    hill_suppression_turns = 0
    total_turns_eval = max(len(frames) - 1, 1)
    formation_stats: dict[str, list[float]] = {
        k: [0.0, 0.0, 0.0]  # [count, kills, deaths]
        for k in ("1v1", "1vN", "2v1", "3v2", "other_adv", "other_disadv")
    }
    focus_multi_events = 0
    focus_zero_loss_kills = 0
    survival_by_size: dict[str, list[int]] = {
        "2": [0, 0],
        "3..5": [0, 0],
        "6+": [0, 0],
    }

    # 跨 <= 2 回合连通战斗分量与围攻片段追踪
    active_episodes: list[dict[str, Any]] = []
    finished_episodes: list[dict[str, Any]] = []
    next_ep_id = 1
    siege_episodes: dict[tuple[int, int], list[dict[str, Any]]] = {}
    event_records: list[dict[str, Any]] = []

    reach_cache: dict[tuple[int, int], tuple[tuple[int, int], ...]] = {}

    def _get_reach2(pos: tuple[int, int]) -> tuple[tuple[int, int], ...]:
        val = reach_cache.get(pos)
        if val is None:
            val = _two_turn_reach_set(pos, passable, rows, cols)
            reach_cache[pos] = val
        return val

    for t in range(len(frames)):
        f = frames[t]
        turn_num = int(f["turn"])
        ants = [(int(a[0]), int(a[1]), int(a[2]), int(a[3])) for a in (f.get("ants") or [])]
        hills = [(int(h[0]), int(h[1]), int(h[2])) for h in (f.get("hills") or [])]
        own_hills = {(hr, hc) for hr, hc, ho in hills if ho == focal_seat}
        enemy_hills = [(hr, hc) for hr, hc, ho in hills if ho != focal_seat]
        my_ants = [(ar, ac, aid) for ar, ac, ao, aid in ants if ao == focal_seat]
        foe_ants = [(fr, fc, fo, fid) for fr, fc, fo, fid in ants if fo != focal_seat]

        # M19 敌丘压制回合覆盖率：是否存在友军在未摧毁敌丘 4-邻域步数 <= 5 内
        if my_ants and enemy_hills:
            suppressed = False
            for hr, hc in enemy_hills:
                if any(torus_manhattan((ar, ac), (hr, hc), rows, cols) <= 5 for ar, ac, _ in my_ants):
                    # 精确 4-邻域步数复核
                    if _min_geodesic_to_set((hr, hc), [(ar, ac) for ar, ac, _ in my_ants], passable, rows, cols, max_depth=5) <= 5:
                        suppressed = True
                        break
            if suppressed:
                hill_suppression_turns += 1

        # 追踪围攻敌丘片段（进入 5 格半径内即开启/续接围攻片段，记录象限覆盖 M51）
        for hr, hc in enemy_hills:
            near_siege_ants = [
                (ar, ac, aid)
                for ar, ac, aid in my_ants
                if torus_manhattan((ar, ac), (hr, hc), rows, cols) <= 5
                and _min_geodesic_to_set((ar, ac), [(hr, hc)], passable, rows, cols, max_depth=5) <= 5
            ]
            if near_siege_ants:
                quads = set()
                for ar, ac, _ in near_siege_ants:
                    dr_s = (ar - hr + rows // 2) % rows - rows // 2
                    dc_s = (ac - hc + cols // 2) % cols - cols // 2
                    if dr_s == 0 and dc_s == 0:
                        continue
                    if abs(dr_s) >= abs(dc_s):
                        quads.add("S" if dr_s > 0 else "N")
                    else:
                        quads.add("E" if dc_s > 0 else "W")
                ep_list = siege_episodes.setdefault((hr, hc), [])
                if not ep_list or turn_num - ep_list[-1]["last_turn"] > 2:
                    ep_list.append({
                        "hill": (hr, hc),
                        "start_turn": turn_num,
                        "last_turn": turn_num,
                        "max_quads": len(quads),
                        "max_ants": len(near_siege_ants),
                        "razed": False,
                        "had_isolation": False,
                        "had_lag_ge2": False,
                    })
                else:
                    cur_se = ep_list[-1]
                    cur_se["last_turn"] = turn_num
                    cur_se["max_quads"] = max(cur_se["max_quads"], len(quads))
                    cur_se["max_ants"] = max(cur_se["max_ants"], len(near_siege_ants))

        # 动作层统计（M36 / M40 / M53 / M54）
        if t + 1 < len(frames):
            f_next = frames[t + 1]
            turn_deltas = deltas_by_turn.get(turn_num)
            if turn_deltas is not None and focal_seat < len(turn_deltas):
                orders_str = turn_deltas[focal_seat]
                my_sorted = sorted(my_ants, key=lambda x: (x[0] * cols + x[1], x[2]))
                next_my_pos = {
                    int(a[3]): (int(a[0]), int(a[1]))
                    for a in (f_next.get("ants") or [])
                    if int(a[2]) == focal_seat
                }
                intended_by_idx: list[tuple[int, int]] = []
                ord_by_id: dict[int, str] = {}
                for idx_m, (ar, ac, aid) in enumerate(my_sorted):
                    ch = orders_str[idx_m] if idx_m < len(orders_str) else "-"
                    ord_by_id[aid] = ch
                    all_orders += 1
                    on_own = (ar, ac) in own_hills
                    if on_own:
                        own_hill_steps += 1
                    if ch == "-":
                        hold_orders += 1
                        if on_own:
                            own_hill_holds += 1
                        intended_by_idx.append((ar, ac))
                        # M54 检测：非己方蚁穴的前锋执行 HOLD 且 2..4 步内有友军、3..5 步内有敌军
                        if (not on_own) and foe_ants:
                            d_foe_min = min(torus_manhattan((ar, ac), (fr, fc), rows, cols) for fr, fc, _, _ in foe_ants)
                            if 2 <= d_foe_min <= 5:
                                has_near_ally = any(
                                    2 <= torus_manhattan((ar, ac), (br, bc), rows, cols) <= 4
                                    for br, bc, bid in my_sorted
                                    if bid != aid
                                )
                                if has_near_ally:
                                    sync_wait_events += 1
                                    pending_sync_waits.append((aid, turn_num))
                    else:
                        m_idx = MOVES.index(ch) if ch in MOVES else HOLD
                        if m_idx < 4:
                            dr, dc = DELTAS[m_idx]
                            intended_by_idx.append(((ar + dr) % rows, (ac + dc) % cols))
                        else:
                            intended_by_idx.append((ar, ac))

                # M53 对向换位检测
                for i_a in range(len(my_sorted)):
                    ar, ac, aid = my_sorted[i_a]
                    dest_a = intended_by_idx[i_a]
                    if dest_a == (ar, ac):
                        continue
                    for j_b in range(i_a + 1, len(my_sorted)):
                        br, bc, bid = my_sorted[j_b]
                        if torus_manhattan((ar, ac), (br, bc), rows, cols) != 1:
                            continue
                        if dest_a == (br, bc) and intended_by_idx[j_b] == (ar, ac):
                            swap_attempts += 1
                            if next_my_pos.get(aid) == (br, bc) and next_my_pos.get(bid) == (ar, ac):
                                swap_successes += 1

            # 统计下一帧死亡事件（M18 / M32 / M35）
            deaths_next = f_next.get("deaths") or []
            coll_cells: dict[tuple[int, int], list[int]] = {}
            pre_my_positions = [(ar, ac) for ar, ac, _ in my_ants]
            for d in deaths_next:
                ant_d = d["ant"]
                dr_p, dc_p, d_own, d_id = int(ant_d[0]), int(ant_d[1]), int(ant_d[2]), int(ant_d[3])
                by_list = d.get("by") or []
                if not by_list:
                    coll_cells.setdefault((dr_p, dc_p), []).append(d_own)
                else:
                    if d_own == focal_seat:
                        combat_deaths += 1
                        # M32 孤军阵亡：阵亡时刻半径 d^2 <= 10 内无其他己方存活或参战蚂蚁
                        near_ally_cnt = sum(
                            1 for ar, ac, aid in my_ants
                            if aid != d_id and torus_dist2((ar, ac), (dr_p, dc_p), rows, cols) <= 10
                        )
                        if near_ally_cnt == 0:
                            isolated_combat_deaths += 1
                    else:
                        killers = {int(k[2]) for k in by_list if int(k[2]) != d_own}
                        if focal_seat in killers:
                            combat_kills += 1.0 / float(len(killers))

            for cell, owners in coll_cells.items():
                if len(set(owners)) == 1 and owners[0] == focal_seat:
                    friendly_collisions += len(owners)

            # 标记本回合主动摧毁敌丘的围攻片段
            razed_next = active_raze_coords_by_turn.get(turn_num + 1, set())
            for r_coord in razed_next:
                if r_coord in siege_episodes and siege_episodes[r_coord]:
                    siege_episodes[r_coord][-1]["razed"] = True

        # 构建本回合跨 <= 2 回合连通战斗分量（仅在双方均存在时构造）
        turn_components: list[dict[str, Any]] = []
        if my_ants and foe_ants:
            my_reach = [_get_reach2((ar, ac)) for ar, ac, _ in my_ants]
            foe_reach = [_get_reach2((fr, fc)) for fr, fc, _, _ in foe_ants]
            # 敌我二分交互边：存在 p in R2(u), q in R2(v) 使 d2(p, q) <= 5
            adj_my: list[list[int]] = [[] for _ in my_ants]
            adj_foe: list[list[int]] = [[] for _ in foe_ants]
            for mi, (mr, mc, _mid) in enumerate(my_ants):
                r_m = my_reach[mi]
                for fi, (fr, fc, _fo, _fid) in enumerate(foe_ants):
                    if torus_manhattan((mr, mc), (fr, fc), rows, cols) > 7:
                        continue
                    r_f = foe_reach[fi]
                    linked = False
                    for pm in r_m:
                        for pf in r_f:
                            if torus_dist2(pm, pf, rows, cols) <= ATTACK_RADIUS2:
                                linked = True
                                break
                        if linked:
                            break
                    if linked:
                        adj_my[mi].append(fi)
                        adj_foe[fi].append(mi)

            vis_m = [False] * len(my_ants)
            vis_f = [False] * len(foe_ants)
            for start_m in range(len(my_ants)):
                if vis_m[start_m] or not adj_my[start_m]:
                    continue
                comp_m: list[int] = []
                comp_f: list[int] = []
                q_nodes: deque[tuple[str, int]] = deque([("m", start_m)])
                vis_m[start_m] = True
                while q_nodes:
                    kind, idx_n = q_nodes.popleft()
                    if kind == "m":
                        comp_m.append(idx_n)
                        for fi in adj_my[idx_n]:
                            if not vis_f[fi]:
                                vis_f[fi] = True
                                q_nodes.append(("f", fi))
                    else:
                        comp_f.append(idx_n)
                        for mi in adj_foe[idx_n]:
                            if not vis_m[mi]:
                                vis_m[mi] = True
                                q_nodes.append(("m", mi))

                comp_my_ids = {my_ants[i][2] for i in comp_m}
                comp_foe_ids = {(int(foe_ants[i][2]), int(foe_ants[i][3])) for i in comp_f}
                foe_by_owner: dict[int, int] = {}
                for fi in comp_f:
                    fo = foe_ants[fi][2]
                    foe_by_owner[fo] = foe_by_owner.get(fo, 0) + 1
                max_foe_faction = max(foe_by_owner.values()) if foe_by_owner else 0

                # 统计已进入直接/1步威胁边缘（d_manhattan <= 3 或存在直接交战）的己方蚂蚁与最紧迫备份距离
                threat_my: list[int] = []
                for mi in comp_m:
                    mr, mc, mid = my_ants[mi]
                    min_f_md = min(torus_manhattan((mr, mc), (foe_ants[fi][0], foe_ants[fi][1]), rows, cols) for fi in comp_f)
                    if min_f_md <= 3:
                        threat_my.append(mi)

                n_f_comp = len(comp_m)
                n_f_threat = len(threat_my)
                total_comp_ants = n_f_comp + len(comp_f)
                size_bucket = "2" if total_comp_ants <= 2 else ("3..5" if total_comp_ants <= 5 else "6+")
                survival_by_size[size_bucket][1] += n_f_comp

                # 先锋单兵脱节（M50）：首个在威胁边缘的己方蚂蚁，距最近其他友军 >= 4 步
                vanguard_isolated = False
                if threat_my:
                    for mi in threat_my:
                        mr, mc, _ = my_ants[mi]
                        other_dists = [
                            torus_manhattan((mr, mc), (ar, ac), rows, cols)
                            for ar, ac, aid in my_ants
                            if aid != my_ants[mi][2]
                        ]
                        nearest_ally_d = min(other_dists, default=999)
                        if nearest_ally_d >= 4:
                            vanguard_isolated = True
                            break

                # M31 / M33 / M34：按实际产生直接交战或死伤的回合统计局部阵型与聚火效率
                comp_deaths_my = 0
                comp_kills_my = 0.0
                if t + 1 < len(frames):
                    deaths_next = frames[t + 1].get("deaths") or []
                    for d in deaths_next:
                        d_id = int(d["ant"][3])
                        d_own = int(d["ant"][2])
                        by_list = d.get("by") or []
                        if not by_list:
                            continue
                        if d_own == focal_seat and d_id in comp_my_ids:
                            comp_deaths_my += 1
                        elif d_own != focal_seat and (d_own, d_id) in comp_foe_ids:
                            killers = {int(k[2]) for k in by_list if int(k[2]) != d_own}
                            if focal_seat in killers:
                                comp_kills_my += 1.0 / float(len(killers))
                survival_by_size[size_bucket][0] += max(0, n_f_comp - comp_deaths_my)

                if comp_deaths_my > 0 or comp_kills_my > 0 or threat_my:
                    eff_n = n_f_threat if n_f_threat > 0 else n_f_comp
                    form_key = _classify_formation(eff_n, max_foe_faction)
                    formation_stats[form_key][0] += 1.0
                    formation_stats[form_key][1] += comp_kills_my
                    formation_stats[form_key][2] += float(comp_deaths_my)

                if n_f_comp >= 2 and (comp_kills_my > 0 or comp_deaths_my > 0):
                    focus_multi_events += 1
                    if comp_kills_my > 0 and comp_deaths_my == 0:
                        focus_zero_loss_kills += 1

                # M54 回溯 4 回合：若等待蚂蚁在等待后 4 回合内以局部人数优势参战
                if pending_sync_waits and threat_my and n_f_comp > max_foe_faction:
                    threat_ids = {my_ants[mi][2] for mi in threat_my}
                    kept_pending: list[tuple[int, int]] = []
                    for w_aid, w_turn in pending_sync_waits:
                        if turn_num - w_turn <= 4 and w_aid in threat_ids:
                            sync_wait_conversions += 1
                        elif turn_num - w_turn < 4:
                            kept_pending.append((w_aid, w_turn))
                    pending_sync_waits = kept_pending

                # 关联到近邻敌丘围攻片段（若分量附近 <= 5 格存在敌丘）
                comp_pts = [(my_ants[i][0], my_ants[i][1]) for i in comp_m] + [
                    (foe_ants[i][0], foe_ants[i][1]) for i in comp_f
                ]
                cent_r = comp_pts[0][0]
                cent_c = comp_pts[0][1]
                for hr, hc in enemy_hills:
                    if any(torus_manhattan(pt, (hr, hc), rows, cols) <= 5 for pt in comp_pts):
                        if (hr, hc) in siege_episodes and siege_episodes[(hr, hc)] and vanguard_isolated:
                            siege_episodes[(hr, hc)][-1]["had_isolation"] = True

                # 记录本回合分量以跨时间链接为时空战斗片段
                turn_components.append({
                    "turn": turn_num,
                    "my_ids": comp_my_ids,
                    "threat_my_ids": {my_ants[i][2] for i in threat_my},
                    "foe_ids": comp_foe_ids,
                    "cent": (cent_r, cent_c),
                    "n_f": n_f_comp,
                    "n_f_threat": n_f_threat,
                    "m_e": max_foe_faction,
                    "vanguard_isolated": vanguard_isolated,
                    "comp_kills": comp_kills_my,
                    "comp_deaths": comp_deaths_my,
                })

        # 链接 turn_components 到 active_episodes（跨 <= 2 回合通过共享蚂蚁 ID 或 5 格邻域连续）
        matched_ep_indices: set[int] = set()
        for tc in turn_components:
            best_ep_idx: int | None = None
            best_score = -1
            for ei, ep in enumerate(active_episodes):
                if turn_num - ep["last_turn"] > 2:
                    continue
                shared_my = len(tc["my_ids"] & ep["all_my_ids"])
                shared_foe = len(tc["foe_ids"] & ep["all_foe_ids"])
                near_cent = torus_manhattan(tc["cent"], ep["last_cent"], rows, cols) <= 5
                score = shared_my * 4 + shared_foe * 3 + (2 if near_cent else 0)
                if score > 0 and score > best_score:
                    best_score = score
                    best_ep_idx = ei

            if best_ep_idx is None:
                ep = {
                    "ep_id": next_ep_id,
                    "start_turn": turn_num,
                    "last_turn": turn_num,
                    "last_cent": tc["cent"],
                    "all_my_ids": set(tc["my_ids"]),
                    "all_foe_ids": set(tc["foe_ids"]),
                    "threat_entry_turns": {},
                    "entry_turns": {},
                    "any_vanguard_isolated": tc["vanguard_isolated"],
                    "max_n_f": tc["n_f"],
                    "max_m_e": tc["m_e"],
                    "had_advantage": tc["n_f"] > tc["m_e"],
                    "kills": tc["comp_kills"],
                    "deaths": tc["comp_deaths"],
                    "active_razes_in_ep": 0,
                }
                for aid in tc["my_ids"]:
                    ep["entry_turns"][aid] = turn_num
                for aid in tc["threat_my_ids"]:
                    ep["threat_entry_turns"][aid] = turn_num
                active_episodes.append(ep)
                matched_ep_indices.add(len(active_episodes) - 1)
                next_ep_id += 1
            else:
                ep = active_episodes[best_ep_idx]
                matched_ep_indices.add(best_ep_idx)
                ep["last_turn"] = turn_num
                ep["last_cent"] = tc["cent"]
                ep["all_my_ids"] |= tc["my_ids"]
                ep["all_foe_ids"] |= tc["foe_ids"]
                ep["any_vanguard_isolated"] = ep["any_vanguard_isolated"] or tc["vanguard_isolated"]
                ep["max_n_f"] = max(ep["max_n_f"], tc["n_f"])
                ep["max_m_e"] = max(ep["max_m_e"], tc["m_e"])
                ep["had_advantage"] = ep["had_advantage"] or (tc["n_f"] > tc["m_e"])
                ep["kills"] += tc["comp_kills"]
                ep["deaths"] += tc["comp_deaths"]
                for aid in tc["my_ids"]:
                    ep["entry_turns"].setdefault(aid, turn_num)
                for aid in tc["threat_my_ids"]:
                    ep["threat_entry_turns"].setdefault(aid, turn_num)

        # 检查下一回合发生在战区的主动摧毁归属到对应战斗片段
        if t + 1 < len(frames):
            for hr_z, hc_z in active_raze_coords_by_turn.get(turn_num + 1, set()):
                best_ep_idx = None
                best_d = 999
                for ei, ep in enumerate(active_episodes):
                    if turn_num - ep["last_turn"] <= 2:
                        d_ep = torus_manhattan((hr_z, hc_z), ep["last_cent"], rows, cols)
                        if d_ep <= 6 and d_ep < best_d:
                            best_d = d_ep
                            best_ep_idx = ei
                if best_ep_idx is not None:
                    active_episodes[best_ep_idx]["active_razes_in_ep"] += 1

        still_active: list[dict[str, Any]] = []
        for ep in active_episodes:
            if turn_num - ep["last_turn"] > 2:
                finished_episodes.append(ep)
            else:
                still_active.append(ep)
        active_episodes = still_active

    finished_episodes.extend(active_episodes)

    # 汇总 M48 / M49 / M50 / M51 / M52 / M16
    lag_hist: dict[str, int] = {"0": 0, "1": 0, "2": 0, "3": 0, "4+": 0, "unreinforced": 0}
    arrival_lags: list[int] = []
    multi_entrant_episodes = 0
    sync_le2_episodes = 0
    sync_lt2_episodes = 0
    isolated_episodes = 0
    advantage_episodes = 0
    coop_raze_participants: list[int] = []

    for ep in finished_episodes:
        times_dict = ep["threat_entry_turns"] if len(ep["threat_entry_turns"]) > 0 else ep["entry_turns"]
        sorted_times = sorted(times_dict.values())
        if ep["any_vanguard_isolated"]:
            isolated_episodes += 1
        if ep["had_advantage"]:
            advantage_episodes += 1
        if ep["active_razes_in_ep"] > 0:
            coop_raze_participants.append(len(ep["all_my_ids"]))

        if len(sorted_times) >= 2:
            multi_entrant_episodes += 1
            lag = int(sorted_times[1] - sorted_times[0])
            arrival_lags.append(lag)
            if lag == 0:
                lag_hist["0"] += 1
            elif lag == 1:
                lag_hist["1"] += 1
            elif lag == 2:
                lag_hist["2"] += 1
            elif lag == 3:
                lag_hist["3"] += 1
            else:
                lag_hist["4+"] += 1
            if lag <= 2:
                sync_le2_episodes += 1
            if lag < 2:
                sync_lt2_episodes += 1
        elif len(sorted_times) == 1:
            lag_hist["unreinforced"] += 1

        event_records.append({
            "match_id": match_id,
            "turn": ep["start_turn"],
            "component_id": ep["ep_id"],
            "my_ants": len(ep["all_my_ids"]),
            "max_foe_faction": ep["max_m_e"],
            "arrival_lag": int(sorted_times[1] - sorted_times[0]) if len(sorted_times) >= 2 else "缺失",
            "vanguard_isolated": bool(ep["any_vanguard_isolated"]),
            "active_razes": int(ep["active_razes_in_ep"]),
        })

    all_sieges = [se for lst in siege_episodes.values() for se in lst]
    converted_sieges = [se for se in all_sieges if se["razed"]]
    missed_sieges = [se for se in all_sieges if not se["razed"]]
    missed_with_iso = [se for se in missed_sieges if se["had_isolation"]]
    quad_coverages = [se["max_quads"] for se in all_sieges if se["max_quads"] > 0]

    n_episodes = len(finished_episodes)
    ranks = replay.get("engine_ranks") or []
    scores = replay.get("scores") or []
    my_rank = int(ranks[focal_seat]) if focal_seat < len(ranks) else 99
    rank_denom = max(len(ranks) - 1, 1)
    better = sum(1 for r in ranks if int(r) > my_rank)
    tied = max(0, sum(1 for r in ranks if int(r) == my_rank) - 1)
    rank_pct = (better + 0.5 * tied) / float(rank_denom) if len(ranks) > 1 else 1.0

    return {
        "match_id": match_id,
        "map_id": map_id,
        "focal_seat": focal_seat,
        "rank_pct": rank_pct,
        "score": int(scores[focal_seat]) if focal_seat < len(scores) else 0,
        "turns": int(replay.get("turns", len(frames) - 1)),
        "reason": str(replay.get("reason", "缺失")),
        "topology": topo_info,
        "M11_active_hill_razes": len(focal_active_razes),
        "M14_lone_survivor_tail_razes": len(focal_tail_razes),
        "M16_siege_episodes": len(all_sieges),
        "M16_siege_conversions": len(converted_sieges),
        "M16_missed_active_hill_razes": len(missed_sieges),
        "M16_missed_with_vanguard_isolation": len(missed_with_iso),
        "M17_survival_by_size": survival_by_size,
        "M18_combat_kills": round(combat_kills, 4),
        "M18_combat_deaths": combat_deaths,
        "M19_hill_suppression_turns": hill_suppression_turns,
        "M19_total_turns": total_turns_eval,
        "M31_advantage_episodes": advantage_episodes,
        "M31_total_episodes": n_episodes,
        "M32_isolated_combat_deaths": isolated_combat_deaths,
        "M33_formation_stats": formation_stats,
        "M34_focus_multi_events": focus_multi_events,
        "M34_focus_zero_loss_kills": focus_zero_loss_kills,
        "M35_friendly_collisions": friendly_collisions,
        "M36_all_orders": all_orders,
        "M36_hold_orders": hold_orders,
        "M40_own_hill_steps": own_hill_steps,
        "M40_own_hill_holds": own_hill_holds,
        "M48_arrival_lags": arrival_lags,
        "M48_lag_hist": lag_hist,
        "M49_multi_entrant_episodes": multi_entrant_episodes,
        "M49_sync_le2_episodes": sync_le2_episodes,
        "M49_sync_lt2_episodes": sync_lt2_episodes,
        "M50_isolated_episodes": isolated_episodes,
        "M51_quad_coverages": quad_coverages,
        "M52_coop_raze_participants": coop_raze_participants,
        "M53_swap_attempts": swap_attempts,
        "M53_swap_successes": swap_successes,
        "M54_sync_wait_events": sync_wait_events,
        "M54_sync_wait_conversions": sync_wait_conversions,
        "events": event_records,
    }


def cluster_bootstrap_ci(
    map_values: dict[str, list[float]],
    n_boot: int = 10_000,
    seed: int = 20261227,
) -> dict[str, Any]:
    map_ids = sorted(map_values.keys())
    if not map_ids:
        return {"mean": "缺失", "ci95": ["缺失", "缺失"], "n_maps": 0}
    per_map = np.array([float(np.mean(map_values[m])) for m in map_ids], dtype=np.float64)
    n_maps = len(per_map)
    mean_v = float(per_map.mean())
    if n_maps == 1:
        return {"mean": round(mean_v, 6), "ci95": [round(mean_v, 6), round(mean_v, 6)], "n_maps": 1}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_maps, size=(n_boot, n_maps))
    boot_means = per_map[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {"mean": round(mean_v, 6), "ci95": [round(float(lo), 6), round(float(hi), 6)], "n_maps": n_maps}


def aggregate_exp140_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"n_matches": 0}
    n_matches = len(records)
    m11_total = sum(int(r["M11_active_hill_razes"]) for r in records)
    m14_total = sum(int(r["M14_lone_survivor_tail_razes"]) for r in records)
    siege_ep_total = sum(int(r["M16_siege_episodes"]) for r in records)
    siege_conv_total = sum(int(r["M16_siege_conversions"]) for r in records)
    missed_razes = sum(int(r["M16_missed_active_hill_razes"]) for r in records)
    missed_with_iso = sum(int(r["M16_missed_with_vanguard_isolation"]) for r in records)

    kills_tot = sum(float(r["M18_combat_kills"]) for r in records)
    deaths_tot = sum(int(r["M18_combat_deaths"]) for r in records)
    iso_deaths_tot = sum(int(r["M32_isolated_combat_deaths"]) for r in records)
    supp_turns = sum(int(r["M19_hill_suppression_turns"]) for r in records)
    total_turns = sum(int(r["M19_total_turns"]) for r in records)

    adv_ep = sum(int(r["M31_advantage_episodes"]) for r in records)
    tot_ep = sum(int(r["M31_total_episodes"]) for r in records)
    focus_multi = sum(int(r["M34_focus_multi_events"]) for r in records)
    focus_zero_loss = sum(int(r["M34_focus_zero_loss_kills"]) for r in records)

    all_lags = [lag for r in records for lag in r["M48_arrival_lags"]]
    lag_hist = {"0": 0, "1": 0, "2": 0, "3": 0, "4+": 0, "unreinforced": 0}
    for r in records:
        for k, v in r["M48_lag_hist"].items():
            lag_hist[k] += int(v)

    multi_ent = sum(int(r["M49_multi_entrant_episodes"]) for r in records)
    sync_le2 = sum(int(r["M49_sync_le2_episodes"]) for r in records)
    sync_lt2 = sum(int(r["M49_sync_lt2_episodes"]) for r in records)
    iso_eps = sum(int(r["M50_isolated_episodes"]) for r in records)
    quads = [q for r in records for q in r["M51_quad_coverages"]]
    coop_parts = [c for r in records for c in r["M52_coop_raze_participants"]]

    swap_att = sum(int(r["M53_swap_attempts"]) for r in records)
    swap_ok = sum(int(r["M53_swap_successes"]) for r in records)
    sw_events = sum(int(r["M54_sync_wait_events"]) for r in records)
    sw_conv = sum(int(r["M54_sync_wait_conversions"]) for r in records)

    all_ord = sum(int(r["M36_all_orders"]) for r in records)
    hold_ord = sum(int(r["M36_hold_orders"]) for r in records)
    own_steps = sum(int(r["M40_own_hill_steps"]) for r in records)
    own_holds = sum(int(r["M40_own_hill_holds"]) for r in records)
    f_colls = sum(int(r["M35_friendly_collisions"]) for r in records)

    surv_out: dict[str, Any] = {}
    for bucket in ("2", "3..5", "6+"):
        s_ok = sum(int(r["M17_survival_by_size"][bucket][0]) for r in records)
        s_tot = sum(int(r["M17_survival_by_size"][bucket][1]) for r in records)
        surv_out[bucket] = round(s_ok / s_tot, 4) if s_tot > 0 else "缺失"

    form_out: dict[str, Any] = {}
    for fk in ("1v1", "1vN", "2v1", "3v2", "other_adv", "other_disadv"):
        fc = sum(float(r["M33_formation_stats"][fk][0]) for r in records)
        fkl = sum(float(r["M33_formation_stats"][fk][1]) for r in records)
        fdt = sum(float(r["M33_formation_stats"][fk][2]) for r in records)
        form_out[fk] = {
            "events": int(fc),
            "kills": round(fkl, 2),
            "deaths": int(fdt),
            "kd": round(fkl / fdt, 3) if fdt > 0 else (round(fkl, 3) if fkl > 0 else "缺失"),
        }

    # 按棋盘聚类的 10,000-bootstrap 置信区间（隔离率、同步达成率与围攻转化率）
    map_iso: dict[str, list[float]] = {}
    map_sync_lt2: dict[str, list[float]] = {}
    map_siege_conv: dict[str, list[float]] = {}
    for r in records:
        mid = r["map_id"]
        if r["M31_total_episodes"] > 0:
            map_iso.setdefault(mid, []).append(r["M50_isolated_episodes"] / r["M31_total_episodes"])
        if r["M49_multi_entrant_episodes"] > 0:
            map_sync_lt2.setdefault(mid, []).append(r["M49_sync_lt2_episodes"] / r["M49_multi_entrant_episodes"])
        if r["M16_siege_episodes"] > 0:
            map_siege_conv.setdefault(mid, []).append(r["M16_siege_conversions"] / r["M16_siege_episodes"])

    return {
        "n_matches": n_matches,
        "n_maps": len({r["map_id"] for r in records}),
        "mean_rank_pct": round(100.0 * sum(float(r["rank_pct"]) for r in records) / n_matches, 2),
        "M11_active_hill_razes": m11_total,
        "M14_lone_survivor_tail_razes": m14_total,
        "M16_siege_episodes": siege_ep_total,
        "M16_siege_conversions": siege_conv_total,
        "M16_missed_active_hill_razes": missed_razes,
        "M16_missed_with_isolation": missed_with_iso,
        "M16_siege_conversion_rate": round(siege_conv_total / siege_ep_total, 4) if siege_ep_total > 0 else "缺失",
        "M16_siege_conversion_ci95": cluster_bootstrap_ci(map_siege_conv),
        "M17_combat_survival_by_size": surv_out,
        "M18_combat_kills_total": round(kills_tot, 2),
        "M18_combat_deaths_total": deaths_tot,
        "M18_kd_ratio": round(kills_tot / deaths_tot, 3) if deaths_tot > 0 else "缺失",
        "M19_hill_suppression_coverage": round(supp_turns / max(total_turns, 1), 4),
        "M31_local_advantage_rate": round(adv_ep / tot_ep, 4) if tot_ep > 0 else "缺失",
        "M32_isolated_combat_death_rate": round(iso_deaths_tot / deaths_tot, 4) if deaths_tot > 0 else "缺失",
        "M33_formation_kd": form_out,
        "M34_focus_suppression_zero_loss_rate": round(focus_zero_loss / focus_multi, 4) if focus_multi > 0 else "缺失",
        "M35_friendly_collisions_mean": round(f_colls / n_matches, 3),
        "M36_hold_rate": round(hold_ord / max(all_ord, 1), 4),
        "M40_on_own_hill_hold_rate": round(own_holds / own_steps, 4) if own_steps > 0 else 0.0,
        "M48_arrival_lag_mean": round(float(np.mean(all_lags)), 3) if all_lags else "缺失",
        "M48_arrival_lag_p50": round(float(np.percentile(all_lags, 50)), 2) if all_lags else "缺失",
        "M48_arrival_lag_p90": round(float(np.percentile(all_lags, 90)), 2) if all_lags else "缺失",
        "M48_lag_histogram": lag_hist,
        "M49_multi_path_sync_le2_rate": round(sync_le2 / multi_ent, 4) if multi_ent > 0 else "缺失",
        "M49_multi_path_sync_lt2_rate": round(sync_lt2 / multi_ent, 4) if multi_ent > 0 else "缺失",
        "M49_sync_lt2_ci95": cluster_bootstrap_ci(map_sync_lt2),
        "M50_vanguard_isolation_rate": round(iso_eps / tot_ep, 4) if tot_ep > 0 else "缺失",
        "M50_isolation_ci95": cluster_bootstrap_ci(map_iso),
        "M51_siege_quadrant_coverage_mean": round(float(np.mean(quads)), 3) if quads else "缺失",
        "M52_coop_active_raze_participants_mean": round(float(np.mean(coop_parts)), 3) if coop_parts else "缺失",
        "M53_swap_attempts": swap_att,
        "M53_swap_successes": swap_ok,
        "M53_swap_success_rate": round(swap_ok / swap_att, 4) if swap_att > 0 else "缺失",
        "M54_sync_wait_events": sw_events,
        "M54_sync_wait_conversions": sw_conv,
        "M54_sync_wait_conversion_rate": round(sw_conv / sw_events, 4) if sw_events > 0 else "缺失",
    }


def collect_exp140_replay_specs(
    runs_root: Path | None = None,
    max_per_group: int | None = None,
) -> list[dict[str, Any]]:
    base_runs = (runs_root or (MAIN_REPO / "runs")).resolve()
    specs: list[dict[str, Any]] = []
    targets = (
        ("vs_100arb", base_runs / "exp101" / "live76_cal_vs_100arb_replays"),
        ("vs_085fix", base_runs / "exp101" / "live76_cal_vs_085fix_replays"),
    )
    for suite_tag, rdir in targets:
        if not rdir.is_dir():
            continue
        for p in sorted(rdir.glob("*.json")):
            if p.name.startswith("_"):
                continue
            name = p.stem
            # 筛选 exp100_cal 与 exp101_cal 对局（强对手 H2H、exp083 对抗与 4p/6p 多入口地图）
            if "exp100_cal" in name:
                model_tag = "exp100_cal"
            elif "exp101_cal" in name:
                model_tag = "exp101_cal"
            else:
                continue

            if name.startswith("h2h-2p-"):
                opp_tier = "strong_h2h"
            elif name.startswith("live-4p-") or name.startswith("live-6p-"):
                opp_tier = "multiseat"
            elif "-exp083-" in name:
                opp_tier = "strong_live2p"
            else:
                continue

            # 若两个套件存在相同 live-4p/6p 对局，仅在 vs_100arb 保留一份避免重复计数
            if suite_tag == "vs_085fix" and not name.startswith("h2h-2p-"):
                continue
            specs.append({
                "path": p,
                "suite_tag": suite_tag,
                "model": model_tag,
                "opp_tier": opp_tier,
            })

    if max_per_group is not None and max_per_group > 0:
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for sp in specs:
            grouped.setdefault((sp["model"], sp["opp_tier"]), []).append(sp)
        trimmed: list[dict[str, Any]] = []
        for k in sorted(grouped.keys()):
            trimmed.extend(grouped[k][:max_per_group])
        return trimmed
    return specs


def run_exp140_audit(
    out_dir: Path,
    runs_root: Path | None = None,
    dist_dir: Path | None = None,
    max_per_group: int | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = collect_exp140_replay_specs(runs_root=runs_root, max_per_group=max_per_group)
    if not specs:
        raise FileNotFoundError("未找到可供 EXP-140 审计的 exp100_cal / exp101_cal 回放文件")

    decoded = decode_replays_wasm([sp["path"] for sp in specs], dist_dir=dist_dir)
    all_records: list[dict[str, Any]] = []
    events_path = out_dir / "exp140_events_audit.jsonl.gz"
    with gzip.open(events_path, "wt", encoding="utf-8") as ew:
        for sp in specs:
            rp = str(sp["path"].resolve())
            item = decoded[rp]
            seats = item["replay"].get("seats") or []
            focal_seat: int | None = None
            for idx_s, s_meta in enumerate(seats):
                lbl = str(s_meta.get("label", ""))
                if lbl == sp["model"]:
                    focal_seat = int(s_meta.get("seat", idx_s))
                    break
            if focal_seat is None:
                continue
            rec = analyze_replay_siege_components(item, focal_seat=focal_seat, match_id=sp["path"].stem)
            rec["model"] = sp["model"]
            rec["opp_tier"] = sp["opp_tier"]
            rec["suite_tag"] = sp["suite_tag"]
            for ev in rec.pop("events"):
                ev["model"] = sp["model"]
                ev["map_id"] = rec["map_id"]
                ew.write(json.dumps(ev, ensure_ascii=False) + "\n")
            all_records.append(rec)

    by_model: dict[str, Any] = {}
    for model_name in sorted({r["model"] for r in all_records}):
        m_recs = [r for r in all_records if r["model"] == model_name]
        strong_recs = [r for r in m_recs if r["opp_tier"] in ("strong_h2h", "strong_live2p")]
        multi_ent_recs = [r for r in m_recs if r["topology"]["is_multi_entrance"]]
        single_ent_recs = [r for r in m_recs if not r["topology"]["is_multi_entrance"]]
        strong_multi_recs = [r for r in strong_recs if r["topology"]["is_multi_entrance"]]
        by_model[model_name] = {
            "overall": aggregate_exp140_records(m_recs),
            "strong_opponents": aggregate_exp140_records(strong_recs),
            "multi_entrance_maps": aggregate_exp140_records(multi_ent_recs),
            "single_entrance_maps": aggregate_exp140_records(single_ent_recs),
            "strong_and_multi_entrance": aggregate_exp140_records(strong_multi_recs),
        }

    # 归纳受到孤立进军/到达时滞影响的棋盘、对局与主动摧毁敌丘流失数
    affected_records = [
        r for r in all_records
        if r["M50_isolated_episodes"] > 0 or r["M16_missed_with_vanguard_isolation"] > 0
    ]
    report = {
        "exp_id": "EXP-140",
        "engine_digest": EXPECTED_ENGINE_DIGEST,
        "total_replays_audited": len(all_records),
        "total_maps_audited": len({r["map_id"] for r in all_records}),
        "affected_maps": len({r["map_id"] for r in affected_records}),
        "affected_matches": len(affected_records),
        "total_missed_active_hill_razes": sum(int(r["M16_missed_active_hill_razes"]) for r in all_records),
        "missed_with_vanguard_isolation": sum(int(r["M16_missed_with_vanguard_isolation"]) for r in all_records),
        "models": by_model,
        "events_audit_path": str(events_path),
    }
    out_file = out_dir / "exp140_audit.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


class TemporalSyncTacticalV2Teacher(TacticalV2Teacher):
    def __init__(
        self,
        hill_lead: int = 8,
        food_match_radius: int = 15,
        guard_radius: int = 8,
        hill_alert_radius: int = 10,
        min_garrison_allies: int = 5,
        explore_horizon: int = 12,
        repulsion_radius: int = 3,
        repulsion_cap: float = 1.6,
        repulsion_weight: float = 0.45,
        max_depth: int | None = None,
        sync_window: int = 3,
        max_sync_wait: int = 2,
    ) -> None:
        super().__init__(
            hill_lead=hill_lead,
            food_match_radius=food_match_radius,
            guard_radius=guard_radius,
            hill_alert_radius=hill_alert_radius,
            min_garrison_allies=min_garrison_allies,
            explore_horizon=explore_horizon,
            repulsion_radius=repulsion_radius,
            repulsion_cap=repulsion_cap,
            repulsion_weight=repulsion_weight,
            max_depth=max_depth,
        )
        self.sync_window = int(sync_window)
        self.max_sync_wait = int(max_sync_wait)
        self._last_sync_wait_indices: list[int] = []

    def reset(self) -> None:
        super().reset()
        self._last_sync_wait_indices.clear()

    def get_last_sync_waits(self) -> list[int]:
        return list(self._last_sync_wait_indices)

    def orders(
        self,
        obs: dict,
        water: np.ndarray,
        seen: np.ndarray,
        memory: dict | None = None,
        explored: np.ndarray | None = None,
        collect_telemetry: bool = False,
        stall_counters: dict[int, int] | None = None,
        fair_mode: bool = False,
    ) -> np.ndarray:
        base_out = super().orders(
            obs,
            water,
            seen,
            memory=memory,
            explored=explored,
            collect_telemetry=collect_telemetry,
            stall_counters=stall_counters,
            fair_mode=fair_mode,
        )
        self._last_sync_wait_indices = []
        mine = obs.get("mine")
        if not mine or len(mine) < 2:
            return base_out

        rows, cols = (int(obs["size"][0]), int(obs["size"][1])) if "size" in obs else (int(water.shape[0]), int(water.shape[1]))
        water_bool = np.asarray(water, dtype=bool)
        seen_bool = np.asarray(seen, dtype=bool)
        vis_obs = obs.get("vis")
        if isinstance(vis_obs, dict) and "rle" in vis_obs:
            vis_raw = Board(rows, cols).rle(vis_obs["rle"]).astype(bool)
            current_vis = vis_raw if vis_raw.any() else (seen_bool & (~water_bool))
        else:
            current_vis = seen_bool & (~water_bool)
        explored_mask = seen_bool | current_vis if explored is None else (np.asarray(explored, dtype=bool) | seen_bool | current_vis)
        water_known = water_bool & explored_mask

        food_mask = np.zeros((rows, cols), dtype=bool)
        for f in obs.get("food", []):
            fr, fc = int(f[0]), int(f[1])
            if 0 <= fr < rows and 0 <= fc < cols and current_vis[fr, fc]:
                food_mask[fr, fc] = True
        passable_known = explored_mask & (~water_known) & (~food_mask)

        foes = [
            (int(f[0]), int(f[1]))
            for f in obs.get("foes", [])
            if 0 <= int(f[0]) < rows and 0 <= int(f[1]) < cols and current_vis[int(f[0]), int(f[1])]
        ]
        if not foes:
            return base_out

        friendly_hills_set: set[tuple[int, int]] = set()
        enemy_hills_set: set[tuple[int, int]] = set()
        for h in obs.get("hills", []):
            if len(h) >= 3:
                hr, hc, ho = int(h[0]), int(h[1]), int(h[2])
                if 0 <= hr < rows and 0 <= hc < cols:
                    if ho == 0:
                        friendly_hills_set.add((hr, hc))
                    elif current_vis[hr, hc]:
                        enemy_hills_set.add((hr, hc))
        if memory:
            for item in memory.get("hill_foe_seen", ()):
                hr, hc = int(item[0]), int(item[1])
                if 0 <= hr < rows and 0 <= hc < cols and (not current_vis[hr, hc]) and (not water_known[hr, hc]):
                    enemy_hills_set.add((hr, hc))

        ant_positions = [(int(m[0]), int(m[1])) for m in mine]
        total_ants = len(ant_positions)
        occupied_own_hills = friendly_hills_set & set(ant_positions)

        # 构建局部 31x31 D4 规范签名与局部敌威胁目标距离场（严格零迷雾泄漏）
        board_u8 = np.zeros((rows, cols), dtype=np.uint8)
        for ar, ac in ant_positions:
            board_u8[ar, ac] |= 1
        for fr, fc in foes:
            board_u8[fr, fc] |= 2
        board_u8[food_mask] |= 4
        board_u8[water_known] |= 8
        for hr, hc in friendly_hills_set:
            board_u8[hr, hc] |= 16
        for hr, hc in enemy_hills_set:
            board_u8[hr, hc] |= 32
        board_u8[explored_mask] |= 64
        d4_sig_cache: dict[tuple[int, int], tuple[int, int]] = {}

        # 敌方可达格与威胁接触点集合
        foe_reach_cells: list[set[tuple[int, int]]] = []
        foe_pos_mask = np.zeros((rows, cols), dtype=bool)
        for fr, fc in foes:
            if passable_known[fr, fc]:
                foe_pos_mask[fr, fc] = True
            rcell = {(fr, fc)}
            for dr, dc in DELTAS:
                nr, nc = (fr + dr) % rows, (fc + dc) % cols
                if not water_known[nr, nc] and not food_mask[nr, nc]:
                    rcell.add((nr, nc))
            foe_reach_cells.append(rcell)

        dist_foe = compute_geodesic_potential_field(
            sources={0: foe_pos_mask},
            passable_mask=passable_known,
            rows=rows,
            cols=cols,
            max_depth=LOCAL_RF_RADIUS,
            return_meta=False,
        ) if foe_pos_mask.any() else np.full((rows, cols), FAR, dtype=np.int32)

        hill_src = np.zeros((rows, cols), dtype=bool)
        for hr, hc in enemy_hills_set:
            if passable_known[hr, hc]:
                hill_src[hr, hc] = True
        dist_ehill = compute_geodesic_potential_field(
            sources={0: hill_src},
            passable_mask=passable_known,
            rows=rows,
            cols=cols,
            max_depth=LOCAL_RF_RADIUS,
            return_meta=False,
        ) if hill_src.any() else np.full((rows, cols), FAR, dtype=np.int32)

        tasks = self.get_last_tasks()
        sync_waits: set[int] = set()
        ant_ids_raw = obs.get("ids")

        for i in range(total_ants):
            act = int(base_out[i])
            if act == HOLD:
                continue
            ar, ac = ant_positions[i]
            if (ar, ac) in friendly_hills_set:
                continue
            if any(((ar + dr) % rows, (ac + dc) % cols) in occupied_own_hills for dr, dc in DELTAS):
                continue
            adj_food_i = any(food_mask[(ar + dr) % rows, (ac + dc) % cols] for dr, dc in DELTAS)
            d_eh_i = int(dist_ehill[ar, ac])
            if tasks.get(i) == TaskState.GATHER and (adj_food_i or d_eh_i > 7):
                continue

            dr, dc = DELTAS[act]
            nr, nc = (ar + dr) % rows, (ac + dc) % cols
            if (nr, nc) in friendly_hills_set:
                continue

            # 仅考虑 31x31 局部感受野内（max(|dr|, |dc|) <= 15）的敌方与友军
            local_foe_idx = [
                fi for fi, (fr, fc) in enumerate(foes)
                if _torus_diff(ar, fr, rows) <= LOCAL_RF_RADIUS and _torus_diff(ac, fc, cols) <= LOCAL_RF_RADIUS
            ]
            if not local_foe_idx:
                continue

            # 确认当前格安全（敌人 1 步可达无法打到当前格），而迈出这 1 步会踏入敌方 1 步打击圈或敌丘紧逼危险圈
            cur_under_threat = any(
                torus_dist2((ar, ac), fc_cell, rows, cols) <= ATTACK_RADIUS2
                for fi in local_foe_idx
                for fc_cell in foe_reach_cells[fi]
            )
            if cur_under_threat:
                continue

            next_enters_threat = any(
                torus_dist2((nr, nc), fc_cell, rows, cols) <= ATTACK_RADIUS2
                for fi in local_foe_idx
                for fc_cell in foe_reach_cells[fi]
            )

            # 局部敌兵力（按 1 步战斗支援半径 d2 <= 5 聚类，识别最近前线防守团块真实人数）
            d_self = min(int(dist_foe[ar, ac]), int(dist_ehill[ar, ac]))
            if d_self >= FAR:
                continue

            near_fi = min(
                local_foe_idx,
                key=lambda fi: (torus_dist2((ar, ac), foes[fi], rows, cols), foes[fi][0], foes[fi][1]),
            )
            if torus_dist2((ar, ac), foes[near_fi], rows, cols) > 81:
                continue
            comp_foes = {near_fi}
            q_comp = [near_fi]
            while q_comp:
                u = q_comp.pop()
                for v in local_foe_idx:
                    if v not in comp_foes and torus_dist2(foes[u], foes[v], rows, cols) <= ATTACK_RADIUS2:
                        comp_foes.add(v)
                        q_comp.append(v)

            # 统一使用局部前线防守团块 comp_foes 的几何测地距离评估多翼到达同步性（避免仅靠敌丘中心产生方位角偏差）
            comp_mask = np.zeros((rows, cols), dtype=bool)
            for fi in comp_foes:
                fr_f, fc_f = foes[fi]
                if passable_known[fr_f, fc_f]:
                    comp_mask[fr_f, fc_f] = True
            if not comp_mask.any():
                continue

            d_to_local_tgt = compute_geodesic_potential_field(
                sources={0: comp_mask},
                passable_mask=passable_known,
                rows=rows,
                cols=cols,
                max_depth=min(LOCAL_RF_RADIUS, int(d_self) + self.sync_window + 3),
                return_meta=False,
            )
            d_self_t = int(d_to_local_tgt[ar, ac])
            if d_self_t >= FAR:
                continue

            near_defended_hill = (
                int(dist_ehill[ar, ac]) in (4, 5, 6, 7)
                and (
                    int(dist_ehill[nr, nc]) < int(dist_ehill[ar, ac])
                    or int(d_to_local_tgt[nr, nc]) < d_self_t
                )
                and any(
                    torus_dist2((nr, nc), (foes[fi][0], foes[fi][1]), rows, cols) <= 36
                    for fi in local_foe_idx
                )
            )
            if not (next_enters_threat or near_defended_hill):
                continue

            allies_ready = 1
            backup_in_window = 0
            for j, (br, bc) in enumerate(ant_positions):
                if j == i:
                    continue
                if _torus_diff(ar, br, rows) > LOCAL_RF_RADIUS or _torus_diff(ac, bc, cols) > LOCAL_RF_RADIUS:
                    continue
                d_b_t = int(d_to_local_tgt[br, bc])
                if d_b_t >= FAR:
                    continue
                if d_b_t <= d_self_t:
                    allies_ready += 1
                elif 1 <= (d_b_t - d_self_t) <= self.sync_window:
                    backup_in_window += 1

            foes_count = len(comp_foes)
            if allies_ready <= foes_count and backup_in_window > 0 and (allies_ready + backup_in_window) > allies_ready:
                if stall_counters is not None and ant_ids_raw is not None and i < len(ant_ids_raw):
                    aid = int(ant_ids_raw[i])
                    if int(stall_counters.get(aid, 0)) >= self.max_sync_wait:
                        continue
                sync_waits.add(i)

        # 解锁多翼同步夹击僵局：若 base_out 因 6 格欧氏半径漏计对向侧翼而静止（HOLD）或偏离，
        # 且 31x31 局部感受野内已对前线防守团块形成人数优势（allies_ready > foes_cluster），协同推进
        sync_pushes: dict[int, list[int]] = {}
        if hill_src.any():
            for i in range(total_ants):
                if i in sync_waits:
                    continue
                ar, ac = ant_positions[i]
                adj_food_i = any(food_mask[(ar + dr) % rows, (ac + dc) % cols] for dr, dc in DELTAS)
                d_self_h = int(dist_ehill[ar, ac])
                if (ar, ac) in friendly_hills_set or (tasks.get(i) == TaskState.GATHER and (adj_food_i or d_self_h > 7)):
                    continue
                if any(((ar + dr) % rows, (ac + dc) % cols) in occupied_own_hills for dr, dc in DELTAS):
                    continue
                if any(torus_dist2((ar, ac), (hr, hc), rows, cols) <= 16 for hr, hc in friendly_hills_set):
                    continue
                if d_self_h > 9 or d_self_h >= FAR:
                    continue
                local_foe_idx = [
                    fi for fi, (fr, fc) in enumerate(foes)
                    if _torus_diff(ar, fr, rows) <= LOCAL_RF_RADIUS and _torus_diff(ac, fc, cols) <= LOCAL_RF_RADIUS
                ]
                if not local_foe_idx:
                    continue
                near_fi = min(
                    local_foe_idx,
                    key=lambda fi: (torus_dist2((ar, ac), foes[fi], rows, cols), foes[fi][0], foes[fi][1]),
                )
                if torus_dist2((ar, ac), foes[near_fi], rows, cols) > 81:
                    continue
                comp_foes = {near_fi}
                q_comp = [near_fi]
                while q_comp:
                    u = q_comp.pop()
                    for v in local_foe_idx:
                        if v not in comp_foes and torus_dist2(foes[u], foes[v], rows, cols) <= ATTACK_RADIUS2:
                            comp_foes.add(v)
                            q_comp.append(v)

                comp_mask2 = np.zeros((rows, cols), dtype=bool)
                for fi in comp_foes:
                    fr_f, fc_f = foes[fi]
                    if passable_known[fr_f, fc_f]:
                        comp_mask2[fr_f, fc_f] = True
                if not comp_mask2.any():
                    continue
                d_to_comp2 = compute_geodesic_potential_field(
                    sources={0: comp_mask2},
                    passable_mask=passable_known,
                    rows=rows,
                    cols=cols,
                    max_depth=LOCAL_RF_RADIUS,
                    return_meta=False,
                )
                d_self_c = int(d_to_comp2[ar, ac])
                if d_self_c >= FAR:
                    continue
                allies_ready = 1
                for j, (br, bc) in enumerate(ant_positions):
                    if j == i:
                        continue
                    if _torus_diff(ar, br, rows) > LOCAL_RF_RADIUS or _torus_diff(ac, bc, cols) > LOCAL_RF_RADIUS:
                        continue
                    d_b = int(d_to_comp2[br, bc])
                    if d_b < FAR and d_b <= d_self_c:
                        allies_ready += 1

                if allies_ready > len(comp_foes):
                    legal_steps = [
                        k for k in range(4)
                        if passable_known[(ar + DELTAS[k][0]) % rows, (ac + DELTAS[k][1]) % cols]
                        and int(dist_ehill[(ar + DELTAS[k][0]) % rows, (ac + DELTAS[k][1]) % cols]) < d_self_h
                    ]
                    if legal_steps:
                        min_nd = min(int(dist_ehill[(ar + DELTAS[k][0]) % rows, (ac + DELTAS[k][1]) % cols]) for k in legal_steps)
                        best_steps = [
                            k for k in legal_steps
                            if int(dist_ehill[(ar + DELTAS[k][0]) % rows, (ac + DELTAS[k][1]) % cols]) == min_nd
                        ]
                        other_steps = [k for k in legal_steps if k not in best_steps]
                        ordered_steps = self._d4_tie_break_actions(best_steps, d4_sig_cache, board_u8, ar, ac, rows, cols)
                        ordered_steps.extend(self._d4_tie_break_actions(other_steps, d4_sig_cache, board_u8, ar, ac, rows, cols))
                        sync_pushes[i] = ordered_steps

        if not sync_waits and not sync_pushes:
            return base_out

        # 重建候选序列并再次执行 arbitrate_orders，确保拦截任何后继友军撞入等待中的先锋格
        candidate_sequences: list[list[int]] = []
        potentials = np.zeros(total_ants, dtype=np.int32)
        squad_tiers: list[int] = []
        spatial_keys: list[int] = []

        for i in range(total_ants):
            ar, ac = ant_positions[i]
            on_own = (ar, ac) in friendly_hills_set
            d_h = int(dist_ehill[ar, ac])
            d_f = int(dist_foe[ar, ac])
            potentials[i] = min(d_h, d_f) if min(d_h, d_f) < FAR else 100
            squad_tiers.append(0 if on_own else (1 if tasks.get(i) == TaskState.FORTIFY else 2))
            sig = d4_sig_cache.get((ar, ac))
            if sig is None:
                sig = self._build_d4_cell_signature(board_u8, ar, ac, rows, cols)
                d4_sig_cache[(ar, ac)] = sig
            spatial_keys.append(sig[0])

            legal_dirs = [
                k for k in range(4)
                if (not water_known[(ar + DELTAS[k][0]) % rows, (ac + DELTAS[k][1]) % cols])
                and (not food_mask[(ar + DELTAS[k][0]) % rows, (ac + DELTAS[k][1]) % cols])
            ]
            legal_dirs = self._d4_tie_break_actions(legal_dirs, d4_sig_cache, board_u8, ar, ac, rows, cols)
            b_act = int(base_out[i])
            if i in sync_waits:
                seq = [HOLD] + [k for k in legal_dirs if k != b_act] + ([b_act] if b_act != HOLD else [])
            elif i in sync_pushes:
                p_list = sync_pushes[i]
                seq = list(p_list) + [k for k in legal_dirs if k not in p_list]
                if HOLD not in seq:
                    seq.append(HOLD)
            else:
                seq = [b_act] + [k for k in legal_dirs if k != b_act]
                if HOLD not in seq:
                    seq.append(HOLD)
            candidate_sequences.append(seq)

        out, _ = arbitrate_orders(
            mine_coords=mine,
            candidate_sequences=candidate_sequences,
            potentials=potentials,
            stall_counters=stall_counters,
            fair_mode=fair_mode if stall_counters is not None else False,
            rows=rows,
            cols=cols,
            ids=spatial_keys,
            squad_tiers=squad_tiers,
        )
        self._last_sync_wait_indices = [i for i in sorted(sync_waits) if int(out[i]) == HOLD]
        return out


class ConditionalSyncBufferGate(nn.Module):
    def __init__(
        self,
        base_model: nn.Module,
        sync_stay_bonus: float = 1.5,
        arbitrate_rounds: int = 3,
        stay_detour_bias: float = 6.0,
    ) -> None:
        super().__init__()
        self.base = base_model
        self.trunk = getattr(base_model, "trunk", base_model)
        self.memory_ports = getattr(base_model, "memory_ports", True)
        self.memory_kind = getattr(base_model, "memory_kind", "wavefront")
        self.memory_planes = int(getattr(base_model, "memory_planes", 6))
        self.sync_stay_bonus = float(sync_stay_bonus)
        self.arbitrate_rounds = int(arbitrate_rounds)
        self.stay_detour_bias = float(stay_detour_bias)

        # 构造 9x9 分组常量卷积核（groups=2，仅 324 个 fp16 权重 = 648 B），
        # 在保持环面精确性与 ONNX opset-17 白名单合规的前提下提取接战缓冲环内的敌我分布计数：
        # out[0]: 友军 d^2 <= 5；out[1]: 友军 5 < d^2 <= 16；out[2]: 敌军 d^2 <= 5；out[3]: 敌军 5 < d^2 <= 20
        kern = torch.zeros((4, 1, 9, 9), dtype=torch.float32)
        for dr in range(-4, 5):
            for dc in range(-4, 5):
                d2 = dr * dr + dc * dc
                ri, ci = dr + 4, dc + 4
                if d2 <= 5:
                    kern[0, 0, ri, ci] = 1.0
                    kern[2, 0, ri, ci] = 1.0
                if 5 < d2 <= 16:
                    kern[1, 0, ri, ci] = 1.0
                if 5 < d2 <= 20:
                    kern[3, 0, ri, ci] = 1.0
        self.register_buffer("sync_kernel", kern)

    def _compute_sync_mask(self, board: torch.Tensor) -> torch.Tensor:
        bf = board.float()
        aff = torch.cat([bf[:, 0:1], bf[:, 1:2]], dim=1)
        counts = F.conv2d(nets.wrap(aff, 4), self.sync_kernel.to(dtype=bf.dtype, device=bf.device), groups=2)
        allies_r5 = counts[:, 0:1]
        allies_bak = counts[:, 1:2]
        foes_r5 = counts[:, 2:3]
        foes_buf = counts[:, 3:4]

        # 严格仅使用 ONNX 白名单算子 Greater / Not / And（禁止 <= 或 < 产生 LessOrEqual/Less）
        has_ant = bf[:, 0:1] > 0.5
        not_own_hill = ~(bf[:, 4:5] > 0.5)
        safe_now = ~(foes_r5 > 0.5)
        foe_near = foes_buf > 0.5
        not_superior = ~(allies_r5 > foes_buf)
        has_backup = allies_bak > 0.5
        return (has_ant & not_own_hill & safe_now & foe_near & not_superior & has_backup).to(bf.dtype)

    def forward_raw(self, board: torch.Tensor, memory_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if hasattr(self.base, "forward_raw"):
            logits, mem_next = self.base.forward_raw(board, memory_in)
        else:
            logits, mem_next = self.base(board, memory_in)
        sync_mask = self._compute_sync_mask(board)
        zeros_1 = torch.zeros_like(sync_mask)
        bonus_5 = torch.cat([zeros_1, zeros_1, zeros_1, zeros_1, sync_mask * self.sync_stay_bonus], dim=1)
        return logits + bonus_5, mem_next

    def forward(self, board: torch.Tensor, memory_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, mem_next = self.forward_raw(board, memory_in)
        if not self.training:
            logits = nets.arbitrate_policy_logits(
                logits,
                board,
                rounds=self.arbitrate_rounds,
                stay_detour_bias=self.stay_detour_bias,
            )
        return logits, mem_next


def build_dual_flank_siege_map(
    lag: int,
    force_n: int = 2,
    rows: int = 124,
    cols: int = 32,
    variant_idx: int = 0,
) -> dict[str, Any]:
    # 构造严格满足 (0, cols//2) 平移对称与双通道正交围攻拓扑的 2p 受控实验棋盘：
    # H0=(60, 8), H1=(60, 24)，北翼 (Channel A) 经 (54, 24) 从北侧进入 H1，
    # 西翼 (Channel B) 经 (60, 18) 从西侧进入 H1，外围设远距食物吸收坪避免随机刷粮扰动定员编组。
    if lag < 0 or lag > 8:
        raise ValueError(f"lag 必须位于 [0, 8]，实际为 {lag}")
    if force_n not in (2, 3):
        raise ValueError(f"force_n 必须为 2 或 3，实际为 {force_n}")
    if rows < 96 or cols < 32 or rows % 2 != 0 or cols % 2 != 0:
        raise ValueError(f"棋盘尺寸必须为 >= 96x32 的偶数，实际为 {rows}x{cols}")

    dr_sym, dc_sym = 0, cols // 2
    mid_r = rows // 2
    h0 = (mid_r, 8)
    h1 = (mid_r, 8 + dc_sym)
    grid = np.ones((rows, cols), dtype=np.int8)

    def _open_sym(r: int, c: int) -> None:
        r0, c0 = r % rows, c % cols
        r1, c1 = (r0 + dr_sym) % rows, (c0 + dc_sym) % cols
        grid[r0, c0] = 0
        grid[r1, c1] = 0

    # H0 [58..62]x[6..10] 与 H1 [58..62]x[22..26] 庭院
    for r in range(mid_r - 2, mid_r + 3):
        for c in range(6, 11):
            _open_sym(r, c)

    # 通道 A（北翼 3 格宽走廊）：(mid_r, 8) -> (mid_r-6, 8) -> (mid_r-6, 24) -> (mid_r-1, 24)
    for r in range(mid_r - 7, mid_r - 1):
        for c in (7, 8, 9):
            _open_sym(r, c)
    for r in (mid_r - 7, mid_r - 6, mid_r - 5):
        for c in range(8, 26):
            _open_sym(r, c)
    for r in range(mid_r - 6, mid_r - 1):
        for c in (23, 24, 25):
            _open_sym(r, c)

    # 通道 B（西翼 3 格宽走廊）：(mid_r, 8) -> (mid_r+6, 8) -> (mid_r+6, 18) -> (mid_r, 18) -> (mid_r, 22)
    for r in range(mid_r + 2, mid_r + 8):
        for c in (7, 8, 9):
            _open_sym(r, c)
    for r in (mid_r + 5, mid_r + 6, mid_r + 7):
        for c in range(8, 20):
            _open_sym(r, c)
    for r in range(mid_r - 1, mid_r + 7):
        for c in (17, 18, 19):
            _open_sym(r, c)
    for r in (mid_r - 1, mid_r, mid_r + 1):
        for c in range(18, 23):
            _open_sym(r, c)

    # 外围食物吸收区：[0..30] 与 [94..123] 环带，经长 25 格单廊连通，使作战走廊与局部视野内几乎不刷干扰食物
    for r in range(0, 31):
        for c in range(cols):
            _open_sym(r, c)
    for r in range(rows - 30, rows):
        for c in range(cols):
            _open_sym(r, c)
    tunnel_c = 10 + (variant_idx % 2)
    for r in range(mid_r + 8, rows - 29):
        _open_sym(r, tunnel_c)

    # 对称初始食物：北邻与西邻各 1 组；守军侧固定采食两组以保留远端后勤工蚁 (108, 26)，进攻侧按 force_n 仅采 1 或 2 组
    food: list[tuple[int, int]] = [(mid_r - 2, 8), (mid_r - 2, 8 + dc_sym), (mid_r, 6), (mid_r, 6 + dc_sym)]
    for fr, fc in food:
        _open_sym(fr, fc)

    suffix = chr(ord("a") + force_n) + chr(ord("a") + lag) + chr(ord("a") + (variant_idx % 26))
    board = {
        "id": f"small-cave{suffix}-2p-1h",
        "rows": rows,
        "cols": cols,
        "players": 2,
        "water": mask_to_rle(grid != 0),
        "hills": [[h0[0], h0[1]], [h1[0], h1[1]]],
        "food": [[int(fr), int(fc)] for fr, fc in food],
        "food_target": len(food),
        "symmetry": {"dr": dr_sym, "dc": dc_sym},
    }
    return board


def _shortest_path_action(
    src: tuple[int, int],
    dst: tuple[int, int],
    passable: np.ndarray,
    rows: int,
    cols: int,
) -> int:
    if src == dst:
        return HOLD
    tgt = np.zeros((rows, cols), dtype=bool)
    tgt[dst[0], dst[1]] = True
    dist = compute_geodesic_potential_field(
        sources={0: tgt},
        passable_mask=passable,
        rows=rows,
        cols=cols,
        max_depth=rows * cols,
        return_meta=False,
    )
    cur_d = int(dist[src[0], src[1]])
    for k in range(4):
        nr, nc = (src[0] + DELTAS[k][0]) % rows, (src[1] + DELTAS[k][1]) % cols
        if passable[nr, nc] and int(dist[nr, nc]) < cur_d:
            return k
    return HOLD


class _FrozenONNXPolicy:
    def __init__(self, model_dir: Path | None = None, onnx_module: nn.Module | None = None) -> None:
        self.model_dir = model_dir
        self.ort_sess: ort.InferenceSession | None = None
        self.pt_model: nn.Module | None = None
        self.has_memory: bool = True
        self.mem_channels: int = 6
        if onnx_module is not None:
            self.pt_model = onnx_module.eval()
            self.has_memory = bool(getattr(self.pt_model, "memory_ports", True))
            self.mem_channels = int(getattr(self.pt_model, "memory_planes", 6)) if self.has_memory else 0
        elif model_dir is not None:
            self.ort_sess = ort.InferenceSession(
                str((model_dir / "model.onnx").resolve()),
                providers=["CPUExecutionProvider"],
            )
            mem_inp = next((inp for inp in self.ort_sess.get_inputs() if inp.name == "memory_in"), None)
            if mem_inp is None:
                self.has_memory = False
                self.mem_channels = 0
            else:
                self.has_memory = True
                ch_dim = mem_inp.shape[1] if len(mem_inp.shape) >= 2 else 6
                self.mem_channels = int(ch_dim) if isinstance(ch_dim, int) and ch_dim > 0 else 6
        else:
            raise ValueError("必须提供 model_dir 或 onnx_module")
        self.mem_by_seat: dict[int, np.ndarray] = {}

    def reset(self) -> None:
        self.mem_by_seat.clear()

    def act(self, obs: dict, seat: int = 0) -> list[int]:
        rows, cols = int(obs["size"][0]), int(obs["size"][1])
        mine = obs.get("mine") or []
        board = encode(obs)
        if not self.has_memory:
            if self.ort_sess is not None:
                (pol,) = self.ort_sess.run(None, {"board": board})
            else:
                with torch.no_grad():
                    assert self.pt_model is not None
                    out_t = self.pt_model(torch.from_numpy(board))
                    pol = (out_t[0] if isinstance(out_t, tuple) else out_t).cpu().numpy()
        else:
            mem = self.mem_by_seat.get(seat)
            if mem is None or mem.shape[1] != self.mem_channels or mem.shape[2:] != (rows, cols):
                mem = np.zeros((1, self.mem_channels, rows, cols), dtype=np.int8)
            if self.ort_sess is not None:
                pol, mem_next = self.ort_sess.run(None, {"board": board, "memory_in": mem})
            else:
                with torch.no_grad():
                    assert self.pt_model is not None
                    pol_t, mem_next_t = self.pt_model(torch.from_numpy(board), torch.from_numpy(mem))
                    pol = pol_t.cpu().numpy()
                    mem_next = mem_next_t.cpu().numpy()
            self.mem_by_seat[seat] = mem_next
        if not mine:
            return []
        rr = np.asarray([m[0] for m in mine], dtype=np.int64)
        cc = np.asarray([m[1] for m in mine], dtype=np.int64)
        return [int(a) for a in pol[0][:, rr, cc].argmax(axis=0)]


def load_exp100_pytorch_model(
    weights_path: Path,
    stay_detour_bias: float = 6.0,
    stay_logit_bias: float = -0.75,
) -> nets.GeodesicWavefrontMemory:
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
    spec = dict(ckpt.get("spec") or {"arch": "res_trunk", "channels": 40, "blocks": 3, "dilate": True})
    spec.pop("stride", None)
    model = nets.build(spec, memory="wavefront")
    model.load_state_dict(ckpt.get("trunk", ckpt))
    model.stay_detour_bias = float(stay_detour_bias)
    model.arbitrate_rounds = 3
    if stay_logit_bias != 0.0:
        with torch.no_grad():
            model.trunk.head.bias[4] += float(stay_logit_bias)
    model.eval()
    return model


def _assign_flanks_and_stage_step(
    obs0: dict,
    obs1: dict,
    water: np.ndarray,
    rows: int,
    cols: int,
    force_n: int,
    lag: int,
    flank_a_stage: tuple[int, int],
    flank_b_stage: tuple[int, int],
    def_positions: list[tuple[int, int]],
    turn_idx: int,
) -> tuple[str, str]:
    def _arb_stage_side(
        obs_side: dict,
        targets_by_id: dict[int, tuple[int, int]],
        gather_aid: int | None,
    ) -> str:
        food_set = {(int(f[0]), int(f[1])) for f in obs_side.get("food", [])}
        passable = ~water
        for fr, fc in food_set:
            passable[fr, fc] = False
        mine = [(int(m[0]), int(m[1])) for m in obs_side.get("mine", [])]
        ids = [int(x) for x in obs_side.get("ids", [])]
        if not mine:
            return ""
        cand_seqs: list[list[int]] = []
        pots: list[int] = []
        for pos, aid in zip(mine, ids):
            if gather_aid is not None and aid == gather_aid and food_set:
                adj_food = [
                    k for k in range(4)
                    if any(
                        torus_manhattan(((pos[0] + DELTAS[k][0]) % rows, (pos[1] + DELTAS[k][1]) % cols), fc_p, rows, cols) == 1
                        for fc_p in food_set
                    )
                    and passable[(pos[0] + DELTAS[k][0]) % rows, (pos[1] + DELTAS[k][1]) % cols]
                ]
                if adj_food:
                    best_k = adj_food[0]
                    legal = [k for k in range(4) if passable[(pos[0] + DELTAS[k][0]) % rows, (pos[1] + DELTAS[k][1]) % cols]]
                    cand_seqs.append([best_k] + [k for k in legal if k != best_k] + [HOLD])
                    pots.append(0)
                    continue
            tgt = targets_by_id.get(aid, pos)
            # 若目标格恰好刷出食物，先走到其正交邻格将其采集消除
            if tgt in food_set:
                adj_tgts = [
                    ((tgt[0] + dr) % rows, (tgt[1] + dc) % cols)
                    for dr, dc in DELTAS
                    if passable[(tgt[0] + dr) % rows, (tgt[1] + dc) % cols]
                ]
                if adj_tgts:
                    tgt = min(adj_tgts, key=lambda p: torus_manhattan(pos, p, rows, cols))
            best_k = _shortest_path_action(pos, tgt, passable, rows, cols)
            legal = [k for k in range(4) if passable[(pos[0] + DELTAS[k][0]) % rows, (pos[1] + DELTAS[k][1]) % cols]]
            seq = [best_k] + [k for k in legal if k != best_k]
            if HOLD not in seq:
                seq.append(HOLD)
            cand_seqs.append(seq)
            pots.append(torus_manhattan(pos, tgt, rows, cols))
        orders, _ = arbitrate_orders(
            mine_coords=mine,
            candidate_sequences=cand_seqs,
            potentials=pots,
            stall_counters=None,
            fair_mode=False,
            rows=rows,
            cols=cols,
            ids=ids,
        )
        return orders_from_indices(orders, [len(mine)])[0]

    # 回合 0 由 aid=0 触及北邻食物（回合 2 生成 aid=1）；回合 2 若为 force_n=3 进攻方或任何守军方，由 aid=1 触及西邻食物（回合 4 生成 aid=2）
    gather_a = 0 if turn_idx == 0 else (1 if (force_n == 3 and turn_idx == 2) else None)
    gather_b = 0 if turn_idx == 0 else (1 if turn_idx == 2 else None)
    targets0 = {
        0: flank_a_stage,
        1: flank_b_stage,
        2: (flank_b_stage[0] + 1, flank_b_stage[1]),
    }
    targets1 = {aid: def_positions[aid] if aid < len(def_positions) else (76, 26) for aid in range(6)}
    return _arb_stage_side(obs0, targets0, gather_a), _arb_stage_side(obs1, targets1, gather_b)


def _run_t15_episode(
    map_path: Path,
    force_n: int,
    lag: int,
    policy_mode: str,
    seed: int,
    out_dir: Path,
    freeze_flank_a_turn: int | None = None,
    models_root: Path | None = None,
    registry_path: Path | None = None,
    dist_dir: Path | None = None,
) -> dict[str, Any]:
    reg = resolve_registry(registry_path)
    os.environ["TINYBRAINS_REGISTRY"] = str(reg)
    board_dict = json.loads(map_path.read_text(encoding="utf-8"))
    rows, cols = int(board_dict["rows"]), int(board_dict["cols"])
    water = rle_to_mask(board_dict["water"], rows, cols)
    h0 = (int(board_dict["hills"][0][0]), int(board_dict["hills"][0][1]))
    h1 = (int(board_dict["hills"][1][0]), int(board_dict["hills"][1][1]))

    # 设定双翼接战缓冲起点与守军站位（120x32 正交双翼棋盘）：
    # lag=0 时北翼 (54, 24) 与西翼 (60, 18) 距敌丘 H1=(60, 24) 均为 6 步；
    # 随着 lag=1..4，西翼沿走廊后撤至 (60 + lag, 18)，精确制造 0..4 回合到达时滞
    flank_a_stage = (h1[0] - 6, h1[1])
    flank_b_stage = (h1[0] + lag, h1[1] - 6)
    flank_b_tail = (h1[0] + lag + 1, h1[1] - 6)
    # force_n=2: 前置孤立哨兵 (59, 23) + 二线护丘卫兵 (62, 26) -> 仅当双翼协同 2v1 击杀前置哨兵后方能 2v1 拔除二线护丘卫兵
    # force_n=3: 双互援护丘守军 (59, 23) & (60, 23) -> 协同 3v2 可破，孤军 1v2 必折
    # 双方额外后方冗余单位滞留远端通道外侧 (90, 28) / (60, 8)，保障主动踏丘计分严格归入 M11
    def_positions = (
        [(h1[0] - 1, h1[1] - 1), (h1[0] + 2, h1[1]), (h1[0] + 14, 26)]
        if force_n == 2
        else [(h1[0] - 2, h1[1] - 1), (h1[0] - 1, h1[1] - 1), (h1[0] + 14, 26)]
    )

    teacher_agent: TacticalV2Teacher | None = None
    onnx_agent: _FrozenONNXPolicy | None = None
    if policy_mode == "tactical_v2":
        teacher_agent = TacticalV2Teacher(hill_lead=8)
    elif policy_mode == "temporal_sync":
        teacher_agent = TemporalSyncTacticalV2Teacher(hill_lead=8, sync_window=5, max_sync_wait=5)
    elif policy_mode in ("exp100_cal", "exp101_cal"):
        mroot = models_root or (MAIN_REPO / "models")
        onnx_agent = _FrozenONNXPolicy(model_dir=mroot / policy_mode)
    elif policy_mode == "conditional_sync_onnx":
        pt_base = load_exp100_pytorch_model(
            (MAIN_REPO / "runs" / "exp100" / "k4" / "best.pt"),
            stay_detour_bias=6.0,
            stay_logit_bias=-0.75,
        )
        onnx_agent = _FrozenONNXPolicy(onnx_module=ConditionalSyncBufferGate(pt_base, sync_stay_bonus=1.5))
    elif policy_mode != "controlled_push":
        raise ValueError(f"未知 policy_mode: {policy_mode}")

    mem_t0: dict[str, Any] | None = None
    explored0: np.ndarray | None = None
    all_deltas: list[dict[str, Any]] = []
    flank_a_id: int | None = None
    flank_b_id: int | None = None
    entry_turn_a: int | None = None
    entry_turn_b: int | None = None
    freeze_applied_turn: int | None = None
    regrouped_after_freeze = False
    post_freeze_waits = 0
    min_lag_after_freeze: int | None = None
    max_turns = 80 + lag

    with Env(waves=1, matches_per_wave=1, max_turns=max_turns, seed=seed, maps=str(map_path)) as env:
        step = env.reset()
        in_siege_phase = False
        siege_start_turn: int | None = None
        final_ended = None

        while step.seats and not step.ended:
            obs_by_seat = {s.seat: s.obs for s in step.seats}
            obs0 = obs_by_seat.get(0)
            obs1 = obs_by_seat.get(1)
            if obs0 is None or obs1 is None:
                break
            t_cur = int(step.seats[0].turn)

            explored0 = update_explored_from_obs(explored0, obs0)
            mem_t0 = remember(mem_t0, obs0, mode="where")
            mine0 = [(int(m[0]), int(m[1])) for m in obs0.get("mine", [])]
            ids0 = [int(x) for x in obs0.get("ids", [])]

            if not in_siege_phase and len(mine0) >= force_n:
                pos_by_id0 = {aid: pos for pos, aid in zip(mine0, ids0)}
                a_ready = pos_by_id0.get(0) == flank_a_stage
                b_ready = pos_by_id0.get(1) == flank_b_stage
                tail_ready = (force_n == 2) or (pos_by_id0.get(2) == flank_b_tail)
                if a_ready and b_ready and tail_ready and t_cur >= 8:
                    in_siege_phase = True
                    siege_start_turn = t_cur
                    flank_a_id = 0
                    flank_b_id = 1

            onnx_pred0 = onnx_agent.act(obs0, seat=0) if onnx_agent is not None else None

            if not in_siege_phase:
                act0_str, act1_str = _assign_flanks_and_stage_step(
                    obs0, obs1, water, rows, cols, force_n, lag, flank_a_stage, flank_b_stage, def_positions, t_cur
                )
            else:
                mine1 = [(int(m[0]), int(m[1])) for m in obs1.get("mine", [])]
                ids1 = [int(x) for x in obs1.get("ids", [])]
                pass1 = ~water
                for fr, fc in obs1.get("food", []):
                    pass1[int(fr), int(fc)] = False
                cand1 = []
                pot1 = []
                for pos, aid in zip(mine1, ids1):
                    tgt = def_positions[aid] if aid < len(def_positions) else (h1[0] + 14, 26)
                    if force_n == 2 and aid == 1 and (0 not in ids1) and any(torus_manhattan(mp, h1, rows, cols) <= 1 for mp in mine0):
                        tgt = (h1[0] + 1, h1[1])
                    bk = _shortest_path_action(pos, tgt, pass1, rows, cols)
                    legal1 = [k for k in range(4) if pass1[(pos[0] + DELTAS[k][0]) % rows, (pos[1] + DELTAS[k][1]) % cols]]
                    seq1 = [bk] + [k for k in legal1 if k != bk]
                    if HOLD not in seq1:
                        seq1.append(HOLD)
                    cand1.append(seq1)
                    pot1.append(torus_manhattan(pos, tgt, rows, cols))
                acts1_ord, _ = arbitrate_orders(mine1, cand1, pot1, rows=rows, cols=cols, ids=ids1)
                act1_str = orders_from_indices(acts1_ord, [len(mine1)])[0]

                if policy_mode == "controlled_push":
                    pass0 = ~water
                    for fr, fc in obs0.get("food", []):
                        pass0[int(fr), int(fc)] = False
                    cand0 = []
                    pot0 = []
                    for pos, aid in zip(mine0, ids0):
                        if aid >= force_n and torus_manhattan(pos, h0, rows, cols) <= 3:
                            cand0.append([HOLD])
                            pot0.append(0)
                        else:
                            bk0 = _shortest_path_action(pos, h1, pass0, rows, cols)
                            legal0 = [k for k in range(4) if pass0[(pos[0] + DELTAS[k][0]) % rows, (pos[1] + DELTAS[k][1]) % cols]]
                            seq0 = [bk0] + [k for k in legal0 if k != bk0]
                            if HOLD not in seq0:
                                seq0.append(HOLD)
                            cand0.append(seq0)
                            pot0.append(torus_manhattan(pos, h1, rows, cols))
                    acts0_ord, _ = arbitrate_orders(mine0, cand0, pot0, rows=rows, cols=cols, ids=ids0)
                    acts0_idx = [int(a) for a in acts0_ord]
                elif teacher_agent is not None:
                    w0, s0 = known(obs0)
                    acts0_idx = [int(a) for a in teacher_agent.orders(obs0, w0, s0, mem_t0, explored=explored0)]
                    for idx_a, aid in enumerate(ids0):
                        if aid >= force_n and torus_manhattan(mine0[idx_a], h0, rows, cols) <= 3:
                            acts0_idx[idx_a] = HOLD
                else:
                    assert onnx_pred0 is not None
                    acts0_idx = list(onnx_pred0)
                    for idx_a, aid in enumerate(ids0):
                        if aid >= force_n and torus_manhattan(mine0[idx_a], h0, rows, cols) <= 3:
                            acts0_idx[idx_a] = HOLD

                for pos, aid in zip(mine0, ids0):
                    d_h1 = torus_manhattan(pos, h1, rows, cols)
                    if aid == flank_a_id and entry_turn_a is None and d_h1 <= 4:
                        entry_turn_a = t_cur
                    if aid == flank_b_id and entry_turn_b is None and d_h1 <= 4:
                        entry_turn_b = t_cur

                if (
                    freeze_flank_a_turn is not None
                    and siege_start_turn is not None
                    and freeze_applied_turn is None
                    and (t_cur - siege_start_turn) == freeze_flank_a_turn
                ):
                    for idx_a, aid in enumerate(ids0):
                        if aid == flank_a_id:
                            acts0_idx[idx_a] = HOLD
                            freeze_applied_turn = t_cur
                            break

                if freeze_applied_turn is not None and t_cur > freeze_applied_turn:
                    pos_by_id = {aid: pos for pos, aid in zip(mine0, ids0)}
                    if flank_a_id in pos_by_id and flank_b_id in pos_by_id:
                        da = torus_manhattan(pos_by_id[flank_a_id], h1, rows, cols)
                        db = torus_manhattan(pos_by_id[flank_b_id], h1, rows, cols)
                        gap = abs(da - db)
                        if min_lag_after_freeze is None or gap < min_lag_after_freeze:
                            min_lag_after_freeze = gap
                        if gap == 0 and da >= 3:
                            regrouped_after_freeze = True
                        if (t_cur - freeze_applied_turn) <= 3:
                            for idx_a, aid in enumerate(ids0):
                                if aid == flank_b_id and acts0_idx[idx_a] == HOLD:
                                    post_freeze_waits += 1

                act0_str = orders_from_indices(np.asarray(acts0_idx, dtype=np.int64), [len(mine0)])[0]

            step_actions = [act0_str if s.seat == 0 else act1_str for s in step.seats]
            all_deltas.append({"t": t_cur, "a": [act0_str, act1_str]})
            step = env.step(step_actions)
            if step.ended:
                final_ended = step.ended[0]

    freeze_tag = f"_fz{freeze_flank_a_turn}" if freeze_flank_a_turn is not None else ""
    replay_path = out_dir / f"t15_f{force_n}_lag{lag}_{policy_mode}{freeze_tag}_s{seed}.json"
    replay_payload = {
        "map": board_dict,
        "map_id": board_dict["id"],
        "seed": seed,
        "max_turns": max_turns,
        "turns": len(all_deltas),
        "deltas": all_deltas,
        "reason": final_ended.reason if final_ended else "max_turns",
        "scores": final_ended.scores if final_ended else [0, 0],
        "engine_ranks": final_ended.ranks if final_ended else [1, 1],
        "seats": [{"seat": 0, "label": policy_mode}, {"seat": 1, "label": "defender"}],
    }
    replay_path.write_text(json.dumps(replay_payload), encoding="utf-8")
    decoded = decode_replays_wasm([replay_path], dist_dir=dist_dir)
    rec = analyze_replay_siege_components(decoded[str(replay_path.resolve())], focal_seat=0, match_id=replay_path.stem)
    rec.pop("events", None)
    eff_lag = abs(entry_turn_b - entry_turn_a) if (entry_turn_a is not None and entry_turn_b is not None) else "缺失"
    return {
        "force_n": force_n,
        "lag": lag,
        "policy": policy_mode,
        "seed": seed,
        "effective_entry_lag": eff_lag,
        "regrouped_after_freeze": regrouped_after_freeze,
        "min_lag_after_freeze": min_lag_after_freeze if min_lag_after_freeze is not None else "缺失",
        "post_freeze_waits": post_freeze_waits,
        "active_hill_raze": int(rec["M11_active_hill_razes"] > 0),
        "local_adv_rate": round(rec["M31_advantage_episodes"] / rec["M31_total_episodes"], 4) if rec["M31_total_episodes"] > 0 else "缺失",
        "combat_kills": rec["M18_combat_kills"],
        "combat_deaths": rec["M18_combat_deaths"],
        "vanguard_isolated": int(rec["M50_isolated_episodes"] > 0),
    }


def run_exp141_lag_scan(
    out_dir: Path,
    lags: tuple[int, ...] = (0, 1, 2, 3, 4),
    forces: tuple[int, ...] = (2, 3),
    seeds: tuple[int, ...] = (101, 102, 103),
    policies: tuple[str, ...] = ("controlled_push", "exp100_cal", "tactical_v2", "temporal_sync"),
    models_root: Path | None = None,
    registry_path: Path | None = None,
    dist_dir: Path | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    maps_dir = out_dir / "t15_maps"
    replays_dir = out_dir / "t15_replays"
    maps_dir.mkdir(parents=True, exist_ok=True)
    replays_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for force_n in forces:
        for lag in lags:
            board = build_dual_flank_siege_map(lag=lag, force_n=force_n)
            mpath = maps_dir / f"{board['id']}.json"
            mpath.write_text(json.dumps(board), encoding="utf-8")
            for pol in policies:
                for seed in seeds:
                    rows.append(
                        _run_t15_episode(
                            map_path=mpath,
                            force_n=force_n,
                            lag=lag,
                            policy_mode=pol,
                            seed=seed,
                            out_dir=replays_dir,
                            models_root=models_root,
                            registry_path=registry_path,
                            dist_dir=dist_dir,
                        )
                    )

    curve: dict[str, dict[str, Any]] = {}
    for pol in policies:
        curve[pol] = {}
        for lag in lags:
            sub = [r for r in rows if r["policy"] == pol and r["lag"] == lag]
            adv_vals = [float(r["local_adv_rate"]) for r in sub if isinstance(r["local_adv_rate"], (int, float))]
            kills_tot = sum(float(r["combat_kills"]) for r in sub)
            deaths_tot = sum(int(r["combat_deaths"]) for r in sub)
            curve[pol][str(lag)] = {
                "episodes": len(sub),
                "active_raze_conversion": round(sum(r["active_hill_raze"] for r in sub) / max(len(sub), 1), 4),
                "local_adv_rate": round(float(np.mean(adv_vals)), 4) if adv_vals else "缺失",
                "vanguard_isolation_rate": round(sum(r["vanguard_isolated"] for r in sub) / max(len(sub), 1), 4),
                "kd_ratio": round(kills_tot / deaths_tot, 3) if deaths_tot > 0 else (round(kills_tot, 3) if kills_tot > 0 else "缺失"),
            }

    report = {
        "exp_id": "EXP-141",
        "task": "T15",
        "lags": list(lags),
        "forces": list(forces),
        "policies": list(policies),
        "curve": curve,
        "episodes": rows,
    }
    (out_dir / "exp141_t15_lag_scan.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def run_exp142_freeze_perturbation(
    out_dir: Path,
    seeds: tuple[int, ...] = (201, 202, 203),
    policies: tuple[str, ...] = ("exp100_cal", "exp101_cal", "tactical_v2", "temporal_sync"),
    models_root: Path | None = None,
    registry_path: Path | None = None,
    dist_dir: Path | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    maps_dir = out_dir / "t16_maps"
    replays_dir = out_dir / "t16_replays"
    maps_dir.mkdir(parents=True, exist_ok=True)
    replays_dir.mkdir(parents=True, exist_ok=True)

    board_eq = build_dual_flank_siege_map(lag=0, force_n=2)
    mpath_eq = maps_dir / f"{board_eq['id']}.json"
    mpath_eq.write_text(json.dumps(board_eq), encoding="utf-8")

    results: list[dict[str, Any]] = []
    for pol in policies:
        for seed in seeds:
            base_ep = _run_t15_episode(
                map_path=mpath_eq,
                force_n=2,
                lag=0,
                policy_mode=pol,
                seed=seed,
                out_dir=replays_dir,
                freeze_flank_a_turn=None,
                models_root=models_root,
                registry_path=registry_path,
                dist_dir=dist_dir,
            )
            pert_ep = _run_t15_episode(
                map_path=mpath_eq,
                force_n=2,
                lag=0,
                policy_mode=pol,
                seed=seed,
                out_dir=replays_dir,
                freeze_flank_a_turn=0,
                models_root=models_root,
                registry_path=registry_path,
                dist_dir=dist_dir,
            )
            results.append({
                "policy": pol,
                "seed": seed,
                "baseline_lag": base_ep["effective_entry_lag"],
                "baseline_raze": base_ep["active_hill_raze"],
                "perturbed_lag": pert_ep["effective_entry_lag"],
                "perturbed_regrouped": pert_ep["regrouped_after_freeze"],
                "perturbed_waits": pert_ep["post_freeze_waits"],
                "perturbed_raze": pert_ep["active_hill_raze"],
                "perturbed_adv": pert_ep["local_adv_rate"],
            })

    summary: dict[str, Any] = {}
    for pol in policies:
        sub = [r for r in results if r["policy"] == pol]
        summary[pol] = {
            "episodes": len(sub),
            "coincidental_equal_path_raze_rate": round(sum(r["baseline_raze"] for r in sub) / max(len(sub), 1), 4),
            "post_freeze_regroup_rate": round(sum(1 for r in sub if r["perturbed_regrouped"]) / max(len(sub), 1), 4),
            "post_freeze_wait_mean": round(float(np.mean([r["perturbed_waits"] for r in sub])), 2),
            "post_freeze_raze_rate": round(sum(r["perturbed_raze"] for r in sub) / max(len(sub), 1), 4),
        }

    report = {
        "exp_id": "EXP-142",
        "task": "T16",
        "summary": summary,
        "episodes": results,
    }
    (out_dir / "exp142_t16_regroup.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def _fork_buffer_rollout(
    replay_raw: dict[str, Any],
    branch_turn: int,
    vanguard_idx: int,
    arm_name: str,
    horizon: int,
    models_root: Path,
    weights_pt: Path,
    maps_dir: Path,
    registry_path: Path,
    focal_policy_override: _FrozenONNXPolicy | None = None,
    opp_cache: dict[str, _FrozenONNXPolicy] | None = None,
) -> dict[str, Any]:
    reg = resolve_registry(registry_path)
    os.environ["TINYBRAINS_REGISTRY"] = str(reg)
    board = dict(replay_raw["map"])
    map_id = str(replay_raw.get("map_id") or board.get("id") or "fork_map")
    board["id"] = map_id
    mpath = maps_dir / f"{map_id}.json"
    if not mpath.is_file():
        mpath.write_text(json.dumps(board), encoding="utf-8")

    seed = int(replay_raw["seed"])
    max_turns = int(replay_raw.get("max_turns", 1000))
    seats_meta = replay_raw.get("seats") or []
    focal_seat = 0
    for idx_s, sm in enumerate(seats_meta):
        if "exp100_cal" in str(sm.get("label", "")):
            focal_seat = int(sm.get("seat", idx_s))
            break
    opp_seat = 1 - focal_seat

    deltas = replay_raw.get("deltas") or []
    if focal_policy_override is not None:
        focal_policy = focal_policy_override
    elif arm_name == "exp100_cal":
        focal_policy = _FrozenONNXPolicy(model_dir=models_root / "exp100_cal")
    elif arm_name == "immediate_push":
        focal_policy = _FrozenONNXPolicy(model_dir=models_root / "exp100_cal")
    elif arm_name == "global_stay_bias_0":
        pt_m = load_exp100_pytorch_model(weights_pt, stay_detour_bias=6.0, stay_logit_bias=0.0)
        focal_policy = _FrozenONNXPolicy(onnx_module=pt_m)
    elif arm_name == "conditional_sync_wait":
        pt_m = load_exp100_pytorch_model(weights_pt, stay_detour_bias=6.0, stay_logit_bias=-0.75)
        focal_policy = _FrozenONNXPolicy(onnx_module=ConditionalSyncBufferGate(pt_m, sync_stay_bonus=1.5))
    else:
        raise ValueError(f"未知反事实分支: {arm_name}")

    opp_label = str(seats_meta[opp_seat].get("label", "exp100_arb")) if opp_seat < len(seats_meta) else "exp100_arb"
    opp_dir = models_root / opp_label
    opp_resolved = opp_dir if opp_dir.is_dir() else (models_root / "exp100_arb")
    if opp_cache is not None:
        opp_key = str(opp_resolved.resolve())
        if opp_key not in opp_cache:
            opp_cache[opp_key] = _FrozenONNXPolicy(model_dir=opp_resolved)
        opp_policy = opp_cache[opp_key]
    else:
        opp_policy = _FrozenONNXPolicy(model_dir=opp_resolved)
    focal_policy.reset()
    opp_policy.reset()

    ants_start = 0
    ants_end = 0
    deaths_focal = 0
    kills_focal = 0.0
    hold_cnt = 0
    total_cnt = 0
    own_hill_holds = 0
    own_hill_steps = 0
    unnecessary_idle_holds = 0

    with Env(waves=1, matches_per_wave=1, max_turns=max_turns, seed=seed, maps=str(mpath)) as env:
        step = env.reset()
        for t in range(min(branch_turn + horizon, max_turns)):
            if not step.seats or step.ended:
                break
            obs_by_seat = {s.seat: s.obs for s in step.seats}
            if focal_seat not in obs_by_seat or opp_seat not in obs_by_seat:
                break
            obs_f = obs_by_seat[focal_seat]
            obs_o = obs_by_seat[opp_seat]
            pred_f = focal_policy.act(obs_f, seat=focal_seat)
            pred_o = opp_policy.act(obs_o, seat=opp_seat)

            if t < branch_turn:
                t_delta = deltas[t]["a"]
                act_f = str(t_delta[focal_seat])
                act_o = str(t_delta[opp_seat])
            else:
                if t == branch_turn:
                    ants_start = len(obs_f.get("mine", []))
                    if arm_name == "immediate_push" and vanguard_idx < len(pred_f):
                        # 强制前锋向最近敌方或敌丘前进，不等待增援
                        mine_f = obs_f["mine"]
                        foes_f = obs_f.get("foes", [])
                        if foes_f:
                            vr, vc = mine_f[vanguard_idx]
                            rows_b, cols_b = int(obs_f["size"][0]), int(obs_f["size"][1])
                            water_b, _ = known(obs_f)
                            food_b = {(int(f[0]), int(f[1])) for f in obs_f.get("food", [])}
                            near_foe = min(foes_f, key=lambda fp: torus_manhattan((vr, vc), (int(fp[0]), int(fp[1])), rows_b, cols_b))
                            best_k = min(
                                (
                                    k for k in range(4)
                                    if not water_b[(vr + DELTAS[k][0]) % rows_b, (vc + DELTAS[k][1]) % cols_b]
                                    and ((vr + DELTAS[k][0]) % rows_b, (vc + DELTAS[k][1]) % cols_b) not in food_b
                                ),
                                key=lambda k: torus_manhattan(
                                    ((vr + DELTAS[k][0]) % rows_b, (vc + DELTAS[k][1]) % cols_b),
                                    (int(near_foe[0]), int(near_foe[1])),
                                    rows_b,
                                    cols_b,
                                ),
                                default=HOLD,
                            )
                            pred_f[vanguard_idx] = best_k
                    elif arm_name == "conditional_sync_wait" and vanguard_idx < len(pred_f):
                        pred_f[vanguard_idx] = HOLD

                own_hills_f = {(int(h[0]), int(h[1])) for h in obs_f.get("hills", []) if int(h[2]) == 0}
                foes_f = obs_f.get("foes", [])
                mine_f = obs_f.get("mine", [])
                rows_b, cols_b = int(obs_f["size"][0]), int(obs_f["size"][1])
                for idx_a, a_idx in enumerate(pred_f):
                    pos = (int(mine_f[idx_a][0]), int(mine_f[idx_a][1]))
                    total_cnt += 1
                    on_own = pos in own_hills_f
                    if on_own:
                        own_hill_steps += 1
                    if a_idx == HOLD:
                        hold_cnt += 1
                        if on_own:
                            own_hill_holds += 1
                        has_near_foe = any(torus_manhattan(pos, (int(fp[0]), int(fp[1])), rows_b, cols_b) <= 5 for fp in foes_f)
                        if (not on_own) and (not has_near_foe):
                            unnecessary_idle_holds += 1

                act_f = orders_from_indices(np.asarray(pred_f, dtype=np.int64), [len(pred_f)])[0]
                act_o = orders_from_indices(np.asarray(pred_o, dtype=np.int64), [len(pred_o)])[0]

            step_actions = [act_f if s.seat == focal_seat else act_o for s in step.seats]
            prev_f_count = len(obs_f.get("mine", []))
            prev_o_count = len(obs_o.get("mine", []))
            step = env.step(step_actions)
            if t >= branch_turn:
                next_obs_by_seat = {s.seat: s.obs for s in step.seats}
                if focal_seat in next_obs_by_seat:
                    ants_end = len(next_obs_by_seat[focal_seat].get("mine", []))
                # 利用回合前后人口变化结合得分增量估算分叉窗口内伤亡
                if focal_seat in next_obs_by_seat and prev_f_count > len(next_obs_by_seat[focal_seat].get("mine", [])):
                    deaths_focal += max(0, prev_f_count - len(next_obs_by_seat[focal_seat].get("mine", [])))
                if opp_seat in next_obs_by_seat and prev_o_count > len(next_obs_by_seat[opp_seat].get("mine", [])):
                    kills_focal += max(0, prev_o_count - len(next_obs_by_seat[opp_seat].get("mine", [])))

    return {
        "arm": arm_name,
        "branch_turn": branch_turn,
        "horizon": horizon,
        "ants_delta": ants_end - ants_start,
        "kills_window": kills_focal,
        "deaths_window": deaths_focal,
        "hold_cnt": hold_cnt,
        "total_cnt": total_cnt,
        "own_hill_holds": own_hill_holds,
        "own_hill_steps": own_hill_steps,
        "unnecessary_idle_holds": unnecessary_idle_holds,
    }


def run_exp143_counterfactual(
    out_dir: Path,
    runs_root: Path | None = None,
    models_root: Path | None = None,
    registry_path: Path | None = None,
    dist_dir: Path | None = None,
    max_forks: int = 10,
    horizon: int = 4,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    base_runs = (runs_root or (MAIN_REPO / "runs")).resolve()
    mroot = (models_root or (MAIN_REPO / "models")).resolve()
    weights_pt = base_runs / "exp100" / "k4" / "best.pt"
    reg = resolve_registry(registry_path)

    # 1. 从真实强敌回放中定位“前锋 1 步接触敌威胁且 2..4 步内有友军增援”的分叉帧
    rdir = base_runs / "exp101" / "live76_cal_vs_100arb_replays"
    candidates = sorted(p for p in rdir.glob("h2h-2p-*exp100_cal*.json"))[:24]
    decoded = decode_replays_wasm(candidates, dist_dir=dist_dir)

    fork_targets: list[tuple[dict[str, Any], int, int]] = []
    for p in candidates:
        item = decoded[str(p.resolve())]
        replay = item["replay"]
        frames = item["frames"]
        seats = replay.get("seats") or []
        focal_seat = next((int(s.get("seat", i)) for i, s in enumerate(seats) if "exp100_cal" in str(s.get("label", ""))), 0)
        for f in frames[:-horizon - 1]:
            t = int(f["turn"])
            if t < 15:
                continue
            rows_b, cols_b = int(f["size"][0]), int(f["size"][1])
            my_ants = sorted(
                [(int(a[0]), int(a[1]), int(a[3])) for a in (f.get("ants") or []) if int(a[2]) == focal_seat],
                key=lambda x: (x[0] * cols_b + x[1], x[2]),
            )
            foes = [(int(a[0]), int(a[1])) for a in (f.get("ants") or []) if int(a[2]) != focal_seat]
            own_hills = {(int(h[0]), int(h[1])) for h in (f.get("hills") or []) if int(h[2]) == focal_seat}
            if len(my_ants) < 2 or not foes:
                continue
            picked_idx: int | None = None
            for idx_a, (ar, ac, _aid) in enumerate(my_ants):
                if (ar, ac) in own_hills:
                    continue
                d_foe = min(torus_manhattan((ar, ac), fp, rows_b, cols_b) for fp in foes)
                if d_foe not in (3, 4):
                    continue
                backup = sum(
                    1 for idx_b, (br, bc, _) in enumerate(my_ants)
                    if idx_b != idx_a and 2 <= torus_manhattan((ar, ac), (br, bc), rows_b, cols_b) <= 4
                )
                ready = 1 + sum(
                    1 for idx_b, (br, bc, _) in enumerate(my_ants)
                    if idx_b != idx_a and torus_manhattan((ar, ac), (br, bc), rows_b, cols_b) <= 2
                )
                foes_local = sum(1 for fp in foes if torus_manhattan((ar, ac), fp, rows_b, cols_b) <= 4)
                if backup >= 1 and ready <= foes_local:
                    picked_idx = idx_a
                    break
            if picked_idx is not None:
                fork_targets.append((replay, t, picked_idx))
                break
        if len(fork_targets) >= max_forks:
            break

    # 先导出 ConditionalSyncBufferGate 与 bias0 ONNX 探针并在后续全部分叉与护栏评测中复用 ORT 会话
    probe_dir = MAIN_REPO / "models" / "idea014_sync_gate_probe"
    pt_m = load_exp100_pytorch_model(weights_pt, stay_detour_bias=6.0, stay_logit_bias=-0.75)
    gate_mod = ConditionalSyncBufferGate(pt_m, sync_stay_bonus=1.5).eval()
    onnx_probe = verify_onnx_export_and_check(
        module=gate_mod,
        out_dir=probe_dir,
        method="idea014_sync_gate_probe: exp100_cal + ConditionalSyncBufferGate",
        registry_path=reg,
    )
    bias0_dir = out_dir / "tmp" / "exp143_bias0_probe"
    pt_bias0 = load_exp100_pytorch_model(weights_pt, stay_detour_bias=6.0, stay_logit_bias=0.0)
    verify_onnx_export_and_check(
        module=pt_bias0,
        out_dir=bias0_dir,
        method="idea014_bias0_probe: exp100 + stay_logit_bias=0.0",
        registry_path=reg,
    )
    cal_policy = _FrozenONNXPolicy(model_dir=mroot / "exp100_cal")
    arm_policies = {
        "exp100_cal": cal_policy,
        "immediate_push": cal_policy,
        "global_stay_bias_0": _FrozenONNXPolicy(model_dir=bias0_dir),
        "conditional_sync_wait": _FrozenONNXPolicy(model_dir=probe_dir),
    }
    opp_cache: dict[str, _FrozenONNXPolicy] = {}

    maps_dir = out_dir / "t13_maps"
    maps_dir.mkdir(parents=True, exist_ok=True)
    arms = ("exp100_cal", "immediate_push", "global_stay_bias_0", "conditional_sync_wait")
    fork_rows: list[dict[str, Any]] = []
    for replay, b_turn, v_idx in fork_targets:
        for arm in arms:
            fork_rows.append(
                _fork_buffer_rollout(
                    replay_raw=replay,
                    branch_turn=b_turn,
                    vanguard_idx=v_idx,
                    arm_name=arm,
                    horizon=horizon,
                    models_root=mroot,
                    weights_pt=weights_pt,
                    maps_dir=maps_dir,
                    registry_path=reg,
                    focal_policy_override=arm_policies[arm],
                    opp_cache=opp_cache,
                )
            )

    fork_summary: dict[str, Any] = {}
    for arm in arms:
        sub = [r for r in fork_rows if r["arm"] == arm]
        tot_h = sum(r["hold_cnt"] for r in sub)
        tot_a = sum(r["total_cnt"] for r in sub)
        tot_oh_h = sum(r["own_hill_holds"] for r in sub)
        tot_oh_s = sum(r["own_hill_steps"] for r in sub)
        tot_unnec = sum(r["unnecessary_idle_holds"] for r in sub)
        fork_summary[arm] = {
            "forks": len(sub),
            "mean_ants_delta": round(float(np.mean([r["ants_delta"] for r in sub])), 3) if sub else "缺失",
            "kills_sum": sum(r["kills_window"] for r in sub),
            "deaths_sum": sum(r["deaths_window"] for r in sub),
            "M36_window_hold_rate": round(tot_h / max(tot_a, 1), 4) if sub else "缺失",
            "M40_window_own_hill_hold_rate": round(tot_oh_h / tot_oh_s, 4) if tot_oh_s > 0 else 0.0,
            "M69_unnecessary_idle_hold_rate": round(tot_unnec / max(tot_a, 1), 4) if sub else "缺失",
        }

    # 2. 在 4 张典型多入口与开阔全盘棋盘上对比全局 HOLD% (M36)、己方蚁穴驻留 (M40)、与分段 STAY (M68)
    eval_maps = sorted((MAIN_REPO / "runs" / "eval_repro_audit" / "live_season_maps").glob("*.json"))
    chosen_maps = [m for m in eval_maps if ("2p" in m.name and ("cave" in m.name or "maze" in m.name))][:4]
    guardrail_summary = _eval_full_match_stay_guardrails(
        map_paths=chosen_maps,
        weights_pt=weights_pt,
        models_root=mroot,
        registry_path=reg,
        max_turns=250,
        bias0_dir=bias0_dir,
        sync_gate_dir=probe_dir,
    )

    base_delta = fork_summary["immediate_push"]["mean_ants_delta"]
    cond_delta = fork_summary["conditional_sync_wait"]["mean_ants_delta"]
    m67_gain = (
        round(float(cond_delta) - float(base_delta), 3)
        if isinstance(cond_delta, (int, float)) and isinstance(base_delta, (int, float))
        else "缺失"
    )

    report = {
        "exp_id": "EXP-143",
        "task": "T13",
        "n_forks": len(fork_targets),
        "horizon_turns": horizon,
        "M67_conditional_wait_net_ants_gain_vs_push": m67_gain,
        "fork_counterfactual_summary": fork_summary,
        "full_match_guardrails": guardrail_summary,
        "onnx_sync_gate_probe": onnx_probe,
    }
    (out_dir / "exp143_t13_counterfactual.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def _eval_full_match_stay_guardrails(
    map_paths: list[Path],
    weights_pt: Path,
    models_root: Path,
    registry_path: Path,
    max_turns: int = 250,
    bias0_dir: Path | None = None,
    sync_gate_dir: Path | None = None,
) -> dict[str, Any]:
    reg = resolve_registry(registry_path)
    os.environ["TINYBRAINS_REGISTRY"] = str(reg)
    if bias0_dir is not None and (bias0_dir / "model.onnx").is_file():
        bias0_policy = _FrozenONNXPolicy(model_dir=bias0_dir)
    else:
        pt_bias0 = load_exp100_pytorch_model(weights_pt, stay_detour_bias=6.0, stay_logit_bias=0.0)
        bias0_policy = _FrozenONNXPolicy(onnx_module=pt_bias0)
    if sync_gate_dir is not None and (sync_gate_dir / "model.onnx").is_file():
        sync_gate_policy = _FrozenONNXPolicy(model_dir=sync_gate_dir)
    else:
        pt_cal = load_exp100_pytorch_model(weights_pt, stay_detour_bias=6.0, stay_logit_bias=-0.75)
        sync_gate_policy = _FrozenONNXPolicy(onnx_module=ConditionalSyncBufferGate(pt_cal, sync_stay_bonus=1.5).eval())

    arms: dict[str, Any] = {
        "exp100_cal": _FrozenONNXPolicy(model_dir=models_root / "exp100_cal"),
        "global_stay_bias_0": bias0_policy,
        "conditional_sync_gate": sync_gate_policy,
        "tactical_v2_teacher": TacticalV2Teacher(hill_lead=8),
        "temporal_sync_teacher": TemporalSyncTacticalV2Teacher(hill_lead=8),
    }
    opp_template = _FrozenONNXPolicy(model_dir=models_root / "exp085_fix")
    summary: dict[str, Any] = {}

    for arm_name, agent in arms.items():
        all_ord = 0
        hold_ord = 0
        own_steps = 0
        own_holds = 0
        unnec_idle = 0
        early_a, early_h = 0, 0
        mid_a, mid_h = 0, 0
        late_a, late_h = 0, 0

        for idx_m, mpath in enumerate(map_paths):
            if hasattr(agent, "reset"):
                agent.reset()
            opp_template.reset()
            explored0: np.ndarray | None = None
            mem0: dict[str, Any] | None = None
            with Env(waves=1, matches_per_wave=1, max_turns=max_turns, seed=202614 + idx_m, maps=str(mpath)) as env:
                step = env.reset()
                while step.seats and not step.ended:
                    obs_by_seat = {s.seat: s.obs for s in step.seats}
                    obs0 = obs_by_seat.get(0)
                    obs1 = obs_by_seat.get(1)
                    if obs0 is None or obs1 is None:
                        break
                    t_cur = int(step.seats[0].turn)
                    explored0 = update_explored_from_obs(explored0, obs0)
                    mem0 = remember(mem0, obs0, mode="where")

                    if isinstance(agent, TacticalV2Teacher):
                        w0, s0 = known(obs0)
                        pred0 = [int(a) for a in agent.orders(obs0, w0, s0, mem0, explored=explored0)]
                    else:
                        pred0 = agent.act(obs0, seat=0)
                    pred1 = opp_template.act(obs1, seat=1)

                    own_hills = {(int(h[0]), int(h[1])) for h in obs0.get("hills", []) if int(h[2]) == 0}
                    foes0 = obs0.get("foes", [])
                    mine0 = obs0.get("mine", [])
                    rows_b, cols_b = int(obs0["size"][0]), int(obs0["size"][1])

                    for idx_a, a_idx in enumerate(pred0):
                        pos = (int(mine0[idx_a][0]), int(mine0[idx_a][1]))
                        all_ord += 1
                        on_own = pos in own_hills
                        if on_own:
                            own_steps += 1
                        if t_cur <= 100:
                            early_a += 1
                        elif t_cur <= 400:
                            mid_a += 1
                        else:
                            late_a += 1
                        if a_idx == HOLD:
                            hold_ord += 1
                            if on_own:
                                own_holds += 1
                            if t_cur <= 100:
                                early_h += 1
                            elif t_cur <= 400:
                                mid_h += 1
                            else:
                                late_h += 1
                            has_near_foe = any(torus_manhattan(pos, (int(fp[0]), int(fp[1])), rows_b, cols_b) <= 5 for fp in foes0)
                            if (not on_own) and (not has_near_foe):
                                unnec_idle += 1

                    act0 = orders_from_indices(np.asarray(pred0, dtype=np.int64), [len(pred0)])[0]
                    act1 = orders_from_indices(np.asarray(pred1, dtype=np.int64), [len(pred1)])[0]
                    step = env.step([act0 if s.seat == 0 else act1 for s in step.seats])

        summary[arm_name] = {
            "M36_hold_rate": round(hold_ord / max(all_ord, 1), 4),
            "M40_on_own_hill_hold_rate": round(own_holds / own_steps, 4) if own_steps > 0 else 0.0,
            "M68_early_hold_rate": round(early_h / early_a, 4) if early_a > 0 else "缺失",
            "M68_mid_hold_rate": round(mid_h / mid_a, 4) if mid_a > 0 else "缺失",
            "M68_late_hold_rate": round(late_h / late_a, 4) if late_a > 0 else "缺失",
            "M69_unnecessary_idle_hold_rate": round(unnec_idle / max(all_ord, 1), 4),
            "all_orders": all_ord,
        }
    return summary


def verify_onnx_export_and_check(
    module: nn.Module,
    out_dir: Path,
    method: str,
    registry_path: Path | None = None,
    cls: str = "micro",
    memory_flat_bytes: int = 102_400,
    memory_cell_bytes: int = 1,
) -> dict[str, Any]:
    from .export import export as export_onnx_model

    reg = resolve_registry(registry_path)
    os.environ["TINYBRAINS_REGISTRY"] = str(reg)
    tb_home = DEFAULT_SCRATCH_DIR / "tb_home"
    tb_home.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TINYBRAINS_HOME", str(tb_home.resolve()))
    metrics = export_onnx_model(
        trunk=module,
        name=cls,
        out=out_dir,
        method=method,
        repro="python -m tools.run_idea014 stage1",
        memory_flat_bytes=memory_flat_bytes,
        memory_cell_bytes=memory_cell_bytes,
    )
    mem = metrics.get("memory") or {}
    rt = mem.get("round_trip") or {}
    return {
        "out_dir": str(out_dir),
        "ok": True,
        "size_metric_bytes": int(metrics["size_metric_bytes"]),
        "class_max_bytes": int(metrics["class_max_bytes"]),
        "nodes": int(metrics["nodes"]),
        "operators": list(metrics["operators"]),
        "adapter_ops_max": int(metrics["adapter_ops_max"]),
        "infer_us_max": int(metrics["infer_us_max"]),
        "engine_digest": str(metrics["engine_digest"]),
        "cell_bytes": mem.get("cell_bytes"),
        "bytes_at_max": mem.get("bytes_at_max"),
        "round_trip_checked": rt.get("checked"),
        "round_trip_failed": rt.get("failed"),
    }
