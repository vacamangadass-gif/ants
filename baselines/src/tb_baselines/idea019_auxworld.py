# IDEA-019 多任务辅助学习与世界状态预测核心模块（EXP-190/191/192/193）。

from __future__ import annotations

from collections import Counter, defaultdict, deque
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
from typing import Any, Iterator
import zlib

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import adapters, export, nets, planes
from .train import bc

EXPECTED_ENGINE_DIGEST = "sha256:819166e7918117a1cbbd67dc042e7368a076a2dd45cea5122683983912d591e1"
EXP100_CAL_SPEC: dict[str, Any] = {
    "arch": "res_trunk",
    "channels": 40,
    "blocks": 3,
    "dilate": True,
}
EXP100_CAL_BYTES = 125_734
EXP100_CAL_NODES = 612
EXP100_CAL_PARAMS = 49_985
ATTACK_RADIUS2 = 5
LOCAL_COMBAT_RADIUS2 = planes.VIEW_RADIUS2
RAZE_MANHATTAN_RADIUS = 32
SIEGE_RADIUS2 = 25
ISOLATED_DEATH_RADIUS2 = 10

AUX_HEAD_NAMES: tuple[str, ...] = ("surv_1", "combat_8", "raze_32", "multifaction_8")
AUX_TARGET_NAMES: tuple[str, ...] = (
    "surv_1",
    "combat_contact_8",
    "combat_kd_pos_8",
    "raze_32",
    "mf_multi_enemy_8",
    "mf_combat_8",
)
AUX_HEAD_CHANNEL_SLICES: dict[str, tuple[int, int]] = {
    "surv_1": (0, 1),
    "combat_8": (1, 3),
    "raze_32": (3, 4),
    "multifaction_8": (4, 6),
}
AUX_HEAD_METADATA: dict[str, dict[str, Any]] = {
    "surv_1": {
        "channels": 1,
        "targets": ["surv_1"],
        "horizon_turns": 1,
        "study_control": False,
        "description": "1-turn individual ant survival at active friendly ant cell",
    },
    "combat_8": {
        "channels": 2,
        "targets": ["combat_contact_8", "combat_kd_pos_8"],
        "horizon_turns": 8,
        "study_control": False,
        "description": "8-turn local tactical combat contact and positive K/D balance",
    },
    "raze_32": {
        "channels": 1,
        "targets": ["raze_32"],
        "horizon_turns": 32,
        "study_control": False,
        "description": "32-turn T04 active hill raze conversion excluding reason=1 lone_survivor tail credits",
    },
    "multifaction_8": {
        "channels": 2,
        "targets": ["mf_multi_enemy_8", "mf_combat_8"],
        "horizon_turns": 8,
        "study_control": "representation_only_study_control",
        "deployment_note": "4p/6p 训练期表征对照头；部署期观测通过 _rc_only 剥离敌方 owner 标签",
        "description": "4p/6p multi-faction combat auxiliary control label (representation-only study control)",
    },
}

DEFAULT_HEAD_WEIGHTS: dict[str, float] = {
    "surv_1": 0.25,
    "combat_8": 0.25,
    "raze_32": 0.25,
    "multifaction_8": 0.25,
}

VARIANT_HEADS: dict[str, tuple[str, ...]] = {
    "no_aux": (),
    "only_surv1": ("surv_1",),
    "only_combat8": ("combat_8",),
    "only_raze32": ("raze_32",),
    "multi_head": ("surv_1", "combat_8", "raze_32"),
    "multifaction_control": ("surv_1", "combat_8", "raze_32", "multifaction_8"),
}

_DECODE_JS = (
    'import { allFrames } from "__ENGINE_JS__";'
    'import { readFileSync } from "node:fs";'
    "for (const p of process.argv.slice(1)) {"
    '  const r = JSON.parse(readFileSync(p, "utf8"));'
    "  console.log(JSON.stringify({file: p, frames: allFrames(r)}));"
    "}"
)


def resolve_repo_root(start: Path | None = None) -> Path:
    here = (start or Path(__file__)).resolve()
    for p in [here, *here.parents]:
        if (p / "baselines" / "classes.toml").exists() and (p / "engine").exists():
            return p
    return Path(__file__).resolve().parents[3]


def resolve_asset_path(rel_path: str, work_root: Path | None = None) -> Path:
    root = work_root or resolve_repo_root()
    candidates = [root / rel_path, Path("/home/host/project/ants") / rel_path]
    for cand in candidates:
        if cand.exists():
            return cand.resolve()
    raise FileNotFoundError(f"未找到资产路径: {rel_path} (已检索: {[str(c) for c in candidates]})")


def resolve_dist_dir(dist_dir: Path | None = None, work_root: Path | None = None) -> Path:
    if dist_dir is not None:
        if not (dist_dir / "viz" / "engine.js").exists():
            raise FileNotFoundError(f"指定的 dist 目录缺少 viz/engine.js: {dist_dir}")
        return dist_dir.resolve()
    root = work_root or resolve_repo_root()
    for cand in (root / "dist", Path("/home/host/project/ants/dist")):
        if (cand / "viz" / "engine.js").exists():
            return cand.resolve()
    raise FileNotFoundError("未找到包含 viz/engine.js 的 dist 目录")


def resolve_registry_path(work_root: Path | None = None) -> Path:
    env_reg = os.environ.get("TINYBRAINS_REGISTRY")
    if env_reg and Path(env_reg).exists():
        return Path(env_reg).resolve()
    root = work_root or resolve_repo_root()
    for cand_root in (root, Path("/home/host/project/ants")):
        if (cand_root / "dist" / "tb-ants.wasm").exists() and (cand_root / "baselines" / "games.toml").exists():
            return (cand_root / "baselines" / "games.toml").resolve()
    raise FileNotFoundError("未找到包含有效 dist/tb-ants.wasm 的 games.toml 注册表")


def torus_dist2(r1: int, c1: int, r2: int, c2: int, rows: int, cols: int) -> int:
    dr = abs(r1 - r2)
    if dr > rows - dr:
        dr = rows - dr
    dc = abs(c1 - c2)
    if dc > cols - dc:
        dc = cols - dc
    return dr * dr + dc * dc


def torus_manhattan(r1: int, c1: int, r2: int, c2: int, rows: int, cols: int) -> int:
    dr = abs(r1 - r2)
    if dr > rows - dr:
        dr = rows - dr
    dc = abs(c1 - c2)
    if dc > cols - dc:
        dc = cols - dc
    return dr + dc


def bool_grid_to_rle(mask: np.ndarray) -> list[int]:
    flat = np.asarray(mask, dtype=np.uint8).ravel()
    if flat.size == 0:
        return []
    change_idx = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [flat.size]))
    runs: list[int] = []
    for s, e in zip(starts.tolist(), ends.tolist()):
        runs.extend([int(flat[s]), int(e - s)])
    return runs


def decode_replay_frames(
    replay_paths: list[Path],
    dist_dir: Path | None = None,
    batch_size: int = 12,
) -> Iterator[tuple[Path, dict[str, Any], list[dict[str, Any]]]]:
    resolved_dist = resolve_dist_dir(dist_dir)
    engine_js = resolved_dist / "viz" / "engine.js"
    js_code = _DECODE_JS.replace("__ENGINE_JS__", str(engine_js))
    step_n = max(1, int(batch_size))
    for i in range(0, len(replay_paths), step_n):
        chunk = [Path(p).resolve() for p in replay_paths[i : i + step_n]]
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", js_code, *[str(p) for p in chunk]],
            cwd=str(resolved_dist),
            capture_output=True,
            text=True,
            check=True,
        )
        by_path: dict[str, list[dict[str, Any]]] = {}
        for line in proc.stdout.splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            by_path[str(Path(item["file"]).resolve())] = item["frames"]
        for p in chunk:
            replay = json.loads(p.read_text(encoding="utf-8"))
            frames = by_path[str(p)]
            yield p, replay, frames


def decode_single_replay_dict(replay: dict[str, Any], dist_dir: Path | None = None) -> list[dict[str, Any]]:
    resolved_dist = resolve_dist_dir(dist_dir)
    engine_js = resolved_dist / "viz" / "engine.js"
    js_code = (
        f'import {{ allFrames }} from "{engine_js}";'
        'import { readFileSync } from "node:fs";'
        'const r = JSON.parse(readFileSync(0, "utf8"));'
        "console.log(JSON.stringify(allFrames(r)));"
    )
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", js_code],
        input=json.dumps(replay),
        cwd=str(resolved_dist),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def classify_frame_razings(frame: dict[str, Any]) -> tuple[list[dict[str, int]], list[dict[str, int]]]:
    # 依据 engine/src/turn.rs:171-200 与 384-410 分离主动踩穴摧毁与 reason=1 孤立幸存者终局尾账
    turn = int(frame["turn"])
    alive_pos_owner = {(int(a[0]), int(a[1]), int(a[2])) for a in frame.get("ants", ())}
    active_razes: list[dict[str, int]] = []
    tail_credits: list[dict[str, int]] = []
    for rz in frame.get("razed", ()):
        hr, hc, victim_owner, by_seat = int(rz[0]), int(rz[1]), int(rz[2]), int(rz[3])
        rec = {"turn": turn, "row": hr, "col": hc, "owner": victim_owner, "by": by_seat}
        if (hr, hc, by_seat) in alive_pos_owner:
            active_razes.append(rec)
        else:
            tail_credits.append(rec)
    return active_razes, tail_credits


def _index_frames_and_deltas(replay: dict[str, Any], frames: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]]]:
    sorted_frames = sorted(frames, key=lambda f: int(f["turn"]))
    delta_by_turn: dict[int, dict[str, Any]] = {}
    for idx, d in enumerate(replay.get("deltas", ())):
        if isinstance(d, dict) and "a" in d:
            t_val = int(d["t"]) if "t" in d else idx
            delta_by_turn[t_val] = d
    return sorted_frames, delta_by_turn


def _build_causal_obs(
    frame: dict[str, Any],
    seat: int,
    players: int,
    rows: int,
    cols: int,
    water_global: np.ndarray,
    known_mask: np.ndarray,
    board_helper: planes.Board,
) -> tuple[dict[str, Any], list[tuple[int, int, int]]]:
    # 严格仅读取当前回合及此前已探索地形，不涉及任何未来帧信息
    for coord in frame.get("discovered", ())[seat] if seat < len(frame.get("discovered", ())) else ():
        known_mask[int(coord[0]), int(coord[1])] = True

    ants_seat = sorted(
        [
            (int(a[0]), int(a[1]), int(a[3]))
            for a in frame.get("ants", ())
            if int(a[2]) == seat
        ],
        key=lambda item: (item[0] * cols + item[1], item[2]),
    )
    mine = [[r, c] for r, c, _ in ants_seat]
    ids = [aid for _, _, aid in ants_seat]
    vis = board_helper.dilate(board_helper.scatter(mine), planes.VIEW_RADIUS2).astype(bool)
    known_mask |= vis

    foes = [
        [int(a[0]), int(a[1]), (int(a[2]) + players - seat) % players]
        for a in frame.get("ants", ())
        if int(a[2]) != seat and vis[int(a[0]), int(a[1])]
    ]
    food = [
        [int(f[0]), int(f[1])]
        for f in frame.get("food", ())
        if vis[int(f[0]), int(f[1])]
    ]
    hills = [
        [int(h[0]), int(h[1]), (int(h[2]) + players - seat) % players]
        for h in frame.get("hills", ())
        if vis[int(h[0]), int(h[1])]
    ]
    obs = {
        "size": [rows, cols],
        "mine": mine,
        "ids": ids,
        "foes": foes,
        "food": food,
        "hills": hills,
        "water": {"rle": bool_grid_to_rle(water_global & known_mask)},
        "vis": {"rle": bool_grid_to_rle(vis)},
    }
    return obs, ants_seat


def extract_episode_aux_records(
    replay: dict[str, Any],
    frames: list[dict[str, Any]],
    ep_id: int,
    seats_filter: set[int] | None = None,
    seat_labels_override: dict[int, str] | None = None,
    include_observations: bool = True,
    memory_mode: str = "where",
    teacher: Any | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    sorted_frames, delta_by_turn = _index_frames_and_deltas(replay, frames)
    if len(sorted_frames) < 2:
        return [], {
            "ep_id": int(ep_id),
            "map_id": str(replay.get("map_id") or (replay.get("map") or {}).get("id") or "缺失"),
            "players": int((replay.get("map") or {}).get("players") or len(replay.get("scores", ())) or 0),
            "reason": str(replay.get("reason") or "缺失"),
            "turns": 0,
            "rows_extracted": 0,
            "ant_samples": 0,
            "t04_active_razes": 0,
            "excluded_tail_credits": 0,
            "raze32_false_positive_flips": 0,
        }

    f0 = sorted_frames[0]
    rows, cols = int(f0["size"][0]), int(f0["size"][1])
    map_meta = replay.get("map") or {}
    players = int(map_meta.get("players") or len(f0.get("score", ())) or len(replay.get("scores", ())))
    map_id = str(replay.get("map_id") or map_meta.get("id") or "缺失")
    reason = str(replay.get("reason") or "缺失")
    board_helper = planes.Board(rows, cols)
    water_global = board_helper.rle(f0["water"]["rle"]).astype(bool)

    seat_names: dict[int, str] = {}
    for idx, s in enumerate(replay.get("seats", ())):
        sid = int(s["seat"]) if "seat" in s and s["seat"] is not None else idx
        seat_names[sid] = str(s.get("label") or f"seat_{sid}")
    if seat_labels_override:
        seat_names.update(seat_labels_override)

    # 预先按回合索引未来事件表，所有未来标签仅从同一 (ep, seat) 轨迹窗口提取
    total_steps = len(sorted_frames) - 1
    alive_ids_by_turn: list[dict[int, set[int]]] = []
    # (vr, vc, victim_owner, killer_owners_set)
    combat_deaths_by_turn: list[list[tuple[int, int, int, set[int]]]] = []
    active_razes_by_turn: list[list[dict[str, int]]] = []
    tail_credits_by_turn: list[list[dict[str, int]]] = []
    ant_occ = np.zeros((total_steps, players, rows, cols), dtype=bool) if players >= 3 else None

    t04_active_count = 0
    tail_credit_count = 0

    for k in range(1, len(sorted_frames)):
        fk = sorted_frames[k]
        idx_k = k - 1
        alive_map: dict[int, set[int]] = defaultdict(set)
        for a in fk.get("ants", ()):
            ar, ac, a_own, a_id = int(a[0]), int(a[1]), int(a[2]), int(a[3])
            alive_map[a_own].add(a_id)
            if ant_occ is not None and 0 <= a_own < players:
                ant_occ[idx_k, a_own, ar, ac] = True
        alive_ids_by_turn.append(alive_map)

        c_deaths: list[tuple[int, int, int, set[int]]] = []
        for d in fk.get("deaths", ()):
            if d.get("by"):
                vr, vc, v_own, _ = [int(x) for x in d["ant"]]
                k_owners = {int(ka[2]) for ka in d["by"] if int(ka[2]) != v_own}
                c_deaths.append((vr, vc, v_own, k_owners))
        combat_deaths_by_turn.append(c_deaths)

        act_r, tail_r = classify_frame_razings(fk)
        active_razes_by_turn.append(act_r)
        tail_credits_by_turn.append(tail_r)
        t04_active_count += len(act_r)
        tail_credit_count += len(tail_r)

    target_seats = sorted(seats_filter) if seats_filter is not None else list(range(players))
    known_by_seat = {s: np.zeros((rows, cols), dtype=bool) for s in target_seats}
    mem_by_seat: dict[int, dict[str, Any] | None] = {s: None for s in target_seats}
    explored_by_seat: dict[int, np.ndarray | None] = {s: None for s in target_seats}
    need_obs_build = bool(include_observations or teacher is not None)

    records: list[dict[str, Any]] = []
    ant_samples = 0
    surv1_pos = 0
    combat8_pos = 0
    kd_pos_count = 0
    kd_valid_count = 0
    raze32_pos = 0
    raze32_unfiltered_pos = 0
    mf_multi_pos = 0
    mf_combat_pos = 0
    mf_valid_count = 0

    for t in range(total_steps):
        ft = sorted_frames[t]
        delta_t = delta_by_turn.get(int(ft["turn"]))
        end_8 = min(t + 8, total_steps)
        end_32 = min(t + 32, total_steps)
        deaths_8 = [ev for k in range(t, end_8) for ev in combat_deaths_by_turn[k]]

        # 在 4p/6p 轨迹上预先按阵营膨胀 8 回合内敌蚁占位，避免 O(M*N_f) 循环
        dilated_occ_8: list[np.ndarray] | None = None
        if ant_occ is not None:
            win_occ = ant_occ[t:end_8].any(axis=0)
            dilated_occ_8 = [
                board_helper.dilate(win_occ[p], LOCAL_COMBAT_RADIUS2).astype(bool)
                if win_occ[p].any()
                else np.zeros((rows, cols), dtype=bool)
                for p in range(players)
            ]

        ants_by_seat_frame: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
        if not need_obs_build:
            for a in ft.get("ants", ()):
                ants_by_seat_frame[int(a[2])].append((int(a[0]), int(a[1]), int(a[3])))
            for s_k in ants_by_seat_frame:
                ants_by_seat_frame[s_k].sort(key=lambda item: (item[0] * cols + item[1], item[2]))

        for seat in target_seats:
            if need_obs_build:
                obs, ants_seat = _build_causal_obs(
                    ft,
                    seat=seat,
                    players=players,
                    rows=rows,
                    cols=cols,
                    water_global=water_global,
                    known_mask=known_by_seat[seat],
                    board_helper=board_helper,
                )
                cur_mem = mem_by_seat[seat]
                if teacher is not None and ants_seat:
                    water_t = board_helper.rle(obs["water"]["rle"]).astype(bool)
                    seen_t = board_helper.rle(obs["vis"]["rle"]).astype(bool)
                    exp_prev = explored_by_seat[seat]
                    exp_now = seen_t if exp_prev is None else (exp_prev | seen_t)
                    explored_by_seat[seat] = exp_now
                    moves = teacher.orders(obs, water_t, seen_t, cur_mem, explored=exp_now)
                    action_str = "".join(planes.MOVES[int(m)] for m in moves)
                elif delta_t is not None and seat < len(delta_t["a"]):
                    action_str = str(delta_t["a"][seat])
                else:
                    action_str = "-" * len(ants_seat)
                next_mem = planes.remember(cur_mem, obs, mode=memory_mode)
                if not ants_seat:
                    mem_by_seat[seat] = next_mem
                    continue
            else:
                obs = None
                cur_mem = None
                ants_seat = ants_by_seat_frame.get(seat, [])
                if not ants_seat:
                    continue
                if delta_t is not None and seat < len(delta_t["a"]):
                    action_str = str(delta_t["a"][seat])
                else:
                    action_str = "-" * len(ants_seat)

            if len(action_str) != len(ants_seat):
                raise ValueError(
                    f"ep={ep_id} seat={seat} turn={t}: action_str 长度 {len(action_str)} != 蚂蚁数 {len(ants_seat)}"
                )

            m_ants = len(ants_seat)
            mine_r = np.array([a[0] for a in ants_seat], dtype=np.int32)
            mine_c = np.array([a[1] for a in ants_seat], dtype=np.int32)

            alive_next = alive_ids_by_turn[t].get(seat, set())
            surv1_arr = [1 if aid in alive_next else 0 for _, _, aid in ants_seat]
            surv1_pos += sum(surv1_arr)

            if deaths_8:
                n_d = len(deaths_8)
                d_r = np.array([ev[0] for ev in deaths_8], dtype=np.int32)[None, :]
                d_c = np.array([ev[1] for ev in deaths_8], dtype=np.int32)[None, :]
                dr = np.abs(mine_r[:, None] - d_r)
                dr = np.minimum(dr, rows - dr)
                dc = np.abs(mine_c[:, None] - d_c)
                dc = np.minimum(dc, cols - dc)
                in_rad = (dr * dr + dc * dc) <= LOCAL_COMBAT_RADIUS2

                is_own_death = np.array([ev[2] == seat for ev in deaths_8], dtype=bool)
                kill_credit = np.array(
                    [1.0 / float(max(1, len(ev[3]))) if (ev[2] != seat and seat in ev[3]) else 0.0 for ev in deaths_8],
                    dtype=np.float64,
                )
                local_deaths_arr = in_rad[:, is_own_death].sum(axis=1) if is_own_death.any() else np.zeros(m_ants, dtype=np.int64)
                local_kills_arr = in_rad @ kill_credit
                contact_mask = (local_kills_arr > 0.0) | (local_deaths_arr > 0)
                kd_pos_mask = contact_mask & (local_kills_arr > local_deaths_arr.astype(np.float64))

                c_contact_arr = contact_mask.astype(np.int64).tolist()
                c_kd_pos_arr = kd_pos_mask.astype(np.int64).tolist()
                c_kd_mask_arr = list(c_contact_arr)
                combat8_pos += int(contact_mask.sum())
                kd_valid_count += int(contact_mask.sum())
                kd_pos_count += int(kd_pos_mask.sum())

                if players >= 3:
                    # 统计每个战斗死亡事件涉及的外部敌方阵营集合（排除己方席位）
                    ev_foes = []
                    for vr, vc, v_own, k_owners in deaths_8:
                        f_set = set(k_owners)
                        if v_own != seat:
                            f_set.add(v_own)
                        f_set.discard(seat)
                        ev_foes.append(f_set)
                    mf_combat_arr = []
                    for i_a in range(m_ants):
                        row_idx = np.flatnonzero(in_rad[i_a])
                        if row_idx.size == 0:
                            mf_combat_arr.append(0)
                        else:
                            owners_u: set[int] = set()
                            for j_d in row_idx.tolist():
                                owners_u |= ev_foes[j_d]
                                if len(owners_u) >= 2:
                                    break
                            mf_combat_arr.append(1 if len(owners_u) >= 2 else 0)
                    mf_combat_pos += sum(mf_combat_arr)
                else:
                    mf_combat_arr = [0] * m_ants
            else:
                c_contact_arr = [0] * m_ants
                c_kd_pos_arr = [0] * m_ants
                c_kd_mask_arr = [0] * m_ants
                mf_combat_arr = [0] * m_ants

            act_razes_32 = [
                (rz["row"], rz["col"])
                for k in range(t, end_32)
                for rz in active_razes_by_turn[k]
                if rz["by"] == seat
            ]
            tail_razes_32 = [
                (rz["row"], rz["col"])
                for k in range(t, end_32)
                for rz in tail_credits_by_turn[k]
                if rz["by"] == seat
            ]

            if act_razes_32:
                ar_r = np.array([p[0] for p in act_razes_32], dtype=np.int32)[None, :]
                ar_c = np.array([p[1] for p in act_razes_32], dtype=np.int32)[None, :]
                mdr = np.abs(mine_r[:, None] - ar_r)
                mdr = np.minimum(mdr, rows - mdr)
                mdc = np.abs(mine_c[:, None] - ar_c)
                mdc = np.minimum(mdc, cols - mdc)
                r32_active_mask = ((mdr + mdc) <= RAZE_MANHATTAN_RADIUS).any(axis=1)
            else:
                r32_active_mask = np.zeros(m_ants, dtype=bool)

            if tail_razes_32:
                tr_r = np.array([p[0] for p in tail_razes_32], dtype=np.int32)[None, :]
                tr_c = np.array([p[1] for p in tail_razes_32], dtype=np.int32)[None, :]
                mdr = np.abs(mine_r[:, None] - tr_r)
                mdr = np.minimum(mdr, rows - mdr)
                mdc = np.abs(mine_c[:, None] - tr_c)
                mdc = np.minimum(mdc, cols - mdc)
                r32_tail_mask = ((mdr + mdc) <= RAZE_MANHATTAN_RADIUS).any(axis=1)
            else:
                r32_tail_mask = np.zeros(m_ants, dtype=bool)

            raze32_arr = r32_active_mask.astype(np.int64).tolist()
            raze32_pos += int(r32_active_mask.sum())
            raze32_unfiltered_pos += int((r32_active_mask | r32_tail_mask).sum())

            if players >= 3 and dilated_occ_8 is not None:
                foe_cnt = np.zeros(m_ants, dtype=np.int32)
                for p_own in range(players):
                    if p_own != seat:
                        foe_cnt += dilated_occ_8[p_own][mine_r, mine_c].astype(np.int32)
                mf_multi_mask = foe_cnt >= 2
                mf_multi_arr = mf_multi_mask.astype(np.int64).tolist()
                mf_multi_pos += int(mf_multi_mask.sum())
                mf_valid_count += m_ants
                mf_mask_val = 1
            else:
                mf_multi_arr = [0] * m_ants
                mf_mask_val = 0

            ant_samples += m_ants

            aux_payload = {
                "surv_1": surv1_arr,
                "combat_contact_8": c_contact_arr,
                "combat_kd_pos_8": c_kd_pos_arr,
                "combat_kd_mask_8": c_kd_mask_arr,
                "raze_32": raze32_arr,
                "mf_multi_enemy_8": mf_multi_arr,
                "mf_combat_8": mf_combat_arr,
                "mf_mask_8": [mf_mask_val] * m_ants,
            }
            rec: dict[str, Any] = {
                "k": [int(ep_id), int(seat), int(t)],
                "players": players,
                "map_id": map_id,
                "seat_label": seat_names.get(seat, f"seat_{seat}"),
                "n_ants": m_ants,
                "a": action_str,
                "aux": aux_payload,
            }
            if include_observations and obs is not None:
                rec["o"] = obs
                rec["m"] = cur_mem or {}
            records.append(rec)
            if need_obs_build:
                mem_by_seat[seat] = next_mem

    ep_stats = {
        "ep_id": int(ep_id),
        "map_id": map_id,
        "players": players,
        "reason": reason,
        "turns": total_steps,
        "rows_extracted": len(records),
        "ant_samples": ant_samples,
        "surv1_pos": surv1_pos,
        "combat8_pos": combat8_pos,
        "kd_pos": kd_pos_count,
        "kd_valid": kd_valid_count,
        "raze32_pos": raze32_pos,
        "raze32_unfiltered_pos": raze32_unfiltered_pos,
        "raze32_false_positive_flips": raze32_unfiltered_pos - raze32_pos,
        "mf_multi_pos": mf_multi_pos,
        "mf_combat_pos": mf_combat_pos,
        "mf_valid": mf_valid_count,
        "t04_active_razes": t04_active_count,
        "excluded_tail_credits": tail_credit_count,
    }
    return records, ep_stats


def _rate_summary(pos: int, total: int) -> dict[str, Any]:
    if total <= 0:
        return {"pos": 0, "total": 0, "pos_rate": "缺失", "neg_pos_ratio": "缺失"}
    neg = total - pos
    ratio = round(float(neg) / float(pos), 4) if pos > 0 else "缺失"
    return {
        "pos": int(pos),
        "total": int(total),
        "pos_rate": round(float(pos) / float(total), 6),
        "neg_pos_ratio": ratio,
    }


def _aggregate_ep_stats(stats_list: list[dict[str, Any]]) -> dict[str, Any]:
    ant_tot = sum(int(s["ant_samples"]) for s in stats_list)
    kd_valid = sum(int(s["kd_valid"]) for s in stats_list)
    mf_valid = sum(int(s["mf_valid"]) for s in stats_list)
    t04_act = sum(int(s["t04_active_razes"]) for s in stats_list)
    tail_ex = sum(int(s["excluded_tail_credits"]) for s in stats_list)
    r32_pos = sum(int(s["raze32_pos"]) for s in stats_list)
    r32_unf = sum(int(s["raze32_unfiltered_pos"]) for s in stats_list)
    return {
        "episodes": len(stats_list),
        "rows": sum(int(s["rows_extracted"]) for s in stats_list),
        "ant_samples": ant_tot,
        "t04_active_razes": t04_act,
        "excluded_lone_survivor_tail_credits": tail_ex,
        "raze32_false_positive_flips_prevented": r32_unf - r32_pos,
        "labels": {
            "surv_1": _rate_summary(sum(int(s["surv1_pos"]) for s in stats_list), ant_tot),
            "combat_contact_8": _rate_summary(sum(int(s["combat8_pos"]) for s in stats_list), ant_tot),
            "combat_kd_pos_8": _rate_summary(sum(int(s["kd_pos"]) for s in stats_list), kd_valid),
            "raze_32": _rate_summary(r32_pos, ant_tot),
            "mf_multi_enemy_8": {
                **_rate_summary(sum(int(s["mf_multi_pos"]) for s in stats_list), mf_valid),
                "study_control": "representation_only_study_control",
            },
            "mf_combat_8": {
                **_rate_summary(sum(int(s["mf_combat_pos"]) for s in stats_list), mf_valid),
                "study_control": "representation_only_study_control",
            },
        },
    }


def split_records_by_episode(records: list[dict[str, Any]], holdout: float = 0.2, seed: int = 20261227) -> tuple[list[int], list[int]]:
    # 沿用 bc.episode_split_indices 相同对局分组隔离规则，保证同一对局不同席位与回合永不跨集
    groups: dict[int, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        ep_id = int(rec["k"][0])
        groups[ep_id].append(idx)
    group_ids = list(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(group_ids)
    if holdout <= 0.0 or len(group_ids) <= 1:
        return [i for g in group_ids for i in groups[g]], []
    n_val = max(1, min(len(group_ids) - 1, int(round(len(group_ids) * holdout))))
    val_groups = group_ids[-n_val:]
    train_groups = group_ids[:-n_val]
    return [i for g in train_groups for i in groups[g]], [i for g in val_groups for i in groups[g]]


def audit_auxiliary_dataset(
    records: list[dict[str, Any]],
    ep_stats_list: list[dict[str, Any]],
    holdout: float = 0.2,
    seed: int = 20261227,
) -> dict[str, Any]:
    train_idx, val_idx = split_records_by_episode(records, holdout=holdout, seed=seed)
    train_eps = {int(records[i]["k"][0]) for i in train_idx}
    val_eps = {int(records[i]["k"][0]) for i in val_idx}
    overlap_eps = sorted(train_eps & val_eps)

    by_players: dict[str, list[dict[str, Any]]] = defaultdict(list)
    reasons_count: Counter[str] = Counter()
    for st in ep_stats_list:
        by_players[f"{int(st['players'])}p"].append(st)
        reasons_count[str(st["reason"])] += 1

    return {
        "overall": _aggregate_ep_stats(ep_stats_list),
        "by_players": {k: _aggregate_ep_stats(v) for k, v in sorted(by_players.items())},
        "end_reasons": dict(sorted(reasons_count.items())),
        "episode_split_audit": {
            "holdout_ratio": holdout,
            "seed": seed,
            "train_rows": len(train_idx),
            "val_rows": len(val_idx),
            "train_episodes": len(train_eps),
            "val_episodes": len(val_eps),
            "episode_overlap_count": len(overlap_eps),
            "zero_train_val_leakage": len(overlap_eps) == 0,
        },
        "head_metadata": AUX_HEAD_METADATA,
    }


def write_aux_jsonl_gz(
    out_path: Path,
    records: list[dict[str, Any]],
    header_extra: dict[str, Any] | None = None,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = {
        "kind": "aux-world-dataset",
        "engine_digest": EXPECTED_ENGINE_DIGEST,
        "teacher_remembers": True,
        "memory": [m.name for m in planes.MEMORY],
        "memory_mode": "where",
        "aux_heads": list(AUX_HEAD_NAMES),
        "aux_targets": list(AUX_TARGET_NAMES),
        "aux_head_metadata": AUX_HEAD_METADATA,
    }
    if header_extra:
        header.update(header_extra)
    with gzip.open(out_path, "wt", encoding="utf-8", compresslevel=1) as f:
        f.write(json.dumps(header, ensure_ascii=False) + "\n")
        for rec in records:
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")
    return out_path


class AuxWorldModelWrapper(nn.Module):
    # 在训练期挂载多时间尺度世界状态辅助预测头读取共享 trunk.features；导出前彻底剥离
    def __init__(
        self,
        policy_model: nn.Module,
        active_heads: tuple[str, ...] = ("surv_1", "combat_8", "raze_32"),
    ):
        super().__init__()
        for h in active_heads:
            if h not in AUX_HEAD_NAMES:
                raise ValueError(f"未知的辅助头名称 '{h}'，允许项: {AUX_HEAD_NAMES}")
        self.policy_model = policy_model
        trunk = getattr(policy_model, "trunk", policy_model)
        if not hasattr(trunk, "features") or not hasattr(trunk, "head") or not hasattr(trunk, "channels"):
            raise TypeError("policy_model.trunk 必须提供 channels、features 与 head")
        self.channels = int(trunk.channels)
        self.active_heads = tuple(active_heads)
        heads: dict[str, nn.Module] = {}
        for name in self.active_heads:
            out_ch = int(AUX_HEAD_METADATA[name]["channels"])
            heads[name] = nn.Conv2d(self.channels, out_ch, kernel_size=1)
        self.aux_heads = nn.ModuleDict(heads)

    def extract_features_and_policy(
        self,
        board: torch.Tensor,
        memory_in: torch.Tensor | None = None,
        arbitrate: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        do_arb = (not self.training) if arbitrate is None else bool(arbitrate)
        pm = self.policy_model
        if hasattr(pm, "step_memory_i8"):
            if memory_in is None:
                raise ValueError("GeodesicWavefrontMemory 需要传入 memory_in")
            mem_next = pm.step_memory_i8(board, memory_in)
            mem_in_trunk = torch.cat([mem_next[:, 0:2].float(), mem_next[:, 2:6].float() / 127.0], dim=1)
            f = pm.trunk.features(torch.cat([board.float(), mem_in_trunk], dim=1))
            logits = nets.apply_board_action_masks(pm.trunk.head(f), board)
            if do_arb:
                logits = nets.arbitrate_policy_logits(
                    logits,
                    board,
                    rounds=pm.arbitrate_rounds,
                    stay_detour_bias=pm.stay_detour_bias,
                )
            return f, logits, mem_next
        if getattr(pm, "memory_ports", False):
            if memory_in is None:
                raise ValueError("带记忆模型需要传入 memory_in")
            f = pm.trunk.features(torch.cat([board.float(), pm.read(memory_in)], dim=1))
            logits = pm.trunk.head(f)
            mem_next = pm.write(f, board, memory_in)
            return f, logits, mem_next
        f = pm.features(board.float())
        return f, pm.head(f), None

    def forward_aux(
        self,
        board: torch.Tensor,
        memory_in: torch.Tensor | None = None,
        arbitrate: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, torch.Tensor]]:
        f, logits, mem_next = self.extract_features_and_policy(board, memory_in=memory_in, arbitrate=arbitrate)
        aux_out = {name: self.aux_heads[name](f) for name in self.active_heads}
        return logits, mem_next, aux_out

    def forward(self, board: torch.Tensor, memory_in: torch.Tensor | None = None):
        if memory_in is None and not getattr(self.policy_model, "memory_ports", False):
            return self.policy_model(board)
        return self.policy_model(board, memory_in)

    def strip_for_export(self) -> nn.Module:
        return self.policy_model


def load_exp100_cal_policy(
    weights_path: Path,
    stay_detour_bias: float = 6.0,
    stay_logit_bias: float = -0.75,
    arbitrate_rounds: int = 3,
    device: str | torch.device = "cpu",
) -> nets.GeodesicWavefrontMemory:
    ckpt = torch.load(weights_path, map_location=device, weights_only=True)
    spec = dict(ckpt.get("spec") or EXP100_CAL_SPEC)
    if spec.get("arch") in ("trunk", "percell", "res_trunk"):
        spec.pop("stride", None)
    model = nets.build(spec, memory="wavefront")
    if not isinstance(model, nets.GeodesicWavefrontMemory):
        raise TypeError(f"预期 GeodesicWavefrontMemory，实际为 {type(model).__name__}")
    model.stay_detour_bias = float(stay_detour_bias)
    model.arbitrate_rounds = int(arbitrate_rounds)
    state_dict = ckpt["trunk"] if (isinstance(ckpt, dict) and "trunk" in ckpt) else ckpt
    model.load_state_dict(state_dict, strict=True)
    if stay_logit_bias != 0.0:
        with torch.no_grad():
            model.trunk.head.bias[4] += float(stay_logit_bias)
    return model.to(device)


def compute_binary_calibration_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_prob, dtype=np.float64).ravel()
    n = int(yt.size)
    if n == 0:
        return {
            "n": 0,
            "pos": 0,
            "pos_rate": "缺失",
            "auroc": "缺失",
            "brier": "缺失",
            "accuracy": "缺失",
            "balanced_accuracy": "缺失",
        }
    pos = int((yt >= 0.5).sum())
    neg = n - pos
    brier = float(np.mean((yp - yt) ** 2))
    pred = yp >= 0.5
    truth = yt >= 0.5
    acc = float(np.mean(pred == truth))

    if pos > 0 and neg > 0:
        # 基于平均秩处理并列分值的精确 Mann-Whitney U AUROC 计算
        order = np.argsort(yp, kind="mergesort")
        sorted_p = yp[order]
        sorted_y = truth[order]
        ranks = np.empty(n, dtype=np.float64)
        i = 0
        while i < n:
            j = i + 1
            while j < n and sorted_p[j] == sorted_p[i]:
                j += 1
            avg_rank = 0.5 * (i + j - 1) + 1.0
            ranks[i:j] = avg_rank
            i = j
        sum_pos_ranks = float(ranks[sorted_y].sum())
        auroc: float | str = round((sum_pos_ranks - pos * (pos + 1) / 2.0) / float(pos * neg), 6)
        tpr = float((pred & truth).sum()) / float(pos)
        tnr = float((~pred & ~truth).sum()) / float(neg)
        bal_acc: float | str = round(0.5 * (tpr + tnr), 6)
    else:
        auroc = "缺失"
        bal_acc = "缺失"

    return {
        "n": n,
        "pos": pos,
        "pos_rate": round(float(pos) / float(n), 6),
        "auroc": auroc,
        "brier": round(brier, 6),
        "accuracy": round(acc, 6),
        "balanced_accuracy": bal_acc,
    }


def _evaluate_tract_match_parity(
    onnx_path: Path,
    manifest_path: Path,
    wrapped_model: AuxWorldModelWrapper,
    stripped_model: nn.Module,
    map_spec: str,
    max_turns: int,
    seed: int,
    registry_path: Path,
    match_work_dir: Path | None = None,
) -> dict[str, Any]:
    work_dir = (match_work_dir or (onnx_path.parent / "_m75_match")).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    batch_path = work_dir / "batch.json"
    batch_doc = {
        "game": "ants",
        "vars": {"max_turns": int(max_turns)},
        "rows": [
            {
                "id": "m75_parity",
                "seed": int(seed),
                "map": map_spec,
                "seat_count": 2,
                "seats": [
                    {
                        "seat": 0,
                        "label": "candidate",
                        "weights": str(onnx_path.resolve()),
                        "manifest": str(manifest_path.resolve()),
                    },
                    {
                        "seat": 1,
                        "label": "mirror",
                        "weights": str(onnx_path.resolve()),
                        "manifest": str(manifest_path.resolve()),
                    },
                ],
            }
        ],
    }
    batch_path.write_text(json.dumps(batch_doc), encoding="utf-8")
    env = os.environ.copy()
    env["TINYBRAINS_REGISTRY"] = str(registry_path)
    subprocess.run(
        [export.cli(), str(batch_path), "--out", str(work_dir)],
        cwd=str(resolve_repo_root()),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    replay = json.loads((work_dir / "m75_parity.json").read_text(encoding="utf-8"))

    # 构造与 ONNX fp16 初始化器逐比特等价权重的 PyTorch 镜像实例，分离 fp16 舍入与计算图语义差异
    pt_fp16 = nets.build(EXP100_CAL_SPEC, memory="wavefront").eval()
    pt_fp16.load_state_dict(stripped_model.state_dict())
    pt_fp16.stay_detour_bias = float(getattr(stripped_model, "stay_detour_bias", 0.0))
    pt_fp16.arbitrate_rounds = int(getattr(stripped_model, "arbitrate_rounds", 3))
    with torch.no_grad():
        for p in pt_fp16.parameters():
            if p.is_floating_point():
                p.copy_(p.half().float())

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    wrapped_model.eval()
    stripped_model.eval()

    mem_wrap: torch.Tensor | None = None
    mem_fp16: torch.Tensor | None = None
    mem_ort: np.ndarray | None = None

    ant_decisions = 0
    wrap_vs_strip_max_diff = 0.0
    fp16_pt_ort_flips = 0
    ort_tract_flips = 0
    fp16_pt_tract_flips = 0
    fp32_pt_tract_flips = 0
    mem_diff_fp16_ort = 0
    mem_diff_fp32_ort = 0

    from .env import Env

    prev_reg = os.environ.get("TINYBRAINS_REGISTRY")
    os.environ["TINYBRAINS_REGISTRY"] = str(registry_path)
    try:
        with Env(waves=1, matches_per_wave=1, max_turns=max_turns, seed=seed, maps=map_spec) as game_env:
            step = game_env.reset()
            for delta in replay.get("deltas", ()):
                acts: list[str] = []
                for s in step.seats:
                    rec_a = str(delta["a"][s.seat])
                    if s.seat == 0:
                        obs = s.obs
                        h, w = int(obs["size"][0]), int(obs["size"][1])
                        b_np = planes.encode(obs)
                        b_t = torch.from_numpy(b_np)
                        if mem_wrap is None:
                            mem_wrap = torch.zeros((1, 6, h, w), dtype=torch.int8)
                            mem_fp16 = torch.zeros((1, 6, h, w), dtype=torch.int8)
                            mem_ort = np.zeros((1, 6, h, w), dtype=np.int8)
                        with torch.no_grad():
                            w_pol, mem_wrap_next, _ = wrapped_model.forward_aux(b_t, mem_wrap, arbitrate=True)
                            s_pol, mem_strip_next = stripped_model(b_t, mem_wrap)
                            f16_pol, mem_fp16 = pt_fp16(b_t, mem_fp16)
                        ort_pol, mem_ort = sess.run(None, {"board": b_np, "memory_in": mem_ort})

                        wrap_vs_strip_max_diff = max(
                            wrap_vs_strip_max_diff,
                            float((w_pol - s_pol).abs().max().item()),
                            float((mem_wrap_next.int() - mem_strip_next.int()).abs().max().item()),
                        )
                        mem_wrap = mem_wrap_next
                        mem_diff_fp16_ort += int(np.any(mem_fp16.numpy() != mem_ort))
                        mem_diff_fp32_ort += int(np.any(mem_wrap.numpy() != mem_ort))

                        mine = obs.get("mine", ())
                        if mine:
                            rr = np.array([p[0] for p in mine], dtype=np.int64)
                            cc = np.array([p[1] for p in mine], dtype=np.int64)
                            s_str = "".join(planes.MOVES[i] for i in s_pol.numpy()[0, :, rr, cc].argmax(axis=1))
                            f16_str = "".join(planes.MOVES[i] for i in f16_pol.numpy()[0, :, rr, cc].argmax(axis=1))
                            ort_str = "".join(planes.MOVES[i] for i in ort_pol[0, :, rr, cc].argmax(axis=1))
                            ant_decisions += len(mine)
                            fp16_pt_ort_flips += sum(x != y for x, y in zip(f16_str, ort_str))
                            ort_tract_flips += sum(x != y for x, y in zip(ort_str, rec_a))
                            fp16_pt_tract_flips += sum(x != y for x, y in zip(f16_str, rec_a))
                            fp32_pt_tract_flips += sum(x != y for x, y in zip(s_str, rec_a))
                    acts.append(rec_a)
                step = game_env.step(acts)
                if not step.seats:
                    break
    finally:
        if prev_reg is None:
            os.environ.pop("TINYBRAINS_REGISTRY", None)
        else:
            os.environ["TINYBRAINS_REGISTRY"] = prev_reg

    return {
        "map": map_spec,
        "seed": int(seed),
        "turns": len(replay.get("deltas", ())),
        "ant_decisions": ant_decisions,
        "wrapped_vs_stripped_max_abs_diff": wrap_vs_strip_max_diff,
        "fp16_matched_pytorch_vs_ort_flips": fp16_pt_ort_flips,
        "ort_vs_tract_flips": ort_tract_flips,
        "fp16_matched_pytorch_vs_tract_flips": fp16_pt_tract_flips,
        "fp32_pytorch_vs_tract_near_tie_flips": fp32_pt_tract_flips,
        "mem_i8_diff_fp16_pytorch_vs_ort": mem_diff_fp16_ort,
        "mem_i8_diff_fp32_pytorch_vs_ort": mem_diff_fp32_ort,
    }


def verify_stripped_export(
    wrapper: AuxWorldModelWrapper,
    out_dir: Path,
    reference_obs_path: Path,
    registry_path: Path,
    baseline_model_dir: Path | None = None,
    parity_map: str = "basic-tiny-2p",
    parity_turns: int = 80,
    seed: int = 20261227,
    memory_flat_bytes: int = 102_400,
    memory_cell_bytes: int = 1,
    method: str = "idea019_exp192: stripped AuxWorldModelWrapper verification",
    match_work_dir: Path | None = None,
) -> dict[str, Any]:
    out_dir = out_dir.resolve()
    stripped = wrapper.strip_for_export().eval()
    prev_reg = os.environ.get("TINYBRAINS_REGISTRY")
    os.environ["TINYBRAINS_REGISTRY"] = str(registry_path.resolve())
    try:
        metrics = export.export(
            stripped,
            "micro",
            out_dir,
            method=method,
            repro="python -m tools.run_idea019 exp192",
            memory_flat_bytes=memory_flat_bytes,
            memory_cell_bytes=memory_cell_bytes,
        )
    finally:
        if prev_reg is None:
            os.environ.pop("TINYBRAINS_REGISTRY", None)
        else:
            os.environ["TINYBRAINS_REGISTRY"] = prev_reg

    onnx_path = out_dir / "model.onnx"
    manifest_path = out_dir / "manifest.json"
    verdict = export.verdict(
        onnx_path,
        manifest_path,
        memory_flat_bytes=memory_flat_bytes,
        memory_cell_bytes=memory_cell_bytes,
    )

    # 检验剥离前后 PyTorch 策略分支与参考观测逐位一致（M74）
    ref_doc = json.loads(reference_obs_path.read_text(encoding="utf-8"))
    ref_obs = ref_doc["observations"] if isinstance(ref_doc, dict) else list(ref_doc)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess_stripped = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    sess_base = None
    if baseline_model_dir is not None and (baseline_model_dir / "model.onnx").exists():
        sess_base = ort.InferenceSession(
            str(baseline_model_dir / "model.onnx"),
            sess_options=so,
            providers=["CPUExecutionProvider"],
        )

    wrapper.eval()
    stripped.eval()
    ref_wrap_strip_max_diff = 0.0
    ref_stripped_vs_base_onnx_diff = 0.0 if sess_base is not None else "缺失"
    ref_action_flips = 0
    ref_mem_diffs = 0
    ref_ant_count = 0

    mem_by_size: dict[tuple[int, int], tuple[torch.Tensor, np.ndarray]] = {}
    for obs in ref_obs:
        h, w = int(obs["size"][0]), int(obs["size"][1])
        if (h, w) not in mem_by_size:
            mem_by_size[(h, w)] = (
                torch.zeros((1, 6, h, w), dtype=torch.int8),
                np.zeros((1, 6, h, w), dtype=np.int8),
            )
        pt_mem, ort_mem = mem_by_size[(h, w)]
        b_np = planes.encode(obs)
        b_t = torch.from_numpy(b_np)
        with torch.no_grad():
            w_pol, w_mem, _ = wrapper.forward_aux(b_t, pt_mem, arbitrate=True)
            s_pol, s_mem = stripped(b_t, pt_mem)
        ort_pol, ort_mem_next = sess_stripped.run(None, {"board": b_np, "memory_in": ort_mem})
        ref_wrap_strip_max_diff = max(
            ref_wrap_strip_max_diff,
            float((w_pol - s_pol).abs().max().item()),
            float((w_mem.int() - s_mem.int()).abs().max().item()),
        )
        if sess_base is not None:
            base_pol, base_mem_next = sess_base.run(None, {"board": b_np, "memory_in": ort_mem})
            ref_stripped_vs_base_onnx_diff = max(
                float(ref_stripped_vs_base_onnx_diff),
                float(np.max(np.abs(ort_pol - base_pol))),
                float(np.max(np.abs(ort_mem_next.astype(np.int32) - base_mem_next.astype(np.int32)))),
            )
        ref_mem_diffs += int(np.any(s_mem.numpy() != ort_mem_next))
        mine = obs.get("mine", ())
        if mine:
            rr = np.array([p[0] for p in mine], dtype=np.int64)
            cc = np.array([p[1] for p in mine], dtype=np.int64)
            pt_act = s_pol.numpy()[0, :, rr, cc].argmax(axis=1)
            ort_act = ort_pol[0, :, rr, cc].argmax(axis=1)
            ref_action_flips += int((pt_act != ort_act).sum())
            ref_ant_count += len(mine)
        mem_by_size[(h, w)] = (s_mem, ort_mem_next)

    match_parity = _evaluate_tract_match_parity(
        onnx_path=onnx_path,
        manifest_path=manifest_path,
        wrapped_model=wrapper,
        stripped_model=stripped,
        map_spec=parity_map,
        max_turns=parity_turns,
        seed=seed,
        registry_path=registry_path,
        match_work_dir=match_work_dir,
    )

    onnx_model = onnx.load(str(onnx_path))
    report = {
        "out_dir": str(out_dir),
        "ok": bool(verdict.get("ok")),
        "engine_digest": verdict.get("engine_digest"),
        "size_metric_bytes": int(verdict["size_metric_bytes"]),
        "artifact_bytes": int(verdict["artifact_bytes"]),
        "manifest_bytes": int(verdict["manifest_bytes"]),
        "nodes": int(verdict["graph"]["nodes"]),
        "params": int(verdict["graph"]["parameters"]),
        "opset": int(verdict["graph"]["opset"]),
        "operators": verdict["graph"]["operators"],
        "weights_hash": verdict.get("weights_hash"),
        "manifest_hash": verdict.get("manifest_hash"),
        "adapter_ops_max": int(verdict["ops_max"]),
        "infer_us_max": int(verdict["infer_us_max"]),
        "probe_median_ms": verdict.get("probe", {}).get("median_ms", "缺失"),
        "memory": verdict.get("memory"),
        "onnx_checker_node_count": len(onnx_model.graph.node),
        "m74": {
            "wrapped_vs_stripped_pytorch_max_abs_diff": ref_wrap_strip_max_diff,
            "stripped_onnx_vs_baseline_onnx_max_abs_diff": ref_stripped_vs_base_onnx_diff,
            "ref_observations_checked": len(ref_obs),
            "ref_ant_decisions": ref_ant_count,
            "ref_pt_vs_ort_action_flips": ref_action_flips,
            "ref_pt_vs_ort_mem_i8_diffs": ref_mem_diffs,
        },
        "m75": match_parity,
        "metrics_written": metrics,
    }
    return report


class AuxRows:
    # 继承 bc.Rows 的懒解析与按尺寸分批能力，同步提取辅助世界状态标签与掩码
    def __init__(self, path: Path):
        self.base = bc.Rows(path)
        self.header = self.base.header
        self.lines = self.base.lines
        self.sizes = self.base.sizes
        self.keys = self.base.keys
        self.sample_weights: np.ndarray | None = None
        self.wavefront_mem_zlib: list[bytes] | None = None
        self.wavefront_planes: int = 0

    def __len__(self) -> int:
        return len(self.lines)

    def parse(self, i: int) -> dict[str, Any]:
        return json.loads(self.lines[i])


def load_aux_rows(path: Path, spec: dict[str, Any] | None = None) -> AuxRows:
    rows = AuxRows(path)
    resolved_spec = dict(spec or EXP100_CAL_SPEC)
    if resolved_spec.get("arch") in ("trunk", "percell", "res_trunk"):
        resolved_spec.pop("stride", None)
    cpu_wf = nets.build(resolved_spec, memory="wavefront").eval()
    wf_planes = int(getattr(cpu_wf, "memory_planes", planes.WAVEFRONT_N_MEMORY))
    rows.wavefront_planes = wf_planes
    rows.wavefront_mem_zlib = bc.precompute_wavefront_memory(rows, cpu_wf.step_memory_i8, wf_planes)
    return rows


class StatefulONNXOpponent:
    # 针对 0/2/6 通道记忆 ONNX 对手的多席位、多对局隔离状态驱动器
    def __init__(self, model_dir: Path | str, name: str | None = None):
        mdir = Path(model_dir)
        onnx_path = mdir / "model.onnx" if mdir.is_dir() else mdir
        if not onnx_path.exists():
            raise FileNotFoundError(f"未找到对手 ONNX 模型文件: {onnx_path}")
        self.name = name or (mdir.name if mdir.is_dir() else onnx_path.stem)
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        inputs_by_name = {inp.name: inp for inp in self.session.get_inputs()}
        self.output_names = [out.name for out in self.session.get_outputs()]
        self.uses_memory = "memory_in" in inputs_by_name
        self.has_memory_output = "memory" in self.output_names
        if self.uses_memory:
            mem_shape = inputs_by_name["memory_in"].shape
            self.mem_channels = int(mem_shape[1])
        else:
            self.mem_channels = 0

    def init_memory(self, rows: int, cols: int) -> np.ndarray | None:
        if not self.uses_memory:
            return None
        return np.zeros((1, self.mem_channels, rows, cols), dtype=np.int8)

    def act(
        self,
        obs: dict[str, Any],
        memory_in: np.ndarray | None = None,
    ) -> tuple[str, np.ndarray | None]:
        rows, cols = int(obs["size"][0]), int(obs["size"][1])
        mine = obs.get("mine", [])
        feed: dict[str, np.ndarray] = {"board": planes.encode(obs)}
        if self.uses_memory:
            if memory_in is None or tuple(memory_in.shape) != (1, self.mem_channels, rows, cols):
                mem_arr = self.init_memory(rows, cols)
            else:
                mem_arr = memory_in
            assert mem_arr is not None
            feed["memory_in"] = mem_arr
        outputs = dict(zip(self.output_names, self.session.run(self.output_names, feed)))
        next_mem = outputs.get("memory") if self.has_memory_output else None
        if not mine:
            return "", next_mem
        policy = outputs["policy"]
        rr = np.array([r for r, c in mine], dtype=np.int64)
        cc = np.array([c for r, c in mine], dtype=np.int64)
        ant_logits = policy[0][:, rr, cc].T
        seat_moves = ant_logits.argmax(axis=-1)
        order_str = "".join(planes.MOVES[int(a)] for a in seat_moves)
        return order_str, next_mem


def collect_aux_dataset_from_env(
    out_path: Path,
    map_paths: list[Path],
    target_rows: int = 2000,
    waves: int = 1,
    matches_per_wave: int = 4,
    max_turns: int = 300,
    seed: int = 20261227,
    hill_lead: int = 8,
    dist_dir: Path | None = None,
    exclude_map_ids: set[str] | None = None,
    opponent_model_dirs: list[Path] | None = None,
) -> dict[str, Any]:
    # 严禁将留出盲测棋盘或 live_season_maps 混入训练数据采集
    from .dagger import InformationAlignmentGate, build_teacher_by_name
    from .env import Env

    excluded = set(exclude_map_ids or ())
    map_by_id: dict[str, dict[str, Any]] = {}
    usable_paths: list[Path] = []
    for mp in map_paths:
        m_doc = json.loads(Path(mp).read_text(encoding="utf-8"))
        mid = str(m_doc.get("id") or Path(mp).stem)
        if mid in excluded:
            continue
        map_by_id[mid] = m_doc
        usable_paths.append(Path(mp).resolve())
    if not usable_paths:
        raise ValueError("过滤留出棋盘后无可用训练棋盘")

    rng = random.Random(int(seed))
    rng.shuffle(usable_paths)

    teacher = build_teacher_by_name("tactical_v2", hill_lead=hill_lead)
    gate = InformationAlignmentGate(teacher, hill_lead=hill_lead)
    opp_drivers = [StatefulONNXOpponent(Path(d), name=Path(d).name) for d in (opponent_model_dirs or ())]

    collected_records: list[dict[str, Any]] = []
    ep_stats_list: list[dict[str, Any]] = []
    next_ep_id = 0
    round_idx = 0
    max_rounds = max(len(usable_paths) * 4, int(target_rows // 10) + 10)

    while len(collected_records) < target_rows and round_idx < max_rounds:
        round_idx += 1
        pick_map = usable_paths[(round_idx - 1) % len(usable_paths)]
        map_doc = map_by_id[str(json.loads(pick_map.read_text(encoding="utf-8")).get("id") or pick_map.stem)]
        p_cnt = int(map_doc.get("players", 2))
        deltas_by_ep: dict[int, list[dict[str, Any]]] = defaultdict(list)
        started_from_zero: set[int] = set()
        focal_seat_by_ep: dict[int, int] = {}
        seat_opp_by_ep: dict[tuple[int, int], StatefulONNXOpponent] = {}
        opp_mem_by_seat: dict[tuple[int, int], np.ndarray | None] = {}
        mem_by_seat: dict[tuple[int, int], dict[str, Any] | None] = {}
        exp_by_seat: dict[tuple[int, int], np.ndarray | None] = {}
        teacher_actions: dict[tuple[int, int, int], str] = {}
        ended_in_wave = 0
        target_eps_per_wave = max(1, int(waves) * int(matches_per_wave))

        with Env(
            waves=waves,
            matches_per_wave=matches_per_wave,
            max_turns=max_turns,
            seed=int(seed) + round_idx * 101,
            maps=str(pick_map),
        ) as env:
            step = env.reset()
            while step.seats:
                actions: list[str] = []
                turn_cmds: dict[int, dict[int, str]] = defaultdict(dict)
                for s in step.seats:
                    if s.turn == 0:
                        started_from_zero.add(s.ep)
                    if s.ep not in focal_seat_by_ep:
                        focal_seat_by_ep[s.ep] = rng.randrange(p_cnt)
                        for other_s in range(p_cnt):
                            if other_s != focal_seat_by_ep[s.ep] and opp_drivers:
                                opp = rng.choice(opp_drivers)
                                seat_opp_by_ep[(s.ep, other_s)] = opp
                                opp_mem_by_seat[(s.ep, other_s)] = None
                    key = (s.ep, s.seat)
                    obs = s.obs

                    if s.seat == focal_seat_by_ep[s.ep] or key not in seat_opp_by_ep:
                        rows_h, cols_w = int(obs["size"][0]), int(obs["size"][1])
                        vis_mask = planes.Board(rows_h, cols_w).rle(obs["vis"]["rle"]).astype(bool)
                        prev_exp = exp_by_seat.get(key)
                        cur_exp = vis_mask if prev_exp is None else (prev_exp | vis_mask)
                        exp_by_seat[key] = cur_exp
                        cur_mem = mem_by_seat.get(key)
                        _, order_str = gate.label(obs, cur_mem, explored=cur_exp)
                        teacher_actions[(s.ep, s.seat, s.turn)] = order_str
                        mem_by_seat[key] = planes.remember(cur_mem, obs, mode="where")
                    else:
                        drv = seat_opp_by_ep[key]
                        order_str, next_opp_mem = drv.act(obs, opp_mem_by_seat.get(key))
                        opp_mem_by_seat[key] = next_opp_mem

                    actions.append(order_str)
                    turn_cmds[s.ep][s.seat] = order_str

                for ep_k, seat_cmds in turn_cmds.items():
                    t_cur = len(deltas_by_ep[ep_k])
                    deltas_by_ep[ep_k].append({"t": t_cur, "a": [seat_cmds.get(i, "") for i in range(p_cnt)]})

                step = env.step(actions)
                for e in step.ended:
                    ended_in_wave += 1
                    f_seat = focal_seat_by_ep.pop(e.ep, None)
                    ep_deltas = deltas_by_ep.pop(e.ep, [])
                    for seat_i in range(p_cnt):
                        seat_opp_by_ep.pop((e.ep, seat_i), None)
                        opp_mem_by_seat.pop((e.ep, seat_i), None)
                        mem_by_seat.pop((e.ep, seat_i), None)
                        exp_by_seat.pop((e.ep, seat_i), None)
                    if e.ep not in started_from_zero or f_seat is None:
                        continue
                    replay_doc = {
                        "seed": int(e.seed),
                        "max_turns": int(max_turns),
                        "turns": int(e.turns),
                        "map_id": str(e.map_id),
                        "map": map_doc,
                        "reason": str(e.reason),
                        "engine_ranks": list(e.ranks),
                        "scores": list(e.scores),
                        "deltas": ep_deltas,
                    }
                    frames = decode_single_replay_dict(replay_doc, dist_dir=dist_dir)
                    recs, st = extract_episode_aux_records(
                        replay_doc,
                        frames,
                        ep_id=next_ep_id,
                        seats_filter={f_seat},
                        include_observations=True,
                        memory_mode="where",
                    )
                    for rec in recs:
                        t_turn = int(rec["k"][2])
                        t_seat = int(rec["k"][1])
                        t_act = teacher_actions.pop((e.ep, t_seat, t_turn), None)
                        if t_act is not None:
                            rec["a"] = t_act
                    collected_records.extend(recs)
                    ep_stats_list.append(st)
                    next_ep_id += 1
                if len(collected_records) >= target_rows or ended_in_wave >= target_eps_per_wave:
                    break

    write_aux_jsonl_gz(
        out_path,
        collected_records,
        header_extra={
            "teacher_type": "tactical_v2",
            "hill_lead": int(hill_lead),
            "maps": sorted(map_by_id.keys()),
            "excluded_maps_count": len(excluded),
        },
    )
    audit = audit_auxiliary_dataset(collected_records, ep_stats_list, holdout=0.2, seed=int(seed))
    stats_path = out_path.with_suffix("").with_suffix(".stats.json")
    stats_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return audit


def _prepare_aux_batch(
    rows: AuxRows,
    batch: list[int],
    board_balance: str = "sqrt",
) -> tuple[torch.Tensor, ...]:
    parsed = [rows.parse(i) for i in batch]
    boards = np.concatenate([planes.encode(r["o"]) for r in parsed], axis=0)
    if rows.wavefront_mem_zlib is None:
        raise RuntimeError("AuxRows 必须先预计算 wavefront_mem_zlib")
    mem_list = []
    c_mem = int(rows.wavefront_planes)
    for idx, r in zip(batch, parsed):
        h, w = int(r["o"]["size"][0]), int(r["o"]["size"][1])
        raw = zlib.decompress(rows.wavefront_mem_zlib[idx])
        mem_list.append(np.frombuffer(raw, dtype=np.int8).reshape(1, c_mem, h, w).copy())
    mem_np = np.concatenate(mem_list, axis=0)

    b_idx: list[int] = []
    rr: list[int] = []
    cc: list[int] = []
    yy: list[int] = []
    ww: list[float] = []
    aux_y: list[list[float]] = []
    aux_m: list[list[float]] = []

    for i, (idx, r) in enumerate(zip(batch, parsed)):
        mine = r["o"]["mine"]
        n_ants = len(mine)
        row_w = float(rows.sample_weights[idx]) if rows.sample_weights is not None else 1.0
        if board_balance == "sqrt" and n_ants > 0:
            ant_w = row_w / math.sqrt(float(n_ants))
        elif board_balance == "inv" and n_ants > 0:
            ant_w = row_w / float(n_ants)
        else:
            ant_w = row_w

        ax = r["aux"]
        s1 = ax["surv_1"]
        c8 = ax["combat_contact_8"]
        kd8 = ax["combat_kd_pos_8"]
        kdm8 = ax["combat_kd_mask_8"]
        r32 = ax["raze_32"]
        mfm8 = ax["mf_multi_enemy_8"]
        mfc8 = ax["mf_combat_8"]
        mfmk8 = ax["mf_mask_8"]

        for j, ((row_p, col_p), ch) in enumerate(zip(mine, r["a"])):
            b_idx.append(i)
            rr.append(int(row_p))
            cc.append(int(col_p))
            yy.append(bc.MOVE_INDEX.get(ch, bc.MOVE_INDEX["-"]))
            ww.append(ant_w)
            aux_y.append([
                float(s1[j]),
                float(c8[j]),
                float(kd8[j]),
                float(r32[j]),
                float(mfm8[j]),
                float(mfc8[j]),
            ])
            aux_m.append([
                1.0,
                1.0,
                float(kdm8[j]),
                1.0,
                float(mfmk8[j]),
                float(mfmk8[j]),
            ])

    return (
        torch.from_numpy(boards),
        torch.from_numpy(mem_np),
        torch.asarray(b_idx, dtype=torch.int64),
        torch.asarray(rr, dtype=torch.int64),
        torch.asarray(cc, dtype=torch.int64),
        torch.asarray(yy, dtype=torch.int64),
        torch.asarray(ww, dtype=torch.float32),
        torch.asarray(aux_y, dtype=torch.float32),
        torch.asarray(aux_m, dtype=torch.float32),
    )


def compute_aux_loss(
    aux_outputs: dict[str, torch.Tensor],
    b_idx: torch.Tensor,
    r_idx: torch.Tensor,
    c_idx: torch.Tensor,
    aux_targets: torch.Tensor,
    aux_masks: torch.Tensor,
    ant_weights: torch.Tensor,
    head_weights: dict[str, float] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    hw = head_weights or DEFAULT_HEAD_WEIGHTS
    total_aux = torch.zeros((), device=aux_targets.device, dtype=torch.float32)
    per_head: dict[str, float] = {}
    for name, logits_map in aux_outputs.items():
        lo, hi = AUX_HEAD_CHANNEL_SLICES[name]
        pred_ant = logits_map[b_idx, :, r_idx, c_idx].float()
        tgt = aux_targets[:, lo:hi].float()
        msk = aux_masks[:, lo:hi].float() * ant_weights.unsqueeze(-1).float()
        denom = msk.sum()
        if float(denom.item()) <= 1e-12:
            per_head[name] = 0.0
            continue
        bce = F.binary_cross_entropy_with_logits(pred_ant, tgt, reduction="none")
        head_loss = (bce * msk).sum() / denom
        w = float(hw.get(name, 0.25))
        total_aux = total_aux + w * head_loss
        per_head[name] = float(head_loss.detach().item())
    return total_aux, per_head


def _run_aux_epoch(
    wrapper: AuxWorldModelWrapper,
    rows: AuxRows,
    chunks: list[list[int]],
    dev: torch.device,
    opt: torch.optim.Optimizer | None = None,
    sched: Any = None,
    ema: bc.ModelEMA | None = None,
    augment_d4: bool = True,
    aug_rng: random.Random | None = None,
    board_balance: str = "sqrt",
    head_weights: dict[str, float] | None = None,
    max_steps: int | None = None,
    steps_done: int = 0,
) -> dict[str, Any]:
    train = opt is not None
    wrapper.train(train)
    ce_loss_sum = 0.0
    ce_weight_sum = 0.0
    aux_loss_sum = 0.0
    batch_count = 0
    correct = 0
    seen = 0

    prob_buf: list[np.ndarray] = []
    targ_buf: list[np.ndarray] = []
    mask_buf: list[np.ndarray] = []

    for batch in chunks:
        if max_steps is not None and train and steps_done >= max_steps:
            break
        boards_c, mem_c, b_c, r_c, c_c, y_c, w_c, ay_c, am_c = _prepare_aux_batch(
            rows,
            batch,
            board_balance=board_balance,
        )
        if y_c.numel() == 0:
            continue
        boards = boards_c.to(dev)
        mem = mem_c.to(dev)
        b = b_c.to(dev)
        r = r_c.to(dev)
        c = c_c.to(dev)
        y = y_c.to(dev)
        w = w_c.to(dev)
        ay = ay_c.to(dev)
        am = am_c.to(dev)

        if train and augment_d4:
            op_idx = aug_rng.randrange(len(bc.D4_LABEL_MAPS)) if aug_rng is not None else random.randrange(len(bc.D4_LABEL_MAPS))
            boards, mem, r, c, y = bc.apply_d4_batch(boards, mem, r, c, y, op_idx)

        with torch.set_grad_enabled(train):
            # 训练与验证统一读取未经仲裁的 raw logits，保持梯度平滑与评估一致性
            policy, _, aux_out = wrapper.forward_aux(boards, mem, arbitrate=False)
            logits = bc.ant_logits(policy, b, r, c).float()
            per_ant_ce = F.cross_entropy(logits, y, reduction="none")
            ce_loss = (per_ant_ce * w).sum() / w.sum().clamp(min=1e-12)
            aux_loss, _ = compute_aux_loss(
                aux_out,
                b,
                r,
                c,
                ay,
                am,
                w,
                head_weights=head_weights,
            )
            loss = ce_loss + aux_loss
            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(wrapper.parameters(), 1.0)
                opt.step()
                steps_done += 1
                if sched is not None:
                    sched.step()
                if ema is not None:
                    ema.update(wrapper)

        ce_loss_sum += float((per_ant_ce.detach().double() * w.double()).sum().item())
        ce_weight_sum += float(w.double().sum().item())
        aux_loss_sum += float(aux_loss.detach().item())
        batch_count += 1
        correct += int((logits.argmax(1) == y).sum().item())
        seen += int(y.numel())

        if not train and wrapper.active_heads:
            # 收集每个辅助通道在活跃己方蚂蚁位置的校准概率
            full_probs = np.full((int(y.numel()), len(AUX_TARGET_NAMES)), np.nan, dtype=np.float32)
            for h_name, h_logits in aux_out.items():
                lo, hi = AUX_HEAD_CHANNEL_SLICES[h_name]
                p_vals = torch.sigmoid(h_logits[b, :, r, c].float()).detach().cpu().numpy()
                full_probs[:, lo:hi] = p_vals
            prob_buf.append(full_probs)
            targ_buf.append(ay.detach().cpu().numpy())
            mask_buf.append(am.detach().cpu().numpy())

    cal_metrics: dict[str, Any] = {}
    if not train and prob_buf:
        all_p = np.concatenate(prob_buf, axis=0)
        all_y = np.concatenate(targ_buf, axis=0)
        all_m = np.concatenate(mask_buf, axis=0)
        for ch_idx, t_name in enumerate(AUX_TARGET_NAMES):
            valid = (all_m[:, ch_idx] > 0.5) & np.isfinite(all_p[:, ch_idx])
            if int(valid.sum()) > 0:
                cal_metrics[t_name] = compute_binary_calibration_metrics(all_y[valid, ch_idx], all_p[valid, ch_idx])
            else:
                cal_metrics[t_name] = compute_binary_calibration_metrics(np.zeros(0), np.zeros(0))
    else:
        for t_name in AUX_TARGET_NAMES:
            cal_metrics[t_name] = "缺失"

    return {
        "ce_loss": ce_loss_sum / max(ce_weight_sum, 1e-12),
        "aux_loss": aux_loss_sum / max(batch_count, 1),
        "acc": float(correct) / max(seen, 1),
        "seen": seen,
        "steps_done": steps_done,
        "calibration": cal_metrics,
    }


def train_aux_variant(
    rows: AuxRows,
    train_idx: list[int],
    val_idx: list[int],
    variant: str,
    seed: int,
    out_dir: Path,
    epochs: int = 8,
    batch_size: int = 64,
    lr: float = 1e-3,
    ema_decay: float = 0.999,
    warmup_frac: float = 0.05,
    augment_d4: bool = True,
    board_balance: str = "sqrt",
    head_weights: dict[str, float] | None = None,
    init_weights: Path | None = None,
    max_steps: int | None = None,
    stay_detour_bias: float = 6.0,
    stay_logit_bias: float = 0.0,
    dev: torch.device | None = None,
) -> dict[str, Any]:
    if variant not in VARIANT_HEADS:
        raise ValueError(f"未知实验变体 '{variant}'，允许项: {sorted(VARIANT_HEADS)}")
    active_heads = VARIANT_HEADS[variant]
    use_dev = dev or bc.device()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 先按种子初始化策略骨干，再创建辅助头，确保各对照变体拥有逐比特相同的初始策略权重
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    policy_model = nets.build(EXP100_CAL_SPEC, memory="wavefront")
    policy_model.stay_detour_bias = float(stay_detour_bias)
    if init_weights is not None:
        ckpt = torch.load(init_weights, map_location="cpu", weights_only=True)
        sd = ckpt["trunk"] if (isinstance(ckpt, dict) and "trunk" in ckpt) else ckpt
        policy_model.load_state_dict(sd, strict=True)
    if stay_logit_bias != 0.0:
        with torch.no_grad():
            policy_model.trunk.head.bias[4] += float(stay_logit_bias)

    wrapper = AuxWorldModelWrapper(policy_model, active_heads=active_heads).to(use_dev)

    # 锁定所有变体的训练批次顺序与增强随机流完全一致
    batch_rng = random.Random(int(seed))
    aug_rng = random.Random(int(seed) + 1337)
    steps_per_epoch = max(1, len(bc.batches(rows, train_idx, batch_size, random.Random(int(seed)), shuffle=False)))
    total_steps = max_steps if max_steps is not None else max(1, steps_per_epoch * max(epochs, 1))
    warmup_steps = max(1, int(round(warmup_frac * total_steps))) if (warmup_frac > 0.0 and total_steps >= 10) else 0

    decay_params = [p for p in wrapper.parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for p in wrapper.parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 1e-4},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=float(lr),
    )

    def _lr_lambda(step_idx: int) -> float:
        if warmup_steps > 0 and step_idx < warmup_steps:
            return 0.05 + 0.95 * float(step_idx + 1) / float(warmup_steps)
        progress = min(1.0, float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    ema = bc.ModelEMA(wrapper, decay=ema_decay) if (ema_decay > 0.0) else None
    val_chunks = bc.batches(rows, val_idx, batch_size, random.Random(int(seed)), shuffle=False)

    best_val_ce = float("inf")
    best_summary: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    steps_done = 0
    train_samples_seen = 0

    for epoch in range(1, epochs + 1):
        if max_steps is not None and steps_done >= max_steps:
            break
        chunks = bc.batches(rows, train_idx, batch_size, batch_rng, shuffle=True)
        tr = _run_aux_epoch(
            wrapper,
            rows,
            chunks,
            use_dev,
            opt=opt,
            sched=sched,
            ema=ema,
            augment_d4=augment_d4,
            aug_rng=aug_rng,
            board_balance=board_balance,
            head_weights=head_weights,
            max_steps=max_steps,
            steps_done=steps_done,
        )
        steps_done = int(tr["steps_done"])
        train_samples_seen += int(tr["seen"])

        if ema is not None:
            with ema.average_scope(wrapper):
                va = _run_aux_epoch(
                    wrapper,
                    rows,
                    val_chunks,
                    use_dev,
                    opt=None,
                    augment_d4=False,
                    board_balance=board_balance,
                    head_weights=head_weights,
                )
        else:
            va = _run_aux_epoch(
                wrapper,
                rows,
                val_chunks,
                use_dev,
                opt=None,
                augment_d4=False,
                board_balance=board_balance,
                head_weights=head_weights,
            )

        ep_rec = {
            "epoch": epoch,
            "steps_done": steps_done,
            "train_ce": round(tr["ce_loss"], 6),
            "train_aux": round(tr["aux_loss"], 6),
            "train_acc": round(tr["acc"], 6),
            "val_ce": round(va["ce_loss"], 6),
            "val_aux": round(va["aux_loss"], 6),
            "val_acc": round(va["acc"], 6),
            "val_calibration": va["calibration"],
        }
        history.append(ep_rec)

        sel_metric = va["ce_loss"] if va["seen"] > 0 else tr["ce_loss"]
        if sel_metric < best_val_ce:
            best_val_ce = sel_metric
            best_summary = ep_rec
            if ema is not None:
                with ema.average_scope(wrapper):
                    stripped_sd = {k: v.detach().cpu() for k, v in wrapper.strip_for_export().state_dict().items()}
                    full_sd = {k: v.detach().cpu() for k, v in wrapper.state_dict().items()}
            else:
                stripped_sd = {k: v.detach().cpu() for k, v in wrapper.strip_for_export().state_dict().items()}
                full_sd = {k: v.detach().cpu() for k, v in wrapper.state_dict().items()}
            torch.save(
                {
                    "trunk": stripped_sd,
                    "wrapper": full_sd,
                    "class": "micro",
                    "arch": "res_trunk",
                    "spec": dict(EXP100_CAL_SPEC),
                    "memory": "wavefront",
                    "variant": variant,
                    "active_heads": list(active_heads),
                    "seed": int(seed),
                    "engine_digest": EXPECTED_ENGINE_DIGEST,
                },
                out_dir / "best.pt",
            )

    cal_best = best_summary.get("val_calibration") or {}
    m70 = {
        "surv_1": cal_best.get("surv_1", "缺失") if "surv_1" in active_heads else "缺失",
        "combat_contact_8": cal_best.get("combat_contact_8", "缺失") if "combat_8" in active_heads else "缺失",
        "combat_kd_pos_8": cal_best.get("combat_kd_pos_8", "缺失") if "combat_8" in active_heads else "缺失",
        "mf_multi_enemy_8": cal_best.get("mf_multi_enemy_8", "缺失") if "multifaction_8" in active_heads else "缺失",
        "mf_combat_8": cal_best.get("mf_combat_8", "缺失") if "multifaction_8" in active_heads else "缺失",
    }
    m71 = cal_best.get("raze_32", "缺失") if "raze_32" in active_heads else "缺失"

    summary = {
        "variant": variant,
        "active_heads": list(active_heads),
        "head_metadata": {h: AUX_HEAD_METADATA[h] for h in active_heads},
        "seed": int(seed),
        "device": use_dev.type,
        "train_rows": len(train_idx),
        "val_rows": len(val_idx),
        "train_ant_samples_total": train_samples_seen,
        "optimizer_steps": steps_done,
        "best_val_ce": round(best_val_ce, 6),
        "best_val_acc": best_summary.get("val_acc", "缺失"),
        "m70": m70,
        "m71": m71,
        "best_pt": str((out_dir / "best.pt").resolve()),
        "epochs": history,
    }
    (out_dir / "history.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def _connected_combat_components(
    frame_prev: dict[str, Any],
    frame_curr: dict[str, Any],
    rows: int,
    cols: int,
) -> list[dict[str, Any]]:
    # 基于回合内死亡与存活蚂蚁位置构建聚焦战斗连通分量，计算 M31-M34 局部兵力几何指标
    # 参战实体由死亡记录中的受害者与击杀者坐标集合界定
    deaths = [d for d in frame_curr.get("deaths", ()) if d.get("by")]
    if not deaths:
        return []

    participants: dict[tuple[int, int], tuple[int, int, int, int, bool]] = {}
    for d in deaths:
        vr, vc, vo, vid = [int(x) for x in d["ant"]]
        participants[(vo, vid)] = (vr, vc, vo, vid, True)
        for ka in d["by"]:
            kr, kc, ko, kid = [int(x) for x in ka]
            if (ko, kid) not in participants:
                participants[(ko, kid)] = (kr, kc, ko, kid, False)

    items = list(participants.values())
    n = len(items)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    for i in range(n):
        ri, ci, oi, _, _ = items[i]
        for j in range(i + 1, n):
            rj, cj, oj, _, _ = items[j]
            d2_val = torus_dist2(ri, ci, rj, cj, rows, cols)
            if oi != oj and d2_val <= ATTACK_RADIUS2:
                union(i, j)
            elif oi == oj and d2_val <= ISOLATED_DEATH_RADIUS2:
                union(i, j)

    groups: dict[int, list[tuple[int, int, int, int, bool]]] = defaultdict(list)
    for i, item in enumerate(items):
        groups[find(i)].append(item)

    comp_list: list[dict[str, Any]] = []
    for members in groups.values():
        counts_by_owner: Counter[int] = Counter()
        deaths_by_owner: Counter[int] = Counter()
        for _, _, own, _, died in members:
            counts_by_owner[own] += 1
            if died:
                deaths_by_owner[own] += 1
        comp_list.append(
            {
                "members": members,
                "counts_by_owner": counts_by_owner,
                "deaths_by_owner": deaths_by_owner,
            }
        )
    return comp_list


def analyze_combat_and_siege_metrics(
    replay: dict[str, Any],
    frames: list[dict[str, Any]],
) -> dict[str, Any]:
    sorted_frames, delta_by_turn = _index_frames_and_deltas(replay, frames)
    f0 = sorted_frames[0]
    rows, cols = int(f0["size"][0]), int(f0["size"][1])
    ranks = [int(r) for r in replay.get("engine_ranks", ())]
    scores = [int(s) for s in replay.get("scores", ())]
    num_seats = max(len(ranks), len(scores), int((replay.get("map") or {}).get("players", 0)))

    best_rank = min(ranks) if ranks else 1
    winners_count = sum(1 for r in ranks if r == best_rank)
    rank_denom = max(1, num_seats - 1)

    m11_active_razes = [0] * num_seats
    m14_tail_credits = [0] * num_seats
    combat_deaths = [0] * num_seats
    combat_kills = [0.0] * num_seats
    isolated_deaths = [0] * num_seats
    comps_total = [0] * num_seats
    comps_adv = [0] * num_seats
    focus_fire_multi = [0] * num_seats
    focus_fire_clean = [0] * num_seats
    formation_stats: list[dict[str, list[int]]] = [
        {"1v1": [0, 0], "2v1": [0, 0], "3v2": [0, 0]} for _ in range(num_seats)
    ]

    # 围攻状态追踪: (hill_row, hill_col, hill_owner, attacker_seat) -> 曾触发围攻回合记录
    active_siege_pairs: set[tuple[int, int, int, int]] = set()
    converted_siege_pairs: set[tuple[int, int, int, int]] = set()

    all_orders = [0] * num_seats
    hold_orders = [0] * num_seats
    own_hill_steps = [0] * num_seats
    own_hill_hold = [0] * num_seats

    for t in range(len(sorted_frames) - 1):
        f_prev = sorted_frames[t]
        f_curr = sorted_frames[t + 1]

        # 围攻进入监测：在敌方尚未被摧毁的蚁穴 5 格内出现己方蚂蚁
        standing_hills = [(int(h[0]), int(h[1]), int(h[2])) for h in f_prev.get("hills", ())]
        for a in f_prev.get("ants", ()):
            ar, ac, a_own, _ = [int(x) for x in a]
            for hr, hc, h_own in standing_hills:
                if h_own != a_own and torus_dist2(ar, ac, hr, hc, rows, cols) <= SIEGE_RADIUS2:
                    active_siege_pairs.add((hr, hc, h_own, a_own))

        act_r, tail_r = classify_frame_razings(f_curr)
        for rz in act_r:
            by_s = rz["by"]
            if 0 <= by_s < num_seats:
                m11_active_razes[by_s] += 1
            key = (rz["row"], rz["col"], rz["owner"], by_s)
            active_siege_pairs.add(key)
            converted_siege_pairs.add(key)
        for rz in tail_r:
            by_s = rz["by"]
            if 0 <= by_s < num_seats:
                m14_tail_credits[by_s] += 1

        # 战斗统计与 M31-M34
        for d in f_curr.get("deaths", ()):
            if not d.get("by"):
                continue
            vr, vc, v_own, _ = [int(x) for x in d["ant"]]
            if 0 <= v_own < num_seats:
                combat_deaths[v_own] += 1
                has_ally = any(
                    int(a[2]) == v_own
                    and (int(a[0]) != vr or int(a[1]) != vc)
                    and torus_dist2(vr, vc, int(a[0]), int(a[1]), rows, cols) <= ISOLATED_DEATH_RADIUS2
                    for a in f_prev.get("ants", ())
                )
                if not has_ally:
                    isolated_deaths[v_own] += 1
            killers = {int(ka[2]) for ka in d["by"] if int(ka[2]) != v_own}
            if killers:
                share = 1.0 / float(len(killers))
                for k_s in killers:
                    if 0 <= k_s < num_seats:
                        combat_kills[k_s] += share

        for comp in _connected_combat_components(f_prev, f_curr, rows, cols):
            c_own = comp["counts_by_owner"]
            d_own = comp["deaths_by_owner"]
            for s in c_own:
                if not (0 <= s < num_seats):
                    continue
                my_n = int(c_own[s])
                enemy_counts = [cnt for eo, cnt in c_own.items() if eo != s]
                if not enemy_counts:
                    continue
                max_enemy_n = max(enemy_counts)
                comps_total[s] += 1
                if my_n > max_enemy_n:
                    comps_adv[s] += 1
                if len(enemy_counts) == 1:
                    en_n = enemy_counts[0]
                    en_seat = next(eo for eo in c_own if eo != s)
                    en_died = int(d_own[en_seat])
                    my_died = int(d_own[s])
                    if (my_n, en_n) == (1, 1):
                        formation_stats[s]["1v1"][0] += en_died
                        formation_stats[s]["1v1"][1] += my_died
                    elif (my_n, en_n) == (2, 1):
                        formation_stats[s]["2v1"][0] += en_died
                        formation_stats[s]["2v1"][1] += my_died
                    elif (my_n, en_n) == (3, 2):
                        formation_stats[s]["3v2"][0] += en_died
                        formation_stats[s]["3v2"][1] += my_died
                if my_n >= 2:
                    total_en_died = sum(int(d_own[eo]) for eo in c_own if eo != s)
                    if total_en_died >= 1:
                        focus_fire_multi[s] += 1
                        if int(d_own[s]) == 0:
                            focus_fire_clean[s] += 1

        # HOLD 与己方蚁穴 HOLD
        delta = delta_by_turn.get(int(f_prev["turn"]))
        if delta is not None:
            own_hills_s = {s: set() for s in range(num_seats)}
            for h in f_prev.get("hills", ()):
                hs = int(h[2])
                if 0 <= hs < num_seats:
                    own_hills_s[hs].add((int(h[0]), int(h[1])))
            for s in range(num_seats):
                orders = str(delta["a"][s]) if s < len(delta["a"]) else ""
                my_ants = sorted(
                    [(int(a[0]), int(a[1]), int(a[3])) for a in f_prev.get("ants", ()) if int(a[2]) == s],
                    key=lambda item: (item[0] * cols + item[1], item[2]),
                )
                for idx_a, (ar, ac, _) in enumerate(my_ants):
                    ord_ch = orders[idx_a] if idx_a < len(orders) else "-"
                    all_orders[s] += 1
                    on_hill = (ar, ac) in own_hills_s[s]
                    if on_hill:
                        own_hill_steps[s] += 1
                    if ord_ch == "-":
                        hold_orders[s] += 1
                        if on_hill:
                            own_hill_hold[s] += 1

    seat_meta = {
        (int(s["seat"]) if "seat" in s and s["seat"] is not None else idx): s
        for idx, s in enumerate(replay.get("seats", ()))
    }
    per_seat: list[dict[str, Any]] = []
    for s in range(num_seats):
        my_rank = ranks[s] if s < len(ranks) else num_seats
        better = sum(1 for r in ranks if r > my_rank)
        tied = max(0, sum(1 for r in ranks if r == my_rank) - 1)
        rank_pct = (better + 0.5 * tied) / float(rank_denom) if num_seats > 1 else 1.0
        siege_tot = sum(1 for pair in active_siege_pairs if pair[3] == s)
        siege_conv = sum(1 for pair in converted_siege_pairs if pair[3] == s)
        sm = seat_meta.get(s, {})
        per_seat.append(
            {
                "seat": s,
                "label": str(sm.get("label") or f"seat_{s}"),
                "rank": my_rank,
                "rank_pct": rank_pct,
                "score": scores[s] if s < len(scores) else 0,
                "won": my_rank == best_rank and winners_count == 1,
                "m11_active_hill_razes": m11_active_razes[s],
                "m14_tail_credits": m14_tail_credits[s],
                "m16_siege_events": siege_tot,
                "m16_siege_conversions": siege_conv,
                "m16_siege_conversion_rate": round(siege_conv / float(siege_tot), 6) if siege_tot > 0 else "缺失",
                "combat_kills": round(combat_kills[s], 4),
                "combat_deaths": combat_deaths[s],
                "m13_kd_ratio": round(combat_kills[s] / float(combat_deaths[s]), 4) if combat_deaths[s] > 0 else "缺失",
                "m31_adv_components": comps_adv[s],
                "m31_total_components": comps_total[s],
                "m31_force_adv_ratio": round(comps_adv[s] / float(comps_total[s]), 6) if comps_total[s] > 0 else "缺失",
                "m32_isolated_deaths": isolated_deaths[s],
                "m32_isolated_loss_rate": round(isolated_deaths[s] / float(combat_deaths[s]), 6) if combat_deaths[s] > 0 else "缺失",
                "m33_formations": formation_stats[s],
                "m34_focus_clean": focus_fire_clean[s],
                "m34_focus_total": focus_fire_multi[s],
                "m34_focus_efficiency": round(focus_fire_clean[s] / float(focus_fire_multi[s]), 6) if focus_fire_multi[s] > 0 else "缺失",
                "hold_orders": hold_orders[s],
                "all_orders": all_orders[s],
                "hold_rate": round(hold_orders[s] / float(all_orders[s]), 6) if all_orders[s] > 0 else "缺失",
                "own_hill_hold": own_hill_hold[s],
                "own_hill_steps": own_hill_steps[s],
                "on_own_hill_hold_rate": round(own_hill_hold[s] / float(own_hill_steps[s]), 6) if own_hill_steps[s] > 0 else "缺失",
                "infer_us_max": int(sm["infer_us_max"]) if "infer_us_max" in sm and sm["infer_us_max"] is not None else "缺失",
                "strikes": int(sm.get("strikes", 0)),
                "forfeit": bool(sm.get("forfeit", False)),
            }
        )
    return {
        "match_id": str(replay.get("match_id") or "缺失"),
        "map_id": str(replay.get("map_id") or (replay.get("map") or {}).get("id") or "缺失"),
        "players": num_seats,
        "turns": len(sorted_frames) - 1,
        "reason": str(replay.get("reason") or "缺失"),
        "seats": per_seat,
    }


def bootstrap_paired_ci(
    cand_map_means: list[float],
    base_map_means: list[float],
    n_boot: int = 10_000,
    seed: int = 20261227,
) -> dict[str, Any]:
    if len(cand_map_means) != len(base_map_means) or not cand_map_means:
        return {"mean_delta_pp": "缺失", "ci95_pp": ["缺失", "缺失"], "n_clusters": 0}
    diffs = (np.asarray(cand_map_means, dtype=np.float64) - np.asarray(base_map_means, dtype=np.float64)) * 100.0
    n = int(diffs.size)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n_clusters": n,
        "n_boot": int(n_boot),
        "mean_delta_pp": round(float(diffs.mean()), 4),
        "ci95_pp": [round(float(lo), 4), round(float(hi), 4)],
    }


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, dict[str, Any]]:
    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(ordered)
    out: dict[str, dict[str, Any]] = {}
    running_max = 0.0
    for rank_idx, (name, p_val) in enumerate(ordered):
        adj = min(1.0, float(p_val) * float(m - rank_idx))
        running_max = max(running_max, adj)
        out[name] = {"raw_p": float(p_val), "adjusted_p": round(running_max, 6), "significant_0_05": running_max < 0.05}
    return out
