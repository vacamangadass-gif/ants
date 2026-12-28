# IDEA-013 群体交通流三阶遥测、基本图测绘、受控分流与开阔区采食负反馈模块。

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

from . import nets
from .collect import update_explored_from_obs
from .coordination import (
    FAR,
    compute_batch_torus_geodesics,
    compute_batch_torus_geodesics_multibucket,
    compute_corridor_width_grid,
)
from .env import Env, orders_from_indices
from .planes import (
    MOVES,
    VIEW_RADIUS2,
    WAVEFRONT_N_MEMORY,
    Board,
    encode,
    encode_memory,
    remember,
)
from .tactical_v2_teacher import (
    ATTACK_RADIUS2,
    DELTAS,
    HOLD,
    TacticalV2Teacher,
    _torus_dist2,
    _torus_manhattan,
)
from .teacher import TaskState, arbitrate_orders, compute_geodesic_potential_field, extract_exploration_frontier, known
from .telemetry import FieldMetadata, RejectionCode, SOURCE_FOOD_MEMORY, SOURCE_FOOD_VISIBLE, SOURCE_NONE, TelemetryRecord, evaluate_ant_telemetry

MISSING_VALUE = "缺失"
DENSITY_BIN_EDGES: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0001)
DENSITY_BIN_LABELS: tuple[str, ...] = (
    "[0.0,0.1)",
    "[0.1,0.2)",
    "[0.2,0.3)",
    "[0.3,0.4)",
    "[0.4,0.5)",
    "[0.5,0.6)",
    "[0.6,0.7)",
    "[0.7,0.8)",
    "[0.8,1.0]",
)
WIDTH_BUCKETS: tuple[str, ...] = ("width_1", "width_2", "width_3plus")


def _configure_cjk_matplotlib() -> None:
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = [
        "Noto Sans CJK SC",
        "WenQuanYi Zen Hei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def mask_to_rle(mask: np.ndarray) -> list[int]:
    """将二维布尔或整型掩码压缩为行优先 RLE 列表。"""
    flat = np.asarray(mask, dtype=np.uint8).ravel()
    if flat.size == 0:
        return []
    diffs = np.diff(flat)
    change_idx = np.flatnonzero(diffs != 0) + 1
    bounds = np.concatenate(([0], change_idx, [flat.size]))
    rle: list[int] = []
    for i in range(bounds.size - 1):
        s, e = int(bounds[i]), int(bounds[i + 1])
        rle.append(int(flat[s]))
        rle.append(int(e - s))
    return rle


def decode_replays_with_wasm(
    replay_paths: list[Path],
    dist_dir: Path,
    work_tmp_dir: Path,
    batch_size: int = 16,
) -> dict[str, list[dict[str, Any]]]:
    """调用官方 Wasm 解码器 dist/viz/engine.js 批量提取全部对局帧，严禁在脚本内重实现规则。"""
    engine_js = dist_dir / "viz" / "engine.js"
    if not engine_js.exists():
        raise FileNotFoundError(f"未找到官方 Wasm 回放解码器: {engine_js}")
    work_tmp_dir.mkdir(parents=True, exist_ok=True)
    decoder_mjs = work_tmp_dir / "_decode_batch.mjs"
    decoder_mjs.write_text(
        "import { allFrames } from "
        + json.dumps(engine_js.resolve().as_uri())
        + ";\n"
        + "import { readFileSync, writeFileSync } from 'node:fs';\n"
        + "const req = JSON.parse(readFileSync(process.argv[2], 'utf8'));\n"
        + "const lines = [];\n"
        + "for (const p of req.files) {\n"
        + "  const replay = JSON.parse(readFileSync(p, 'utf8'));\n"
        + "  lines.push(JSON.stringify({ file: p, frames: allFrames(replay) }));\n"
        + "}\n"
        + "writeFileSync(req.out, lines.join('\\n') + '\\n', 'utf8');\n",
        encoding="utf-8",
    )

    out_frames: dict[str, list[dict[str, Any]]] = {}
    for start in range(0, len(replay_paths), max(1, int(batch_size))):
        chunk = replay_paths[start : start + max(1, int(batch_size))]
        req_file = work_tmp_dir / f"_decode_req_{start}.json"
        res_file = work_tmp_dir / f"_decode_res_{start}.jsonl"
        req_file.write_text(
            json.dumps({"files": [str(p.resolve()) for p in chunk], "out": str(res_file.resolve())}),
            encoding="utf-8",
        )
        subprocess.run(["node", str(decoder_mjs), str(req_file)], check=True)
        for line in res_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            out_frames[item["file"]] = item["frames"]
        req_file.unlink(missing_ok=True)
        res_file.unlink(missing_ok=True)
    return out_frames


def reconstruct_seat_obs(
    frame: dict[str, Any],
    water_global: np.ndarray,
    known_mask: np.ndarray,
    seat: int,
    players: int,
) -> tuple[dict[str, Any], np.ndarray]:
    """根据 Wasm 回放帧、全局水域与本席位累积已知掩码精确重构 engine/src/observe.rs 同款观测。"""
    rows, cols = int(frame["size"][0]), int(frame["size"][1])
    b_helper = Board(rows, cols)
    ants_mine = sorted(
        [a for a in frame.get("ants", []) if int(a[2]) == seat],
        key=lambda a: (int(a[0]) * cols + int(a[1]), int(a[3])),
    )
    mine_coords = [[int(a[0]), int(a[1])] for a in ants_mine]
    mine_ids = [int(a[3]) for a in ants_mine]

    vis_mask = b_helper.dilate(b_helper.scatter(mine_coords), VIEW_RADIUS2).astype(bool)
    updated_known = known_mask | vis_mask

    foes = [
        [int(a[0]), int(a[1]), (int(a[2]) + players - seat) % players]
        for a in frame.get("ants", [])
        if int(a[2]) != seat and vis_mask[int(a[0]), int(a[1])]
    ]
    food = [
        [int(f[0]), int(f[1])]
        for f in frame.get("food", [])
        if vis_mask[int(f[0]), int(f[1])]
    ]
    hills = [
        [int(h[0]), int(h[1]), (int(h[2]) + players - seat) % players]
        for h in frame.get("hills", [])
        if vis_mask[int(h[0]), int(h[1])]
    ]

    obs = {
        "size": [rows, cols],
        "mine": mine_coords,
        "ids": mine_ids,
        "foes": foes,
        "food": food,
        "hills": hills,
        "water": {"rle": mask_to_rle(water_global & updated_known)},
        "vis": {"rle": mask_to_rle(vis_mask)},
    }
    return obs, updated_known


class IntentPredictor:
    """统一封装三阶遥测第一阶原始意图与第二阶仲裁还原的推理器。"""

    def __init__(self, label: str) -> None:
        self.label = label
        self.supports_raw_intent = False

    def reset_state(self) -> None:
        pass

    def clone_fresh(self) -> "IntentPredictor":
        return self

    def predict_turn(
        self, obs: dict[str, Any]
    ) -> tuple[list[int] | None, list[int] | None, list[int] | None]:
        """返回 `(unmasked_raw_actions, masked_raw_actions, arbitrated_actions)`。"""
        return None, None, None


class WavefrontIntentPredictor(IntentPredictor):
    """基于 PyTorch 权重重建 GeodesicWavefrontMemory 的原始意图与仲裁后指令。"""

    def __init__(
        self,
        label: str,
        ckpt_path: Path | None = None,
        stay_detour_bias: float = 6.0,
        stay_logit_bias: float = -0.75,
        arbitrate_rounds: int = 3,
        shared_model: nn.Module | None = None,
    ) -> None:
        super().__init__(label)
        torch.set_num_threads(1)
        if shared_model is not None:
            self.model = shared_model
        else:
            if ckpt_path is None:
                raise ValueError("ckpt_path 与 shared_model 不能同时为空")
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            self.model = nets.build(ckpt["spec"], memory="wavefront").eval()
            self.model.load_state_dict(ckpt["trunk"])
            self.model.stay_detour_bias = float(stay_detour_bias)
            self.model.arbitrate_rounds = int(arbitrate_rounds)
            if stay_logit_bias != 0.0:
                with torch.no_grad():
                    self.model.trunk.head.bias[4] += float(stay_logit_bias)
        self.mem: torch.Tensor | None = None
        self.supports_raw_intent = True

    def reset_state(self) -> None:
        self.mem = None

    def clone_fresh(self) -> "WavefrontIntentPredictor":
        return WavefrontIntentPredictor(label=self.label, shared_model=self.model)

    def predict_turn(
        self, obs: dict[str, Any]
    ) -> tuple[list[int] | None, list[int] | None, list[int] | None]:
        rows, cols = int(obs["size"][0]), int(obs["size"][1])
        mine = obs.get("mine", [])
        board_t = torch.from_numpy(encode(obs))
        if self.mem is None or tuple(self.mem.shape[2:]) != (rows, cols):
            self.mem = torch.zeros((1, WAVEFRONT_N_MEMORY, rows, cols), dtype=torch.int8)
        with torch.no_grad():
            mem_next = self.model.step_memory_i8(board_t, self.mem)
            mem_in_trunk = torch.cat([mem_next[:, 0:2].float(), mem_next[:, 2:6].float() / 127.0], dim=1)
            feats = self.model.trunk.features(torch.cat([board_t.float(), mem_in_trunk], dim=1))
            unmasked_logits = self.model.trunk.head(feats)
            masked_raw_logits = nets.apply_board_action_masks(unmasked_logits, board_t)
            arb_logits = nets.arbitrate_policy_logits(
                masked_raw_logits,
                board_t,
                rounds=self.model.arbitrate_rounds,
                stay_detour_bias=self.model.stay_detour_bias,
            )
            self.mem = mem_next
        if not mine:
            return [], [], []
        rr = torch.tensor([int(p[0]) for p in mine], dtype=torch.long)
        cc = torch.tensor([int(p[1]) for p in mine], dtype=torch.long)
        unmasked_acts = [int(x) for x in unmasked_logits[0, :, rr, cc].argmax(dim=0).tolist()]
        raw_acts = [int(x) for x in masked_raw_logits[0, :, rr, cc].argmax(dim=0).tolist()]
        arb_acts = [int(x) for x in arb_logits[0, :, rr, cc].argmax(dim=0).tolist()]
        return unmasked_acts, raw_acts, arb_acts


class UnmaskedWhereOnnxPredictor(IntentPredictor):
    """针对无图内掩码与仲裁层的 Where-memory ONNX 模型（如 exp085_fix），其输出即原始意图。"""

    def __init__(
        self,
        label: str,
        model_dir: Path | None = None,
        shared_sess: ort.InferenceSession | None = None,
    ) -> None:
        super().__init__(label)
        if shared_sess is not None:
            self.sess = shared_sess
        else:
            if model_dir is None:
                raise ValueError("model_dir 与 shared_sess 不能同时为空")
            so = ort.SessionOptions()
            so.intra_op_num_threads = 1
            so.inter_op_num_threads = 1
            self.sess = ort.InferenceSession(
                str((model_dir / "model.onnx").resolve()),
                sess_options=so,
                providers=["CPUExecutionProvider"],
            )
        self.mem_state: dict[str, Any] | None = None
        self.supports_raw_intent = True

    def reset_state(self) -> None:
        self.mem_state = None

    def clone_fresh(self) -> "UnmaskedWhereOnnxPredictor":
        return UnmaskedWhereOnnxPredictor(label=self.label, shared_sess=self.sess)

    def predict_turn(
        self, obs: dict[str, Any]
    ) -> tuple[list[int] | None, list[int] | None, list[int] | None]:
        rows, cols = int(obs["size"][0]), int(obs["size"][1])
        mine = obs.get("mine", [])
        board_np = encode(obs)
        mem_np = encode_memory(self.mem_state, (rows, cols))
        self.mem_state = remember(self.mem_state, obs, mode="where")
        logits, _ = self.sess.run(None, {"board": board_np, "memory_in": mem_np})
        if not mine:
            return [], [], []
        rr = np.asarray([int(p[0]) for p in mine], dtype=np.int64)
        cc = np.asarray([int(p[1]) for p in mine], dtype=np.int64)
        acts = [int(x) for x in logits[0][:, rr, cc].argmax(axis=0).tolist()]
        return acts, acts, acts


def build_default_predictors(project_root: Path) -> dict[str, IntentPredictor]:
    """构建 exp100_cal 与 exp085_fix 的三阶意图推理器。"""
    predictors: dict[str, IntentPredictor] = {}
    exp100_ckpt = project_root / "runs" / "exp100" / "k4" / "best.pt"
    if exp100_ckpt.exists():
        predictors["exp100_cal"] = WavefrontIntentPredictor(
            label="exp100_cal",
            ckpt_path=exp100_ckpt,
            stay_detour_bias=6.0,
            stay_logit_bias=-0.75,
            arbitrate_rounds=3,
        )
    exp085_dir = project_root / "models" / "exp085_fix"
    if (exp085_dir / "model.onnx").exists():
        predictors["exp085_fix"] = UnmaskedWhereOnnxPredictor(
            label="exp085_fix",
            model_dir=exp085_dir,
        )
    return predictors


def _init_density_bin_accumulators() -> dict[str, dict[str, dict[str, int]]]:
    out: dict[str, dict[str, dict[str, int]]] = {}
    for wb in (*WIDTH_BUCKETS, "all"):
        out[wb] = {}
        for lbl in DENSITY_BIN_LABELS:
            out[wb][lbl] = {
                "ant_steps": 0,
                "cell_turns": 0,
                "moved_ok": 0,
                "exec_hold": 0,
                "engine_blocked": 0,
                "raw_move_intents": 0,
                "arb_forced_hold": 0,
                "arb_diverted": 0,
                "collision_deaths": 0,
            }
    return out


def _density_bin_index(rho: float) -> int:
    for idx in range(len(DENSITY_BIN_LABELS)):
        if DENSITY_BIN_EDGES[idx] <= rho < DENSITY_BIN_EDGES[idx + 1]:
            return idx
    return len(DENSITY_BIN_LABELS) - 1


def _local_window_sums(grid: np.ndarray, radius: int = 2) -> np.ndarray:
    """在二维环面上高效计算 (2*radius+1)x(2*radius+1) 滑动窗口总和。"""
    acc_r = np.zeros_like(grid, dtype=np.int32)
    for dr in range(-radius, radius + 1):
        acc_r += np.roll(grid, dr, axis=0)
    acc_rc = np.zeros_like(acc_r, dtype=np.int32)
    for dc in range(-radius, radius + 1):
        acc_rc += np.roll(acc_r, dc, axis=1)
    return acc_rc


def _attribute_food_gathering_and_m55(
    obs: dict[str, Any],
    exec_orders_idx: list[int],
    frame_now: dict[str, Any],
    frame_next: dict[str, Any],
    passable_known: np.ndarray,
    rows: int,
    cols: int,
) -> tuple[int, int, int, int]:
    """统计本回合本席位真实采食数与 M55 食物扎堆浪费事件。"""
    # 1. 依据 engine/src/turn.rs:265-295 统计本回合实际被本席位采集的食物数
    food_now = {(int(f[0]), int(f[1])) for f in frame_now.get("food", [])}
    food_next = {(int(f[0]), int(f[1])) for f in frame_next.get("food", [])}
    vanished = food_now - food_next
    ants_next_by_pos: dict[tuple[int, int], int] = {}
    for a in frame_next.get("ants", []):
        ants_next_by_pos[(int(a[0]), int(a[1]))] = int(a[2])

    seat_gathered = 0
    if vanished and frame_now.get("ants"):
        # 仅当上一帧确实有本席位蚂蚁且下一帧在该消失食物 SPAWN_RADIUS2=1 内唯独出现己方蚂蚁时计入
        seat_idx = -1
        if obs["mine"]:
            mine_set = {(int(p[0]), int(p[1])) for p in obs["mine"]}
            for a in frame_now.get("ants", []):
                if (int(a[0]), int(a[1])) in mine_set:
                    seat_idx = int(a[2])
                    break
        if seat_idx >= 0:
            for fr, fc in vanished:
                claimants: set[int] = set()
                for dr, dc in ((0, 0), (-1, 0), (0, 1), (1, 0), (0, -1)):
                    pos = ((fr + dr) % rows, (fc + dc) % cols)
                    if pos in ants_next_by_pos:
                        claimants.add(ants_next_by_pos[pos])
                if claimants == {seat_idx}:
                    seat_gathered += 1

    # 2. M55 食物扎堆浪费统计：在局部 R <= 15 内向同一可见食物移动且非唯一最近追逐者
    mine = obs.get("mine", [])
    vis_foods = [(int(f[0]), int(f[1])) for f in obs.get("food", [])]
    if not mine or not vis_foods:
        return seat_gathered, 0, 0, 0

    food_chased: dict[int, list[tuple[int, int]]] = {}
    active_local_foods: set[int] = set()
    for i, (ar_raw, ac_raw) in enumerate(mine):
        ar, ac = int(ar_raw), int(ac_raw)
        act = int(exec_orders_idx[i])
        if act == HOLD:
            continue
        dr, dc = DELTAS[act]
        nr, nc = (ar + dr) % rows, (ac + dc) % cols
        best_f = -1
        best_d = 999
        for fi, (fr, fc) in enumerate(vis_foods):
            d_cur = _torus_manhattan((ar, ac), (fr, fc), rows, cols)
            if d_cur <= 15 and d_cur < best_d:
                best_d = d_cur
                best_f = fi
        if best_f >= 0:
            active_local_foods.add(best_f)
            fr, fc = vis_foods[best_f]
            d_next = _torus_manhattan((nr, nc), (fr, fc), rows, cols)
            if d_next < best_d:
                food_chased.setdefault(best_f, []).append((best_d, i))

    pileup_foods = 0
    redundant_chases = 0
    for fi, chasers in food_chased.items():
        if len(chasers) >= 2:
            pileup_foods += 1
            redundant_chases += len(chasers) - 1
    return seat_gathered, len(active_local_foods), pileup_foods, redundant_chases


def _compute_m58_turn_stats(
    mine_coords: list[list[int]],
    known_passable: np.ndarray,
    rows: int,
    cols: int,
    enemy_hills: list[tuple[int, int]],
    foes: list[tuple[int, int]],
) -> tuple[float | None, float, int, int]:
    """计算单回合 M58 最近邻格距、已探索域覆盖率与前线突击组集结比率。"""
    n_ants = len(mine_coords)
    passable_cnt = max(1, int(known_passable.sum()))
    if n_ants == 0:
        return None, 0.0, 0, 0

    arr = np.asarray(mine_coords, dtype=np.int32)
    b_helper = Board(rows, cols)
    cov_mask = b_helper.dilate(b_helper.scatter(mine_coords), 4).astype(bool) & known_passable
    spread_cov = float(cov_mask.sum()) / float(passable_cnt)

    if n_ants < 2:
        return None, spread_cov, 0, 0

    dr = np.abs(arr[:, 0:1] - arr[None, :, 0])
    dr = np.minimum(dr, rows - dr)
    dc = np.abs(arr[:, 1:2] - arr[None, :, 1])
    dc = np.minimum(dc, cols - dc)
    manhattan = dr + dc
    np.fill_diagonal(manhattan, 999999)
    nn_mean = float(manhattan.min(axis=1).mean())

    d2 = dr * dr + dc * dc
    np.fill_diagonal(d2, 999999)
    # 前线集结指标（对应 EXP-091C striker_massing_rate）：处于敌丘 <= 12 格或接敌 <= 6 格的蚂蚁中，
    # 在 d2 <= 10 格内拥有至少 1 名友军伴随的比例。
    frontline_total = 0
    frontline_massed = 0
    if enemy_hills or foes:
        for i in range(n_ants):
            ar, ac = int(arr[i, 0]), int(arr[i, 1])
            near_h = any(_torus_manhattan((ar, ac), h, rows, cols) <= 12 for h in enemy_hills)
            near_f = any(_torus_dist2(ar, ac, f[0], f[1], rows, cols) <= 36 for f in foes)
            if near_h or near_f:
                frontline_total += 1
                if int((d2[i] <= 10).sum()) >= 1:
                    frontline_massed += 1
    return nn_mean, spread_cov, frontline_total, frontline_massed


def analyze_replay_three_stage(
    replay: dict[str, Any],
    frames: list[dict[str, Any]],
    predictors_by_label: dict[str, IntentPredictor] | None = None,
    bypass_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """对单场对局执行意图-仲裁-引擎三阶交通流遥测与 M44-M47 / M55-M58 / M11-M14 统计。"""
    predictors = predictors_by_label or {}
    move_to_idx = {ch: i for i, ch in enumerate(MOVES)}
    rows = int(frames[0]["size"][0])
    cols = int(frames[0]["size"][1])
    water_global = Board(rows, cols).rle(frames[0]["water"]["rle"]).astype(bool)
    passable_global = ~water_global
    width_grid = compute_corridor_width_grid(water_global, use_cache=True)
    passable_win = _local_window_sums(passable_global.astype(np.int32), radius=2)

    raw_seats = sorted(
        [
            {
                "seat": int(s["seat"]) if s.get("seat") is not None else idx,
                "label": str(s.get("label") or f"seat_{idx}"),
            }
            for idx, s in enumerate(replay.get("seats", []))
        ],
        key=lambda item: item["seat"],
    )
    players = max(len(raw_seats), int((replay.get("map") or {}).get("players") or 0), len(replay.get("ranks", [])))
    deltas = replay.get("deltas") or []
    delta_by_t = {int(d.get("t", idx)): d for idx, d in enumerate(deltas) if d and "a" in d}

    known_by_seat = [np.zeros((rows, cols), dtype=bool) for _ in range(players)]
    pos_hist: dict[tuple[int, int], list[tuple[int, int]]] = {}
    seat_preds: dict[int, IntentPredictor | None] = {}
    for st in raw_seats:
        s_idx = st["seat"]
        lbl = st["label"]
        pred = predictors.get(lbl)
        if pred is not None:
            pred = pred.clone_fresh()
            pred.reset_state()
        seat_preds[s_idx] = pred

    # 预先按席位准备累计指标容器
    seat_acc: dict[int, dict[str, Any]] = {}
    for st in raw_seats:
        s_idx = st["seat"]
        has_raw = seat_preds.get(s_idx) is not None and seat_preds[s_idx].supports_raw_intent
        seat_acc[s_idx] = {
            "seat": s_idx,
            "label": st["label"],
            "has_raw_intent": has_raw,
            "all_orders": 0,
            "exec_move_orders": 0,
            "exec_hold_orders": 0,
            "engine_blocked_orders": 0,
            "on_own_hill_steps": 0,
            "on_own_hill_hold_orders": 0,
            "raw_move_intents": 0,
            "raw_hold_intents": 0,
            "raw_terrain_blocked": 0,
            "arb_forced_hold": 0,
            "arb_diverted": 0,
            "arb_rewrites": 0,
            "replay_exec_checked": 0,
            "replay_exec_matched": 0,
            "collision_ants": 0,
            "friendly_collision_ants": 0,
            "hostile_collision_ants": 0,
            "friendly_collision_turns": 0,
            "friendly_collision_squares": 0,
            "combat_deaths": 0,
            "combat_kills": 0.0,
            "osc2_eligible": 0,
            "osc2_steps": 0,
            "idle3_eligible": 0,
            "idle3_steps": 0,
            "corridor_narrow_cells": int(((width_grid >= 1) & (width_grid <= 2)).sum()),
            "corridor_narrow_ant_steps": 0,
            "corridor_narrow_advances": 0,
            "corridor_w1_ant_steps": 0,
            "corridor_w1_advances": 0,
            "corridor_w2_ant_steps": 0,
            "corridor_w2_advances": 0,
            "corridor_w3p_advances": 0,
            "food_gathered_total": 0,
            "food_gathered_first_100": 0,
            "m55_local_food_events": 0,
            "m55_pileup_food_events": 0,
            "m55_redundant_chases": 0,
            "m58_nn_dists": [],
            "m58_spread_covs": [],
            "frontline_total": 0,
            "frontline_massed": 0,
            "active_hill_razes": 0,
            "lone_survivor_credits": 0,
            "hills_lost": 0,
            "bypass_main_entries": 0,
            "bypass_alt_entries": 0,
            "density_bins": _init_density_bin_accumulators(),
        }

    reason = str(replay.get("reason") or "")
    ranks = list(replay.get("engine_ranks") or replay.get("ranks") or [])
    scores = list(replay.get("scores") or [])

    # 逐回合推进三阶诊断（t = 0 .. len(frames)-2）与死亡/摧毁事件统计（frame[t+1]）
    for t in range(len(frames)):
        f_cur = frames[t]
        for s_idx in range(players):
            for dr, dc in f_cur.get("discovered", [[] for _ in range(players)])[s_idx]:
                known_by_seat[s_idx][int(dr), int(dc)] = True

        # 统计 osc2 / idle3 轨迹（按 (owner, aid) 键控，防止跨席位 ant.id 碰撞）
        for a in f_cur.get("ants", []):
            r, c, owner, aid = int(a[0]), int(a[1]), int(a[2]), int(a[3])
            if owner not in seat_acc:
                continue
            hist = pos_hist.setdefault((owner, aid), [])
            hist.append((r, c))
            if len(hist) > 3:
                hist.pop(0)
            if len(hist) == 3:
                seat_acc[owner]["osc2_eligible"] += 1
                seat_acc[owner]["idle3_eligible"] += 1
                if hist[0] == hist[2] and hist[1] != hist[0]:
                    seat_acc[owner]["osc2_steps"] += 1
                if hist[0] == hist[1] == hist[2]:
                    seat_acc[owner]["idle3_steps"] += 1

        # 统计本帧事件（deaths, razed）
        if t > 0:
            ants_alive_coords = {(int(a[0]), int(a[1]), int(a[2])) for a in f_cur.get("ants", [])}
            col_cells: dict[tuple[int, int], list[int]] = {}
            for d in f_cur.get("deaths", []):
                ant_d = d["ant"]
                owner = int(ant_d[2])
                by_list = d.get("by") or []
                if not by_list:
                    if owner in seat_acc:
                        seat_acc[owner]["collision_ants"] += 1
                    col_cells.setdefault((int(ant_d[0]), int(ant_d[1])), []).append(owner)
                else:
                    if owner in seat_acc:
                        seat_acc[owner]["combat_deaths"] += 1
                    killers = {int(k[2]) for k in by_list if int(k[2]) != owner and int(k[2]) in seat_acc}
                    if killers:
                        share = 1.0 / float(len(killers))
                        for k_seat in killers:
                            seat_acc[k_seat]["combat_kills"] += share

            turns_friendly_hit: set[int] = set()
            for _cell, owners in col_cells.items():
                uniq = set(owners)
                if len(uniq) == 1:
                    s_owner = next(iter(uniq))
                    if s_owner in seat_acc:
                        seat_acc[s_owner]["friendly_collision_ants"] += len(owners)
                        seat_acc[s_owner]["friendly_collision_squares"] += 1
                        turns_friendly_hit.add(s_owner)
                else:
                    for s_owner in owners:
                        if s_owner in seat_acc:
                            seat_acc[s_owner]["hostile_collision_ants"] += 1
            for s_owner in turns_friendly_hit:
                seat_acc[s_owner]["friendly_collision_turns"] += 1

            for rz in f_cur.get("razed", []):
                rz_r, rz_c, rz_owner, rz_by = int(rz[0]), int(rz[1]), int(rz[2]), int(rz[3])
                if rz_owner in seat_acc:
                    seat_acc[rz_owner]["hills_lost"] += 1
                if rz_by in seat_acc and rz_by != rz_owner:
                    if (rz_r, rz_c, rz_by) in ants_alive_coords:
                        seat_acc[rz_by]["active_hill_razes"] += 1
                    else:
                        seat_acc[rz_by]["lone_survivor_credits"] += 1

        if t + 1 >= len(frames):
            continue

        f_next = frames[t + 1]
        turn_idx = int(f_cur.get("turn", t))
        delta = delta_by_t.get(turn_idx)
        if delta is None:
            continue

        next_pos_by_id: dict[tuple[int, int], tuple[int, int]] = {
            (int(a[2]), int(a[3])): (int(a[0]), int(a[1])) for a in f_next.get("ants", [])
        }
        death_by_id: dict[tuple[int, int], bool] = {}
        for d in f_next.get("deaths", []):
            ant_d = d["ant"]
            death_by_id[(int(ant_d[2]), int(ant_d[3]))] = not bool(d.get("by"))

        own_hills_by_seat: dict[int, set[tuple[int, int]]] = {s: set() for s in seat_acc}
        enemy_hills_by_seat: dict[int, list[tuple[int, int]]] = {s: [] for s in seat_acc}
        for h in f_cur.get("hills", []):
            hr, hc, ho = int(h[0]), int(h[1]), int(h[2])
            for s in seat_acc:
                if ho == s:
                    own_hills_by_seat[s].add((hr, hc))
                else:
                    enemy_hills_by_seat[s].append((hr, hc))

        for s_idx, acc in seat_acc.items():
            obs, known_by_seat[s_idx] = reconstruct_seat_obs(
                f_cur, water_global, known_by_seat[s_idx], s_idx, players
            )
            mine = obs["mine"]
            ids = obs["ids"]
            orders_str = str((delta.get("a") or [])[s_idx] if s_idx < len(delta.get("a") or []) else "")
            exec_idx = [move_to_idx.get(orders_str[i], HOLD) if i < len(orders_str) else HOLD for i in range(len(mine))]

            pred = seat_preds.get(s_idx)
            unmasked_acts: list[int] | None = None
            raw_acts: list[int] | None = None
            arb_acts: list[int] | None = None
            if pred is not None:
                unmasked_acts, raw_acts, arb_acts = pred.predict_turn(obs)

            # 计算 5x5 局部己方蚂蚁密度场（用于密度-通量基本图分桶）
            ant_grid = np.zeros((rows, cols), dtype=np.int32)
            for ar_raw, ac_raw in mine:
                ant_grid[int(ar_raw), int(ac_raw)] += 1
            ant_win = _local_window_sums(ant_grid, radius=2)
            rho_grid = ant_win.astype(np.float64) / np.maximum(1, passable_win).astype(np.float64)

            # 为当前回合内全宽度区间非零密度格累计 cell_turns（用于计算单位单元格通量）
            occupied_mask = ant_grid > 0
            for rr_c, cc_c in np.argwhere(occupied_mask):
                w_val = int(width_grid[rr_c, cc_c])
                wb = "width_1" if w_val == 1 else ("width_2" if w_val == 2 else "width_3plus")
                b_lbl = DENSITY_BIN_LABELS[_density_bin_index(float(rho_grid[rr_c, cc_c]))]
                acc["density_bins"][wb][b_lbl]["cell_turns"] += 1
                acc["density_bins"]["all"][b_lbl]["cell_turns"] += 1

            # 逐蚂蚁统计三阶流向与密度-通量状态
            has_bypass_corridor = bool(bypass_metadata and len(bypass_metadata.get("bypass_cells", ())) > 0)
            main_zone = set(tuple(p) for p in bypass_metadata.get("main_cells", ())) if has_bypass_corridor else set()
            alt_zone = set(tuple(p) for p in bypass_metadata.get("bypass_cells", ())) if has_bypass_corridor else set()

            for i, (ar_raw, ac_raw) in enumerate(mine):
                ar, ac = int(ar_raw), int(ac_raw)
                aid = int(ids[i])
                e_act = int(exec_idx[i])
                on_own = (ar, ac) in own_hills_by_seat[s_idx]
                acc["all_orders"] += 1
                if on_own:
                    acc["on_own_hill_steps"] += 1
                if e_act == HOLD:
                    acc["exec_hold_orders"] += 1
                    if on_own:
                        acc["on_own_hill_hold_orders"] += 1
                else:
                    acc["exec_move_orders"] += 1

                p_next = next_pos_by_id.get((s_idx, aid))
                moved_ok = (p_next is not None) and (p_next != (ar, ac))
                engine_blocked = (e_act != HOLD) and (p_next is not None) and (p_next == (ar, ac))
                if engine_blocked:
                    acc["engine_blocked_orders"] += 1
                died_collision = bool(death_by_id.get((s_idx, aid), False))

                if has_bypass_corridor and p_next is not None and p_next != (ar, ac):
                    if (ar, ac) not in main_zone and p_next in main_zone:
                        acc["bypass_main_entries"] += 1
                    if (ar, ac) not in alt_zone and p_next in alt_zone:
                        acc["bypass_alt_entries"] += 1

                # 第一阶原始意图对比
                r_act: int | None = None
                if raw_acts is not None and i < len(raw_acts):
                    r_act = int(raw_acts[i])
                    if r_act == HOLD:
                        acc["raw_hold_intents"] += 1
                    else:
                        acc["raw_move_intents"] += 1
                        if e_act == HOLD:
                            acc["arb_forced_hold"] += 1
                        elif e_act != r_act:
                            acc["arb_diverted"] += 1
                    if r_act != e_act:
                        acc["arb_rewrites"] += 1
                if unmasked_acts is not None and i < len(unmasked_acts):
                    u_act = int(unmasked_acts[i])
                    if u_act != HOLD and raw_acts is not None and int(raw_acts[i]) != u_act:
                        dr, dc = DELTAS[u_act]
                        nr, nc = (ar + dr) % rows, (ac + dc) % cols
                        if water_global[nr, nc] or any(int(f[0]) == nr and int(f[1]) == nc for f in obs["food"]):
                            acc["raw_terrain_blocked"] += 1
                if arb_acts is not None and i < len(arb_acts):
                    acc["replay_exec_checked"] += 1
                    if int(arb_acts[i]) == e_act:
                        acc["replay_exec_matched"] += 1

                # 走廊宽度与密度分桶统计
                w_val = int(width_grid[ar, ac])
                if w_val == 1:
                    wb = "width_1"
                    acc["corridor_w1_ant_steps"] += 1
                    acc["corridor_narrow_ant_steps"] += 1
                    if moved_ok:
                        acc["corridor_w1_advances"] += 1
                        acc["corridor_narrow_advances"] += 1
                elif w_val == 2:
                    wb = "width_2"
                    acc["corridor_w2_ant_steps"] += 1
                    acc["corridor_narrow_ant_steps"] += 1
                    if moved_ok:
                        acc["corridor_w2_advances"] += 1
                        acc["corridor_narrow_advances"] += 1
                else:
                    wb = "width_3plus"
                    if moved_ok:
                        acc["corridor_w3p_advances"] += 1

                b_lbl = DENSITY_BIN_LABELS[_density_bin_index(float(rho_grid[ar, ac]))]
                for bkt in (acc["density_bins"][wb][b_lbl], acc["density_bins"]["all"][b_lbl]):
                    bkt["ant_steps"] += 1
                    if moved_ok:
                        bkt["moved_ok"] += 1
                    if e_act == HOLD:
                        bkt["exec_hold"] += 1
                    if engine_blocked:
                        bkt["engine_blocked"] += 1
                    if died_collision:
                        bkt["collision_deaths"] += 1
                    if r_act is not None and r_act != HOLD:
                        bkt["raw_move_intents"] += 1
                        if e_act == HOLD:
                            bkt["arb_forced_hold"] += 1
                        elif e_act != r_act:
                            bkt["arb_diverted"] += 1

            # 统计本回合采食量与 M55 / M58
            known_passable = known_by_seat[s_idx] & passable_global
            g_cnt, loc_foods, pile_foods, red_chases = _attribute_food_gathering_and_m55(
                obs, exec_idx, f_cur, f_next, known_passable, rows, cols
            )
            acc["food_gathered_total"] += g_cnt
            if turn_idx < 100:
                acc["food_gathered_first_100"] += g_cnt
            acc["m55_local_food_events"] += loc_foods
            acc["m55_pileup_food_events"] += pile_foods
            acc["m55_redundant_chases"] += red_chases

            foes_coords = [(int(f[0]), int(f[1])) for f in obs["foes"]]
            nn_mean, spread_cov, ft_tot, ft_mass = _compute_m58_turn_stats(
                mine,
                known_passable,
                rows,
                cols,
                enemy_hills_by_seat[s_idx],
                foes_coords,
            )
            if nn_mean is not None:
                acc["m58_nn_dists"].append(nn_mean)
            acc["m58_spread_covs"].append(spread_cov)
            acc["frontline_total"] += ft_tot
            acc["frontline_massed"] += ft_mass

    turns = max(1, int(replay.get("turns") or (len(frames) - 1)))
    seat_summaries: list[dict[str, Any]] = []
    for s_idx, acc in sorted(seat_acc.items()):
        has_raw = bool(acc["has_raw_intent"])
        all_ord = max(1, acc["all_orders"])
        exec_mv = acc["exec_move_orders"]
        raw_mv = acc["raw_move_intents"]

        # 汇总 M44-M47
        narrow_cells = acc["corridor_narrow_cells"]
        m44_narrow_flux = (
            float(acc["corridor_narrow_advances"]) / float(turns)
            if narrow_cells > 0
            else MISSING_VALUE
        )
        m46_throughput_100 = (
            100.0 * float(acc["corridor_narrow_advances"]) / float(turns)
            if narrow_cells > 0
            else MISSING_VALUE
        )
        # 提取临界密度 M45（有效采样 >= 10 ant-steps 桶中的峰值通量密度）
        narrow_bins: dict[str, Any] = {}
        peak_flux_val = -1.0
        m45_crit_density: str | float = MISSING_VALUE
        for lbl in DENSITY_BIN_LABELS:
            d1 = acc["density_bins"]["width_1"][lbl]
            d2 = acc["density_bins"]["width_2"][lbl]
            steps_12 = d1["ant_steps"] + d2["ant_steps"]
            mv_12 = d1["moved_ok"] + d2["moved_ok"]
            ct_12 = d1["cell_turns"] + d2["cell_turns"]
            if steps_12 > 0:
                flux_per_ct = float(mv_12) / float(max(1, ct_12))
                narrow_bins[lbl] = {
                    "ant_steps": steps_12,
                    "moved_ok": mv_12,
                    "move_success_rate": round(float(mv_12) / float(steps_12), 6),
                    "flux_per_occupied_cell": round(flux_per_ct, 6),
                }
                if steps_12 >= 10 and flux_per_ct > peak_flux_val:
                    peak_flux_val = flux_per_ct
                    m45_crit_density = lbl
            else:
                narrow_bins[lbl] = MISSING_VALUE

        bypass_tot = acc["bypass_main_entries"] + acc["bypass_alt_entries"]
        has_bypass_cells = bool(bypass_metadata and len(bypass_metadata.get("bypass_cells", ())) > 0)
        m47_diversion = (
            round(float(acc["bypass_alt_entries"]) / float(bypass_tot), 6)
            if has_bypass_cells and bypass_tot > 0
            else MISSING_VALUE
        )

        # 三阶阻塞与停留核算（缺失原始意图时明确填 "缺失"）
        engine_blocked_rate = round(float(acc["engine_blocked_orders"]) / float(exec_mv), 6) if exec_mv > 0 else 0.0
        exec_hold_rate = round(float(acc["exec_hold_orders"]) / float(all_ord), 6)
        own_hill_hold_rate = (
            round(float(acc["on_own_hill_hold_orders"]) / float(acc["on_own_hill_steps"]), 6)
            if acc["on_own_hill_steps"] > 0
            else 0.0
        )

        if has_raw and raw_mv > 0:
            calibrated_blocked_rate: float | str = round(
                float(acc["arb_forced_hold"] + acc["engine_blocked_orders"]) / float(raw_mv),
                6,
            )
            arb_forced_hold_rate: float | str = round(float(acc["arb_forced_hold"]) / float(raw_mv), 6)
            arb_divert_rate: float | str = round(float(acc["arb_diverted"]) / float(raw_mv), 6)
            m38_rewrite_rate: float | str = round(float(acc["arb_rewrites"]) / float(all_ord), 6)
            raw_terrain_rate: float | str = round(float(acc["raw_terrain_blocked"]) / float(all_ord), 6)
        elif has_raw:
            calibrated_blocked_rate = 0.0
            arb_forced_hold_rate = 0.0
            arb_divert_rate = 0.0
            m38_rewrite_rate = 0.0
            raw_terrain_rate = 0.0
        else:
            calibrated_blocked_rate = MISSING_VALUE
            arb_forced_hold_rate = MISSING_VALUE
            arb_divert_rate = MISSING_VALUE
            m38_rewrite_rate = MISSING_VALUE
            raw_terrain_rate = MISSING_VALUE

        replay_exec_match = (
            round(float(acc["replay_exec_matched"]) / float(acc["replay_exec_checked"]), 6)
            if acc["replay_exec_checked"] > 0
            else MISSING_VALUE
        )

        # 胜负与名次
        my_rank = int(ranks[s_idx]) if s_idx < len(ranks) else 0
        better = sum(1 for r in ranks if int(r) > my_rank)
        tied = max(0, sum(1 for r in ranks if int(r) == my_rank) - 1)
        rank_pct = (better + 0.5 * tied) / float(max(1, len(ranks) - 1)) if len(ranks) > 1 else 1.0

        seat_summaries.append({
            "seat": s_idx,
            "label": acc["label"],
            "rank": my_rank if ranks else MISSING_VALUE,
            "rank_pct": round(rank_pct, 6) if ranks else MISSING_VALUE,
            "score": int(scores[s_idx]) if s_idx < len(scores) else MISSING_VALUE,
            "M11_active_hill_razes": acc["active_hill_razes"],
            "M14_lone_survivor_credits": acc["lone_survivor_credits"],
            "M12_hills_lost": acc["hills_lost"],
            "M13_kd_ratio": round(
                float(acc["combat_kills"]) / float(max(1, acc["combat_deaths"])), 4
            ) if acc["combat_deaths"] > 0 else round(float(acc["combat_kills"]), 4),
            "M35_friendly_collision_rate": round(float(acc["friendly_collision_ants"]) / float(all_ord), 6),
            "M35_friendly_collision_ants": acc["friendly_collision_ants"],
            "M35_friendly_collision_turns": acc["friendly_collision_turns"],
            "M35_friendly_collision_squares": acc["friendly_collision_squares"],
            "M36_engine_blocked_rate": engine_blocked_rate,
            "M36_calibrated_blocked_rate": calibrated_blocked_rate,
            "M36_arb_forced_hold_rate": arb_forced_hold_rate,
            "M36_arb_divert_rate": arb_divert_rate,
            "M36_exec_hold_rate": exec_hold_rate,
            "M36_raw_terrain_intent_rate": raw_terrain_rate,
            "M38_arb_rewrite_rate": m38_rewrite_rate,
            "M40_on_own_hill_hold_rate": own_hill_hold_rate,
            "M44_corridor_mean_flux": round(m44_narrow_flux, 6) if isinstance(m44_narrow_flux, float) else MISSING_VALUE,
            "M45_critical_jam_density_bin": m45_crit_density,
            "M46_chokepoint_throughput_100": round(m46_throughput_100, 4) if isinstance(m46_throughput_100, float) else MISSING_VALUE,
            "M47_bypass_diversion_ratio": m47_diversion,
            "M55_food_pileup_rate": (
                round(float(acc["m55_pileup_food_events"]) / float(acc["m55_local_food_events"]), 6)
                if acc["m55_local_food_events"] > 0
                else MISSING_VALUE
            ),
            "M55_redundant_chase_events": acc["m55_redundant_chases"],
            "M55_local_food_events": acc["m55_local_food_events"],
            "M56_food_per_100_turns": round(100.0 * float(acc["food_gathered_total"]) / float(turns), 4),
            "M56_early_100t_food": acc["food_gathered_first_100"],
            "M58_mean_nn_dist": (
                round(float(np.mean(acc["m58_nn_dists"])), 4) if acc["m58_nn_dists"] else MISSING_VALUE
            ),
            "M58_explored_spread_cov": (
                round(float(np.mean(acc["m58_spread_covs"])), 6) if acc["m58_spread_covs"] else MISSING_VALUE
            ),
            "M58_frontline_massing_rate": (
                round(float(acc["frontline_massed"]) / float(acc["frontline_total"]), 6)
                if acc["frontline_total"] > 0
                else MISSING_VALUE
            ),
            "M64_osc2_rate": (
                round(float(acc["osc2_steps"]) / float(acc["osc2_eligible"]), 6)
                if acc["osc2_eligible"] > 0
                else 0.0
            ),
            "M65_idle3_rate": (
                round(float(acc["idle3_steps"]) / float(acc["idle3_eligible"]), 6)
                if acc["idle3_eligible"] > 0
                else 0.0
            ),
            "replay_exec_match_rate": replay_exec_match,
            "narrow_density_bins": narrow_bins,
            "raw_counts": {
                "all_orders": acc["all_orders"],
                "exec_move_orders": acc["exec_move_orders"],
                "exec_hold_orders": acc["exec_hold_orders"],
                "engine_blocked_orders": acc["engine_blocked_orders"],
                "raw_move_intents": acc["raw_move_intents"] if has_raw else MISSING_VALUE,
                "arb_forced_hold": acc["arb_forced_hold"] if has_raw else MISSING_VALUE,
                "arb_diverted": acc["arb_diverted"] if has_raw else MISSING_VALUE,
                "corridor_narrow_cells": acc["corridor_narrow_cells"],
                "corridor_narrow_ant_steps": acc["corridor_narrow_ant_steps"],
                "corridor_narrow_advances": acc["corridor_narrow_advances"],
                "corridor_w1_ant_steps": acc["corridor_w1_ant_steps"],
                "corridor_w1_advances": acc["corridor_w1_advances"],
                "corridor_w2_ant_steps": acc["corridor_w2_ant_steps"],
                "corridor_w2_advances": acc["corridor_w2_advances"],
                "corridor_w3p_advances": acc["corridor_w3p_advances"],
                "food_gathered_total": acc["food_gathered_total"],
                "frontline_total": acc["frontline_total"],
                "frontline_massed": acc["frontline_massed"],
                "density_bins": acc["density_bins"],
            },
        })

    return {
        "match_id": str(replay.get("match_id") or ""),
        "map_id": str(replay.get("map_id") or (replay.get("map") or {}).get("id") or ""),
        "rows": rows,
        "cols": cols,
        "players": players,
        "seed": replay.get("seed", MISSING_VALUE),
        "turns": turns,
        "reason": reason,
        "seats": seat_summaries,
    }


def aggregate_three_stage_by_label(match_records: list[dict[str, Any]]) -> dict[str, Any]:
    """按参战模型标签汇总三阶遥测、密度-通量基本图分桶与分地图拆分。"""
    grouped: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for rec in match_records:
        for seat in rec["seats"]:
            grouped.setdefault(seat["label"], []).append((rec, seat))

    summary: dict[str, Any] = {}
    for label, items in sorted(grouped.items()):
        bins = _init_density_bin_accumulators()
        tot_all = 0
        tot_exec_mv = 0
        tot_exec_hold = 0
        tot_eng_blk = 0
        tot_raw_mv = 0
        tot_arb_hold = 0
        tot_arb_div = 0
        tot_col_ants = 0
        tot_col_turns = 0
        tot_col_sq = 0
        tot_narrow_adv = 0
        tot_narrow_steps = 0
        tot_w1_adv = 0
        tot_w1_steps = 0
        tot_w2_adv = 0
        tot_w2_steps = 0
        tot_turns_narrow = 0
        tot_turns_all = 0
        tot_food = 0
        tot_food_100 = 0
        tot_m55_loc = 0
        tot_m55_pile = 0
        tot_m55_red = 0
        tot_front_tot = 0
        tot_front_mass = 0
        tot_active_razes = 0
        tot_lone_razes = 0
        nn_vals: list[float] = []
        match_checked = 0
        match_ok = 0
        has_any_raw = False
        per_map_flux: dict[str, list[float]] = {}
        per_map_stalls: dict[str, int] = {}

        for rec, seat in items:
            rc = seat["raw_counts"]
            tot_all += int(rc["all_orders"])
            tot_exec_mv += int(rc["exec_move_orders"])
            tot_exec_hold += int(rc["exec_hold_orders"])
            tot_eng_blk += int(rc["engine_blocked_orders"])
            tot_col_ants += int(seat["M35_friendly_collision_ants"])
            tot_col_turns += int(seat["M35_friendly_collision_turns"])
            tot_col_sq += int(seat["M35_friendly_collision_squares"])
            tot_turns_all += int(rec["turns"])
            tot_food += int(rc["food_gathered_total"])
            tot_food_100 += int(seat["M56_early_100t_food"])
            tot_m55_loc += int(seat["M55_local_food_events"])
            tot_m55_pile += int(round(seat["M55_food_pileup_rate"] * seat["M55_local_food_events"])) if isinstance(seat["M55_food_pileup_rate"], float) else 0
            tot_m55_red += int(seat["M55_redundant_chase_events"])
            tot_front_tot += int(rc["frontline_total"])
            tot_front_mass += int(rc["frontline_massed"])
            tot_active_razes += int(seat["M11_active_hill_razes"])
            tot_lone_razes += int(seat["M14_lone_survivor_credits"])

            if isinstance(seat["M58_mean_nn_dist"], float):
                nn_vals.append(float(seat["M58_mean_nn_dist"]))
            if rc["raw_move_intents"] != MISSING_VALUE:
                has_any_raw = True
                tot_raw_mv += int(rc["raw_move_intents"])
                tot_arb_hold += int(rc["arb_forced_hold"])
                tot_arb_div += int(rc["arb_diverted"])
            if isinstance(seat["replay_exec_match_rate"], float):
                match_checked += int(rc["all_orders"])
                match_ok += int(round(seat["replay_exec_match_rate"] * rc["all_orders"]))

            if int(rc["corridor_narrow_cells"]) > 0:
                tot_turns_narrow += int(rec["turns"])
                tot_narrow_adv += int(rc["corridor_narrow_advances"])
                tot_narrow_steps += int(rc["corridor_narrow_ant_steps"])
                tot_w1_adv += int(rc["corridor_w1_advances"])
                tot_w1_steps += int(rc["corridor_w1_ant_steps"])
                tot_w2_adv += int(rc["corridor_w2_advances"])
                tot_w2_steps += int(rc["corridor_w2_ant_steps"])
                if isinstance(seat["M44_corridor_mean_flux"], float):
                    per_map_flux.setdefault(rec["map_id"], []).append(float(seat["M44_corridor_mean_flux"]))
            stall_events = int(rc["engine_blocked_orders"]) + (int(rc["arb_forced_hold"]) if rc["arb_forced_hold"] != MISSING_VALUE else 0)
            per_map_stalls[rec["map_id"]] = per_map_stalls.get(rec["map_id"], 0) + stall_events

            db_src = rc["density_bins"]
            for wb in (*WIDTH_BUCKETS, "all"):
                for lbl in DENSITY_BIN_LABELS:
                    for fk in bins[wb][lbl]:
                        bins[wb][lbl][fk] += int(db_src[wb][lbl][fk])

        fundamental_diagram: dict[str, dict[str, Any]] = {}
        crit_density_by_width: dict[str, str] = {}
        for wb in (*WIDTH_BUCKETS, "all"):
            fundamental_diagram[wb] = {}
            peak_flux = -1.0
            peak_lbl = MISSING_VALUE
            for lbl in DENSITY_BIN_LABELS:
                cell = bins[wb][lbl]
                steps = cell["ant_steps"]
                if steps == 0:
                    fundamental_diagram[wb][lbl] = MISSING_VALUE
                    continue
                ct = max(1, cell["cell_turns"])
                mv = cell["moved_ok"]
                flux_occ = float(mv) / float(ct)
                mv_rate = float(mv) / float(steps)
                r_mv = cell["raw_move_intents"]
                fundamental_diagram[wb][lbl] = {
                    "ant_steps": steps,
                    "cell_turns": cell["cell_turns"],
                    "moved_ok": mv,
                    "move_success_rate": round(mv_rate, 6),
                    "flux_per_occupied_cell": round(flux_occ, 6),
                    "exec_hold_rate": round(float(cell["exec_hold"]) / float(steps), 6),
                    "engine_blocked_rate": round(float(cell["engine_blocked"]) / float(steps), 6),
                    "arb_forced_hold_rate": round(float(cell["arb_forced_hold"]) / float(r_mv), 6) if (has_any_raw and r_mv > 0) else MISSING_VALUE,
                    "arb_divert_rate": round(float(cell["arb_diverted"]) / float(r_mv), 6) if (has_any_raw and r_mv > 0) else MISSING_VALUE,
                    "collision_death_rate": round(float(cell["collision_deaths"]) / float(steps), 6),
                }
                if steps >= 20 and flux_occ > peak_flux:
                    peak_flux = flux_occ
                    peak_lbl = lbl
            crit_density_by_width[wb] = peak_lbl

        # 也对 width_1 + width_2 合并统计窄通道 M45
        narrow_peak_flux = -1.0
        narrow_crit_lbl = MISSING_VALUE
        for lbl in DENSITY_BIN_LABELS:
            c1 = bins["width_1"][lbl]
            c2 = bins["width_2"][lbl]
            s12 = c1["ant_steps"] + c2["ant_steps"]
            ct12 = c1["cell_turns"] + c2["cell_turns"]
            mv12 = c1["moved_ok"] + c2["moved_ok"]
            if s12 >= 20:
                f12 = float(mv12) / float(max(1, ct12))
                if f12 > narrow_peak_flux:
                    narrow_peak_flux = f12
                    narrow_crit_lbl = lbl

        summary[label] = {
            "matches_count": len(items),
            "maps_count": len({rec["map_id"] for rec, _ in items}),
            "all_orders": tot_all,
            "exec_move_orders": tot_exec_mv,
            "M11_active_hill_razes": tot_active_razes,
            "M14_lone_survivor_credits": tot_lone_razes,
            "M35_friendly_collision_ants": tot_col_ants,
            "M35_friendly_collision_turns": tot_col_turns,
            "M35_friendly_collision_squares": tot_col_sq,
            "M35_friendly_collision_rate": round(float(tot_col_ants) / float(max(1, tot_all)), 6),
            "M36_engine_blocked_rate": round(float(tot_eng_blk) / float(max(1, tot_exec_mv)), 6),
            "M36_exec_hold_rate": round(float(tot_exec_hold) / float(max(1, tot_all)), 6),
            "M36_raw_move_intents": tot_raw_mv if has_any_raw else MISSING_VALUE,
            "M36_arb_forced_hold_rate": round(float(tot_arb_hold) / float(tot_raw_mv), 6) if (has_any_raw and tot_raw_mv > 0) else MISSING_VALUE,
            "M36_arb_divert_rate": round(float(tot_arb_div) / float(tot_raw_mv), 6) if (has_any_raw and tot_raw_mv > 0) else MISSING_VALUE,
            "M36_calibrated_blocked_rate": (
                round(float(tot_arb_hold + tot_eng_blk) / float(tot_raw_mv), 6)
                if (has_any_raw and tot_raw_mv > 0)
                else MISSING_VALUE
            ),
            "M44_narrow_corridor_mean_flux": (
                round(float(tot_narrow_adv) / float(tot_turns_narrow), 6)
                if tot_turns_narrow > 0
                else MISSING_VALUE
            ),
            "M44_narrow_advance_efficiency": (
                round(float(tot_narrow_adv) / float(tot_narrow_steps), 6)
                if tot_narrow_steps > 0
                else MISSING_VALUE
            ),
            "M44_width1_advance_efficiency": (
                round(float(tot_w1_adv) / float(tot_w1_steps), 6)
                if tot_w1_steps > 0
                else MISSING_VALUE
            ),
            "M44_width2_advance_efficiency": (
                round(float(tot_w2_adv) / float(tot_w2_steps), 6)
                if tot_w2_steps > 0
                else MISSING_VALUE
            ),
            "M45_critical_jam_density_narrow": narrow_crit_lbl,
            "M45_critical_jam_density_by_width": crit_density_by_width,
            "M46_chokepoint_throughput_100": (
                round(100.0 * float(tot_narrow_adv) / float(tot_turns_narrow), 4)
                if tot_turns_narrow > 0
                else MISSING_VALUE
            ),
            "M55_food_pileup_rate": (
                round(float(tot_m55_pile) / float(tot_m55_loc), 6) if tot_m55_loc > 0 else MISSING_VALUE
            ),
            "M55_redundant_chases": tot_m55_red,
            "M56_food_per_100_turns": round(100.0 * float(tot_food) / float(max(1, tot_turns_all)), 4),
            "M56_early_100t_food_mean": round(float(tot_food_100) / float(max(1, len(items))), 4),
            "M58_mean_nn_dist": round(float(np.mean(nn_vals)), 4) if nn_vals else MISSING_VALUE,
            "M58_frontline_massing_rate": (
                round(float(tot_front_mass) / float(tot_front_tot), 6) if tot_front_tot > 0 else MISSING_VALUE
            ),
            "replay_exec_match_rate": (
                round(float(match_ok) / float(match_checked), 6) if match_checked > 0 else MISSING_VALUE
            ),
            "top_stall_maps": sorted(per_map_stalls.items(), key=lambda kv: -kv[1])[:10],
            "fundamental_diagram": fundamental_diagram,
        }
    return summary


def plot_exp130_fundamental_diagram(agg_summary: dict[str, Any], out_png: Path) -> Path:
    """绘制 EXP-130 三阶交通遥测与局部密度-通量基本图（M44-M47）。"""
    _configure_cjk_matplotlib()
    labels_x = list(DENSITY_BIN_LABELS)
    x_mid = [0.05 + 0.1 * i for i in range(len(labels_x))]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), dpi=220)
    models = [m for m in ("exp100_cal", "exp085_fix") if m in agg_summary]
    if not models:
        models = sorted(agg_summary.keys())[:2]
    colors = {"exp100_cal": "#1f77b4", "exp085_fix": "#d62728"}

    # 子图 1: 窄通道 (width 1 & 2) 移动成功率随局部占格密度变化
    ax = axes[0]
    for m in models:
        fd = agg_summary[m]["fundamental_diagram"]
        for wb, ls, mk in (("width_1", "-", "o"), ("width_2", "--", "s")):
            xs, ys = [], []
            for xi, lbl in zip(x_mid, labels_x):
                cell = fd[wb][lbl]
                if isinstance(cell, dict) and cell["ant_steps"] >= 10:
                    xs.append(xi)
                    ys.append(cell["move_success_rate"] * 100.0)
            if xs:
                ax.plot(xs, ys, linestyle=ls, marker=mk, linewidth=2.0, color=colors.get(m, "#2ca02c"), label=f"{m} ({wb})")
    ax.set_title("窄通道有效前进成功率 vs 局部占格密度 (M44-M45)", fontsize=11, fontweight="bold")
    ax.set_xlabel("5x5 局部占格密度 (ants / passable_cells)")
    ax.set_ylabel("有效前进率 (%)")
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5)

    # 子图 2: 单位占有格净通量基本图（Fundamental Diagram）
    ax = axes[1]
    for m in models:
        fd = agg_summary[m]["fundamental_diagram"]
        for wb, ls, mk in (("width_1", "-", "o"), ("width_3plus", ":", "^")):
            xs, ys = [], []
            for xi, lbl in zip(x_mid, labels_x):
                cell = fd[wb][lbl]
                if isinstance(cell, dict) and cell["ant_steps"] >= 10:
                    xs.append(xi)
                    ys.append(cell["flux_per_occupied_cell"])
            if xs:
                ax.plot(xs, ys, linestyle=ls, marker=mk, linewidth=2.0, color=colors.get(m, "#2ca02c"), label=f"{m} ({wb})")
    ax.set_title("密度-通量基本图 (Fundamental Diagram, M44)", fontsize=11, fontweight="bold")
    ax.set_xlabel("5x5 局部占格密度 (ants / passable_cells)")
    ax.set_ylabel("每占有格每回合平均净通过人次")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5)

    # 子图 3: 三阶损耗拆解（揭露 blocked_rate=0.000% 盲区）
    ax = axes[2]
    x_pos = np.arange(len(models))
    width_bar = 0.22
    eng_blk = [
        agg_summary[m]["M36_engine_blocked_rate"] * 100.0
        if isinstance(agg_summary[m]["M36_engine_blocked_rate"], float)
        else 0.0
        for m in models
    ]
    arb_hold = [
        agg_summary[m]["M36_arb_forced_hold_rate"] * 100.0
        if isinstance(agg_summary[m]["M36_arb_forced_hold_rate"], float)
        else 0.0
        for m in models
    ]
    arb_div = [
        agg_summary[m]["M36_arb_divert_rate"] * 100.0
        if isinstance(agg_summary[m]["M36_arb_divert_rate"], float)
        else 0.0
        for m in models
    ]
    col_rate = [
        agg_summary[m]["M35_friendly_collision_rate"] * 100.0
        for m in models
    ]
    ax.bar(x_pos - 1.5 * width_bar, eng_blk, width_bar, label="引擎表面受阻率 (engine_blocked)")
    ax.bar(x_pos - 0.5 * width_bar, arb_hold, width_bar, label="仲裁强转 HOLD 率 (arb_forced_hold)")
    ax.bar(x_pos + 0.5 * width_bar, arb_div, width_bar, label="仲裁强制改道率 (arb_divert)")
    ax.bar(x_pos + 1.5 * width_bar, col_rate, width_bar, label="友军自撞率 (friendly_collision)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(models)
    ax.set_title("三阶阻塞损耗拆解（显影 0.000% 盲区）", fontsize=11, fontweight="bold")
    ax.set_ylabel("占原始移动意图/总行动比例 (%)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.0)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


# ==============================================================================
# 第二部分：局部交通流分型控制器（EXP-131 / EXP-132）
# ==============================================================================


class TrafficControlledTeacher(TacticalV2Teacher):
    """在 31x31 局部感受野内区分开阔区重复食物、可绕行分支与单入口瓶颈的交通流增强教师。"""

    VALID_MODES = (
        "no_control",
        "static_repulsion",
        "flux_diversion",
        "temporal_stagger",
        "duplicate_food_feedback",
        "adaptive_steam",
    )

    def __init__(
        self,
        traffic_mode: str = "adaptive_steam",
        hill_lead: int = 8,
        siege_guard_radius: int = 14,
        dup_food_alpha: float = 6.0,
        flux_alpha: float = 3.0,
        stagger_max_wait: int = 2,
        enable_duplicate_food_feedback: bool | None = None,
        enable_flux_diversion: bool | None = None,
        enable_temporal_stagger: bool | None = None,
        repulsion_weight: float | None = None,
        repulsion_cap: float = 2.0,
        repulsion_radius: int = 3,
    ) -> None:
        if traffic_mode not in self.VALID_MODES:
            raise ValueError(f"未知交通控制模式: {traffic_mode!r}")

        if traffic_mode == "static_repulsion":
            eff_rep_w = 0.5 if repulsion_weight is None else float(repulsion_weight)
        else:
            eff_rep_w = 0.0 if repulsion_weight is None else float(repulsion_weight)

        super().__init__(
            hill_lead=hill_lead,
            repulsion_radius=repulsion_radius,
            repulsion_cap=repulsion_cap,
            repulsion_weight=eff_rep_w,
        )
        self.traffic_mode = traffic_mode
        self.siege_guard_radius = int(siege_guard_radius)
        self.dup_food_alpha = float(dup_food_alpha)
        self.flux_alpha = float(flux_alpha)
        self.stagger_max_wait = int(stagger_max_wait)

        self.enable_duplicate_food_feedback = (
            enable_duplicate_food_feedback
            if enable_duplicate_food_feedback is not None
            else traffic_mode in ("duplicate_food_feedback", "adaptive_steam")
        )
        self.enable_flux_diversion = (
            enable_flux_diversion
            if enable_flux_diversion is not None
            else traffic_mode in ("flux_diversion", "adaptive_steam")
        )
        self.enable_temporal_stagger = (
            enable_temporal_stagger
            if enable_temporal_stagger is not None
            else traffic_mode in ("temporal_stagger", "adaptive_steam")
        )

        self._prev_positions: dict[int, tuple[int, int]] = {}
        self._stagger_streaks: dict[int, int] = {}
        self._last_raw_intents: list[int] = []

    def reset(self) -> None:
        super().reset()
        self._prev_positions.clear()
        self._stagger_streaks.clear()
        self._last_raw_intents.clear()

    def get_last_raw_intents(self) -> list[int]:
        return list(self._last_raw_intents)

    def _compute_local_flux_delay(
        self,
        ant_positions: list[tuple[int, int]],
        stalled_flags: list[bool],
        width_grid: np.ndarray,
        passable_known: np.ndarray,
        rows: int,
        cols: int,
    ) -> np.ndarray:
        """计算用于可绕行分支分流的动态通量负载代价网格（对 3+ 宽阔区不施加无谓阻碍）。"""
        occ_grid = np.zeros((rows, cols), dtype=np.float32)
        stall_grid = np.zeros((rows, cols), dtype=np.float32)
        for idx, (ar, ac) in enumerate(ant_positions):
            occ_grid[ar, ac] += 1.0
            if stalled_flags[idx]:
                stall_grid[ar, ac] += 1.0

        # 局部 3x3 窗口聚合占用与停滞流密度，叠加在窄通道上以便多桶测地自然绕行高负载走廊
        occ_3 = np.zeros_like(occ_grid)
        stall_3 = np.zeros_like(stall_grid)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                occ_3 += np.roll(np.roll(occ_grid, dr, axis=0), dc, axis=1)
                stall_3 += np.roll(np.roll(stall_grid, dr, axis=0), dc, axis=1)

        load = occ_3 + 1.5 * stall_3
        safe_w = np.maximum(1.0, width_grid.astype(np.float32))
        narrow_factor = np.where(width_grid <= 1, 2.0, np.where(width_grid == 2, 1.25, 0.0))
        # 当窄通道内出现 >= 1 只蚂蚁（占用 >= 1.0）时沿通路累加延迟代价，避免局部入口端盲区
        excess_load = np.maximum(0.0, load - 0.5)
        raw_delay = self.flux_alpha * narrow_factor * (excess_load / safe_w)
        raw_delay = np.where(passable_known & (width_grid <= 2), raw_delay, 0.0)
        return np.clip(np.round(raw_delay), 0, 4).astype(np.int32)

    def _compute_duplicate_food_ant_fields(
        self,
        remaining_ants: list[int],
        unclaimed_vis: list[tuple[int, int]],
        unclaimed_mem: list[tuple[int, int]],
        ant_positions: list[tuple[int, int]],
        water_known: np.ndarray,
        food_mask: np.ndarray,
        passable_known: np.ndarray,
        d4_sig_cache: dict[tuple[int, int], tuple[int, int]],
        board_u8: np.ndarray,
        rows: int,
        cols: int,
    ) -> dict[int, tuple[np.ndarray, FieldMetadata] | None]:
        """开阔区重复食物负反馈：为冗余追食蚂蚁重定向至次近未竞争食物，无未竞争食物时释放为探索/推进。"""
        all_foods = [(f, False) for f in unclaimed_vis] + [(f, True) for f in unclaimed_mem]
        if not remaining_ants or not all_foods:
            return {}

        food_targets: list[tuple[tuple[int, int], bool, list[tuple[int, int]]]] = []
        unique_g: list[tuple[int, int]] = []
        g_to_idx: dict[tuple[int, int], int] = {}
        for f_coord, is_mem in all_foods:
            fr, fc = f_coord
            g_list: list[tuple[int, int]] = []
            for dr, dc in DELTAS:
                nr, nc = (fr + dr) % rows, (fc + dc) % cols
                if passable_known[nr, nc] and not water_known[nr, nc] and not food_mask[nr, nc]:
                    g_list.append((nr, nc))
                    if (nr, nc) not in g_to_idx:
                        g_to_idx[(nr, nc)] = len(unique_g)
                        unique_g.append((nr, nc))
            if g_list:
                food_targets.append((f_coord, is_mem, g_list))

        if not food_targets or not unique_g:
            return {}

        fields = compute_batch_torus_geodesics(
            unique_g,
            passable_known,
            rows,
            cols,
            max_depth=22,
        )

        # 仅在候选非防卫、非近战交火蚂蚁池（remaining_ants）内统计竞争排名，避免守卫或强攻兵力误抢采食名额
        all_sigs: dict[int, int] = {}
        for ai in remaining_ants:
            ar, ac = ant_positions[ai]
            sig = d4_sig_cache.get((ar, ac))
            if sig is None:
                sig = self._build_d4_cell_signature(board_u8, ar, ac, rows, cols)
                d4_sig_cache[(ar, ac)] = sig
            all_sigs[ai] = sig[0]

        food_ant_dists: list[list[tuple[int, int, int, int]]] = [[] for _ in range(len(food_targets))]
        ant_food_best_g: dict[tuple[int, int], tuple[int, int]] = {}
        for fi, (_f_coord, is_mem, g_list) in enumerate(food_targets):
            for ai in remaining_ants:
                ar, ac = ant_positions[ai]
                best_d = int(FAR)
                best_gi = -1
                for g_coord in g_list:
                    gi = g_to_idx[g_coord]
                    d_val = int(fields[gi][ar, ac])
                    if d_val < best_d:
                        best_d = d_val
                        best_gi = gi
                if best_d < int(FAR) and best_gi >= 0:
                    eff_d = best_d + (2 if is_mem else 0)
                    food_ant_dists[fi].append((eff_d, all_sigs[ai], ai, best_gi))
                    ant_food_best_g[(ai, fi)] = (eff_d, best_gi)
            food_ant_dists[fi].sort()

        closer_count: dict[tuple[int, int], int] = {}
        for fi, ranked in enumerate(food_ant_dists):
            for rank_idx, (_eff_d, _sig, ai, _gi) in enumerate(ranked):
                closer_count[(ai, fi)] = rank_idx

        out_fields: dict[int, tuple[np.ndarray, FieldMetadata] | None] = {}
        for ai in remaining_ants:
            best_score: tuple[float, int, int] | None = None
            chosen_fi = -1
            chosen_gi = -1
            chosen_closer = 0
            for fi in range(len(food_targets)):
                item = ant_food_best_g.get((ai, fi))
                if item is None:
                    continue
                eff_d, best_gi = item
                n_closer = closer_count.get((ai, fi), 0)
                score = float(eff_d) + self.dup_food_alpha * float(n_closer)
                key = (score, eff_d, fi)
                if best_score is None or key < best_score:
                    best_score = key
                    chosen_fi = fi
                    chosen_gi = best_gi
                    chosen_closer = n_closer
            if chosen_fi >= 0 and chosen_gi >= 0:
                if chosen_closer >= 1:
                    # 已有更近友军独占该食物，释放当前蚂蚁改向探索或前线推进（None 表示退出采食追逐）
                    out_fields[ai] = None
                else:
                    _fc, is_mem, _gl = food_targets[chosen_fi]
                    st = SOURCE_FOOD_MEMORY if is_mem else SOURCE_FOOD_VISIBLE
                    sg = np.full((rows, cols), st, dtype=np.int32)
                    meta = FieldMetadata(frontier_size=1, frontier_nonempty_at_limit=False, source_grid=sg)
                    out_fields[ai] = (fields[chosen_gi], meta)
        return out_fields

    def _has_local_bypass_from_cell(
        self,
        ar: int,
        ac: int,
        next_r: int,
        next_c: int,
        dist_field: np.ndarray,
        passable_known: np.ndarray,
        rows: int,
        cols: int,
        max_detour: int = 8,
    ) -> bool:
        """在 31x31 局部感受野内判断若封锁前方瓶颈格 (next_r, next_c)，是否仍存在绕行旁路。"""
        cur_d = int(dist_field[ar, ac])
        if cur_d >= FAR:
            return False
        # 从当前格做受限 BFS（避开 next_r, next_c），查找任意到达比 cur_d 更近区域的替代通路
        max_steps = min(14, max_detour + 4)
        visited = {(ar, ac)}
        q: deque[tuple[int, int, int]] = deque([(ar, ac, 0)])
        while q:
            cr, cc, steps = q.popleft()
            if (cr, cc) != (ar, ac) and int(dist_field[cr, cc]) <= max(0, cur_d - 2):
                # 确保不是一步之外直接穿回 next_r, next_c 的原通道
                return True
            if steps >= max_steps:
                continue
            for dr, dc in DELTAS:
                nr, nc = (cr + dr) % rows, (cc + dc) % cols
                if (nr, nc) == (next_r, next_c):
                    continue
                if passable_known[nr, nc] and (nr, nc) not in visited:
                    visited.add((nr, nc))
                    q.append((nr, nc, steps + 1))
        return False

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
        if self.traffic_mode == "no_control" or self.traffic_mode == "static_repulsion":
            out_base = super().orders(
                obs,
                water,
                seen,
                memory=memory,
                explored=explored,
                collect_telemetry=True,
                stall_counters=stall_counters,
                fair_mode=fair_mode,
            )
            tel_list = self.export_turn_telemetry()
            raw_list: list[int] = []
            for idx_a, rec in enumerate(tel_list):
                taken_dirs = [
                    int(k)
                    for k, v in rec.candidate_rejections.items()
                    if v == RejectionCode.TAKEN.value and 0 <= int(k) < 4
                ]
                if taken_dirs:
                    best_k = min(taken_dirs, key=lambda k: (rec.potential_gradient[k], k))
                    raw_list.append(best_k)
                else:
                    raw_list.append(int(out_base[idx_a]))
            self._last_raw_intents = raw_list
            return out_base

        # 获取基础 TacticalV2Teacher 的策略输出与逐蚁诊断，再统一叠加三类交通控制机制
        base_orders = super().orders(
            obs,
            water,
            seen,
            memory=memory,
            explored=explored,
            collect_telemetry=True,
            stall_counters=stall_counters,
            fair_mode=fair_mode,
        )
        tel_list = self.export_turn_telemetry()
        raw_best_dirs: list[int] = []
        for idx_a in range(len(base_orders)):
            if idx_a < len(tel_list):
                rec = tel_list[idx_a]
                taken_dirs = [
                    int(k)
                    for k, v in rec.candidate_rejections.items()
                    if v == RejectionCode.TAKEN.value and 0 <= int(k) < 4
                ]
                if taken_dirs:
                    raw_best_dirs.append(min(taken_dirs, key=lambda k: (rec.potential_gradient[k], k)))
                    continue
            raw_best_dirs.append(int(base_orders[idx_a]))
        mine = obs.get("mine")
        if not mine:
            return base_orders

        rows, cols = int(obs["size"][0]), int(obs["size"][1])
        ant_positions = [(int(m[0]), int(m[1])) for m in mine]
        ant_ids_raw = obs.get("ids")
        ant_ids = [int(x) for x in ant_ids_raw] if ant_ids_raw is not None else list(range(len(mine)))
        stalled_flags = [
            (self._prev_positions.get(ant_ids[i]) == ant_positions[i])
            for i in range(len(mine))
        ]
        for i, aid in enumerate(ant_ids):
            self._prev_positions[aid] = ant_positions[i]

        water_bool = np.asarray(water, dtype=bool)
        seen_bool = np.asarray(seen, dtype=bool)
        vis_obs = obs.get("vis")
        if isinstance(vis_obs, dict) and "rle" in vis_obs:
            vis_raw = Board(rows, cols).rle(vis_obs["rle"]).astype(bool)
            current_vis = vis_raw if vis_raw.any() else (seen_bool & (~water_bool))
        else:
            current_vis = seen_bool & (~water_bool)
        explored_mask = (
            (np.asarray(explored, dtype=bool) | seen_bool | current_vis)
            if explored is not None
            else (seen_bool | current_vis)
        )
        water_known = water_bool & explored_mask

        food_mask = np.zeros((rows, cols), dtype=bool)
        visible_food: list[tuple[int, int]] = []
        for f in obs.get("food", []):
            fr, fc = int(f[0]), int(f[1])
            if 0 <= fr < rows and 0 <= fc < cols and current_vis[fr, fc]:
                food_mask[fr, fc] = True
                visible_food.append((fr, fc))
        passable_known = explored_mask & (~water_known) & (~food_mask)

        friendly_hills_set: set[tuple[int, int]] = set()
        enemy_hills: set[tuple[int, int]] = set()
        for h in obs.get("hills", []):
            if len(h) >= 3:
                hc = (int(h[0]), int(h[1]))
                if int(h[2]) == 0:
                    friendly_hills_set.add(hc)
                elif current_vis[hc[0], hc[1]]:
                    enemy_hills.add(hc)
        if memory:
            for item in memory.get("hill_foe_seen", ()):
                hr, hc = int(item[0]), int(item[1])
                if 0 <= hr < rows and 0 <= hc < cols and not current_vis[hr, hc] and not water_known[hr, hc]:
                    enemy_hills.add((hr, hc))

        foes = [
            (int(f[0]), int(f[1]))
            for f in obs.get("foes", [])
            if 0 <= int(f[0]) < rows and 0 <= int(f[1]) < cols and current_vis[int(f[0]), int(f[1])]
        ]

        # 构造局部特征与敌丘势能场（用于前线围攻缓冲区保护门控）
        width_grid = self._get_width_grid(water_known)
        if enemy_hills:
            hill_src = np.zeros((rows, cols), dtype=bool)
            for hr, hc in enemy_hills:
                if passable_known[hr, hc]:
                    hill_src[hr, hc] = True
            dist_hill = (
                compute_geodesic_potential_field(
                    sources={0: hill_src},
                    passable_mask=passable_known,
                    rows=rows,
                    cols=cols,
                    max_depth=self.max_depth,
                    return_meta=False,
                )
                if hill_src.any()
                else np.full((rows, cols), FAR, dtype=np.int32)
            )
        else:
            dist_hill = np.full((rows, cols), FAR, dtype=np.int32)

        board_u8 = np.zeros((rows, cols), dtype=np.uint8)
        for ar, ac in ant_positions:
            board_u8[ar, ac] |= 1
        for fr, fc in foes:
            board_u8[fr, fc] |= 2
        board_u8[food_mask] |= 4
        board_u8[water_known] |= 8
        d4_sig_cache: dict[tuple[int, int], tuple[int, int]] = {}

        # 计算开阔区未认领食物负反馈重定向场
        dup_food_fields: dict[int, tuple[np.ndarray, FieldMetadata]] = {}
        if self.enable_duplicate_food_feedback and visible_food:
            # 识别未被紧邻站位直接采食的局部剩余蚂蚁（排除 FORTIFY 防卫、紧邻食物且单蚁专属占位的蚂蚁）
            mem_food_list: list[tuple[int, int]] = []
            if memory:
                for item in memory.get("food_seen", ()):
                    fr, fc = int(item[0]), int(item[1])
                    if 0 <= fr < rows and 0 <= fc < cols and not current_vis[fr, fc] and not water_known[fr, fc]:
                        mem_food_list.append((fr, fc))
            rem_gather = [
                i for i, (ar, ac) in enumerate(ant_positions)
                if self._last_ant_tasks.get(i) != TaskState.FORTIFY
                and dist_hill[ar, ac] > 6
                and not any(_torus_dist2(ar, ac, f[0], f[1], rows, cols) <= 25 for f in foes)
            ]
            dup_food_fields = self._compute_duplicate_food_ant_fields(
                rem_gather,
                visible_food,
                mem_food_list,
                ant_positions,
                water_known,
                food_mask,
                passable_known,
                d4_sig_cache,
                board_u8,
                rows,
                cols,
            )

        # 计算局部动态通量延迟场（仅在 enable_flux_diversion 时使用）
        flux_delay = (
            self._compute_local_flux_delay(ant_positions, stalled_flags, width_grid, passable_known, rows, cols)
            if self.enable_flux_diversion
            else np.zeros((rows, cols), dtype=np.int32)
        )

        # 合成局部候选动作序列并交由统一空间仲裁器 arbitrate_orders 结算
        occupied_set = set(ant_positions)
        candidate_sequences: list[list[int]] = []
        potentials = np.zeros(len(ant_positions), dtype=np.int32)
        squad_tiers: list[int] = []

        # 为释放冗余采食蚂蚁提供前沿与敌丘后备目标场
        g_frontier = extract_exploration_frontier(explored_mask, water_known, rows, cols, food_mask)
        dist_frontier = (
            compute_geodesic_potential_field(
                sources={0: g_frontier},
                passable_mask=passable_known,
                rows=rows,
                cols=cols,
                max_depth=self.max_depth,
                return_meta=False,
            )
            if g_frontier.any()
            else np.full((rows, cols), FAR, dtype=np.int32)
        )

        # 针对开阔区可绕行与单口瓶颈分别构造修正候选动作
        flux_targets: list[tuple[int, int]] = []
        if self.enable_flux_diversion:
            flux_targets.extend(sorted(enemy_hills)[:4])
            for f_coord in visible_food[:6]:
                for dr, dc in DELTAS:
                    nr, nc = (f_coord[0] + dr) % rows, (f_coord[1] + dc) % cols
                    if passable_known[nr, nc]:
                        flux_targets.append((nr, nc))
                        break
        flux_fields_map: dict[tuple[int, int], np.ndarray] = {}
        plain_fields_map: dict[tuple[int, int], np.ndarray] = {}
        if self.enable_flux_diversion and flux_targets and flux_delay.any():
            uniq_t = sorted(set(flux_targets))
            f_fields = compute_batch_torus_geodesics_multibucket(
                uniq_t,
                passable_known,
                flux_delay,
                rows,
                cols,
                max_depth=56,
                max_delay=4,
            )
            p_fields = compute_batch_torus_geodesics(
                uniq_t,
                passable_known,
                rows,
                cols,
                max_depth=56,
            )
            flux_fields_map = {tgt: fld for tgt, fld in zip(uniq_t, f_fields)}
            plain_fields_map = {tgt: fld for tgt, fld in zip(uniq_t, p_fields)}

        raw_intents_out: list[int] = [int(x) for x in raw_best_dirs]
        for i, (ar, ac) in enumerate(ant_positions):
            aid = ant_ids[i]
            base_act = int(base_orders[i])
            on_own_hill = (ar, ac) in friendly_hills_set
            near_own_hill = any(_torus_manhattan((ar, ac), h, rows, cols) <= 2 for h in friendly_hills_set)
            task = self._last_ant_tasks.get(i, TaskState.EXPLORE)
            local_foe_near = any(_torus_dist2(ar, ac, f[0], f[1], rows, cols) <= 25 for f in foes)
            in_siege_guard = (dist_hill[ar, ac] <= self.siege_guard_radius) or local_foe_near

            if on_own_hill:
                squad_tiers.append(0)
            elif task == TaskState.FORTIFY:
                squad_tiers.append(1)
            elif task in (TaskState.GATHER, TaskState.ASSAULT):
                squad_tiers.append(2)
            else:
                squad_tiers.append(3)

            # 前线围攻保护带、守家防卫或己方蚁穴两步出口保护带内不介入改道与错峰，确保 M40 严格零驻留
            if on_own_hill or near_own_hill or task == TaskState.FORTIFY or in_siege_guard:
                self._stagger_streaks[aid] = 0
                candidate_sequences.append([base_act] if base_act == HOLD else [base_act, HOLD])
                continue

            # 1. 开阔区重复食物负反馈重定向（优先引导至未竞争次近食物；若全部有更近友军则转向探索或敌丘）
            if self.enable_duplicate_food_feedback and i in dup_food_fields and task == TaskState.GATHER:
                df_entry = dup_food_fields[i]
                if df_entry is None:
                    fallback_fld = dist_frontier if int(dist_frontier[ar, ac]) < FAR else dist_hill
                else:
                    fallback_fld = df_entry[0]
                cur_d_df = int(fallback_fld[ar, ac])
                if cur_d_df < FAR and cur_d_df > 0:
                    potentials[i] = cur_d_df
                    best_moves: list[tuple[int, int]] = []
                    for k in range(4):
                        dr, dc = DELTAS[k]
                        nr, nc = (ar + dr) % rows, (ac + dc) % cols
                        if (nr, nc) in friendly_hills_set:
                            continue
                        if passable_known[nr, nc] and int(fallback_fld[nr, nc]) < cur_d_df:
                            best_moves.append((int(fallback_fld[nr, nc]), k))
                    if best_moves:
                        best_moves.sort()
                        seq = [act for _, act in best_moves]
                        if HOLD not in seq:
                            seq.append(HOLD)
                        candidate_sequences.append(seq)
                        raw_intents_out[i] = int(seq[0])
                        self._stagger_streaks[aid] = 0
                        continue

            # 2. 检查当前推进意图是否指向高负载狭窄通道且存在可绕行旁路（Flux-Load Bypass Diversion）
            intent_act = int(raw_best_dirs[i]) if i < len(raw_best_dirs) else base_act
            check_act = base_act if base_act != HOLD else intent_act
            if self.enable_flux_diversion and check_act != HOLD and flux_fields_map:
                dr0, dc0 = DELTAS[check_act]
                nr0, nc0 = (ar + dr0) % rows, (ac + dc0) % cols
                best_tgt = None
                best_plain_d = int(FAR)
                for tgt, pfld in plain_fields_map.items():
                    d_cur_p = int(pfld[ar, ac])
                    d_nxt_p = int(pfld[nr0, nc0])
                    if d_nxt_p < d_cur_p < best_plain_d:
                        best_plain_d = d_cur_p
                        best_tgt = tgt
                if best_tgt is not None:
                    best_fld = flux_fields_map[best_tgt]
                    plain_fld = plain_fields_map[best_tgt]
                    best_tgt_d = int(best_fld[ar, ac])
                    # 只有当通量加权代价确实高于纯测地步数（说明前方走廊存在阻塞负载）且存在更低总代价绕行步时分流
                    has_congestion_gap = (best_tgt_d > best_plain_d) or (
                        int(width_grid[nr0, nc0]) <= 2 and int(flux_delay[nr0, nc0]) >= 1
                    )
                    if has_congestion_gap and best_tgt_d < FAR:
                        div_moves: list[tuple[int, int]] = []
                        min_flux_nbr = int(best_fld[nr0, nc0])
                        for k in range(4):
                            dr, dc = DELTAS[k]
                            nr, nc = (ar + dr) % rows, (ac + dc) % cols
                            if (nr, nc) in friendly_hills_set:
                                continue
                            if passable_known[nr, nc]:
                                f_val = int(best_fld[nr, nc])
                                if f_val < min_flux_nbr:
                                    min_flux_nbr = f_val
                                if f_val < best_tgt_d:
                                    div_moves.append((f_val + (1 if (nr, nc) in occupied_set else 0), k))
                        # 仅当存在比当前推进方向严格更低通量代价的绕行方向（或原方向已明显拥塞）时启用
                        if div_moves and (min_flux_nbr < int(best_fld[nr0, nc0]) or (
                            int(width_grid[nr0, nc0]) <= 2
                            and self._has_local_bypass_from_cell(ar, ac, nr0, nc0, plain_fld, passable_known, rows, cols, max_detour=12)
                        )):
                            div_moves.sort()
                            seq = [act for _, act in div_moves]
                            if base_act != HOLD and base_act not in seq:
                                seq.append(base_act)
                            if HOLD not in seq:
                                seq.append(HOLD)
                            candidate_sequences.append(seq)
                            raw_intents_out[i] = int(seq[0])
                            potentials[i] = best_tgt_d
                            self._stagger_streaks[aid] = 0
                            continue

            # 3. 单入口不可绕行窄口的时序错峰控制（Single-Mouth Temporal Staggering）
            if self.enable_temporal_stagger and base_act != HOLD:
                dr0, dc0 = DELTAS[base_act]
                nr0, nc0 = (ar + dr0) % rows, (ac + dc0) % cols
                w_cur = int(width_grid[ar, ac])
                w_next = int(width_grid[nr0, nc0])
                # 位于较宽入口外（w_cur >= 2）准备进入单口窄通道（w_next <= 2）且入口内部拥挤时触发错峰
                if w_cur >= 2 and w_next <= 2:
                    occ_mouth = 1 if (nr0, nc0) in occupied_set else 0
                    for step_mul in (2, 3, 4):
                        tr = (ar + dr0 * step_mul) % rows
                        tc = (ac + dc0 * step_mul) % cols
                        if (tr, tc) in occupied_set:
                            occ_mouth += 1
                    sig_self = self._build_d4_cell_signature(board_u8, ar, ac, rows, cols)[0]
                    closer_or_priority = False
                    for j, (jr, jc) in enumerate(ant_positions):
                        if j == i:
                            continue
                        if _torus_manhattan((jr, jc), (nr0, nc0), rows, cols) <= 1 and (jr, jc) != (ar, ac):
                            sig_j = self._build_d4_cell_signature(board_u8, jr, jc, rows, cols)[0]
                            if sig_j < sig_self or (jr, jc) == (nr0, nc0):
                                closer_or_priority = True
                                break
                    streak = self._stagger_streaks.get(aid, 0)
                    if occ_mouth >= 2 and closer_or_priority and streak < self.stagger_max_wait:
                        self._stagger_streaks[aid] = streak + 1
                        candidate_sequences.append([HOLD, base_act])
                        raw_intents_out[i] = HOLD
                        continue

            self._stagger_streaks[aid] = 0
            if base_act == HOLD:
                candidate_sequences.append([HOLD])
            else:
                candidate_sequences.append([base_act, HOLD])

        self._last_raw_intents = raw_intents_out
        spatial_keys = [
            self._build_d4_cell_signature(board_u8, ar, ac, rows, cols)[0]
            for ar, ac in ant_positions
        ]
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
        return out


# ==============================================================================
# 第三部分：EXP-131 (T14) 与 EXP-132 受控地图工厂与真实引擎评测执行器
# ==============================================================================


def _carve_rect(water: list[list[int]], r0: int, r1: int, c0: int, c1: int, dr: int, dc: int, rows: int, cols: int) -> None:
    for r in range(r0, r1 + 1):
        for c in range(c0, c1 + 1):
            rr, cc = r % rows, c % cols
            water[rr][cc] = 0
            water[(rr + dr) % rows][(cc + dc) % cols] = 0


def build_t14_corridor_map(
    width: int,
    detour_mode: str,
    rows: int = 40,
    cols: int = 48,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """生成满足引擎校验的对称 2p T14 受控走廊地图（含宽度 1/2/3 与旁路长度/单口控制）。"""
    if width not in (1, 2, 3):
        raise ValueError(f"T14 主走廊宽度仅支持 1, 2, 3，实际为 {width}")
    dr, dc = rows // 2, cols // 2
    water = [[1 for _ in range(cols)] for _ in range(rows)]

    # 上半区（seat 0 阵营域）：出生集结厅 r=2..8, c=3..8；汇合出口厅 r=2..8, c=19..24
    _carve_rect(water, 2, 8, 3, 8, dr, dc, rows, cols)
    _carve_rect(water, 2, 8, 19, 24, dr, dc, rows, cols)
    # 经由中线交汇点 (18, 33) 与环面镜像交汇点 (38, 9) 对称连通双方出口厅，保持主走廊与旁路宽度纯净
    _carve_rect(water, 8, 18, 21, 23, dr, dc, rows, cols)
    _carve_rect(water, 16, 18, 21, 33, dr, dc, rows, cols)
    _carve_rect(water, 0, 2, 21, 23, dr, dc, rows, cols)
    _carve_rect(water, 37, 39, 21, 23, dr, dc, rows, cols)
    _carve_rect(water, 37, 39, 9, 23, dr, dc, rows, cols)

    # 主通道位于行 r_main=4..(4+width-1), 列 c=9..18
    main_r0 = 4
    main_r1 = main_r0 + width - 1
    _carve_rect(water, main_r0, main_r1, 9, 18, dr, dc, rows, cols)
    main_cells = [(r, c) for r in range(main_r0, main_r1 + 1) for c in range(9, 19)]

    bypass_cells: list[tuple[int, int]] = []
    if detour_mode == "single_mouth":
        pass
    else:
        detour_map = {"bypass_+2": 1, "bypass_+4": 2, "bypass_+8": 4}
        if detour_mode not in detour_map:
            raise ValueError(f"未知绕行配置: {detour_mode}")
        drop_rows = detour_map[detour_mode]
        # 从出生厅底端 (r=8, c=7..8) 下潜至 r_bypass = 8 + drop_rows，水平跨过后折返至出口厅 (r=8, c=19..20)
        r_b = 8 + drop_rows
        _carve_rect(water, 8, r_b + 1, 7, 8, dr, dc, rows, cols)
        _carve_rect(water, r_b, r_b + 1, 7, 20, dr, dc, rows, cols)
        _carve_rect(water, 8, r_b + 1, 19, 20, dr, dc, rows, cols)
        for r in range(8, r_b + 2):
            for c in (7, 8, 19, 20):
                bypass_cells.append((r, c))
        for r in (r_b, r_b + 1):
            for c in range(9, 19):
                bypass_cells.append((r, c))

    # 验证单连通域
    hill0 = (5, 5)
    hill1 = ((5 + dr) % rows, (5 + dc) % cols)
    visited = [[False for _ in range(cols)] for _ in range(rows)]
    q: deque[tuple[int, int]] = deque([hill0])
    visited[hill0[0]][hill0[1]] = True
    while q:
        cr, cc = q.popleft()
        for d_r, d_c in DELTAS:
            nr, nc = (cr + d_r) % rows, (cc + d_c) % cols
            if not visited[nr][nc] and water[nr][nc] == 0:
                visited[nr][nc] = True
                q.append((nr, nc))
    if not visited[hill1[0]][hill1[1]]:
        raise RuntimeError(f"T14 地图生成未连通: w={width}, mode={detour_mode}")

    # 布置对称食物：出生厅内近邻快速孵化食物（产卵驱动高密度）+ 出口厅与中线高价值食物（牵引穿越走廊）
    seed_foods = [
        (3, 4), (3, 7), (7, 4), (7, 7), (5, 3), (6, 8),
        (4, 21), (6, 22), (3, 23), (7, 20), (12, 21), (15, 22),
    ]
    food_coords: list[list[int]] = []
    seen_food: set[tuple[int, int]] = set()
    for fr, fc in seed_foods:
        for pr, pc in ((fr % rows, fc % cols), ((fr + dr) % rows, (fc + dc) % cols)):
            if water[pr][pc] == 0 and (pr, pc) not in (hill0, hill1) and (pr, pc) not in seen_food:
                seen_food.add((pr, pc))
                food_coords.append([pr, pc])

    w_tag = {1: "a", 2: "b", 3: "c"}[width]
    d_tag = {"bypass_+2": "pa", "bypass_+4": "pb", "bypass_+8": "pc", "single_mouth": "sm"}[detour_mode]
    map_id = f"medium{w_tag}{d_tag}-corridor-2p-1h"
    board_dict = {
        "id": map_id,
        "rows": rows,
        "cols": cols,
        "players": 2,
        "symmetry": {"dr": dr, "dc": dc},
        "hills": [list(hill0), list(hill1)],
        "food": sorted(food_coords),
        "food_target": len(food_coords),
        "water": mask_to_rle(np.asarray(water, dtype=np.uint8)),
    }
    meta = {
        "map_id": map_id,
        "width": width,
        "detour_mode": detour_mode,
        "main_cells": sorted(set(main_cells)),
        "bypass_cells": sorted(set(bypass_cells)),
    }
    return board_dict, meta


# ==============================================================================
# 第四部分：Stage 2（EXP-133）轻量 ONNX 白名单学生策略与导出支持
# ==============================================================================


class TrafficAwareWavefrontPolicy(nets.GeodesicWavefrontMemory):
    """在 6 B/cell 测地波前记忆基础上可选叠加纯 ONNX 白名单局部拥堵与重复采食调制。"""

    def __init__(
        self,
        trunk: nn.Module,
        k_steps: int = 8,
        arbitrate_rounds: int = 3,
        stay_detour_bias: float = 6.0,
        traffic_logit_bias: float = 0.0,
    ) -> None:
        super().__init__(
            trunk=trunk,
            k_steps=k_steps,
            arbitrate_rounds=arbitrate_rounds,
            stay_detour_bias=stay_detour_bias,
        )
        self.traffic_logit_bias = float(traffic_logit_bias)

    def _apply_onnx_traffic_modulation(
        self, logits: torch.Tensor, board: torch.Tensor
    ) -> torch.Tensor:
        if self.traffic_logit_bias == 0.0:
            return logits
        # 仅使用 ONNX 白名单算子（Slice/Concat/Add/Greater/Mul/Where/Not/And/Or）：
        # 1) 若某可见食物正交邻格已存在己方蚂蚁（claimed_food），抑制远处其余蚂蚁继续朝其采食格扎堆；
        # 2) 若某窄通道目标格邻域已存在多名友军且处于非前线区域，施加轻量旁路分流偏置。
        mine_f = (board[:, 0:1] != 0).float()
        mn, me, ms, mw = nets._shift_4nbr_outgoing(mine_f)
        ally_nbr = mn + me + ms + mw
        food_f = (board[:, 2:3] != 0).float()
        claimed_food = (food_f > 0.5) & (ally_nbr > 0.5)
        cn, ce, cs, cw = nets._shift_4nbr_outgoing(claimed_food.float())
        claimed_slot = (cn + ce + cs + cw) > 0.5
        sn, se, ss, sw = nets._shift_4nbr_outgoing(claimed_slot.float())
        claimed_ring2 = (sn + se + ss + sw) > 0.5

        water_f = (board[:, 3:4] != 0).float()
        wn, we, ws, ww = nets._shift_4nbr_outgoing(water_f)
        in_narrow = (wn + we + ws + ww) > 1.5
        foes_f = (board[:, 1:2] != 0).float()
        en, ee, es, ew = nets._shift_4nbr_outgoing(foes_f)
        hill_foe_f = (board[:, 5:6] != 0).float()
        hn, he, hs, hw = nets._shift_4nbr_outgoing(hill_foe_f)
        near_front = (en + ee + es + ew + foes_f + hn + he + hs + hw + hill_foe_f) > 0.5

        dup_food_dest = (claimed_slot | claimed_ring2) & (~near_front)
        narrow_crowd_dest = (ally_nbr > 1.5) & in_narrow & (~near_front)
        pen_dest = (
            dup_food_dest.float() * (-float(self.traffic_logit_bias))
            + narrow_crowd_dest.float() * (-0.5 * float(self.traffic_logit_bias))
        )
        pn, pe, ps, pw = nets._shift_4nbr_outgoing(pen_dest)
        zeros = torch.zeros_like(pen_dest)
        return logits + torch.cat([pn, pe, ps, pw, zeros], dim=1)

    def forward_raw(self, board: torch.Tensor, memory_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, mem_next = super().forward_raw(board, memory_in)
        logits = self._apply_onnx_traffic_modulation(logits, board)
        return logits, mem_next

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


def build_stage2_student_model(
    channels: int = 40,
    blocks: int = 3,
    k_steps: int = 8,
    arbitrate_rounds: int = 3,
    stay_detour_bias: float = 6.0,
    traffic_logit_bias: float = 0.0,
    stay_logit_bias: float = -0.75,
    weights_path: Path | None = None,
) -> TrafficAwareWavefrontPolicy:
    """构建符合 Micro 预算的 Stage 2 学生策略网络并可选择加载已有检查点。"""
    spec = {"arch": "res_trunk", "channels": int(channels), "blocks": int(blocks)}
    planes_in = 7 + WAVEFRONT_N_MEMORY
    trunk = nets.PerBlockResTrunk(
        channels=int(spec["channels"]),
        blocks=int(spec["blocks"]),
        planes=planes_in,
    )
    model = TrafficAwareWavefrontPolicy(
        trunk=trunk,
        k_steps=k_steps,
        arbitrate_rounds=arbitrate_rounds,
        stay_detour_bias=stay_detour_bias,
        traffic_logit_bias=traffic_logit_bias,
    )
    if weights_path is not None:
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
        sd = ckpt["trunk"] if isinstance(ckpt, dict) and "trunk" in ckpt else ckpt
        model.load_state_dict(sd)
    if stay_logit_bias != 0.0:
        with torch.no_grad():
            model.trunk.head.bias[4] += float(stay_logit_bias)
    return model


class RecordedIntentPredictor(IntentPredictor):
    """基于 Env 推演期间按回合记录的原始意图序列回填三阶遥测第一阶数据。"""

    def __init__(self, label: str, raw_by_turn: list[list[int]], exec_by_turn: list[list[int]]) -> None:
        super().__init__(label)
        self.raw_by_turn = raw_by_turn
        self.exec_by_turn = exec_by_turn
        self.turn_cursor = 0
        self.supports_raw_intent = True

    def reset_state(self) -> None:
        self.turn_cursor = 0

    def predict_turn(
        self, obs: dict[str, Any]
    ) -> tuple[list[int] | None, list[int] | None, list[int] | None]:
        t = self.turn_cursor
        self.turn_cursor += 1
        raw = self.raw_by_turn[t] if t < len(self.raw_by_turn) else []
        exe = self.exec_by_turn[t] if t < len(self.exec_by_turn) else []
        return None, raw, exe


class GenericOnnxPolicyAgent:
    """运行任意已导出 ONNX 模型（支持无记忆、where/max 2 通道与 wavefront 6 通道）并追踪记忆。"""

    def __init__(self, label: str, model_dir: Path, raw_wavefront_ckpt: Path | None = None,
                 stay_detour_bias: float = 6.0, stay_logit_bias: float = -0.75,
                 traffic_logit_bias: float = 0.0) -> None:
        self.label = label
        self.model_dir = model_dir
        manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
        input_names = [inp["name"] for inp in manifest.get("inputs", [])]
        self.has_memory = "memory_in" in input_names
        self.mem_planes = 0
        if self.has_memory:
            for inp in manifest["inputs"]:
                if inp["name"] == "memory_in":
                    self.mem_planes = int(inp["shape"][1])
                    break

        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(
            str((model_dir / "model.onnx").resolve()),
            sess_options=so,
            providers=["CPUExecutionProvider"],
        )
        self.mem_tensor: np.ndarray | None = None
        self.mem_dict: dict[str, Any] | None = None
        self.raw_model: TrafficAwareWavefrontPolicy | None = None
        self.raw_mem_t: torch.Tensor | None = None
        if raw_wavefront_ckpt is not None:
            torch.set_num_threads(1)
            ckpt = torch.load(raw_wavefront_ckpt, map_location="cpu", weights_only=True)
            spec = ckpt["spec"]
            self.raw_model = build_stage2_student_model(
                channels=int(spec["channels"]),
                blocks=int(spec["blocks"]),
                stay_detour_bias=stay_detour_bias,
                traffic_logit_bias=traffic_logit_bias,
                stay_logit_bias=stay_logit_bias,
                weights_path=raw_wavefront_ckpt,
            ).eval()
            self.supports_raw_intent = True
        elif self.has_memory and self.mem_planes == 2 and label == "exp085_fix":
            self.supports_raw_intent = True
        else:
            self.supports_raw_intent = False

    def reset(self) -> None:
        self.mem_tensor = None
        self.mem_dict = None
        self.raw_mem_t = None

    def act(self, obs: dict[str, Any]) -> tuple[list[int], list[int] | None]:
        rows, cols = int(obs["size"][0]), int(obs["size"][1])
        mine = obs.get("mine", [])
        board_np = encode(obs)
        feed: dict[str, np.ndarray] = {"board": board_np}
        if self.has_memory:
            if self.mem_planes == 2:
                mem_in = encode_memory(self.mem_dict, (rows, cols))
                self.mem_dict = remember(self.mem_dict, obs, mode="where")
            else:
                if self.mem_tensor is None or tuple(self.mem_tensor.shape[2:]) != (rows, cols):
                    self.mem_tensor = np.zeros((1, self.mem_planes, rows, cols), dtype=np.int8)
                mem_in = self.mem_tensor
            feed["memory_in"] = mem_in
        outputs = self.sess.run(None, feed)
        logits = outputs[0]
        if self.has_memory and len(outputs) > 1 and self.mem_planes != 2:
            self.mem_tensor = outputs[1]

        raw_acts: list[int] | None = None
        if self.raw_model is not None:
            if self.raw_mem_t is None or tuple(self.raw_mem_t.shape[2:]) != (rows, cols):
                self.raw_mem_t = torch.zeros((1, WAVEFRONT_N_MEMORY, rows, cols), dtype=torch.int8)
            with torch.no_grad():
                raw_logits, self.raw_mem_t = self.raw_model.forward_raw(torch.from_numpy(board_np), self.raw_mem_t)
            if mine:
                rr_t = torch.tensor([int(p[0]) for p in mine], dtype=torch.long)
                cc_t = torch.tensor([int(p[1]) for p in mine], dtype=torch.long)
                raw_acts = [int(x) for x in raw_logits[0, :, rr_t, cc_t].argmax(dim=0).tolist()]
            else:
                raw_acts = []

        if not mine:
            return [], (raw_acts if raw_acts is not None else ([] if self.supports_raw_intent else None))
        rr = np.asarray([int(p[0]) for p in mine], dtype=np.int64)
        cc = np.asarray([int(p[1]) for p in mine], dtype=np.int64)
        exec_acts = [int(x) for x in logits[0][:, rr, cc].argmax(axis=0).tolist()]
        if raw_acts is None and self.supports_raw_intent:
            raw_acts = list(exec_acts)
        return exec_acts, raw_acts


def run_env_matches_three_stage(
    match_specs: list[dict[str, Any]],
    replays_dir: Path,
    dist_dir: Path,
    work_tmp_dir: Path,
) -> list[dict[str, Any]]:
    """通过真实 tinybrains env 引擎推演对局，并使用官方 Wasm 解码器汇总三阶交通流遥测。"""
    replays_dir.mkdir(parents=True, exist_ok=True)
    replay_paths: list[Path] = []
    recorded_raw_by_file: dict[str, dict[str, tuple[list[list[int]], list[list[int]]]]] = {}
    meta_by_file: dict[str, dict[str, Any] | None] = {}

    for spec in match_specs:
        map_path = Path(spec["map_path"]).resolve()
        board_json = json.loads(map_path.read_text(encoding="utf-8"))
        max_turns = int(spec["max_turns"])
        seed = int(spec["seed"])
        seat_cfgs = spec["seats"]

        agents: list[Any] = []
        kinds: list[str] = []
        labels: list[str] = []
        for scfg in seat_cfgs:
            kind = str(scfg["kind"])
            lbl = str(scfg["label"])
            kinds.append(kind)
            labels.append(lbl)
            if kind == "teacher":
                agents.append(TrafficControlledTeacher(**scfg.get("kwargs", {})))
            elif kind == "wavefront_model":
                mdl = scfg["model"]
                mdl.eval()
                agents.append(mdl)
            elif kind == "onnx":
                agents.append(
                    GenericOnnxPolicyAgent(
                        label=lbl,
                        model_dir=Path(scfg["model_dir"]),
                        raw_wavefront_ckpt=Path(scfg["ckpt_path"]) if scfg.get("ckpt_path") else None,
                        stay_detour_bias=float(scfg.get("stay_detour_bias", 6.0)),
                        stay_logit_bias=float(scfg.get("stay_logit_bias", -0.75)),
                        traffic_logit_bias=float(scfg.get("traffic_logit_bias", 0.0)),
                    )
                )
            else:
                raise ValueError(f"未知推演代理类型: {kind!r}")

        explored_by_seat: dict[int, np.ndarray] = {}
        mem_by_seat: dict[int, dict[str, Any] | None] = {}
        wf_mem_by_seat: dict[int, torch.Tensor | None] = {}
        raw_by_seat: dict[int, list[list[int]]] = {s: [] for s in range(len(seat_cfgs))}
        exec_by_seat: dict[int, list[list[int]]] = {s: [] for s in range(len(seat_cfgs))}
        deltas: list[dict[str, Any]] = []
        ended_rec: Any = None

        with Env(waves=1, matches_per_wave=1, max_turns=max_turns, seed=seed, maps=str(map_path)) as env:
            engine_digest = env.engine_digest
            step = env.reset()
            while step.seats:
                turn_idx = int(step.turn)
                turn_orders = [""] * len(seat_cfgs)
                for s_obj in step.seats:
                    s_idx = int(s_obj.seat)
                    obs = s_obj.obs
                    kind = kinds[s_idx]
                    agent = agents[s_idx]
                    rows_s, cols_s = int(obs["size"][0]), int(obs["size"][1])

                    if kind == "teacher":
                        water, seen = known(obs)
                        explored_by_seat[s_idx] = update_explored_from_obs(explored_by_seat.get(s_idx), obs)
                        state = mem_by_seat.get(s_idx)
                        moves_np = agent.orders(
                            obs,
                            water,
                            seen,
                            state,
                            explored=explored_by_seat[s_idx],
                        )
                        mem_by_seat[s_idx] = remember(state, obs, mode="where")
                        exec_acts = [int(x) for x in moves_np.tolist()]
                        raw_acts = agent.get_last_raw_intents()
                        raw_by_seat[s_idx].append(raw_acts)
                        exec_by_seat[s_idx].append(exec_acts)
                        turn_orders[s_idx] = orders_from_indices(moves_np, [len(obs["mine"])])[0]
                    elif kind == "wavefront_model":
                        board_t = torch.from_numpy(encode(obs))
                        w_mem = wf_mem_by_seat.get(s_idx)
                        if w_mem is None or tuple(w_mem.shape[2:]) != (rows_s, cols_s):
                            w_mem = torch.zeros((1, WAVEFRONT_N_MEMORY, rows_s, cols_s), dtype=torch.int8)
                        with torch.no_grad():
                            raw_logits, _ = agent.forward_raw(board_t, w_mem)
                            arb_logits, w_mem_next = agent(board_t, w_mem)
                        wf_mem_by_seat[s_idx] = w_mem_next
                        mine = obs.get("mine", [])
                        if mine:
                            rr_t = torch.tensor([int(p[0]) for p in mine], dtype=torch.long)
                            cc_t = torch.tensor([int(p[1]) for p in mine], dtype=torch.long)
                            raw_acts = [int(x) for x in raw_logits[0, :, rr_t, cc_t].argmax(dim=0).tolist()]
                            exec_acts = [int(x) for x in arb_logits[0, :, rr_t, cc_t].argmax(dim=0).tolist()]
                        else:
                            raw_acts = []
                            exec_acts = []
                        raw_by_seat[s_idx].append(raw_acts)
                        exec_by_seat[s_idx].append(exec_acts)
                        turn_orders[s_idx] = orders_from_indices(np.asarray(exec_acts, dtype=np.int64), [len(mine)])[0]
                    else:
                        exec_acts, raw_acts = agent.act(obs)
                        if raw_acts is not None:
                            raw_by_seat[s_idx].append(raw_acts)
                        exec_by_seat[s_idx].append(exec_acts)
                        turn_orders[s_idx] = orders_from_indices(
                            np.asarray(exec_acts, dtype=np.int64), [len(obs["mine"])]
                        )[0]

                deltas.append({"t": turn_idx, "a": turn_orders})
                step = env.step([turn_orders[s_obj.seat] for s_obj in step.seats])
                if step.ended:
                    ended_rec = step.ended[0]
                    break

        if ended_rec is None:
            raise RuntimeError(f"对局 {spec['match_id']} 未正常收到 Ended 记录")

        replay_obj = {
            "match_id": str(spec["match_id"]),
            "map_id": str(spec["map_id"]),
            "seed": seed,
            "turns": int(ended_rec.turns),
            "max_turns": max_turns,
            "engine_digest": engine_digest,
            "reason": str(ended_rec.reason),
            "engine_ranks": list(ended_rec.ranks),
            "scores": list(ended_rec.scores),
            "map": board_json,
            "seats": [{"seat": s, "label": labels[s]} for s in range(len(seat_cfgs))],
            "deltas": deltas,
        }
        r_path = replays_dir / f"{spec['match_id']}.json"
        r_path.write_text(json.dumps(replay_obj, separators=(",", ":")), encoding="utf-8")
        r_key = str(r_path.resolve())
        replay_paths.append(r_path)
        meta_by_file[r_key] = spec.get("bypass_metadata")
        rec_map: dict[str, tuple[list[list[int]], list[list[int]]]] = {}
        for s_idx, lbl in enumerate(labels):
            if raw_by_seat[s_idx]:
                # 防止双方同名标签覆盖：按 seat_label 唯一键区分或同标签独立实例
                rec_map[f"{lbl}__seat{s_idx}"] = (raw_by_seat[s_idx], exec_by_seat[s_idx])
        recorded_raw_by_file[r_key] = rec_map

    decoded = decode_replays_with_wasm(replay_paths, dist_dir=dist_dir, work_tmp_dir=work_tmp_dir, batch_size=16)
    records: list[dict[str, Any]] = []
    for r_path in replay_paths:
        r_key = str(r_path.resolve())
        replay_obj = json.loads(r_path.read_text(encoding="utf-8"))
        # 临时用 seat-unique label 绑定独立轨迹，分析后恢复真实 label
        orig_labels = [str(st["label"]) for st in replay_obj["seats"]]
        for s_idx, st in enumerate(replay_obj["seats"]):
            st["label"] = f"{orig_labels[s_idx]}__seat{s_idx}"
        preds: dict[str, IntentPredictor] = {}
        for uniq_lbl, (raw_t, exe_t) in recorded_raw_by_file[r_key].items():
            preds[uniq_lbl] = RecordedIntentPredictor(uniq_lbl, raw_t, exe_t)
        rec = analyze_replay_three_stage(
            replay_obj,
            decoded[r_key],
            predictors_by_label=preds,
            bypass_metadata=meta_by_file[r_key],
        )
        for s_idx, seat_res in enumerate(rec["seats"]):
            seat_res["label"] = orig_labels[s_idx]
        records.append(rec)
    return records


def bootstrap_paired_ci(
    diffs: list[float], n_boot: int = 10_000, seed: int = 202613
) -> dict[str, Any]:
    """执行 10,000 次棋盘级配对 Bootstrap 并返回均值与 95% 置信区间。"""
    if not diffs:
        return {"mean": MISSING_VALUE, "ci_low": MISSING_VALUE, "ci_high": MISSING_VALUE, "n": 0}
    arr = np.asarray(diffs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean": round(float(arr.mean()), 6),
        "ci_low": round(float(lo), 6),
        "ci_high": round(float(hi), 6),
        "n": int(arr.size),
    }
