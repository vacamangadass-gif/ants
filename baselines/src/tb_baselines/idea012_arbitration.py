# IDEA-012：基于机会成本的空间仲裁、冻结权重探索与 Stage 2 反事实优先级校准模块

from __future__ import annotations

import gzip
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import time
from typing import Any

import numpy as np
import onnx
from onnx import numpy_helper as nh
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import adapters, export, nets
from .export import ROOT as BASELINES_ROOT
from .planes import MOVES, N_MEMORY, N_MOVES, N_PLANES, WAVEFRONT_N_MEMORY, encode, encode_memory, remember
from .teacher import DELTAS, FAR, HOLD, Teacher, known

MAIN_REPO_ROOT = Path("/home/host/project/ants") if Path("/home/host/project/ants").exists() else BASELINES_ROOT.parent
EXPECTED_ENGINE_DIGEST = "sha256:819166e7918117a1cbbd67dc042e7368a076a2dd45cea5122683983912d591e1"
IDEA012_RUNS_DIR = MAIN_REPO_ROOT / "runs" / "idea012"
IDEA012_TMP_DIR = IDEA012_RUNS_DIR / "tmp"
MISSING_VALUE = "缺失"
ANT_CHECKPOINTS: tuple[int, ...] = (25, 50, 100, 150, 200, 300, 500, 750, 1000)

_WASM_WORKER_JS = """import fs from 'node:fs';
import readline from 'node:readline';

const tbAntsPath = process.argv[2];
const { functions } = await import(tbAntsPath);

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
for await (const line of rl) {
  if (!line.trim()) continue;
  let req;
  try {
    req = JSON.parse(line);
    const out = functions.invoke(req.fn, JSON.stringify(req.input));
    process.stdout.write(JSON.stringify({ ok: true, id: req.id ?? null, result: JSON.parse(out) }) + '\\n');
  } catch (err) {
    const code = err && err.payload && err.payload.code ? err.payload.code : 'ERR';
    const msg = err && err.payload && err.payload.message ? err.payload.message : String(err);
    process.stdout.write(JSON.stringify({ ok: false, id: req ? (req.id ?? null) : null, code, error: msg }) + '\\n');
  }
}
"""


def resolve_repo_asset(rel_path: str) -> Path:
    """从当前工作区或主仓库解析只读资产路径。"""
    local_root = BASELINES_ROOT.parent
    for base in (local_root, MAIN_REPO_ROOT):
        cand = base / rel_path
        if cand.exists():
            return cand.resolve()
    raise FileNotFoundError(f"未找到必要资产 '{rel_path}'")


def resolve_registry_path() -> str:
    """解析包含有效 dist/tb-ants.wasm 的 games.toml 注册表路径。"""
    env_reg = os.environ.get("TINYBRAINS_REGISTRY")
    if env_reg and Path(env_reg).exists():
        return str(Path(env_reg).resolve())
    for base in (BASELINES_ROOT.parent, MAIN_REPO_ROOT):
        if (base / "dist" / "tb-ants.wasm").exists():
            return str((base / "baselines" / "games.toml").resolve())
    raise FileNotFoundError("未找到包含 dist/tb-ants.wasm 的 games.toml 注册表")


def _dilate_box3(x: torch.Tensor) -> torch.Tensor:
    """使用纯 ONNX 白名单算子（Slice, Concat, Max）执行 3x3 环面最大膨胀。"""
    xh = torch.cat([x[..., -1:, :], x, x[..., :1, :]], dim=-2)
    yv = torch.maximum(x, torch.maximum(xh[..., :-2, :], xh[..., 2:, :]))
    yw = torch.cat([yv[..., -1:], yv, yv[..., :1]], dim=-1)
    return torch.maximum(yv, torch.maximum(yw[..., :-2], yw[..., 2:]))


def _dilate_box5(x: torch.Tensor) -> torch.Tensor:
    """使用两轮 3x3 环面膨胀覆盖 5x5（覆盖全部 d^2 <= 5 战斗范围）局部区域。"""
    return _dilate_box3(_dilate_box3(x))


def _incoming_from_target(field: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """将目标格属性沿 N/E/S/W 出向移动逆映射回源格 4 方向通道。"""
    return nets._shift_4nbr_outgoing(field)


def _select_unique_action(cur: torch.Tensor, has_ant_f: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """按 N > E > S > W > STAY 词典序在当前合法候选上提取唯一选中动作与最大分值。"""
    l0, l1, l2, l3, l4 = cur[:, 0:1], cur[:, 1:2], cur[:, 2:3], cur[:, 3:4], cur[:, 4:5]
    max_l = torch.maximum(torch.maximum(torch.maximum(l0, l1), torch.maximum(l2, l3)), l4)
    eq_5 = torch.eq(cur, max_l).float()
    c0 = eq_5[:, 0:1] * has_ant_f
    rem = has_ant_f - c0
    c1 = eq_5[:, 1:2] * rem
    rem = rem - c1
    c2 = eq_5[:, 2:3] * rem
    rem = rem - c2
    c3 = eq_5[:, 3:4] * rem
    c4 = rem - c3
    return max_l, (c0, c1, c2, c3, c4)


def _compute_margin_priority(
    q_ref: torch.Tensor,
    cur: torch.Tensor,
    chosen: tuple[torch.Tensor, ...],
    q_floor: torch.Tensor,
    p_unique_val: torch.Tensor,
    clamp_negative: bool = False,
) -> torch.Tensor:
    """在当前剩余合法动作集 M_i^(r) = (cur > -5000) 上计算 P_i^(r) = Q_ref(a_1) - Q_ref(a_2)。"""
    chosen_5 = torch.cat(chosen, dim=1)
    c_bool = chosen_5 > 0.5
    q_chosen = torch.where(c_bool, q_ref, q_floor).max(dim=1, keepdim=True).values
    alt_mask = (cur > -5000.0) & (~c_bool)
    q_alt = torch.where(alt_mask, q_ref, q_floor).max(dim=1, keepdim=True).values
    has_alt = alt_mask.to(q_ref.dtype).max(dim=1, keepdim=True).values > 0.5
    margin = q_chosen - q_alt
    if clamp_negative:
        margin = torch.clamp(margin, min=0.0)
    return torch.where(has_alt, margin, p_unique_val)


def _compute_max_prob_priority(
    q_ref: torch.Tensor,
    cur: torch.Tensor,
    chosen: tuple[torch.Tensor, ...],
    use_chosen_prob: bool = False,
) -> torch.Tensor:
    """在当前剩余合法动作集 M_i^(r) 上通过 Softmax 概率计算跨蚂蚁竞争优先级（EXP-121 对照）。"""
    legal_5 = cur > -5000.0
    q_masked = torch.where(legal_5, q_ref, torch.full_like(q_ref, -1e4))
    probs = torch.softmax(q_masked, dim=1)
    if use_chosen_prob:
        c0, c1, c2, c3, c4 = chosen
        return (
            probs[:, 0:1] * c0
            + probs[:, 1:2] * c1
            + probs[:, 2:3] * c2
            + probs[:, 3:4] * c3
            + probs[:, 4:5] * c4
        )
    return torch.maximum(
        torch.maximum(torch.maximum(probs[:, 0:1], probs[:, 1:2]),
                      torch.maximum(probs[:, 2:3], probs[:, 3:4])),
        probs[:, 4:5],
    )


def apply_conditional_stay_bias(
    logits: torch.Tensor,
    board: torch.Tensor,
    stay_bias_open: float = -0.85,
    stay_bias_combat: float = 0.0,
    foe_box5: torch.Tensor | None = None,
) -> torch.Tensor:
    """在非己方蚁穴格上按局部战斗临近状态施加条件化 STAY 偏置（EXP-124）。"""
    foe_dil = foe_box5 if foe_box5 is not None else _dilate_box5((board[:, 1:2] != 0).float())
    non_own_hill = (board[:, 4:5] == 0).float()
    delta_bias = float(stay_bias_combat) - float(stay_bias_open)
    bias = (float(stay_bias_open) + delta_bias * foe_dil) * non_own_hill
    return torch.cat([logits[:, :4], logits[:, 4:5] + bias], dim=1)


def arbitrate_policy_logits_v2(
    logits: torch.Tensor,
    board: torch.Tensor,
    rounds: int = 3,
    stay_detour_bias: float = 6.0,
    priority_mode: str = "margin",
    wait_counts: torch.Tensor | None = None,
    priority_offset: torch.Tensor | None = None,
    p_unique: float = 20.0,
    clamp_negative_margin: bool = False,
    alpha_wait: float = 0.0,
    w_hill_raze: float = 0.0,
    w_combat: float = 0.0,
    w_food: float = 0.0,
    use_chosen_prob: bool = False,
    tactical_bonus: torch.Tensor | None = None,
) -> torch.Tensor:
    """纯 ONNX 白名单算子实现的多模式空间碰撞仲裁器（支持 max_l / max_prob / margin / 附加紧迫度与等待计数）。"""
    if rounds <= 0:
        return logits
    if priority_mode not in ("max_l", "max_prob", "margin", "margin_wait", "margin_tactical", "margin_calibrated"):
        raise ValueError(f"不支持的仲裁优先级模式: {priority_mode!r}")

    has_ant_f = (board[:, 0:1] != 0).float()
    q_ref = logits
    cur = logits
    if stay_detour_bias != 0.0:
        raw_argmax = cur.argmax(dim=1, keepdim=True)
        max_dir = cur[:, :4].max(dim=1, keepdim=True).values > -5e3
        detour_mask = ((raw_argmax != 4) & max_dir).to(cur.dtype)
        stay_col = cur[:, 4:5] - float(stay_detour_bias) * detour_mask
        cur = torch.cat([cur[:, :4], stay_col], dim=1)

    q0, q1, q2, q3, q4 = q_ref[:, 0:1], q_ref[:, 1:2], q_ref[:, 2:3], q_ref[:, 3:4], q_ref[:, 4:5]
    q_floor = torch.minimum(torch.minimum(torch.minimum(q0, q1), torch.minimum(q2, q3)), q4) - 1.0
    p_unique_val = q_ref.new_tensor(float(p_unique))

    zeros_1 = torch.zeros_like(has_ant_f)
    static_bonus = zeros_1
    has_static_bonus = False
    if priority_offset is not None:
        static_bonus = static_bonus + priority_offset
        has_static_bonus = True
    if wait_counts is not None and alpha_wait != 0.0:
        static_bonus = static_bonus + float(alpha_wait) * wait_counts
        has_static_bonus = True
    if tactical_bonus is not None:
        static_bonus = static_bonus + tactical_bonus
        has_static_bonus = True
    else:
        if w_combat != 0.0:
            static_bonus = static_bonus + float(w_combat) * _dilate_box5((board[:, 1:2] != 0).float())
            has_static_bonus = True
        if w_food != 0.0:
            static_bonus = static_bonus + float(w_food) * _dilate_box3((board[:, 2:3] != 0).float())
            has_static_bonus = True
        if w_hill_raze != 0.0:
            static_bonus = static_bonus + float(w_hill_raze) * _dilate_box3((board[:, 5:6] != 0).float())
            has_static_bonus = True

    for _ in range(rounds):
        max_l, chosen = _select_unique_action(cur, has_ant_f)
        c0, c1, c2, c3, c4 = chosen

        if priority_mode == "max_l":
            prio = max_l
        elif priority_mode == "max_prob":
            prio = _compute_max_prob_priority(q_ref, cur, chosen, use_chosen_prob=use_chosen_prob)
        else:
            prio = _compute_margin_priority(
                q_ref,
                cur,
                chosen,
                q_floor,
                p_unique_val=p_unique_val,
                clamp_negative=clamp_negative_margin,
            )

        if priority_mode != "max_l" and has_static_bonus:
            prio = prio + static_bonus

        ns_p = torch.cat([c0, c2, prio], dim=1)
        ew_p = torch.cat([c1, c3, prio], dim=1)
        xh = torch.cat([ns_p[..., -1:, :], ns_p, ns_p[..., :1, :]], dim=-2)
        xw = torch.cat([ew_p[..., -1:], ew_p, ew_p[..., :1]], dim=-1)
        in_cn, in_pn = xh[:, 0:1, 2:, :], xh[:, 2:3, 2:, :]
        in_cs, in_ps = xh[:, 1:2, :-2, :], xh[:, 2:3, :-2, :]
        in_ce, in_pe = xw[:, 0:1, :, :-2], xw[:, 2:3, :, :-2]
        in_cw, in_pw = xw[:, 1:2, :, 2:], xw[:, 2:3, :, 2:]

        in_c4 = torch.cat([in_cn, in_ce, in_cs, in_cw], dim=1)
        in_p4 = torch.cat([in_pn, in_pe, in_ps, in_pw], dim=1)
        floor_p = torch.minimum(torch.minimum(in_pn, in_pe), torch.minimum(in_ps, in_pw)) - 1.0
        sp_4 = torch.where(in_c4 > 0.5, in_p4, floor_p)
        best_p = torch.maximum(torch.maximum(sp_4[:, 0:1], sp_4[:, 1:2]), torch.maximum(sp_4[:, 2:3], sp_4[:, 3:4]))

        cand_4 = torch.eq(sp_4, best_p).float() * in_c4 * (1.0 - c4)
        wn = cand_4[:, 0:1]
        rw = 1.0 - wn
        we = cand_4[:, 1:2] * rw
        rw = rw - we
        ws = cand_4[:, 2:3] * rw
        ww = cand_4[:, 3:4] * (rw - ws)

        wns = torch.cat([wn, ws], dim=1)
        wew = torch.cat([we, ww], dim=1)
        wh = torch.cat([wns[..., -1:, :], wns, wns[..., :1, :]], dim=-2)
        ww_pad = torch.cat([wew[..., -1:], wew, wew[..., :1]], dim=-1)
        src_win_4 = torch.cat([
            wh[:, 0:1, :-2, :],
            ww_pad[:, 0:1, :, 2:],
            wh[:, 1:2, 2:, :],
            ww_pad[:, 1:2, :, :-2],
        ], dim=1)
        c_dir = torch.cat([c0, c1, c2, c3], dim=1)
        lose_dir = c_dir * (1.0 - src_win_4)
        cur = cur + torch.cat([lose_dir, zeros_1], dim=1) * (-1e4)
    return cur


class Idea012WavefrontPolicy(nn.Module):
    """冻结 exp100_cal 主干并承载机会成本仲裁、bit-packed 等待计数、条件 STAY 偏置与 Stage 2 校准头的 ONNX 导出模型。"""

    memory_ports = True
    memory_kind = "wavefront"
    memory_planes = WAVEFRONT_N_MEMORY

    def __init__(
        self,
        base_model: nets.GeodesicWavefrontMemory,
        priority_mode: str = "margin",
        arbitrate_rounds: int = 3,
        stay_detour_bias: float = 6.0,
        p_unique: float = 20.0,
        clamp_negative_margin: bool = False,
        pack_wait_counter: bool = False,
        alpha_wait: float = 0.0,
        max_wait: int = 15,
        w_hill_raze: float = 0.0,
        w_combat: float = 0.0,
        w_food: float = 0.0,
        conditional_stay_bias: bool = False,
        stay_bias_open: float = -0.85,
        stay_bias_combat: float = 0.0,
        use_prio_head: bool = False,
        use_chosen_prob: bool = False,
    ):
        super().__init__()
        self.trunk = base_model.trunk
        self.k_steps = int(base_model.k_steps)
        self.register_buffer("deltas", base_model.deltas.clone())
        self.priority_mode = str(priority_mode)
        self.arbitrate_rounds = int(arbitrate_rounds)
        self.stay_detour_bias = float(stay_detour_bias)
        self.p_unique = float(p_unique)
        self.clamp_negative_margin = bool(clamp_negative_margin)
        self.pack_wait_counter = bool(pack_wait_counter)
        self.alpha_wait = float(alpha_wait)
        self.max_wait = int(max_wait)
        self.w_hill_raze = float(w_hill_raze)
        self.w_combat = float(w_combat)
        self.w_food = float(w_food)
        self.conditional_stay_bias = bool(conditional_stay_bias)
        self.stay_bias_open = float(stay_bias_open)
        self.stay_bias_combat = float(stay_bias_combat)
        self.use_prio_head = bool(use_prio_head)
        self.use_chosen_prob = bool(use_chosen_prob)
        if self.use_prio_head:
            self.prio_head = nn.Conv2d(self.trunk.channels, 1, 1)
            nn.init.zeros_(self.prio_head.weight)
            nn.init.zeros_(self.prio_head.bias)
        else:
            self.prio_head = None

    def _unpack_memory(self, board: torch.Tensor, memory_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not self.pack_wait_counter:
            return memory_in, None
        mf0 = memory_in[:, 0:1].float()
        wait_raw = torch.floor(mf0 * 0.5)
        food_clean = torch.clamp(mf0 - 2.0 * wait_raw, min=0.0, max=1.0).to(torch.int8)
        has_ant_f = (board[:, 0:1] != 0).float()
        wait_prev = torch.clamp(wait_raw, min=0.0, max=float(self.max_wait)) * has_ant_f
        mem_clean = torch.cat([food_clean, memory_in[:, 1:6]], dim=1)
        return mem_clean, wait_prev

    def _step_clean_memory(self, board: torch.Tensor, mem_clean_in: torch.Tensor) -> torch.Tensor:
        bf = board.float()
        mf = mem_clean_in.float()
        vis = (board[:, 6:7] != 0)
        not_water = (board[:, 3:4] == 0)

        food_seen = torch.where(vis, bf[:, 2:3], mf[:, 0:1])
        hill_foe_seen = torch.where(vis, bf[:, 5:6], mf[:, 1:2])

        rec_prev = mf[:, 2:3]
        rec_dec = torch.clamp(rec_prev - 1.0, min=1.0)
        recency = torch.where(
            vis,
            torch.full_like(rec_prev, 127.0),
            torch.where(rec_prev > 0.5, rec_dec, torch.zeros_like(rec_prev)),
        )
        explored = recency > 0.5
        passable = explored & not_water

        src_3 = torch.cat([hill_foe_seen > 0.5, food_seen > 0.5, ~explored], dim=1)
        pass_3 = passable.expand(-1, 3, -1, -1)
        deltas = self.deltas.to(dtype=bf.dtype, device=bf.device)
        phi_3 = mf[:, 3:6]
        zeros_3 = torch.zeros_like(phi_3)
        full_3 = torch.full_like(phi_3, 127.0)
        for _ in range(self.k_steps):
            m_n, m_e, m_s, m_w = nets._shift_4nbr_outgoing(phi_3)
            nbr_max = torch.maximum(torch.maximum(m_n, m_s), torch.maximum(m_e, m_w))
            phi_3 = torch.where(src_3, full_3, torch.where(pass_3, torch.clamp(nbr_max - deltas, min=0.0), zeros_3))
        return torch.cat([food_seen, hill_foe_seen, recency, phi_3], dim=1).to(torch.int8)

    def forward_raw_with_features(
        self,
        board: torch.Tensor,
        memory_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """返回屏蔽后未仲裁 logits、干净 int8 记忆、主干特征、等待计数与合并后的战术紧急度加权。"""
        mem_clean_in, wait_prev = self._unpack_memory(board, memory_in)
        mem_clean_next = self._step_clean_memory(board, mem_clean_in)
        mem_in_trunk = torch.cat([mem_clean_next[:, 0:2].float(), mem_clean_next[:, 2:6].float() / 127.0], dim=1)
        features = self.trunk.features(torch.cat([board.float(), mem_in_trunk], dim=1))
        logits = nets.apply_board_action_masks(self.trunk.head(features), board)

        tactical_bonus = None
        need_foe = self.conditional_stay_bias or self.w_combat != 0.0
        need_food = self.w_food != 0.0
        need_hill = self.w_hill_raze != 0.0
        if need_foe or need_food or need_hill:
            tac_in = (torch.cat([board[:, 1:3], board[:, 5:6]], dim=1) != 0).float()
            tac_b3 = _dilate_box3(tac_in)
            foe_box5 = _dilate_box3(tac_b3[:, 0:1]) if need_foe else None
            if self.conditional_stay_bias:
                logits = apply_conditional_stay_bias(
                    logits,
                    board,
                    stay_bias_open=self.stay_bias_open,
                    stay_bias_combat=self.stay_bias_combat,
                    foe_box5=foe_box5,
                )
            terms = []
            if self.w_combat != 0.0 and foe_box5 is not None:
                terms.append(float(self.w_combat) * foe_box5)
            if self.w_food != 0.0:
                terms.append(float(self.w_food) * tac_b3[:, 1:2])
            if self.w_hill_raze != 0.0:
                terms.append(float(self.w_hill_raze) * tac_b3[:, 2:3])
            if terms:
                tactical_bonus = terms[0]
                for t in terms[1:]:
                    tactical_bonus = tactical_bonus + t
        return logits, mem_clean_next, features, wait_prev, tactical_bonus

    def forward(
        self,
        board: torch.Tensor,
        memory_in: torch.Tensor,
        external_wait_counts: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits_masked, mem_clean_next, features, wait_prev, tactical_bonus = self.forward_raw_with_features(board, memory_in)
        wait_used = external_wait_counts if external_wait_counts is not None else wait_prev
        prio_offset = self.prio_head(features) if self.prio_head is not None else None

        if self.arbitrate_rounds > 0:
            policy = arbitrate_policy_logits_v2(
                logits_masked,
                board,
                rounds=self.arbitrate_rounds,
                stay_detour_bias=self.stay_detour_bias,
                priority_mode=self.priority_mode,
                wait_counts=wait_used,
                priority_offset=prio_offset,
                p_unique=self.p_unique,
                clamp_negative_margin=self.clamp_negative_margin,
                alpha_wait=self.alpha_wait,
                w_hill_raze=self.w_hill_raze,
                w_combat=self.w_combat,
                w_food=self.w_food,
                use_chosen_prob=self.use_chosen_prob,
                tactical_bonus=tactical_bonus,
            )
        else:
            policy = logits_masked

        if self.pack_wait_counter and wait_prev is not None:
            has_ant = board[:, 0:1] != 0
            raw_move = logits_masked.argmax(dim=1, keepdim=True) != 4
            final_stay = policy.argmax(dim=1, keepdim=True) == 4
            yielded = has_ant & raw_move & final_stay
            wait_next = torch.where(
                yielded,
                torch.clamp(wait_prev + 1.0, max=float(self.max_wait)),
                torch.zeros_like(wait_prev),
            )
            packed_0 = (mem_clean_next[:, 0:1].float() + 2.0 * wait_next).to(torch.int8)
            mem_out = torch.cat([packed_0, mem_clean_next[:, 1:6]], dim=1)
            return policy, mem_out
        return policy, mem_clean_next


def load_exp100_base_model(
    weights_path: Path | None = None,
    stay_logit_bias: float = -0.75,
    stay_detour_bias: float = 6.0,
    arbitrate_rounds: int = 3,
    device: str = "cpu",
) -> nets.GeodesicWavefrontMemory:
    """加载冻结的 exp100/k4/best.pt 权重并重建 exp100_cal 等价模型。"""
    w_path = weights_path or resolve_repo_asset("runs/exp100/k4/best.pt")
    state = torch.load(w_path, map_location=device, weights_only=True)
    spec = dict(state["spec"])
    model = nets.build(spec, memory="wavefront").to(device)
    model.load_state_dict(state["trunk"], strict=True)
    model.stay_detour_bias = float(stay_detour_bias)
    model.arbitrate_rounds = int(arbitrate_rounds)
    if stay_logit_bias != 0.0:
        with torch.no_grad():
            model.trunk.head.bias[4] += float(stay_logit_bias)
    model.eval()
    return model


def load_exp085_fix_model(
    onnx_path: Path | None = None,
    arbitrate_rounds: int = 0,
    stay_detour_bias: float = 0.0,
    priority_mode: str = "max_l",
    device: str = "cpu",
) -> tuple[nn.Module, bool]:
    """从 models/exp085_fix/model.onnx 恢复冻结权重，返回 `(model, uses_arbitration)`。"""
    mp_path = onnx_path or resolve_repo_asset("models/exp085_fix/model.onnx")
    onnx_model = onnx.load(str(mp_path))
    inits = {t.name: nh.to_array(t) for t in onnx_model.graph.initializer}
    base = nets.build({"arch": "trunk", "channels": 40, "blocks": 3, "dilate": True}, memory="where").to(device)
    sd = base.state_dict()
    new_sd = {
        k: (torch.from_numpy(inits["sources"].astype(np.int64)) if k == "sources"
            else torch.from_numpy(inits[f"{k}_h"].astype(np.float32)))
        for k in sd
    }
    base.load_state_dict(new_sd, strict=True)
    base.eval()
    if arbitrate_rounds <= 0:
        return base, False

    class _Exp085Arbitrated(nn.Module):
        memory_ports = True
        memory_kind = "where"
        memory_planes = N_MEMORY

        def __init__(self, inner: nn.Module):
            super().__init__()
            self.inner = inner

        def forward(self, board: torch.Tensor, memory_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            logits, mem_out = self.inner(board, memory_in)
            logits = nets.apply_board_action_masks(logits, board)
            logits = arbitrate_policy_logits_v2(
                logits,
                board,
                rounds=arbitrate_rounds,
                stay_detour_bias=stay_detour_bias,
                priority_mode=priority_mode,
            )
            return logits, mem_out

    return _Exp085Arbitrated(base).eval(), True


def resolve_model_dir(name_or_path: str | Path) -> Path:
    """从工作区 models/、主仓库 models/ 或 ants-starter/models/ 解析已导出模型目录。"""
    p = Path(name_or_path)
    if p.exists():
        return p.resolve()
    candidates = [
        BASELINES_ROOT.parent / "models" / str(name_or_path),
        MAIN_REPO_ROOT / "models" / str(name_or_path),
        Path("/home/host/project/ants-starter/models") / str(name_or_path),
    ]
    for c in candidates:
        if (c / "model.onnx").is_file() and (c / "manifest.json").is_file():
            return c.resolve()
    raise FileNotFoundError(f"未找到模型目录: {name_or_path}")


class OnnxSeatDriver:
    """通过 ONNX Runtime 按平台真实 memory_in->memory 契约驱动任意已导出模型。"""

    def __init__(self, model_dir: str | Path, name: str | None = None):
        mdir = resolve_model_dir(model_dir)
        self.name = name or mdir.name
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(mdir / "model.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
        inputs = {i.name: i for i in self.session.get_inputs()}
        outputs = [o.name for o in self.session.get_outputs()]
        self.uses_memory = "memory_in" in inputs and "memory" in outputs
        self.mem_planes = int(inputs["memory_in"].shape[1]) if self.uses_memory else 0

    def init_state(self) -> dict[str, Any]:
        return {"mem": None}

    def step_obs(self, obs: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
        rows, cols = int(obs["size"][0]), int(obs["size"][1])
        mine = obs.get("mine", [])
        feed: dict[str, np.ndarray] = {"board": encode(obs)}
        if self.uses_memory:
            mem = state["mem"]
            if mem is None or mem.shape[2:] != (rows, cols):
                mem = np.zeros((1, self.mem_planes, rows, cols), dtype=np.int8)
            feed["memory_in"] = mem
            pol, mem_next = self.session.run(["policy", "memory"], feed)
            state["mem"] = mem_next
        else:
            pol = self.session.run(["policy"], feed)[0]

        if not mine:
            return {
                "order_str": "",
                "actions": [],
                "raw_actions": [],
                "raw_logits": np.zeros((0, N_MOVES), dtype=np.float32),
                "post_logits": np.zeros((0, N_MOVES), dtype=np.float32),
            }
        rr = np.array([int(r) for r, _ in mine], dtype=np.int64)
        cc = np.array([int(c) for _, c in mine], dtype=np.int64)
        ant_logits = pol[0][:, rr, cc].T
        acts = ant_logits.argmax(axis=1).astype(np.int64)
        return {
            "order_str": "".join(MOVES[int(a)] for a in acts),
            "actions": [int(a) for a in acts],
            "raw_actions": [int(a) for a in acts],
            "raw_logits": ant_logits,
            "post_logits": ant_logits,
        }


class PolicySeatDriver:
    """统一驱动冻结 PyTorch 策略（支持 exp100_cal 变体、exp085_fix、greedy_wavefront 与外部等待计数消融）。"""

    def __init__(
        self,
        name: str,
        kind: str,
        model: nn.Module | None = None,
        arbitrate_rounds: int = 0,
        stay_detour_bias: float = 0.0,
        priority_mode: str = "margin",
        track_per_ant_yield: bool = False,
        yield_track_mode: str = "stay_only",
        alpha_wait: float = 0.0,
        hill_lead: int = 8,
        device: str = "cpu",
    ):
        self.name = name
        self.kind = kind
        self.model = model
        self.arbitrate_rounds = int(arbitrate_rounds)
        self.stay_detour_bias = float(stay_detour_bias)
        self.priority_mode = str(priority_mode)
        self.track_per_ant_yield = bool(track_per_ant_yield)
        self.yield_track_mode = str(yield_track_mode)
        self.alpha_wait = float(alpha_wait)
        self.teacher = Teacher(hill_lead=hill_lead) if kind == "greedy_wavefront" else None
        self.device = torch.device(device)

    def init_state(self) -> dict[str, Any]:
        return {
            "model_mem": None,
            "where_mem": None,
            "ant_waits": {},
        }

    def _greedy_wavefront_logits(self, obs: dict[str, Any], state: dict[str, Any]) -> torch.Tensor:
        rows, cols = int(obs["size"][0]), int(obs["size"][1])
        water, seen = known(obs)
        state["where_mem"] = remember(state["where_mem"], obs, mode="where")
        dist = self.teacher.field(obs, water, seen, state["where_mem"])
        food_mask = np.zeros((rows, cols), dtype=bool)
        if obs.get("food"):
            f_arr = np.asarray(obs["food"], dtype=np.int64)
            food_mask[f_arr[:, 0], f_arr[:, 1]] = True
        own_hills = {(int(h[0]), int(h[1])) for h in obs.get("hills", []) if len(h) >= 3 and h[2] == 0}
        logits = torch.full((1, N_MOVES, rows, cols), -1e4, dtype=torch.float32, device=self.device)
        for r, c in obs.get("mine", []):
            cur_d = int(dist[r, c])
            for d_idx, (dr, dc) in enumerate(DELTAS):
                nr, nc = (r + dr) % rows, (c + dc) % cols
                if not water[nr, nc] and not food_mask[nr, nc]:
                    nd = int(dist[nr, nc])
                    if cur_d >= int(FAR) and nd >= int(FAR):
                        logits[0, d_idx, r, c] = 0.0
                    else:
                        logits[0, d_idx, r, c] = float(max(-20.0, min(20.0, (cur_d - nd) * 2.0)))
            logits[0, 4, r, c] = -20.0 if (r, c) in own_hills else -0.5
        return logits

    def step_obs(
        self,
        obs: dict[str, Any],
        state: dict[str, Any],
    ) -> dict[str, Any]:
        rows, cols = int(obs["size"][0]), int(obs["size"][1])
        mine = obs.get("mine", [])
        ids = obs.get("ids", list(range(len(mine))))
        board_np = encode(obs)
        board_t = torch.from_numpy(board_np).to(self.device)

        with torch.no_grad():
            if self.kind == "greedy_wavefront":
                logits_raw = self._greedy_wavefront_logits(obs, state)
                logits_masked = nets.apply_board_action_masks(logits_raw, board_t)
                if self.arbitrate_rounds > 0:
                    logits_post = arbitrate_policy_logits_v2(
                        logits_masked,
                        board_t,
                        rounds=self.arbitrate_rounds,
                        stay_detour_bias=self.stay_detour_bias,
                        priority_mode=self.priority_mode,
                    )
                else:
                    logits_post = logits_masked
            elif self.kind == "exp085_fix":
                where_mem = remember(state["where_mem"], obs, mode="where")
                state["where_mem"] = where_mem
                mem_t = torch.from_numpy(encode_memory(where_mem, (rows, cols))).to(self.device)
                inner = getattr(self.model, "inner", self.model)
                logits_raw, _ = inner(board_t, mem_t)
                if self.arbitrate_rounds > 0:
                    logits_masked = nets.apply_board_action_masks(logits_raw, board_t)
                    logits_post = arbitrate_policy_logits_v2(
                        logits_masked,
                        board_t,
                        rounds=self.arbitrate_rounds,
                        stay_detour_bias=self.stay_detour_bias,
                        priority_mode=self.priority_mode,
                    )
                else:
                    logits_masked = logits_raw
                    logits_post = logits_raw
            elif self.kind == "idea012_wavefront":
                mem_t = state["model_mem"]
                if mem_t is None or tuple(mem_t.shape[2:]) != (rows, cols):
                    mem_t = torch.zeros((1, WAVEFRONT_N_MEMORY, rows, cols), dtype=torch.int8, device=self.device)
                ext_wait = None
                if self.track_per_ant_yield and mine:
                    ext_wait = torch.zeros((1, 1, rows, cols), dtype=torch.float32, device=self.device)
                    for (r, c), ant_id in zip(mine, ids):
                        ext_wait[0, 0, r, c] = float(state["ant_waits"].get(int(ant_id), 0))
                logits_masked, _, _, _, _ = self.model.forward_raw_with_features(board_t, mem_t)
                logits_post, mem_next = self.model(board_t, mem_t, external_wait_counts=ext_wait)
                state["model_mem"] = mem_next.detach()
            else:
                raise ValueError(f"未知的策略驱动类型: {self.kind!r}")

        if not mine:
            return {
                "order_str": "",
                "actions": [],
                "raw_actions": [],
                "raw_logits": np.zeros((0, N_MOVES), dtype=np.float32),
                "post_logits": np.zeros((0, N_MOVES), dtype=np.float32),
            }

        rr = np.array([int(r) for r, _ in mine], dtype=np.int64)
        cc = np.array([int(c) for _, c in mine], dtype=np.int64)
        raw_np = logits_masked[0].detach().cpu().numpy()[:, rr, cc].T
        post_np = logits_post[0].detach().cpu().numpy()[:, rr, cc].T
        raw_acts = raw_np.argmax(axis=1).astype(np.int64)
        post_acts = post_np.argmax(axis=1).astype(np.int64)

        if self.track_per_ant_yield:
            new_waits: dict[int, int] = {}
            for idx, ant_id in enumerate(ids):
                aid = int(ant_id)
                prev_w = int(state["ant_waits"].get(aid, 0))
                if self.yield_track_mode == "stay_only":
                    yielded = (raw_acts[idx] != HOLD) and (post_acts[idx] == HOLD)
                else:
                    yielded = (raw_acts[idx] != HOLD) and (post_acts[idx] != raw_acts[idx])
                new_waits[aid] = min(15, prev_w + 1) if yielded else 0
            state["ant_waits"] = new_waits

        order_str = "".join(MOVES[int(a)] for a in post_acts)
        return {
            "order_str": order_str,
            "actions": [int(a) for a in post_acts],
            "raw_actions": [int(a) for a in raw_acts],
            "raw_logits": raw_np,
            "post_logits": post_np,
        }


def export_and_probe_onnx(
    model: nn.Module,
    out_dir: Path,
    method: str,
    summary: str = "",
    notes: str = "",
    memory_flat_bytes: int = 102400,
    memory_cell_bytes: int = 1,
    strict_certify: bool = False,
) -> dict[str, Any]:
    """导出 ONNX 模型，执行 tinybrains check --json 与 PyTorch/ORT 数值一致性验证，返回完整探测记录。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "model.onnx"
    manifest_path = out_dir / "manifest.json"

    mem_kind = getattr(model, "memory_kind", "wavefront")
    manifest_str = adapters.dumps(f"tb.{out_dir.name}", memory=mem_kind, ants=False)
    manifest_path.write_text(manifest_str, encoding="utf-8")

    model.eval()
    export.to_onnx(model, model_path)
    if export.classes()["_"]["dtype"]["default"] == "fp16":
        export.halve(model_path)
    export.shorten(model_path)

    os.environ["TINYBRAINS_REGISTRY"] = resolve_registry_path()
    said = export.verdict(
        model_path,
        manifest_path,
        memory_flat_bytes=memory_flat_bytes,
        memory_cell_bytes=memory_cell_bytes,
    )
    problems = export.certify("micro", said)
    metrics = export.report("micro", said) | export.shape_of(model)
    metrics["surface"] = said.get("surface")
    metrics["probe"] = said.get("probe")
    metrics["ok"] = bool(said.get("ok"))
    metrics["reason"] = said.get("reason")
    metrics["certify_problems"] = problems
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "verdict.json").write_text(json.dumps(said, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    export.write_card(
        out_dir,
        out_dir.name,
        method,
        metrics,
        summary or f"IDEA-012 micro-class policy ({out_dir.name}).",
        notes,
        export.command("tools.run_idea012", ["--probe-dir", str(out_dir)]),
    )

    parity = verify_pytorch_ort_parity(model, model_path)
    metrics["pytorch_ort_parity"] = parity
    if strict_certify and problems:
        raise SystemExit(f"{out_dir} 未通过规格检查: {problems}")
    return metrics


def verify_pytorch_ort_parity(
    model: nn.Module,
    onnx_path: Path,
    seed: int = 20261227,
) -> dict[str, Any]:
    """检验 PyTorch 与 fp16 导出 ONNX 在 ORT 上的动作与 int8 记忆逐位一致性（M75）。"""
    rng = np.random.RandomState(seed)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    mem_planes = int(getattr(model, "memory_planes", WAVEFRONT_N_MEMORY))
    max_mem_diff = 0
    max_pol_diff = 0.0
    action_flips = 0
    total_cells = 0

    for h, w in ((24, 24), (36, 48)):
        b_np = np.zeros((1, N_PLANES, h, w), dtype=np.int8)
        b_np[0, 6] = 1
        b_np[0, 3, 2, :] = 1
        b_np[0, 2, 4, 4] = 1
        b_np[0, 4, 8, 8] = 1
        b_np[0, 5, 16, 16] = 1
        pts = rng.choice(h * w, size=18, replace=False)
        for p in pts:
            r, c = divmod(int(p), w)
            if b_np[0, 3, r, c] == 0 and b_np[0, 2, r, c] == 0:
                b_np[0, 0, r, c] = 1
        foe_pts = rng.choice(h * w, size=6, replace=False)
        for p in foe_pts:
            r, c = divmod(int(p), w)
            if b_np[0, 0, r, c] == 0 and b_np[0, 3, r, c] == 0:
                b_np[0, 1, r, c] = 1

        pt_mem = torch.zeros((1, mem_planes, h, w), dtype=torch.int8)
        ort_mem = np.zeros((1, mem_planes, h, w), dtype=np.int8)
        for _ in range(4):
            with torch.no_grad():
                pt_pol, pt_mem = model(torch.from_numpy(b_np), pt_mem)
            ort_pol, ort_mem = sess.run(None, {"board": b_np, "memory_in": ort_mem})
            mem_diff = int(np.max(np.abs(pt_mem.numpy().astype(np.int32) - ort_mem.astype(np.int32))))
            pol_diff = float(np.max(np.abs(pt_pol.numpy() - ort_pol)))
            max_mem_diff = max(max_mem_diff, mem_diff)
            max_pol_diff = max(max_pol_diff, pol_diff)
            ant_mask = b_np[0, 0] != 0
            pt_acts = pt_pol.numpy()[0].argmax(axis=0)[ant_mask]
            ort_acts = ort_pol[0].argmax(axis=0)[ant_mask]
            action_flips += int(np.sum(pt_acts != ort_acts))
            total_cells += int(ant_mask.sum())
    return {
        "max_mem_i8_diff": max_mem_diff,
        "max_policy_abs_diff": round(max_pol_diff, 6),
        "action_flips": action_flips,
        "total_ant_cells_checked": total_cells,
    }


class WasmBridge:
    """持久化的官方 Wasm 引擎子进程封装（直接调用 dist/viz/engine/tb-ants.js）。"""

    def __init__(self, work_dir: Path | None = None):
        dist_dir = resolve_repo_asset("dist")
        tb_ants_js = dist_dir / "viz" / "engine" / "tb-ants.js"
        if not tb_ants_js.exists():
            raise FileNotFoundError(f"未找到 Wasm 引擎 JS 入口: {tb_ants_js}")
        wdir = work_dir or IDEA012_TMP_DIR
        wdir.mkdir(parents=True, exist_ok=True)
        self.worker_script = wdir / "wasm_worker.mjs"
        self.worker_script.write_text(_WASM_WORKER_JS, encoding="utf-8")
        self.proc = subprocess.Popen(
            ["node", str(self.worker_script), tb_ants_js.as_uri()],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._req_id = 0

    def _call(self, fn: str, payload: dict[str, Any]) -> dict[str, Any]:
        self._req_id += 1
        req = {"id": self._req_id, "fn": fn, "input": payload}
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("WasmBridge Node 子进程已意外终止")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(f"WasmBridge 调用 {fn} 失败 [{resp.get('code')}]: {resp.get('error')}")
        return resp["result"]

    def worldgen(self, seed: int, board_map: dict[str, Any], max_turns: int = 1000) -> dict[str, Any]:
        return self._call("tb.ants.worldgen", {"seeds": [int(seed)], "map": board_map, "max_turns": int(max_turns)})

    def observe(self, wave_state: str) -> list[dict[str, Any]]:
        return self._call("tb.ants.observe", {"wave_state": wave_state})["views"]

    def step(self, wave_state: str, actions_str_per_seat: list[str]) -> dict[str, Any]:
        actions = [list(s) for s in actions_str_per_seat]
        return self._call("tb.ants.step", {"wave_state": wave_state, "actions": actions})

    def finish(self, wave_state: str) -> dict[str, Any]:
        return self._call("tb.ants.finish", {"wave_state": wave_state})["results"][0]

    def replay_decode(self, replay: dict[str, Any], from_turn: int | None = None, to_turn: int | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"payload": replay}
        if from_turn is not None:
            payload["from"] = int(from_turn)
        if to_turn is not None:
            payload["to"] = int(to_turn)
        if from_turn is None and to_turn is None:
            payload["from"] = 0
            payload["to"] = int(replay.get("turns", 0))
        return self._call("tb.ants.replay-decode", payload)

    def close(self) -> None:
        if self.proc.poll() is None:
            if self.proc.stdin is not None:
                self.proc.stdin.close()
            self.proc.wait(timeout=10)

    def __enter__(self) -> "WasmBridge":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def _destinations_for_actions(
    mine: list[list[int]],
    actions: list[int],
    water: np.ndarray,
    food: np.ndarray,
) -> list[tuple[int, int]]:
    rows, cols = water.shape
    out: list[tuple[int, int]] = []
    for (r, c), act in zip(mine, actions):
        if act == HOLD:
            out.append((int(r), int(c)))
        else:
            dr, dc = DELTAS[int(act)]
            nr, nc = (int(r) + dr) % rows, (int(c) + dc) % cols
            if water[nr, nc] or food[nr, nc]:
                out.append((int(r), int(c)))
            else:
                out.append((nr, nc))
    return out


def _single_ant_margins(q_ref_ant: np.ndarray, cur_ant: np.ndarray, act: int, p_unique: float = 20.0) -> float:
    """计算单只蚂蚁在当前合法集合上选择 act 相对于最优合法替代动作的机会成本差值。"""
    legal = [a for a in range(N_MOVES) if cur_ant[a] > -5000.0 and a != act]
    if not legal:
        return float(p_unique)
    best_alt = max(float(q_ref_ant[a]) for a in legal)
    return float(q_ref_ant[act]) - best_alt


def audit_conflicts_and_t10_on_replays(
    bridge: WasmBridge,
    replay_paths: list[Path],
    target_label: str = "exp100_cal",
    shift_constants: tuple[float, ...] = (2.0, 5.0, 10.0),
    seed: int = 20261227,
    max_conflict_records: int = 2500,
    max_shift_trials: int = 400,
) -> dict[str, Any]:
    """在既有 exp100_cal 回放中重建冲突状态，量化让路损失及 T10 常数平移翻转率（M41/M42）。"""
    base_model = load_exp100_base_model()
    rng = random.Random(seed)
    total_replays = 0
    total_seat_turns = 0
    total_ant_decisions = 0
    total_raw_conflicts = 0
    priority_inversions = 0
    excess_cost_sum = 0.0
    max_l_excess_list: list[float] = []

    shift_trials = 0
    shift_flips_by_c: dict[str, dict[str, int]] = {
        str(c): {"max_l_flips": 0, "max_prob_flips": 0, "margin_flips": 0}
        for c in shift_constants
    }
    random_shift_flips = {"max_l": 0, "max_prob": 0, "margin": 0, "total": 0}
    sampled_conflicts: list[dict[str, Any]] = []

    for rp_idx, rp_path in enumerate(replay_paths, 1):
        replay = json.loads(rp_path.read_text(encoding="utf-8"))
        seats_meta = replay.get("seats", [])
        target_seats = [int(s["seat"]) for s in seats_meta if s.get("label") == target_label]
        if not target_seats:
            continue
        total_replays += 1
        if total_replays == 1 or total_replays % 10 == 0 or rp_idx == len(replay_paths):
            print(f"[EXP-120] 审计进度 {rp_idx}/{len(replay_paths)}: {rp_path.name} (已发现原始冲突 {total_raw_conflicts})", flush=True)
        board_map = replay["map"]
        rows, cols = int(board_map["rows"]), int(board_map["cols"])
        max_turns = int(replay.get("max_turns", 1000))
        wg = bridge.worldgen(int(replay["seed"]), board_map, max_turns=max_turns)
        ws = wg["wave_state"]

        mem_by_seat = {
            s: torch.zeros((1, WAVEFRONT_N_MEMORY, rows, cols), dtype=torch.int8)
            for s in target_seats
        }

        deltas = replay.get("deltas", [])
        for turn_idx, d in enumerate(deltas):
            views = bridge.observe(ws)
            view_by_seat = {int(v["seat"]): v["view"] for v in views}
            for s in target_seats:
                obs = view_by_seat.get(s)
                if obs is None:
                    continue
                total_seat_turns += 1
                mine = obs.get("mine", [])
                if not mine:
                    continue
                total_ant_decisions += len(mine)
                b_np = encode(obs)
                board_t = torch.from_numpy(b_np)
                with torch.no_grad():
                    logits_raw, mem_next = base_model.forward_raw(board_t, mem_by_seat[s])
                    mem_by_seat[s] = mem_next.detach()

                raw_np = logits_raw[0].numpy()
                rr = np.array([int(r) for r, _ in mine], dtype=np.int64)
                cc = np.array([int(c) for _, c in mine], dtype=np.int64)
                q_ants = raw_np[:, rr, cc].T  # [N, 5]

                cur_0 = q_ants.copy()
                raw_arg = cur_0.argmax(axis=1)
                has_dir = cur_0[:, :4].max(axis=1) > -5000.0
                for idx_a in range(len(mine)):
                    if raw_arg[idx_a] != HOLD and has_dir[idx_a]:
                        cur_0[idx_a, HOLD] -= 6.0
                intent_acts = cur_0.argmax(axis=1).tolist()
                water_mask = b_np[0, 3] != 0
                food_mask = b_np[0, 2] != 0
                dests = _destinations_for_actions(mine, intent_acts, water_mask, food_mask)

                by_dest: dict[tuple[int, int], list[int]] = {}
                for idx_a, dst in enumerate(dests):
                    if intent_acts[idx_a] != HOLD:
                        by_dest.setdefault(dst, []).append(idx_a)

                stay_cells = {tuple(mine[idx_a]) for idx_a, a in enumerate(intent_acts) if a == HOLD}
                real_conflicts = [
                    (dst, contenders)
                    for dst, contenders in by_dest.items()
                    if len(contenders) >= 2 and dst not in stay_cells
                ]
                if not real_conflicts:
                    continue

                with torch.no_grad():
                    logits_max_l = nets.arbitrate_policy_logits(logits_raw, board_t, rounds=3, stay_detour_bias=6.0)
                    logits_max_p = arbitrate_policy_logits_v2(
                        logits_raw, board_t, rounds=3, stay_detour_bias=6.0, priority_mode="max_prob"
                    )
                    logits_margin = arbitrate_policy_logits_v2(
                        logits_raw, board_t, rounds=3, stay_detour_bias=6.0, priority_mode="margin"
                    )

                post_l_acts = logits_max_l[0].numpy()[:, rr, cc].T.argmax(axis=1).tolist()
                post_p_acts = logits_max_p[0].numpy()[:, rr, cc].T.argmax(axis=1).tolist()
                post_m_acts = logits_margin[0].numpy()[:, rr, cc].T.argmax(axis=1).tolist()

                for dst, contenders in real_conflicts:
                    total_raw_conflicts += 1
                    margins = [_single_ant_margins(q_ants[i], cur_0[i], intent_acts[i]) for i in contenders]
                    winners_l = [i for i in contenders if post_l_acts[i] == intent_acts[i]]
                    winners_p = [i for i in contenders if post_p_acts[i] == intent_acts[i]]
                    winners_m = [i for i in contenders if post_m_acts[i] == intent_acts[i]]

                    best_margin = max(margins)
                    if len(winners_l) == 1:
                        w_idx = contenders.index(winners_l[0])
                        w_margin = margins[w_idx]
                        if w_margin + 1e-6 < best_margin:
                            priority_inversions += 1
                            ex = best_margin - w_margin
                            excess_cost_sum += ex
                            max_l_excess_list.append(ex)

                    if len(sampled_conflicts) < max_conflict_records:
                        sampled_conflicts.append({
                            "replay_path": str(rp_path),
                            "match_id": replay.get("match_id", rp_path.stem),
                            "map_id": replay.get("map_id", MISSING_VALUE),
                            "seat": s,
                            "branch_turn": int(turn_idx),
                            "dest": [int(dst[0]), int(dst[1])],
                            "contender_coords": [[int(mine[i][0]), int(mine[i][1])] for i in contenders],
                            "winner_max_l_margin": margins[contenders.index(winners_l[0])] if len(winners_l) == 1 else None,
                            "best_margin": float(best_margin),
                            "excess_cost": float(best_margin - margins[contenders.index(winners_l[0])]) if len(winners_l) == 1 else 0.0,
                            "inverted": bool(len(winners_l) == 1 and margins[contenders.index(winners_l[0])] + 1e-6 < best_margin),
                        })

                    # T10 常数平移压力测试：仅对竞争集合内受试蚂蚁全部 5 动作同时加减标量常数 c，保持 softmax 严格不变
                    if len(winners_l) == 1 and len(winners_p) == 1 and len(winners_m) == 1 and shift_trials < max_shift_trials:
                        shift_trials += 1
                        w_l = winners_l[0]
                        w_p = winners_p[0]
                        w_m = winners_m[0]

                        for c_val in shift_constants:
                            # 对胜者减去常数 c_val（或对首位败者加上 c_val）保持单蚂蚁概率严格恒等
                            s_board = torch.zeros((1, N_PLANES, 6, 6), dtype=torch.int8)
                            s_logits = torch.full((1, N_MOVES, 6, 6), -1e4, dtype=torch.float32)
                            losers = [i for i in contenders if i != w_l]
                            probe_ants = [w_l] + losers[:3]
                            for slot_k, a_i in enumerate(probe_ants):
                                pr, pc = 2 + (slot_k // 2), 2 + (slot_k % 2)
                                s_board[0, 0, pr, pc] = 1
                                shift_amt = -float(c_val) if slot_k == 0 else 0.0
                                # 全部 4 个方向映射至统一虚拟格 (1, 2) 以单轮精准比较这组蚂蚁
                                s_logits[0, :, pr, pc] = torch.from_numpy(q_ants[a_i]) + shift_amt
                            # 构造真实局部小网格以直接走完相同仲裁器（保持原始空间相对位置仅对这些蚂蚁注入平移）
                            shift_map = torch.zeros_like(logits_raw)
                            for a_i in contenders:
                                sr, sc = mine[a_i]
                                if a_i == w_l:
                                    shift_map[0, :, sr, sc] -= float(c_val)
                            logits_shifted = logits_raw + shift_map
                            with torch.no_grad():
                                sh_l = nets.arbitrate_policy_logits(logits_shifted, board_t, rounds=3, stay_detour_bias=6.0)
                                sh_p = arbitrate_policy_logits_v2(logits_shifted, board_t, rounds=3, stay_detour_bias=6.0, priority_mode="max_prob")
                                sh_m = arbitrate_policy_logits_v2(logits_shifted, board_t, rounds=3, stay_detour_bias=6.0, priority_mode="margin")
                            new_wl = [i for i in contenders if int(sh_l[0, :, mine[i][0], mine[i][1]].argmax().item()) == intent_acts[i]]
                            new_wp = [i for i in contenders if int(sh_p[0, :, mine[i][0], mine[i][1]].argmax().item()) == intent_acts[i]]
                            new_wm = [i for i in contenders if int(sh_m[0, :, mine[i][0], mine[i][1]].argmax().item()) == intent_acts[i]]
                            if new_wl != [w_l]:
                                shift_flips_by_c[str(c_val)]["max_l_flips"] += 1
                            if new_wp != [w_p]:
                                shift_flips_by_c[str(c_val)]["max_prob_flips"] += 1
                            if new_wm != [w_m]:
                                shift_flips_by_c[str(c_val)]["margin_flips"] += 1

                        # 随机全盘每只蚂蚁独立常数偏移 c_i ~ U[-5, 5]
                        rand_shift = torch.zeros_like(logits_raw)
                        for sr, sc in mine:
                            rand_shift[0, :, sr, sc] = rng.uniform(-5.0, 5.0)
                        logits_rand = logits_raw + rand_shift
                        with torch.no_grad():
                            rl_l = nets.arbitrate_policy_logits(logits_rand, board_t, rounds=3, stay_detour_bias=6.0)
                            rl_p = arbitrate_policy_logits_v2(logits_rand, board_t, rounds=3, stay_detour_bias=6.0, priority_mode="max_prob")
                            rl_m = arbitrate_policy_logits_v2(logits_rand, board_t, rounds=3, stay_detour_bias=6.0, priority_mode="margin")
                        rwl = [i for i in contenders if int(rl_l[0, :, mine[i][0], mine[i][1]].argmax().item()) == intent_acts[i]]
                        rwp = [i for i in contenders if int(rl_p[0, :, mine[i][0], mine[i][1]].argmax().item()) == intent_acts[i]]
                        rwm = [i for i in contenders if int(rl_m[0, :, mine[i][0], mine[i][1]].argmax().item()) == intent_acts[i]]
                        random_shift_flips["total"] += 1
                        if rwl != [w_l]:
                            random_shift_flips["max_l"] += 1
                        if rwp != [w_p]:
                            random_shift_flips["max_prob"] += 1
                        if rwm != [w_m]:
                            random_shift_flips["margin"] += 1

            st = bridge.step(ws, d["a"])
            ws = st["wave_state"]

    shift_rates = {}
    for c_key, counts in shift_flips_by_c.items():
        denom = max(shift_trials, 1)
        shift_rates[c_key] = {
            "trials": shift_trials,
            "max_l_m41_flip_rate": round(counts["max_l_flips"] / denom, 6),
            "max_prob_m41_flip_rate": round(counts["max_prob_flips"] / denom, 6),
            "margin_m41_flip_rate": round(counts["margin_flips"] / denom, 6),
            "max_l_flips": counts["max_l_flips"],
            "max_prob_flips": counts["max_prob_flips"],
            "margin_flips": counts["margin_flips"],
        }

    rtot = max(random_shift_flips["total"], 1)
    return {
        "replays_audited": total_replays,
        "target_label": target_label,
        "seat_turns_audited": total_seat_turns,
        "ant_decisions_audited": total_ant_decisions,
        "raw_conflicts_total": total_raw_conflicts,
        "max_l_priority_inversions": priority_inversions,
        "inversion_rate": round(priority_inversions / max(total_raw_conflicts, 1), 6),
        "m42_excess_opportunity_cost_mean": round(excess_cost_sum / max(total_raw_conflicts, 1), 6),
        "m42_excess_cost_on_inverted_mean": round(float(np.mean(max_l_excess_list)) if max_l_excess_list else 0.0, 6),
        "t10_shift_sensitivity_by_c": shift_rates,
        "t10_random_shift_m41": {
            "trials": random_shift_flips["total"],
            "max_l_m41_flip_rate": round(random_shift_flips["max_l"] / rtot, 6),
            "max_prob_m41_flip_rate": round(random_shift_flips["max_prob"] / rtot, 6),
            "margin_m41_flip_rate": round(random_shift_flips["margin"] / rtot, 6),
        },
        "conflict_samples": sampled_conflicts,
    }


def _reconstruct_memory_until(
    bridge: WasmBridge,
    replay: dict[str, Any],
    branch_turn: int,
    seat_drivers: dict[int, PolicySeatDriver],
) -> tuple[str, dict[int, dict[str, Any]]]:
    """从 t=0 精准重放到 branch_turn，返回 `(wave_state, seat_states)`。"""
    board_map = replay["map"]
    max_turns = int(replay.get("max_turns", 1000))
    wg = bridge.worldgen(int(replay["seed"]), board_map, max_turns=max_turns)
    ws = wg["wave_state"]
    states = {s: drv.init_state() for s, drv in seat_drivers.items()}
    deltas = replay["deltas"]
    for t in range(branch_turn):
        views = bridge.observe(ws)
        for v in views:
            s = int(v["seat"])
            if s in seat_drivers:
                seat_drivers[s].step_obs(v["view"], states[s])
        st = bridge.step(ws, deltas[t]["a"])
        ws = st["wave_state"]
    return ws, states


def _clone_state_dict(state: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if "mem" in state:
        out["mem"] = state["mem"].copy() if state["mem"] is not None else None
    if "model_mem" in state:
        out["model_mem"] = state["model_mem"].clone() if state["model_mem"] is not None else None
    if "where_mem" in state:
        out["where_mem"] = (
            {k: [list(pt) for pt in v] for k, v in state["where_mem"].items()}
            if state["where_mem"] is not None else None
        )
    if "ant_waits" in state:
        out["ant_waits"] = dict(state["ant_waits"])
    return out


def _evaluate_window_events(
    frames: list[dict[str, Any]],
    orders_per_turn: list[list[str]],
    focal_seat: int,
) -> dict[str, Any]:
    """统计分叉窗口内的主动摧毁蚁穴（M11）、敌方蚁穴尾账（M14）、友方碰撞、战斗 K/D、食物/人口变化与 HOLD%。"""
    if not frames:
        return {}
    f0 = frames[0]
    f_last = frames[-1]
    start_ants = sum(1 for a in f0.get("ants", []) if int(a[2]) == focal_seat)
    end_ants = sum(1 for a in f_last.get("ants", []) if int(a[2]) == focal_seat)
    start_foes = sum(1 for a in f0.get("ants", []) if int(a[2]) != focal_seat)
    end_foes = sum(1 for a in f_last.get("ants", []) if int(a[2]) != focal_seat)

    friendly_coll_ants = 0
    friendly_coll_turns = 0
    friendly_coll_squares = 0
    combat_deaths = 0
    combat_kills = 0.0
    active_razes = 0
    lone_survivor_razes = 0
    hills_lost = 0

    for t_idx in range(1, len(frames)):
        f = frames[t_idx]
        ant_set = {(int(a[0]), int(a[1]), int(a[2])) for a in f.get("ants", [])}
        coll_cells: dict[tuple[int, int], list[int]] = {}
        for d in f.get("deaths", []):
            owner = int(d["ant"][2])
            by_list = d.get("by", [])
            if not by_list:
                cell = (int(d["ant"][0]), int(d["ant"][1]))
                coll_cells.setdefault(cell, []).append(owner)
            else:
                if owner == focal_seat:
                    combat_deaths += 1
                else:
                    killers = {int(k[2]) for k in by_list if int(k[2]) != owner}
                    if focal_seat in killers:
                        combat_kills += 1.0 / len(killers)
        turn_had_fc = False
        for owners in coll_cells.values():
            if len(set(owners)) == 1 and owners[0] == focal_seat:
                friendly_coll_ants += len(owners)
                friendly_coll_squares += 1
                turn_had_fc = True
        if turn_had_fc:
            friendly_coll_turns += 1

        for r in f.get("razed", []):
            rr, rc, rowner, rby = int(r[0]), int(r[1]), int(r[2]), int(r[3])
            if rowner == focal_seat:
                hills_lost += 1
            if rby == focal_seat:
                if (rr, rc, rby) in ant_set:
                    active_razes += 1
                else:
                    lone_survivor_razes += 1

    hold_orders = sum(o.count("-") for o in orders_per_turn)
    all_orders = sum(len(o) for o in orders_per_turn)
    return {
        "ant_net_delta": end_ants - start_ants,
        "foe_net_delta": end_foes - start_foes,
        "friendly_coll_ants": friendly_coll_ants,
        "friendly_coll_turns": friendly_coll_turns,
        "friendly_coll_squares": friendly_coll_squares,
        "combat_kills": round(combat_kills, 4),
        "combat_deaths": combat_deaths,
        "active_hill_razes": active_razes,
        "lone_survivor_razes": lone_survivor_razes,
        "hills_lost": hills_lost,
        "hold_orders": hold_orders,
        "all_orders": all_orders,
        "tactical_gain_score": round(
            (end_ants - start_ants)
            - (end_foes - start_foes)
            + 3.0 * active_razes
            - 3.0 * hills_lost
            - 1.0 * friendly_coll_ants,
            4,
        ),
    }


def run_forked_rollouts_t07(
    bridge: WasmBridge,
    conflict_samples: list[dict[str, Any]],
    candidate_drivers: dict[str, PolicySeatDriver],
    opponent_driver_factory: Any,
    horizons: tuple[int, ...] = (1, 4, 8),
    max_forks: int = 40,
) -> dict[str, Any]:
    """T07：在真实高冲突分叉节点以相同 seed 分叉演化 1/4/8 回合（L6 契约），比较各优先权策略净收益。"""
    max_h = max(horizons)
    by_replay: dict[str, list[dict[str, Any]]] = {}
    # 优先挑选发生优先级反转或跨对局多样化样本
    ordered = sorted(conflict_samples, key=lambda x: (not x.get("inverted", False), -float(x.get("excess_cost", 0.0))))
    seen_match_turns: set[tuple[str, int, int]] = set()
    picked: list[dict[str, Any]] = []
    for item in ordered:
        key = (item["match_id"], int(item["branch_turn"]), int(item["seat"]))
        if key in seen_match_turns:
            continue
        seen_match_turns.add(key)
        picked.append(item)
        if len(picked) >= max_forks:
            break

    for item in picked:
        by_replay.setdefault(item["replay_path"], []).append(item)

    fork_records: list[dict[str, Any]] = []
    summary_by_mode_h: dict[str, dict[str, list[dict[str, Any]]]] = {
        m: {str(h): [] for h in horizons} for m in candidate_drivers
    }

    for rp_path_str, items in by_replay.items():
        replay = json.loads(Path(rp_path_str).read_text(encoding="utf-8"))
        items.sort(key=lambda x: int(x["branch_turn"]))
        board_map = replay["map"]
        max_turns = int(replay.get("max_turns", 1000))
        seats_meta = replay["seats"]

        for item in items:
            b_turn = int(item["branch_turn"])
            focal_seat = int(item["seat"])
            # 为每个候选模式准备独立同步起点（含 bit-packed wait 状态等）
            per_mode_out: dict[str, Any] = {}
            base_branch_order: str | None = None
            for mode_name, cand_drv in candidate_drivers.items():
                mode_sync_drivers = {
                    int(sm["seat"]): (cand_drv if int(sm["seat"]) == focal_seat else opponent_driver_factory(str(sm.get("label", ""))))
                    for sm in seats_meta
                }
                ws_branch, synced_states = _reconstruct_memory_until(bridge, replay, b_turn, mode_sync_drivers)
                fin_base = bridge.finish(ws_branch)
                base_scores = list(fin_base["scores"])

                ws_cur = ws_branch
                states_cur = {s: _clone_state_dict(st) for s, st in synced_states.items()}
                deltas_fork: list[dict[str, Any]] = []
                orders_focal: list[str] = []
                score_by_h: dict[int, list[int]] = {}
                done_flag = False
                for step_k in range(1, max_h + 1):
                    if done_flag:
                        score_by_h[step_k] = list(score_by_h[step_k - 1])
                        continue
                    views = bridge.observe(ws_cur)
                    if not views:
                        done_flag = True
                        score_by_h[step_k] = list(bridge.finish(ws_cur)["scores"])
                        continue
                    views_sorted = sorted(views, key=lambda v: int(v["seat"]))
                    actions_step: list[str] = []
                    for v in views_sorted:
                        s_idx = int(v["seat"])
                        drv = mode_sync_drivers[s_idx]
                        out_d = drv.step_obs(v["view"], states_cur[s_idx])
                        actions_step.append(out_d["order_str"])
                        if s_idx == focal_seat:
                            orders_focal.append(out_d["order_str"])
                    step_res = bridge.step(ws_cur, actions_step)
                    ws_cur = step_res["wave_state"]
                    if step_res.get("replay_delta"):
                        deltas_fork.append(step_res["replay_delta"][0])
                    if step_res["done"][0]:
                        done_flag = True
                    score_by_h[step_k] = list(bridge.finish(ws_cur)["scores"])

                if mode_name == next(iter(candidate_drivers)):
                    base_branch_order = orders_focal[0] if orders_focal else ""

                # 通过 replay-decode 还原分叉后 0..max_h 帧（复用起点帧+分叉增量）
                sub_replay = {
                    "seed": int(replay["seed"]),
                    "max_turns": int(max_turns),
                    "turns": b_turn + len(deltas_fork),
                    "map": board_map,
                    "deltas": replay["deltas"][:b_turn] + deltas_fork,
                }
                dec = bridge.replay_decode(sub_replay, from_turn=b_turn, to_turn=b_turn + len(deltas_fork))
                frames_win = dec["frames"]
                mode_h_stats: dict[str, Any] = {}
                for h_val in horizons:
                    h_frames = frames_win[: min(len(frames_win), h_val + 1)]
                    h_orders = orders_focal[: min(len(orders_focal), h_val)]
                    ev = _evaluate_window_events(h_frames, h_orders, focal_seat=focal_seat)
                    sc_h = score_by_h.get(h_val, base_scores)
                    opp_mean = (sum(sc_h) - sc_h[focal_seat]) / max(len(sc_h) - 1, 1)
                    base_opp_mean = (sum(base_scores) - base_scores[focal_seat]) / max(len(base_scores) - 1, 1)
                    ev["score_margin_delta"] = round((sc_h[focal_seat] - opp_mean) - (base_scores[focal_seat] - base_opp_mean), 4)
                    ev["action_flipped_at_branch"] = bool(orders_focal and base_branch_order is not None and orders_focal[0] != base_branch_order)
                    mode_h_stats[str(h_val)] = ev
                    summary_by_mode_h[mode_name][str(h_val)].append(ev)
                per_mode_out[mode_name] = mode_h_stats

            fork_records.append({
                "match_id": item["match_id"],
                "map_id": item["map_id"],
                "branch_turn": b_turn,
                "seat": focal_seat,
                "inverted": item.get("inverted", False),
                "results": per_mode_out,
            })

    agg_summary: dict[str, Any] = {}
    for mode_name, by_h in summary_by_mode_h.items():
        agg_summary[mode_name] = {}
        for h_key, ev_list in by_h.items():
            n = len(ev_list)
            if n == 0:
                agg_summary[mode_name][h_key] = {"n": 0}
                continue
            all_ord = sum(e["all_orders"] for e in ev_list)
            hold_ord = sum(e["hold_orders"] for e in ev_list)
            agg_summary[mode_name][h_key] = {
                "n": n,
                "branch_action_flip_rate": round(sum(1 for e in ev_list if e["action_flipped_at_branch"]) / n, 4),
                "mean_tactical_gain_score": round(sum(e["tactical_gain_score"] for e in ev_list) / n, 4),
                "mean_ant_net_delta": round(sum(e["ant_net_delta"] for e in ev_list) / n, 4),
                "mean_foe_net_delta": round(sum(e["foe_net_delta"] for e in ev_list) / n, 4),
                "total_friendly_coll_ants": sum(e["friendly_coll_ants"] for e in ev_list),
                "total_friendly_coll_turns": sum(e["friendly_coll_turns"] for e in ev_list),
                "total_friendly_coll_squares": sum(e["friendly_coll_squares"] for e in ev_list),
                "total_combat_kills": round(sum(e["combat_kills"] for e in ev_list), 2),
                "total_combat_deaths": sum(e["combat_deaths"] for e in ev_list),
                "total_active_hill_razes": sum(e["active_hill_razes"] for e in ev_list),
                "total_hills_lost": sum(e["hills_lost"] for e in ev_list),
                "mean_score_margin_delta": round(sum(e["score_margin_delta"] for e in ev_list) / n, 4),
                "hold_rate": round(hold_ord / max(all_ord, 1), 4),
            }
    return {
        "forks_evaluated": len(fork_records),
        "horizons": list(horizons),
        "summary": agg_summary,
        "records": fork_records,
    }


def _torus_d2(r1: int, c1: int, r2: int, c2: int, rows: int, cols: int) -> int:
    dr = abs(r1 - r2)
    dr = min(dr, rows - dr)
    dc = abs(c1 - c2)
    dc = min(dc, cols - dc)
    return dr * dr + dc * dc


def evaluate_m67_m69_on_matches(
    bridge: WasmBridge,
    match_specs: list[dict[str, Any]],
    drivers_by_label: dict[str, PolicySeatDriver],
    focal_label: str,
    max_m67_forks_per_match: int = 12,
    seed: int = 20261227,
) -> dict[str, Any]:
    """在完整真实对局中测算 T13 核心指标 M67（3-turn STAY 反事实净收益）、M68（分阶段 STAY 分布）与 M69（误阻挡停留比例），以及 M36/M40。"""
    rng = random.Random(seed)
    focal_driver = drivers_by_label[focal_label]
    stage_orders = {"early": [0, 0], "mid": [0, 0], "late": [0, 0]}  # [hold, total]
    own_hill_orders = [0, 0]
    raw_blocked = [0, 0]
    post_blocked = [0, 0]
    arb_rewrites = [0, 0]
    m69_unjustified_stays = 0
    m69_total_stays = 0
    m69_total_decisions = 0
    m67_events: list[dict[str, Any]] = []
    friendly_coll_ants = 0
    friendly_coll_turns = 0
    friendly_coll_squares = 0
    focal_seat_summaries: list[dict[str, Any]] = []

    for m_spec in match_specs:
        board_map = json.loads(Path(m_spec["map"]).read_text(encoding="utf-8"))
        rows, cols = int(board_map["rows"]), int(board_map["cols"])
        max_turns = int(m_spec.get("max_turns", 500))
        wg = bridge.worldgen(int(m_spec["seed"]), board_map, max_turns=max_turns)
        ws = wg["wave_state"]

        seat_labels = {int(s["seat"]): str(s["label"]) for s in m_spec["seats"]}
        n_seats = len(seat_labels)
        seat_states = {s: drivers_by_label[lbl].init_state() for s, lbl in seat_labels.items()}
        focal_seats = [s for s, lbl in seat_labels.items() if lbl == focal_label]
        if not focal_seats:
            continue
        focal_seat = focal_seats[0]
        m67_picked = 0
        deltas_rec: list[dict[str, Any]] = []
        m_all = 0
        m_hold = 0
        m_raw_b = 0
        m_raw_m = 0
        m_post_b = 0
        m_post_m = 0
        m_oh_h = 0
        m_oh_s = 0
        m_arb_r = 0

        for turn in range(max_turns):
            views = bridge.observe(ws)
            if not views:
                break
            views_sorted = sorted(views, key=lambda v: int(v["seat"]))
            step_orders: list[str] = []
            focal_out: dict[str, Any] | None = None
            focal_obs: dict[str, Any] | None = None

            saved_states = {s: _clone_state_dict(st) for s, st in seat_states.items()}
            for v in views_sorted:
                s_idx = int(v["seat"])
                lbl = seat_labels[s_idx]
                out_d = drivers_by_label[lbl].step_obs(v["view"], seat_states[s_idx])
                step_orders.append(out_d["order_str"])
                if s_idx == focal_seat:
                    focal_out = out_d
                    focal_obs = v["view"]

            assert focal_out is not None and focal_obs is not None
            mine = focal_obs.get("mine", [])
            water = np.zeros((rows, cols), dtype=bool)
            if focal_obs.get("water", {}).get("rle"):
                from .planes import Board
                b_obj = Board(rows, cols)
                water = b_obj.rle(focal_obs["water"]["rle"]).astype(bool)
                food_m = b_obj.scatter(focal_obs.get("food", [])).astype(bool)
            else:
                food_m = np.zeros((rows, cols), dtype=bool)
            own_hills = {(int(h[0]), int(h[1])) for h in focal_obs.get("hills", []) if len(h) >= 3 and h[2] == 0}
            foes = [(int(f[0]), int(f[1])) for f in focal_obs.get("foes", [])]

            stage_key = "early" if turn <= 100 else ("mid" if turn <= 400 else "late")
            acts = focal_out["actions"]
            raw_acts = focal_out["raw_actions"]
            raw_logits = focal_out["raw_logits"]
            post_dests = _destinations_for_actions(mine, acts, water, food_m)
            occupied_dests = set(post_dests)

            stay_candidates: list[tuple[int, int]] = []
            for idx_a, ((ar, ac), act) in enumerate(zip(mine, acts)):
                m69_total_decisions += 1
                m_all += 1
                stage_orders[stage_key][1] += 1
                if (ar, ac) in own_hills:
                    own_hill_orders[1] += 1
                    m_oh_s += 1
                    if act == HOLD:
                        own_hill_orders[0] += 1
                        m_oh_h += 1
                if raw_acts[idx_a] != act:
                    arb_rewrites[0] += 1
                    m_arb_r += 1
                arb_rewrites[1] += 1

                if raw_acts[idx_a] != HOLD:
                    raw_blocked[1] += 1
                    m_raw_m += 1
                    dr, dc = DELTAS[raw_acts[idx_a]]
                    nr, nc = (ar + dr) % rows, (ac + dc) % cols
                    if water[nr, nc] or food_m[nr, nc]:
                        raw_blocked[0] += 1
                        m_raw_b += 1

                if act == HOLD:
                    stage_orders[stage_key][0] += 1
                    m_hold += 1
                    m69_total_stays += 1
                    # 检查是否存在安全、非冲突且净推进方向却依然停留（M69）
                    has_safe_uncontested_move = False
                    best_alt_move = -1
                    best_alt_val = -1e9
                    for d_idx, (dr, dc) in enumerate(DELTAS):
                        nr, nc = (ar + dr) % rows, (ac + dc) % cols
                        if water[nr, nc] or food_m[nr, nc]:
                            continue
                        if float(raw_logits[idx_a, d_idx]) > best_alt_val:
                            best_alt_val = float(raw_logits[idx_a, d_idx])
                            best_alt_move = d_idx
                        if (nr, nc) in occupied_dests:
                            continue
                        foe_danger = any(_torus_d2(nr, nc, fr, fc, rows, cols) <= 5 for fr, fc in foes)
                        if not foe_danger and float(raw_logits[idx_a, d_idx]) > float(raw_logits[idx_a, HOLD]) - 0.5:
                            has_safe_uncontested_move = True
                    if has_safe_uncontested_move:
                        m69_unjustified_stays += 1
                    if best_alt_move >= 0 and m67_picked < max_m67_forks_per_match:
                        stay_candidates.append((idx_a, best_alt_move))

            # M67：对抽样 STAY 事件执行 3 回合强制移动反事实分叉
            if stay_candidates and m67_picked < max_m67_forks_per_match:
                chosen_idx, forced_dir = rng.choice(stay_candidates)
                m67_picked += 1
                focal_pos_idx = next(i for i, v in enumerate(views_sorted) if int(v["seat"]) == focal_seat)
                stay_scores, stay_alive = _rollout_short_3turn(
                    bridge, ws, step_orders, saved_states, seat_labels, drivers_by_label, focal_seat, chosen_idx
                )
                forced_orders = list(step_orders)
                f_chars = list(forced_orders[focal_pos_idx])
                f_chars[chosen_idx] = MOVES[forced_dir]
                forced_orders[focal_pos_idx] = "".join(f_chars)
                force_scores, force_alive = _rollout_short_3turn(
                    bridge, ws, forced_orders, saved_states, seat_labels, drivers_by_label, focal_seat, chosen_idx
                )
                m67_events.append({
                    "stay_net_score": stay_scores,
                    "force_net_score": force_scores,
                    "stay_ant_survived": stay_alive,
                    "force_ant_survived": force_alive,
                    "win_delta": 1.0 if stay_scores > force_scores else (-1.0 if stay_scores < force_scores else 0.0),
                    "survival_delta": (1 if stay_alive else 0) - (1 if force_alive else 0),
                })

            st = bridge.step(ws, step_orders)
            ws = st["wave_state"]
            if st.get("replay_delta"):
                deltas_rec.append(st["replay_delta"][0])
            views_after = bridge.observe(ws)
            obs_after = next((v["view"] for v in views_after if int(v["seat"]) == focal_seat), None)
            if obs_after is not None:
                after_ids = {int(aid): (int(pos[0]), int(pos[1])) for aid, pos in zip(obs_after["ids"], obs_after["mine"])}
                for (ar, ac), aid, act in zip(mine, focal_obs["ids"], acts):
                    if act != HOLD:
                        post_blocked[1] += 1
                        m_post_m += 1
                        if after_ids.get(int(aid)) == (int(ar), int(ac)):
                            post_blocked[0] += 1
                            m_post_b += 1
            if st["done"][0]:
                break

        fin = bridge.finish(ws)
        sub_replay = {
            "seed": int(m_spec["seed"]),
            "max_turns": int(max_turns),
            "turns": int(fin["turns"]),
            "map": board_map,
            "deltas": deltas_rec,
        }
        frames = bridge.replay_decode(sub_replay, from_turn=0, to_turn=int(fin["turns"]))["frames"]
        m_fc_ants = 0
        m_fc_turns = 0
        m_fc_sq = 0
        m_ar = 0
        m_lr = 0
        m_hl = 0
        m_cd = 0
        m_ck = 0.0
        pos_hist: dict[tuple[int, int], list[tuple[int, int]]] = {}
        m_osc_s = 0
        m_osc_e = 0
        m_idl_s = 0
        m_idl_e = 0
        for f in frames:
            ant_set = {(int(a[0]), int(a[1]), int(a[2])) for a in f.get("ants", [])}
            for a in f.get("ants", []):
                r_a, c_a, ow_a, aid_a = int(a[0]), int(a[1]), int(a[2]), int(a[3])
                if ow_a == focal_seat:
                    h = pos_hist.setdefault((ow_a, aid_a), [])
                    h.append((r_a, c_a))
                    if len(h) > 3:
                        h.pop(0)
                    if len(h) == 3:
                        m_osc_e += 1
                        m_idl_e += 1
                        if h[0] == h[2] and h[0] != h[1]:
                            m_osc_s += 1
                        elif h[0] == h[2] and h[0] == h[1]:
                            m_idl_s += 1
            coll_cells: dict[tuple[int, int], list[int]] = {}
            for d in f.get("deaths", []):
                ow_d = int(d["ant"][2])
                by_d = d.get("by", [])
                if not by_d:
                    coll_cells.setdefault((int(d["ant"][0]), int(d["ant"][1])), []).append(ow_d)
                else:
                    if ow_d == focal_seat:
                        m_cd += 1
                    killers = {int(k[2]) for k in by_d if int(k[2]) != ow_d}
                    if focal_seat in killers:
                        m_ck += 1.0 / len(killers)
            turn_fc = False
            for owners in coll_cells.values():
                if len(set(owners)) == 1 and owners[0] == focal_seat:
                    friendly_coll_ants += len(owners)
                    friendly_coll_squares += 1
                    m_fc_ants += len(owners)
                    m_fc_sq += 1
                    turn_fc = True
            if turn_fc:
                friendly_coll_turns += 1
                m_fc_turns += 1
            for rz in f.get("razed", []):
                rr_z, rc_z, rowner_z, rby_z = int(rz[0]), int(rz[1]), int(rz[2]), int(rz[3])
                if rowner_z == focal_seat:
                    m_hl += 1
                if rby_z == focal_seat:
                    if (rr_z, rc_z, rby_z) in ant_set:
                        m_ar += 1
                    else:
                        m_lr += 1
        ranks = fin["ranks"]
        scores = fin["scores"]
        my_r = int(ranks[focal_seat])
        better = sum(1 for r in ranks if int(r) > my_r)
        tied = max(0, sum(1 for r in ranks if int(r) == my_r) - 1)
        rank_pct = (better + 0.5 * tied) / max(n_seats - 1, 1) if n_seats > 1 else 1.0
        focal_seat_summaries.append({
            "seat": focal_seat,
            "label": focal_label,
            "rank": my_r,
            "rank_pct": rank_pct,
            "score": int(scores[focal_seat]),
            "active_hill_razes": m_ar,
            "lone_survivor_razes": m_lr,
            "hills_lost": m_hl,
            "combat_kills": round(m_ck, 4),
            "combat_deaths": m_cd,
            "friendly_coll_ants": m_fc_ants,
            "friendly_coll_turns": m_fc_turns,
            "friendly_coll_squares": m_fc_sq,
            "all_orders": m_all,
            "hold_orders": m_hold,
            "raw_blocked": m_raw_b,
            "raw_moves": m_raw_m,
            "post_blocked": m_post_b,
            "post_moves": m_post_m,
            "own_hill_holds": m_oh_h,
            "own_hill_steps": m_oh_s,
            "arb_rewrites": m_arb_r,
            "osc2_steps": m_osc_s,
            "osc2_elig": m_osc_e,
            "idle3_steps": m_idl_s,
            "idle3_elig": m_idl_e,
        })

    total_hold = sum(v[0] for v in stage_orders.values())
    total_all = max(sum(v[1] for v in stage_orders.values()), 1)
    n_m67 = max(len(m67_events), 1)
    agg_seat = summarize_wasm_seat_metrics(focal_seat_summaries)
    agg_seat.update({
        "m36_raw_blocked_rate": round(raw_blocked[0] / max(raw_blocked[1], 1), 6),
        "m36_post_arb_blocked_rate": round(post_blocked[0] / max(post_blocked[1], 1), 6),
        "m36_hold_rate": round(total_hold / total_all, 6),
        "m38_arb_rewrite_rate": round(arb_rewrites[0] / max(arb_rewrites[1], 1), 6),
        "m40_own_hill_hold_rate": round(own_hill_orders[0] / max(own_hill_orders[1], 1), 6) if own_hill_orders[1] > 0 else 0.0,
        "m67_samples": len(m67_events),
        "m67_net_win_diff": round(sum(e["win_delta"] for e in m67_events) / n_m67, 4) if m67_events else MISSING_VALUE,
        "m67_ant_survival_gain": round(sum(e["survival_delta"] for e in m67_events) / n_m67, 4) if m67_events else MISSING_VALUE,
        "m68_hold_overall": round(total_hold / total_all, 6),
        "m68_hold_by_stage": {
            k: round(v[0] / max(v[1], 1), 6) if v[1] > 0 else MISSING_VALUE
            for k, v in stage_orders.items()
        },
        "m69_unjustified_stay_of_all": round(m69_unjustified_stays / max(m69_total_decisions, 1), 6),
        "m69_unjustified_stay_of_stays": round(m69_unjustified_stays / max(m69_total_stays, 1), 6) if m69_total_stays > 0 else 0.0,
        "friendly_coll_ants": friendly_coll_ants,
        "friendly_coll_turns": friendly_coll_turns,
        "friendly_coll_squares": friendly_coll_squares,
    })
    return agg_seat


def _rollout_short_3turn(
    bridge: WasmBridge,
    ws_start: str,
    first_orders: list[str],
    saved_states: dict[int, dict[str, Any]],
    seat_labels: dict[int, str],
    drivers_by_label: dict[str, PolicySeatDriver],
    focal_seat: int,
    tracked_ant_idx: int,
) -> tuple[float, bool]:
    """从当前状态演化 3 回合，返回 `(相对得分差增量, 目标蚂蚁是否存活)`。"""
    views0 = bridge.observe(ws_start)
    v_focal0 = next((v["view"] for v in views0 if int(v["seat"]) == focal_seat), None)
    tracked_id = int(v_focal0["ids"][tracked_ant_idx]) if (v_focal0 and tracked_ant_idx < len(v_focal0["ids"])) else -1
    base_fin = bridge.finish(ws_start)
    base_ants = sum(len(v["view"]["mine"]) for v in views0 if int(v["seat"]) == focal_seat)
    base_foes = sum(len(v["view"]["mine"]) for v in views0 if int(v["seat"]) != focal_seat)

    states = {s: _clone_state_dict(st) for s, st in saved_states.items()}
    st = bridge.step(ws_start, first_orders)
    ws_cur = st["wave_state"]
    for _ in range(2):
        if st["done"][0]:
            break
        views = bridge.observe(ws_cur)
        if not views:
            break
        views_sorted = sorted(views, key=lambda v: int(v["seat"]))
        orders = [drivers_by_label[seat_labels[int(v["seat"])]].step_obs(v["view"], states[int(v["seat"])])["order_str"] for v in views_sorted]
        st = bridge.step(ws_cur, orders)
        ws_cur = st["wave_state"]

    fin = bridge.finish(ws_cur)
    views_end = bridge.observe(ws_cur)
    end_ants = sum(len(v["view"]["mine"]) for v in views_end if int(v["seat"]) == focal_seat)
    end_foes = sum(len(v["view"]["mine"]) for v in views_end if int(v["seat"]) != focal_seat)
    v_focal_end = next((v["view"] for v in views_end if int(v["seat"]) == focal_seat), None)
    alive = bool(v_focal_end and tracked_id in set(int(x) for x in v_focal_end.get("ids", [])))
    sc_base = base_fin["scores"][focal_seat] - (sum(base_fin["scores"]) - base_fin["scores"][focal_seat]) / max(len(base_fin["scores"]) - 1, 1)
    sc_end = fin["scores"][focal_seat] - (sum(fin["scores"]) - fin["scores"][focal_seat]) / max(len(fin["scores"]) - 1, 1)
    net_val = (sc_end - sc_base) * 3.0 + ((end_ants - base_ants) - (end_foes - base_foes))
    return float(net_val), alive


def map_clustered_bootstrap_ci(
    per_map_deltas: dict[str, list[float]],
    n_boot: int = 10_000,
    seed: int = 20261227,
) -> dict[str, Any]:
    """先在单张棋盘内求均值，再按棋盘执行 10,000 次分层配对 Bootstrap 重采样输出 95% CI。"""
    map_ids = sorted(per_map_deltas.keys())
    if not map_ids:
        return {"n_maps": 0, "mean_pp": 0.0, "ci95_pp": [0.0, 0.0]}
    map_means = np.array([sum(per_map_deltas[m]) / len(per_map_deltas[m]) for m in map_ids], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(map_means), size=(n_boot, len(map_means)))
    boot_means = map_means[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n_maps": len(map_means),
        "n_boot": int(n_boot),
        "mean_pp": round(float(map_means.mean()), 4),
        "ci95_pp": [round(float(lo), 4), round(float(hi), 4)],
    }


def run_wasm_match_suite(
    bridge: WasmBridge,
    match_rows: list[dict[str, Any]],
    drivers_by_label: dict[str, PolicySeatDriver],
    max_turns: int = 500,
) -> list[dict[str, Any]]:
    """使用官方 Wasm 引擎运行批量对局并拆解主动摧毁蚁穴（M11）、尾账（M14）、三维友方碰撞（M35）与三段轨迹（M36）。"""
    results: list[dict[str, Any]] = []
    for row in match_rows:
        board_map = json.loads(Path(row["map"]).read_text(encoding="utf-8"))
        rows_h, cols_w = int(board_map["rows"]), int(board_map["cols"])
        wg = bridge.worldgen(int(row["seed"]), board_map, max_turns=max_turns)
        ws = wg["wave_state"]

        seat_labels = {int(s["seat"]): str(s["label"]) for s in row["seats"]}
        n_seats = len(seat_labels)
        states = {s: drivers_by_label[lbl].init_state() for s, lbl in seat_labels.items()}
        deltas_rec: list[dict[str, Any]] = []

        raw_blocked = [0] * n_seats
        raw_moves = [0] * n_seats
        post_blocked = [0] * n_seats
        post_moves = [0] * n_seats
        hold_orders = [0] * n_seats
        all_orders = [0] * n_seats
        own_hill_holds = [0] * n_seats
        own_hill_steps = [0] * n_seats
        arb_rewrites = [0] * n_seats
        infer_us_list = [[] for _ in range(n_seats)]

        for _ in range(max_turns):
            views = bridge.observe(ws)
            if not views:
                break
            views_sorted = sorted(views, key=lambda v: int(v["seat"]))
            step_orders: list[str] = []
            turn_records: dict[int, tuple[dict[str, Any], dict[str, Any]]] = {}

            for v in views_sorted:
                s_idx = int(v["seat"])
                lbl = seat_labels[s_idx]
                t0 = time.perf_counter()
                out_d = drivers_by_label[lbl].step_obs(v["view"], states[s_idx])
                infer_us_list[s_idx].append((time.perf_counter() - t0) * 1e6)
                step_orders.append(out_d["order_str"])
                turn_records[s_idx] = (v["view"], out_d)

                obs = v["view"]
                mine = obs.get("mine", [])
                if mine:
                    from .planes import Board
                    b_obj = Board(rows_h, cols_w)
                    water = b_obj.rle(obs["water"]["rle"]).astype(bool)
                    food_m = b_obj.scatter(obs.get("food", [])).astype(bool)
                    own_hills = {(int(h[0]), int(h[1])) for h in obs.get("hills", []) if len(h) >= 3 and h[2] == 0}
                    for ia, ((ar, ac), ra, pa) in enumerate(zip(mine, out_d["raw_actions"], out_d["actions"])):
                        all_orders[s_idx] += 1
                        if (ar, ac) in own_hills:
                            own_hill_steps[s_idx] += 1
                            if pa == HOLD:
                                own_hill_holds[s_idx] += 1
                        if ra != pa:
                            arb_rewrites[s_idx] += 1
                        if ra != HOLD:
                            raw_moves[s_idx] += 1
                            dr, dc = DELTAS[ra]
                            if water[(ar + dr) % rows_h, (ac + dc) % cols_w] or food_m[(ar + dr) % rows_h, (ac + dc) % cols_w]:
                                raw_blocked[s_idx] += 1
                        if pa == HOLD:
                            hold_orders[s_idx] += 1
                        else:
                            post_moves[s_idx] += 1

            st = bridge.step(ws, step_orders)
            ws = st["wave_state"]
            if st.get("replay_delta"):
                deltas_rec.append(st["replay_delta"][0])

            views_after = {int(v["seat"]): v["view"] for v in bridge.observe(ws)}
            for s_idx, (obs_before, out_d) in turn_records.items():
                obs_a = views_after.get(s_idx)
                if obs_a is None:
                    continue
                after_pos = {int(aid): (int(pos[0]), int(pos[1])) for aid, pos in zip(obs_a["ids"], obs_a["mine"])}
                for (ar, ac), aid, pa in zip(obs_before["mine"], obs_before["ids"], out_d["actions"]):
                    if pa != HOLD and after_pos.get(int(aid)) == (int(ar), int(ac)):
                        post_blocked[s_idx] += 1

            if st["done"][0]:
                break

        fin = bridge.finish(ws)
        full_replay = {
            "seed": int(row["seed"]),
            "max_turns": int(max_turns),
            "turns": int(fin["turns"]),
            "map": board_map,
            "deltas": deltas_rec,
        }
        frames = bridge.replay_decode(full_replay, from_turn=0, to_turn=int(fin["turns"]))["frames"]
        active_razes = [0] * n_seats
        lone_razes = [0] * n_seats
        hills_lost = [0] * n_seats
        friendly_coll_ants = [0] * n_seats
        friendly_coll_turns = [0] * n_seats
        friendly_coll_squares = [0] * n_seats
        combat_deaths = [0] * n_seats
        combat_kills = [0.0] * n_seats
        pos_hist: dict[tuple[int, int], list[tuple[int, int]]] = {}
        osc2_steps = [0] * n_seats
        osc2_elig = [0] * n_seats
        idle3_steps = [0] * n_seats
        idle3_elig = [0] * n_seats

        for f in frames:
            ant_set = set()
            for a in f.get("ants", []):
                r, c, ow, aid = int(a[0]), int(a[1]), int(a[2]), int(a[3])
                ant_set.add((r, c, ow))
                h = pos_hist.setdefault((ow, aid), [])
                h.append((r, c))
                if len(h) > 3:
                    h.pop(0)
                if len(h) == 3 and 0 <= ow < n_seats:
                    osc2_elig[ow] += 1
                    idle3_elig[ow] += 1
                    if h[0] == h[2] and h[0] != h[1]:
                        osc2_steps[ow] += 1
                    elif h[0] == h[2] and h[0] == h[1]:
                        idle3_steps[ow] += 1

            coll_cells: dict[tuple[int, int], list[int]] = {}
            for d in f.get("deaths", []):
                ow = int(d["ant"][2])
                by_list = d.get("by", [])
                if not by_list:
                    coll_cells.setdefault((int(d["ant"][0]), int(d["ant"][1])), []).append(ow)
                else:
                    if 0 <= ow < n_seats:
                        combat_deaths[ow] += 1
                    killers = {int(k[2]) for k in by_list if int(k[2]) != ow}
                    for k in killers:
                        if 0 <= k < n_seats:
                            combat_kills[k] += 1.0 / len(killers)
            had_fc = [False] * n_seats
            for owners in coll_cells.values():
                if len(set(owners)) == 1 and 0 <= owners[0] < n_seats:
                    ow = owners[0]
                    friendly_coll_ants[ow] += len(owners)
                    friendly_coll_squares[ow] += 1
                    had_fc[ow] = True
            for s_idx in range(n_seats):
                if had_fc[s_idx]:
                    friendly_coll_turns[s_idx] += 1

            for rz in f.get("razed", []):
                rr, rc, rowner, rby = int(rz[0]), int(rz[1]), int(rz[2]), int(rz[3])
                if 0 <= rowner < n_seats:
                    hills_lost[rowner] += 1
                if 0 <= rby < n_seats:
                    if (rr, rc, rby) in ant_set:
                        active_razes[rby] += 1
                    else:
                        lone_razes[rby] += 1

        ranks = fin["ranks"]
        scores = fin["scores"]
        rank_denom = max(n_seats - 1, 1)
        seat_entries = []
        for s_idx in range(n_seats):
            my_r = int(ranks[s_idx])
            better = sum(1 for r in ranks if int(r) > my_r)
            tied = max(0, sum(1 for r in ranks if int(r) == my_r) - 1)
            rank_pct = (better + 0.5 * tied) / rank_denom if n_seats > 1 else 1.0
            seat_entries.append({
                "seat": s_idx,
                "label": seat_labels[s_idx],
                "rank": my_r,
                "rank_pct": rank_pct,
                "score": int(scores[s_idx]),
                "active_hill_razes": active_razes[s_idx],
                "lone_survivor_razes": lone_razes[s_idx],
                "hills_lost": hills_lost[s_idx],
                "combat_kills": round(combat_kills[s_idx], 4),
                "combat_deaths": combat_deaths[s_idx],
                "friendly_coll_ants": friendly_coll_ants[s_idx],
                "friendly_coll_turns": friendly_coll_turns[s_idx],
                "friendly_coll_squares": friendly_coll_squares[s_idx],
                "all_orders": all_orders[s_idx],
                "hold_orders": hold_orders[s_idx],
                "raw_blocked": raw_blocked[s_idx],
                "raw_moves": raw_moves[s_idx],
                "post_blocked": post_blocked[s_idx],
                "post_moves": post_moves[s_idx],
                "own_hill_holds": own_hill_holds[s_idx],
                "own_hill_steps": own_hill_steps[s_idx],
                "arb_rewrites": arb_rewrites[s_idx],
                "osc2_steps": osc2_steps[s_idx],
                "osc2_elig": osc2_elig[s_idx],
                "idle3_steps": idle3_steps[s_idx],
                "idle3_elig": idle3_elig[s_idx],
                "infer_us_max": round(max(infer_us_list[s_idx]) if infer_us_list[s_idx] else 0.0, 2),
            })

        results.append({
            "match_id": row["id"],
            "map_id": row.get("map_id", Path(row["map"]).stem),
            "players": n_seats,
            "seed": int(row["seed"]),
            "turns": int(fin["turns"]),
            "reason": str(fin["reason"]),
            "seats": seat_entries,
        })
    return results


def summarize_wasm_seat_metrics(seat_items: list[dict[str, Any]]) -> dict[str, Any]:
    """聚合 Wasm 对局席位指标为统一标准字典。"""
    n = len(seat_items)
    if n == 0:
        return {}
    all_ord = sum(int(x["all_orders"]) for x in seat_items)
    hold_ord = sum(int(x["hold_orders"]) for x in seat_items)
    raw_b_vals = [x["raw_blocked"] for x in seat_items if x.get("raw_blocked") is not None]
    raw_m_vals = [x["raw_moves"] for x in seat_items if x.get("raw_moves") is not None]
    arb_r_vals = [x["arb_rewrites"] for x in seat_items if x.get("arb_rewrites") is not None]
    has_raw_trace = bool(raw_m_vals) and sum(int(v) for v in raw_m_vals) > 0
    raw_b = sum(int(v) for v in raw_b_vals)
    raw_m = sum(int(v) for v in raw_m_vals)
    post_b = sum(int(x["post_blocked"]) for x in seat_items)
    post_m = sum(int(x["post_moves"]) for x in seat_items)
    oh_h = sum(int(x["own_hill_holds"]) for x in seat_items)
    oh_s = sum(int(x["own_hill_steps"]) for x in seat_items)
    arb_r = sum(int(v) for v in arb_r_vals)
    has_arb_trace = bool(arb_r_vals) and all(x.get("arb_rewrites") is not None for x in seat_items)
    fc_ants = sum(int(x["friendly_coll_ants"]) for x in seat_items)
    fc_turns = sum(int(x["friendly_coll_turns"]) for x in seat_items)
    fc_sq = sum(int(x["friendly_coll_squares"]) for x in seat_items)
    kills = sum(float(x["combat_kills"]) for x in seat_items)
    deaths = sum(int(x["combat_deaths"]) for x in seat_items)
    osc_s = sum(int(x["osc2_steps"]) for x in seat_items)
    osc_e = sum(int(x["osc2_elig"]) for x in seat_items)
    idl_s = sum(int(x["idle3_steps"]) for x in seat_items)
    idl_e = sum(int(x["idle3_elig"]) for x in seat_items)

    return {
        "n": n,
        "rank_pct": round(100.0 * sum(float(x["rank_pct"]) for x in seat_items) / n, 2),
        "mean_score": round(sum(float(x["score"]) for x in seat_items) / n, 3),
        "m11_active_hill_razes": sum(int(x["active_hill_razes"]) for x in seat_items),
        "m14_lone_survivor_razes": sum(int(x["lone_survivor_razes"]) for x in seat_items),
        "m12_hills_lost": sum(int(x["hills_lost"]) for x in seat_items),
        "m13_kd_ratio": round(kills / max(deaths, 1), 3),
        "m35_friendly_coll_ants_total": fc_ants,
        "m35_friendly_coll_ants_mean": round(fc_ants / n, 3),
        "m35_friendly_coll_turns_mean": round(fc_turns / n, 3),
        "m35_friendly_coll_squares_mean": round(fc_sq / n, 3),
        "m35_friendly_collision_rate": round(fc_ants / max(all_ord, 1), 6),
        "m36_raw_blocked_rate": round(raw_b / max(raw_m, 1), 6) if has_raw_trace else MISSING_VALUE,
        "m36_post_arb_blocked_rate": round(post_b / max(post_m, 1), 6),
        "m36_hold_rate": round(hold_ord / max(all_ord, 1), 6),
        "m38_arb_rewrite_rate": round(arb_r / max(all_ord, 1), 6) if has_arb_trace else MISSING_VALUE,
        "m40_own_hill_hold_rate": round(oh_h / max(oh_s, 1), 6) if oh_s > 0 else 0.0,
        "m64_osc2_rate": round(osc_s / max(osc_e, 1), 6),
        "m65_idle3_rate": round(idl_s / max(idl_e, 1), 6),
    }


def collect_counterfactual_priority_pairs(
    bridge: WasmBridge,
    replay_paths: list[Path],
    target_label: str = "exp100_cal",
    horizon: int = 4,
    max_pairs: int = 200,
    seed: int = 20261227,
) -> list[dict[str, Any]]:
    """Stage 2 数据采集：在真实 2 蚂蚁碰撞争格状态下分叉演化，记录反事实先通优势标签。"""
    base_model = load_exp100_base_model()
    margin_policy = Idea012WavefrontPolicy(base_model, priority_mode="margin").eval()
    rng = random.Random(seed)
    pairs: list[dict[str, Any]] = []

    shuffled = list(replay_paths)
    rng.shuffle(shuffled)
    for rp_path in shuffled:
        if len(pairs) >= max_pairs:
            break
        replay = json.loads(rp_path.read_text(encoding="utf-8"))
        seats_meta = replay.get("seats", [])
        target_seats = [int(s["seat"]) for s in seats_meta if s.get("label") == target_label]
        if not target_seats:
            continue
        board_map = replay["map"]
        rows_h, cols_w = int(board_map["rows"]), int(board_map["cols"])
        wg = bridge.worldgen(int(replay["seed"]), board_map, max_turns=int(replay.get("max_turns", 1000)))
        ws = wg["wave_state"]
        mem_by_seat = {int(s["seat"]): torch.zeros((1, WAVEFRONT_N_MEMORY, rows_h, cols_w), dtype=torch.int8) for s in seats_meta}

        for turn_idx, d in enumerate(replay.get("deltas", [])):
            if len(pairs) >= max_pairs:
                break
            views = bridge.observe(ws)
            view_by_seat = {int(v["seat"]): v["view"] for v in views}
            for s in target_seats:
                obs = view_by_seat.get(s)
                if obs is None or not obs.get("mine"):
                    continue
                b_np = encode(obs)
                b_t = torch.from_numpy(b_np)
                mem_prev = mem_by_seat[s].clone()
                with torch.no_grad():
                    logits_masked, mem_clean_next, _, _, _ = margin_policy.forward_raw_with_features(b_t, mem_prev)
                    mem_by_seat[s] = mem_clean_next.detach()
                mine = obs["mine"]
                rr = np.array([int(r) for r, _ in mine], dtype=np.int64)
                cc = np.array([int(c) for _, c in mine], dtype=np.int64)
                q_ants = logits_masked[0].numpy()[:, rr, cc].T
                cur_0 = q_ants.copy()
                raw_arg = cur_0.argmax(axis=1)
                has_dir = cur_0[:, :4].max(axis=1) > -5000.0
                for ia in range(len(mine)):
                    if raw_arg[ia] != HOLD and has_dir[ia]:
                        cur_0[ia, HOLD] -= 6.0
                intents = cur_0.argmax(axis=1).tolist()
                dests = _destinations_for_actions(mine, intents, b_np[0, 3] != 0, b_np[0, 2] != 0)
                by_dest: dict[tuple[int, int], list[int]] = {}
                for ia, dst in enumerate(dests):
                    if intents[ia] != HOLD:
                        by_dest.setdefault(dst, []).append(ia)
                for dst, cands in by_dest.items():
                    if len(cands) != 2:
                        continue
                    i_a, i_b = cands[0], cands[1]
                    m_a = _single_ant_margins(q_ants[i_a], cur_0[i_a], intents[i_a])
                    m_b = _single_ant_margins(q_ants[i_b], cur_0[i_b], intents[i_b])
                    # 构造仅强行让 A 胜或让 B 胜的首回合指令并向后演化 horizon 回合
                    alt_a = max([a for a in range(N_MOVES) if cur_0[i_a, a] > -5000.0 and a != intents[i_a]], key=lambda a: q_ants[i_a, a])
                    alt_b = max([a for a in range(N_MOVES) if cur_0[i_b, a] > -5000.0 and a != intents[i_b]], key=lambda a: q_ants[i_b, a])
                    with torch.no_grad():
                        post_m, _ = margin_policy(b_t, mem_prev)
                    base_chars = [MOVES[int(a)] for a in post_m[0].numpy()[:, rr, cc].T.argmax(axis=1)]
                    acts_a_win = list(base_chars)
                    acts_a_win[i_a] = MOVES[intents[i_a]]
                    acts_a_win[i_b] = MOVES[alt_b]
                    acts_b_win = list(base_chars)
                    acts_b_win[i_a] = MOVES[alt_a]
                    acts_b_win[i_b] = MOVES[intents[i_b]]

                    val_a = _fork_pair_outcome(bridge, ws, d["a"], s, "".join(acts_a_win), horizon, replay["seed"], replay["deltas"][:turn_idx], board_map)
                    val_b = _fork_pair_outcome(bridge, ws, d["a"], s, "".join(acts_b_win), horizon, replay["seed"], replay["deltas"][:turn_idx], board_map)
                    pairs.append({
                        "match_id": replay.get("match_id", rp_path.stem),
                        "turn": int(turn_idx),
                        "seat": int(s),
                        "obs": obs,
                        "mem_in_bytes": mem_prev.numpy().tobytes().hex(),
                        "coord_a": [int(mine[i_a][0]), int(mine[i_a][1])],
                        "coord_b": [int(mine[i_b][0]), int(mine[i_b][1])],
                        "base_margin_a": float(m_a),
                        "base_margin_b": float(m_b),
                        "advantage_a_over_b": float(val_a - val_b),
                    })
                    if len(pairs) >= max_pairs:
                        break
            st = bridge.step(ws, d["a"])
            ws = st["wave_state"]
    return pairs


def _fork_pair_outcome(
    bridge: WasmBridge,
    ws_branch: str,
    orig_actions: list[str],
    focal_seat: int,
    override_order: str,
    horizon: int,
    seed: int,
    prefix_deltas: list[dict[str, Any]],
    board_map: dict[str, Any],
) -> float:
    """在单步分叉后推演 horizon 回合，返回综合战术回报分数。"""
    step_acts = list(orig_actions)
    step_acts[focal_seat] = override_order
    st = bridge.step(ws_branch, step_acts)
    ws_cur = st["wave_state"]
    deltas = list(st.get("replay_delta", []))
    fin_base = bridge.finish(ws_branch)
    for _ in range(horizon - 1):
        if st["done"][0]:
            break
        views = bridge.observe(ws_cur)
        if not views:
            break
        views_sorted = sorted(views, key=lambda v: int(v["seat"]))
        acts = ["-" * len(v["view"].get("mine", [])) for v in views_sorted]
        st = bridge.step(ws_cur, acts)
        ws_cur = st["wave_state"]
        deltas.extend(st.get("replay_delta", []))
    fin_end = bridge.finish(ws_cur)
    sub_replay = {
        "seed": int(seed),
        "max_turns": 1000,
        "turns": len(prefix_deltas) + len(deltas),
        "map": board_map,
        "deltas": prefix_deltas + deltas,
    }
    frames = bridge.replay_decode(sub_replay, from_turn=len(prefix_deltas), to_turn=len(prefix_deltas) + len(deltas))["frames"]
    ev = _evaluate_window_events(frames, [override_order], focal_seat=focal_seat)
    sc0 = fin_base["scores"][focal_seat]
    sc1 = fin_end["scores"][focal_seat]
    return float(ev.get("tactical_gain_score", 0.0)) + 2.0 * float(sc1 - sc0)


def train_priority_calibrator(
    pairs: list[dict[str, Any]],
    out_weights: Path,
    epochs: int = 12,
    batch_size: int = 32,
    lr: float = 1e-3,
    l2_reg: float = 1e-2,
    seed: int = 20261227,
    device_str: str = "auto",
) -> dict[str, Any]:
    """Stage 2 轻量级 1x1 优先级校准头训练（冻结全部主干与策略头权重，仅更新 41 参数 prio_head）。"""
    if batch_size > 64:
        raise ValueError(f"本地 GPU 批大小必须 <= 64，当前为 {batch_size}")
    torch.manual_seed(seed)
    rng = random.Random(seed)
    if device_str == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device_str)

    base_model = load_exp100_base_model(device=str(dev))
    cal_model = Idea012WavefrontPolicy(
        base_model,
        priority_mode="margin_calibrated",
        use_prio_head=True,
    ).to(dev)

    for p in cal_model.trunk.parameters():
        p.requires_grad_(False)
    assert cal_model.prio_head is not None
    for p in cal_model.prio_head.parameters():
        p.requires_grad_(True)

    valid_pairs = [x for x in pairs if abs(float(x["advantage_a_over_b"])) > 1e-6]
    if not valid_pairs:
        return {"status": "skipped_no_nonzero_pairs", "pairs_total": len(pairs), "nonzero_pairs": 0}

    # 按对局编号留出 20% 验证集
    ep_ids = sorted({str(x["match_id"]) for x in valid_pairs})
    rng.shuffle(ep_ids)
    n_val = max(1, len(ep_ids) // 5) if len(ep_ids) > 1 else 0
    val_eps = set(ep_ids[:n_val])
    train_items = [x for x in valid_pairs if str(x["match_id"]) not in val_eps]
    val_items = [x for x in valid_pairs if str(x["match_id"]) in val_eps]

    # 预先用冻结主干提取特征图（在无梯度下计算），降低训练期显存与时间
    cal_model.eval()
    cached_samples: list[dict[str, Any]] = []
    for item in valid_pairs:
        obs = item["obs"]
        rows_h, cols_w = int(obs["size"][0]), int(obs["size"][1])
        b_t = torch.from_numpy(encode(obs)).to(dev)
        mem_np = np.frombuffer(bytes.fromhex(item["mem_in_bytes"]), dtype=np.int8).reshape(1, WAVEFRONT_N_MEMORY, rows_h, cols_w).copy()
        mem_t = torch.from_numpy(mem_np).to(dev)
        with torch.no_grad():
            _, _, feat, _, _ = cal_model.forward_raw_with_features(b_t, mem_t)
        ra, ca = item["coord_a"]
        rb, cb = item["coord_b"]
        cached_samples.append({
            "match_id": str(item["match_id"]),
            "feat_a": feat[0, :, ra, ca].detach().cpu(),
            "feat_b": feat[0, :, rb, cb].detach().cpu(),
            "margin_diff": float(item["base_margin_a"]) - float(item["base_margin_b"]),
            "adv": float(item["advantage_a_over_b"]),
        })

    tr_cached = [s for s in cached_samples if s["match_id"] not in val_eps]
    va_cached = [s for s in cached_samples if s["match_id"] in val_eps]

    optimizer = torch.optim.AdamW(cal_model.prio_head.parameters(), lr=lr, weight_decay=0.0)
    history: list[dict[str, Any]] = []
    best_val_loss = float("inf")
    out_weights.parent.mkdir(parents=True, exist_ok=True)

    for ep in range(1, epochs + 1):
        cal_model.prio_head.train()
        rng.shuffle(tr_cached)
        tr_loss_sum = 0.0
        tr_n = 0
        for st_idx in range(0, len(tr_cached), batch_size):
            batch = tr_cached[st_idx : st_idx + batch_size]
            fa = torch.stack([b["feat_a"] for b in batch], dim=0).to(dev).unsqueeze(-1).unsqueeze(-1)
            fb = torch.stack([b["feat_b"] for b in batch], dim=0).to(dev).unsqueeze(-1).unsqueeze(-1)
            md = torch.tensor([b["margin_diff"] for b in batch], dtype=torch.float32, device=dev)
            adv = torch.tensor([b["adv"] for b in batch], dtype=torch.float32, device=dev)

            da = cal_model.prio_head(fa).view(-1)
            db = cal_model.prio_head(fb).view(-1)
            score_diff = md + (da - db)
            target = (adv > 0).float()
            weight = torch.clamp(adv.abs(), max=10.0)
            loss_bce = F.binary_cross_entropy_with_logits(score_diff, target, reduction="none")
            loss = (weight * loss_bce).mean() + float(l2_reg) * (da.pow(2).mean() + db.pow(2).mean())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tr_loss_sum += float(loss.item()) * len(batch)
            tr_n += len(batch)

        val_loss = tr_loss_sum / max(tr_n, 1)
        val_acc = 0.0
        if va_cached:
            cal_model.prio_head.eval()
            with torch.no_grad():
                fa = torch.stack([b["feat_a"] for b in va_cached], dim=0).to(dev).unsqueeze(-1).unsqueeze(-1)
                fb = torch.stack([b["feat_b"] for b in va_cached], dim=0).to(dev).unsqueeze(-1).unsqueeze(-1)
                md = torch.tensor([b["margin_diff"] for b in va_cached], dtype=torch.float32, device=dev)
                adv = torch.tensor([b["adv"] for b in va_cached], dtype=torch.float32, device=dev)
                da = cal_model.prio_head(fa).view(-1)
                db = cal_model.prio_head(fb).view(-1)
                score_diff = md + (da - db)
                target = (adv > 0).float()
                val_loss = float(F.binary_cross_entropy_with_logits(score_diff, target).item())
                val_acc = float(((score_diff > 0) == (adv > 0)).float().mean().item())
        if val_loss <= best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "prio_head": cal_model.prio_head.state_dict(),
                "channels": cal_model.trunk.channels,
                "seed": seed,
            }, out_weights)
        history.append({
            "epoch": ep,
            "train_loss": round(tr_loss_sum / max(tr_n, 1), 6),
            "val_loss": round(val_loss, 6),
            "val_acc": round(val_acc, 4),
        })

    return {
        "status": "trained",
        "device": str(dev),
        "pairs_total": len(pairs),
        "nonzero_pairs": len(valid_pairs),
        "train_pairs": len(train_items),
        "val_pairs": len(val_items),
        "trainable_params": sum(p.numel() for p in cal_model.prio_head.parameters()),
        "weights_path": str(out_weights),
        "history": history,
    }
