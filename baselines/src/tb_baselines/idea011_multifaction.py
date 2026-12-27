# IDEA-011 多阵营关系感知与战术博弈核心模块：
# 包含置换不变 Deep Sets 跨阵营即时平面 F_cross（adapter 与 ONNX 双端一致性实现）、
# 无未来偷窥的阵营感知战术教师 OwnerAwareTacticalV2Teacher（d2 <= 17 候选对与合法一阶可达牵制估算）、
# 4p/6p 回放反事实审计器（T05/T06 / EXP-110）、ONNX 预算导出演算（EXP-113）与负对照变换工具（EXP-112）。

from __future__ import annotations

from collections import Counter, deque
import hashlib
import json
from pathlib import Path
import random
import subprocess
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import adapters, export, nets, planes
from .planes import (
    DTYPE,
    MEMORY,
    MOVES,
    N_MOVES,
    N_PLANES,
    NP_DTYPE,
    VIEW_RADIUS2,
    WAVEFRONT_N_MEMORY,
    Board,
    remember,
)
from .tactical_v2_teacher import (
    ATTACK_RADIUS2,
    LOCAL_RF_RADIUS,
    THREAT_SCAN_RADIUS2,
    TacticalV2Teacher,
    _extract_memory_food_gathering_points_clean,
    _torus_dist2,
)
from .teacher import (
    DELTAS,
    FAR,
    HOLD,
    TaskState,
    arbitrate_orders,
    compute_geodesic_potential_field,
    extract_exploration_frontier,
    extract_food_gathering_points,
    known,
)
from .telemetry import (
    FieldMetadata,
    RejectionCode,
    SOURCE_FOOD_MEMORY,
    SOURCE_FOOD_VISIBLE,
    SOURCE_FRONTIER_UNSEEN,
    SOURCE_HILL_FOE,
    SOURCE_NONE,
    TelemetryRecord,
    evaluate_ant_telemetry,
)

MISSING = "缺失"
MULTIFACTION_BOARD_PLANES = N_PLANES + 1
MAX_OWNER_SLOTS = 7
EXPECTED_ENGINE_DIGEST = "sha256:819166e7918117a1cbbd67dc042e7368a076a2dd45cea5122683983912d591e1"
MOVE_CHAR_TO_DELTA: dict[str, tuple[int, int]] = {"N": (-1, 0), "E": (0, 1), "S": (1, 0), "W": (0, -1)}

_REPO_ROOT = Path(__file__).resolve().parents[3]


def resolve_dist_dir(dist_dir: Path | None = None) -> Path:
    if dist_dir is not None:
        resolved = dist_dir.resolve()
        if not (resolved / "viz" / "engine.js").is_file():
            raise FileNotFoundError(f"未找到 Wasm 引擎解码器: {resolved / 'viz' / 'engine.js'}")
        return resolved
    for cand in (_REPO_ROOT / "dist", Path("/home/host/project/ants/dist")):
        if (cand / "viz" / "engine.js").is_file():
            return cand.resolve()
    raise FileNotFoundError("未找到 dist/viz/engine.js，请先运行 ./build.sh && viz/build.sh")


# ---- 1. 多阵营适配器与 NumPy 编码（7 标准平面 + 1 敌方 owner 平面） ----


def board_adapter_multifaction() -> dict[str, Any]:
    """构建 `[1, 8, H, W]` 的 `i8` 棋盘适配器：前 7 平面与基准一致，第 8 平面通过 `scatter` 直接保留 `foes` 的 `owner`。"""
    size = {"var": "size"}
    plane_exprs = [p.logic(size) for p in planes.PLANES]
    plane_exprs.append({"scatter": [{"var": "foes"}, size, DTYPE]})
    stacked = {"stack": [plane_exprs, 0]}
    return {"reshape": [stacked, {"merge": [[1, MULTIFACTION_BOARD_PLANES], size]}]}


def manifest_multifaction(
    name: str = "tb.idea011",
    version: str = "1",
    memory: bool | str = "wavefront",
) -> dict[str, Any]:
    """生成 IDEA-011 8 平面输入 + 6 通道 wavefront 记忆的官方清单字典。"""
    mkind = ("where" if memory is True else memory) if memory else None
    size = {"var": "size"}
    inputs: list[dict[str, Any]] = [
        {
            "name": "board",
            "dtype": DTYPE,
            "shape": [1, MULTIFACTION_BOARD_PLANES, "H", "W"],
            "adapter": board_adapter_multifaction(),
        }
    ]
    outputs: list[dict[str, Any]] = [
        {"name": "policy", "dtype": "f32", "shape": [1, N_MOVES, "H", "W"]},
    ]
    description = "IDEA-011 TinyBrains Ants: 7 planes + foe_owner + Deep Sets F_cross."
    if mkind in ("where", "max", "learned", "wavefront"):
        mem_planes = WAVEFRONT_N_MEMORY if mkind == "wavefront" else planes.N_MEMORY
        shape_mem = [1, mem_planes, "H", "W"]
        inputs.append(
            {
                "name": "memory_in",
                "dtype": DTYPE,
                "shape": shape_mem,
                "adapter": planes.memory_adapter(size, planes=mem_planes),
            }
        )
        outputs.append({"name": "memory", "dtype": DTYPE, "shape": shape_mem})
        description = (
            "IDEA-011 TinyBrains Ants: 7 planes, foe_owner Deep Sets F_cross, "
            f"and {mem_planes}-plane {mkind} memory."
        )
    elif mkind:
        raise ValueError(f"不支持的记忆模式: {mkind!r}")

    return {
        "abi": adapters.ABI,
        "name": name,
        "version": version,
        "format": "onnx",
        "description": description,
        "inputs": inputs,
        "outputs": outputs,
        "probe_dims": adapters.PROBE_DIMS,
    }


def dumps_multifaction(
    name: str = "tb.idea011",
    version: str = "1",
    memory: bool | str = "wavefront",
) -> str:
    return json.dumps(manifest_multifaction(name=name, version=version, memory=memory), separators=(",", ":"), sort_keys=True)


def encode_multifaction(obs: dict[str, Any]) -> np.ndarray:
    """将单观测编码为 `[1, 8, rows, cols]` (`int8`)，与 `board_adapter_multifaction` 逐元素等价。"""
    rows, cols = int(obs["size"][0]), int(obs["size"][1])
    b = Board(rows, cols)
    plane_list = [p.numpy(obs, b) for p in planes.PLANES]
    foe_owner = b.zeros()
    for f in obs.get("foes", []):
        r, c = int(f[0]), int(f[1])
        owner = int(f[2]) if len(f) >= 3 else 1
        if 0 <= r < rows and 0 <= c < cols:
            foe_owner[r, c] = NP_DTYPE(owner)
    plane_list.append(foe_owner)
    return np.stack(plane_list, axis=0).reshape(1, MULTIFACTION_BOARD_PLANES, rows, cols)


def encode_multifaction_batch(observations: list[dict[str, Any]]) -> np.ndarray:
    return np.concatenate([encode_multifaction(o) for o in observations], axis=0)


def apply_owner_transform_to_obs(
    obs: dict[str, Any],
    mode: str,
    owner_perm: dict[int, int] | None = None,
    rng: random.Random | None = None,
    num_fake_owners: int = 3,
) -> dict[str, Any]:
    """针对 EXP-112 与 M29 对观测的敌方 `owner` 施加重排（permute）、打乱（shuffle）或合并（merge）。"""
    out = dict(obs)
    foes = obs.get("foes", [])
    hills = obs.get("hills", [])

    if mode == "permute":
        if owner_perm is None:
            raise ValueError("mode='permute' 必须提供 owner_perm 双射映射")
        out["foes"] = [[int(f[0]), int(f[1]), int(owner_perm.get(int(f[2]), int(f[2])))] for f in foes]
        out["hills"] = [
            [int(h[0]), int(h[1]), 0 if int(h[2]) == 0 else int(owner_perm.get(int(h[2]), int(h[2])))]
            for h in hills
        ]
    elif mode == "shuffle":
        local_rng = rng if rng is not None else random.Random(0)
        present_owners = sorted({int(f[2]) for f in foes if len(f) >= 3 and int(f[2]) > 0})
        pool = present_owners if len(present_owners) >= 2 else list(range(1, max(2, num_fake_owners) + 1))
        out["foes"] = [[int(f[0]), int(f[1]), int(local_rng.choice(pool))] for f in foes]
    elif mode == "merge":
        out["foes"] = [[int(f[0]), int(f[1]), 1] for f in foes]
    else:
        raise ValueError(f"未知 owner 变换模式: {mode!r}; 可选 'permute', 'shuffle', 'merge'")
    return out


# ---- 2. Deep Sets 跨阵营压力平面 F_cross 与网络封装 ----


def compute_f_cross_numpy(obs: dict[str, Any]) -> np.ndarray:
    """在 NumPy 中直接按任意独立 owner 计算精确 `F_cross` 平面，作为 PyTorch/ONNX 的数学参考实现。"""
    rows, cols = int(obs["size"][0]), int(obs["size"][1])
    foes = obs.get("foes", [])
    if not foes:
        return np.zeros((1, 1, rows, cols), dtype=np.float32)

    by_owner: dict[int, list[tuple[int, int]]] = {}
    for f in foes:
        r, c = int(f[0]), int(f[1])
        ow = int(f[2]) if len(f) >= 3 else 1
        if 0 <= r < rows and 0 <= c < cols and ow > 0:
            by_owner.setdefault(ow, []).append((r, c))

    if len(by_owner) <= 1:
        return np.zeros((1, 1, rows, cols), dtype=np.float32)

    offsets = [(dr, dc) for dr in range(-2, 3) for dc in range(-2, 3) if dr * dr + dc * dc <= ATTACK_RADIUS2]
    sum_n = np.zeros((rows, cols), dtype=np.float32)
    sum_n2 = np.zeros((rows, cols), dtype=np.float32)
    for coords in by_owner.values():
        n_k = np.zeros((rows, cols), dtype=np.float32)
        for fr, fc in coords:
            for dr, dc in offsets:
                n_k[(fr + dr) % rows, (fc + dc) % cols] += 1.0
        sum_n += n_k
        sum_n2 += n_k * n_k
    f_cross = 0.5 * (sum_n * sum_n - sum_n2)
    f_cross = np.clip(f_cross, 0.0, 8.0) * 0.25
    return f_cross.reshape(1, 1, rows, cols)


class DeepSetsWavefrontNet(nn.Module):
    """基于 Deep Sets 置换不变跨阵营冲突平面 F_cross 的 6 通道测地波前策略网络。

    输入为 8 通道棋盘张量 `[B, 8, H, W]`（前 7 通道与基准一致，第 8 通道为 `foe_owner`），
    在 ONNX 白名单算子内计算严格对 `owner in 1..7` 置换不变且在 `2p` 下恒为零的 `F_cross` 平面，
    随后将其拼接至 `PerBlockResTrunk` 输入端（14 通道：7 棋盘 + 6 波前记忆 + 1 `F_cross`）。
    """

    memory_ports = True
    memory_kind = "wavefront"
    memory_planes = WAVEFRONT_N_MEMORY

    def __init__(
        self,
        channels: int = 40,
        blocks: int = 3,
        k_steps: int = 8,
        arbitrate_rounds: int = 3,
        stay_detour_bias: float = 0.0,
        use_fcross: bool = True,
    ) -> None:
        super().__init__()
        self.use_fcross = bool(use_fcross)
        in_planes = N_PLANES + WAVEFRONT_N_MEMORY + (1 if self.use_fcross else 0)
        self.trunk = nets.PerBlockResTrunk(
            channels=channels,
            blocks=blocks,
            planes=in_planes,
            dilate=True,
        )
        self.k_steps = int(k_steps)
        self.arbitrate_rounds = int(arbitrate_rounds)
        self.stay_detour_bias = float(stay_detour_bias)
        self.register_buffer("deltas", torch.tensor([1.0, 4.0, 2.0], dtype=torch.float32).view(1, 3, 1, 1))
        if self.use_fcross:
            self.register_buffer("k_ids", torch.arange(1, MAX_OWNER_SLOTS + 1, dtype=torch.float32).view(1, MAX_OWNER_SLOTS, 1, 1))
            disk = torch.zeros(5, 5, dtype=torch.float32)
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    if dr * dr + dc * dc <= ATTACK_RADIUS2:
                        disk[dr + 2, dc + 2] = 1.0
            self.register_buffer("atk_kernel", disk.view(1, 1, 5, 5).repeat(MAX_OWNER_SLOTS, 1, 1, 1))
            self.register_buffer("sum_kernel", torch.ones(1, MAX_OWNER_SLOTS, 1, 1, dtype=torch.float32))

    def compute_f_cross(self, board: torch.Tensor) -> torch.Tensor:
        foe_owner = board[:, 7:8].float()
        onehot = (foe_owner == self.k_ids).float()
        padded = nets.wrap(onehot, 2)
        n_k = F.conv2d(padded, self.atk_kernel, groups=MAX_OWNER_SLOTS)
        sum_n = F.conv2d(n_k, self.sum_kernel)
        sum_n2 = F.conv2d(n_k * n_k, self.sum_kernel)
        f_cross = (sum_n * sum_n - sum_n2) * 0.5
        return torch.clamp(f_cross, max=8.0) * 0.25

    def step_memory_i8(self, board: torch.Tensor, memory_in: torch.Tensor) -> torch.Tensor:
        bf = board[:, :N_PLANES].float()
        mf = memory_in.float()
        vis = board[:, 6:7] != 0
        not_water = board[:, 3:4] == 0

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
            phi_3 = torch.where(
                src_3,
                full_3,
                torch.where(pass_3, torch.clamp(nbr_max - deltas, min=0.0), zeros_3),
            )
        return torch.cat([food_seen, hill_foe_seen, recency, phi_3], dim=1).to(torch.int8)

    def forward_raw(self, board: torch.Tensor, memory_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b7 = board[:, :N_PLANES]
        mem_next = self.step_memory_i8(b7, memory_in)
        mem_in_trunk = torch.cat([mem_next[:, 0:2].float(), mem_next[:, 2:6].float() / 127.0], dim=1)
        if self.use_fcross:
            f_cross = self.compute_f_cross(board)
            trunk_in = torch.cat([b7.float(), mem_in_trunk, f_cross], dim=1)
        else:
            trunk_in = torch.cat([b7.float(), mem_in_trunk], dim=1)
        f = self.trunk.features(trunk_in)
        logits = nets.apply_board_action_masks(self.trunk.head(f), b7)
        return logits, mem_next

    def forward(self, board: torch.Tensor, memory_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, mem_next = self.forward_raw(board, memory_in)
        if not self.training:
            logits = nets.arbitrate_policy_logits(
                logits,
                board[:, :N_PLANES],
                rounds=self.arbitrate_rounds,
                stay_detour_bias=self.stay_detour_bias,
            )
        return logits, mem_next


def build_idea011_model(
    use_fcross: bool = True,
    channels: int = 40,
    blocks: int = 3,
    k_steps: int = 8,
    arbitrate_rounds: int = 3,
    stay_detour_bias: float = 0.0,
) -> nn.Module:
    if not use_fcross:
        spec = {"arch": "res_trunk", "channels": channels, "blocks": blocks, "dilate": True}
        m = nets.build(spec, memory="wavefront")
        m.k_steps = int(k_steps)
        m.arbitrate_rounds = int(arbitrate_rounds)
        m.stay_detour_bias = float(stay_detour_bias)
        return m
    return DeepSetsWavefrontNet(
        channels=channels,
        blocks=blocks,
        k_steps=k_steps,
        arbitrate_rounds=arbitrate_rounds,
        stay_detour_bias=stay_detour_bias,
        use_fcross=True,
    )


def export_idea011_model(
    model: nn.Module,
    out_dir: Path,
    model_name: str,
    method: str,
    use_fcross: bool = True,
    stay_detour_bias: float = 6.0,
    stay_logit_bias: float = -0.75,
    memory_flat_bytes: int = 102400,
    memory_cell_bytes: int = 1,
    repro: str = "",
) -> dict[str, Any]:
    """导出 IDEA-011 ONNX Opset 17 模型并执行 `tinybrains check --json` 准入校验。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "stay_detour_bias"):
        model.stay_detour_bias = float(stay_detour_bias)
    if stay_logit_bias != 0.0:
        base_head = getattr(getattr(model, "trunk", model), "head", None)
        if base_head is None or getattr(base_head, "bias", None) is None or base_head.bias.shape[0] <= 4:
            raise ValueError("当前网络结构不支持 stay_logit_bias 校准")
        with torch.no_grad():
            base_head.bias[4] += float(stay_logit_bias)

    model.eval()
    model_path = out_dir / "model.onnx"
    manifest_path = out_dir / "manifest.json"
    if use_fcross:
        manifest_path.write_text(dumps_multifaction(name=model_name, memory="wavefront"), encoding="utf-8")
        export.to_onnx(model, model_path, planes=MULTIFACTION_BOARD_PLANES)
    else:
        manifest_path.write_text(adapters.dumps(model_name, memory="wavefront"), encoding="utf-8")
        export.to_onnx(model, model_path, planes=N_PLANES)

    export.halve(model_path)
    export.shorten(model_path)

    said = export.verdict(
        model_path,
        manifest_path,
        memory_flat_bytes=memory_flat_bytes,
        memory_cell_bytes=memory_cell_bytes,
    )
    problems = export.certify("micro", said)
    metrics = export.report("micro", said) | export.shape_of(model)
    metrics["use_fcross"] = bool(use_fcross)
    metrics["board_planes"] = MULTIFACTION_BOARD_PLANES if use_fcross else N_PLANES
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (out_dir / "check_memory_verdict.json").write_text(json.dumps(said, indent=2) + "\n", encoding="utf-8")
    export.write_card(
        out_dir,
        out_dir.name,
        method,
        metrics,
        summary=f"IDEA-011 {'DeepSets F_cross' if use_fcross else 'baseline'} Micro policy.",
        notes="",
        repro=repro or "tools/run_idea011.py",
    )
    if problems:
        raise SystemExit(f"{out_dir}: 准入校验未通过\n  " + "\n  ".join(problems))
    return {"metrics": metrics, "verdict": said}


# ---- 3. 无未来动作偷窥的阵营感知战术教师 OwnerAwareTacticalV2Teacher ----


class OwnerAwareTacticalV2Teacher(TacticalV2Teacher):
    """保留 `obs['foes']` 相对 `owner` 的局部战术教师：
    1) 仅将 `owner` 相同的敌方蚂蚁计入 `foe_cluster_sz`；
    2) 在 `d2 <= 17` 范围内枚举互异阵营候选敌对对 `(fi, fj)`；
    3) 严格依据 `foe_reach[fj]` 的无未来偷窥合法可达覆盖比例估算跨阵营焦点下界，
       且对 `owner` 编号置换与 D4 对称严格不变，在 `2p` 下与 `TacticalV2Teacher` 逐比特等价。
    """

    def _evaluate_combat_candidates_owner_aware(
        self,
        ant_idx: int,
        ar: int,
        ac: int,
        cur_d: int,
        on_own_hill: bool,
        adj_occ_hill: bool,
        at_bound: bool,
        task: Any,
        near_own_hill: bool,
        hold_staging: bool,
        local_foes: list[int],
        min_cur_foe_d2: int,
        nbr_allies: list[int],
        foes: list[tuple[int, int]],
        foe_owners: list[int],
        cross_nbrs: list[list[int]],
        foe_reach: list[list[tuple[int, int]]],
        foe_cluster_sz: list[int],
        ally_reach: list[list[tuple[int, int]]],
        ant_positions: list[tuple[int, int]],
        dist_field: np.ndarray,
        dist_hill: np.ndarray,
        water_known: np.ndarray,
        food_mask: np.ndarray,
        friendly_hills_set: set[tuple[int, int]],
        enemy_hills: set[tuple[int, int]],
        d4_sig_cache: dict[tuple[int, int], tuple[int, int]],
        board_u8: np.ndarray,
        rows: int,
        cols: int,
        rejections: dict[int, str],
        committed_dests: list[tuple[int, int]] | None = None,
    ) -> tuple[list[int], int]:
        scored_moves: list[tuple[int, int, float, int, int]] = []
        top_tier_by_move: dict[int, int] = {}

        for k in (0, 1, 2, 3, HOLD):
            if k == HOLD:
                nr, nc = ar, ac
            else:
                dr, dc = DELTAS[k]
                nr, nc = (ar + dr) % rows, (ac + dc) % cols
                if water_known[nr, nc]:
                    rejections[k] = RejectionCode.WATER.value
                    continue
                if food_mask[nr, nc]:
                    rejections[k] = RejectionCode.FOOD.value
                    continue

            nd = int(dist_field[nr, nc])
            allies_near_dest = 1 + sum(
                1 for j in nbr_allies
                if _torus_dist2(nr, nc, ant_positions[j][0], ant_positions[j][1], rows, cols) <= 25
            )
            foes_near_dest = sum(
                1 for fi in local_foes
                if _torus_dist2(nr, nc, foes[fi][0], foes[fi][1], rows, cols) <= 36
            )
            has_local_sup = allies_near_dest > foes_near_dest

            threat_foes: list[int] = []
            static_foes_cnt = 0
            worst_sup_curr = 999
            worst_sup_step = 999
            min_threat_d2 = 999

            for fi in local_foes:
                fr, fc = foes[fi]
                hitting_steps = [
                    (fr2, fc2)
                    for fr2, fc2 in foe_reach[fi]
                    if _torus_dist2(nr, nc, fr2, fc2, rows, cols) <= ATTACK_RADIUS2
                ]
                if not hitting_steps:
                    continue
                threat_foes.append(fi)
                fd2 = _torus_dist2(nr, nc, fr, fc, rows, cols)
                if fd2 <= ATTACK_RADIUS2:
                    static_foes_cnt += 1
                if fd2 < min_threat_d2:
                    min_threat_d2 = fd2

                allow_flank = (
                    committed_dests is None
                    and (
                        ((foe_cluster_sz[fi] == 1) and (len(threat_foes) == 1) and (len(local_foes) == 1))
                        or has_local_sup
                    )
                )
                c_nbrs_fi = cross_nbrs[fi]
                min_step_for_fi = 999
                for fr2, fc2 in hitting_steps:
                    sc_step = 1
                    if committed_dests is not None:
                        for j in nbr_allies:
                            jr2, jc2 = committed_dests[j]
                            if _torus_dist2(jr2, jc2, fr2, fc2, rows, cols) <= ATTACK_RADIUS2:
                                sc_step += 1
                    elif allow_flank:
                        for j in nbr_allies:
                            if any(_torus_dist2(jr2, jc2, fr2, fc2, rows, cols) <= ATTACK_RADIUS2 for jr2, jc2 in ally_reach[j]):
                                sc_step += 1
                    else:
                        for j in nbr_allies:
                            jr, jc = ant_positions[j]
                            if _torus_dist2(jr, jc, fr2, fc2, rows, cols) <= ATTACK_RADIUS2:
                                sc_step += 1

                    # 无未来偷窥的跨阵营牵制下界：fj 当前位处于 ATTACK_RADIUS2 且严格半数以上可达步覆盖 (fr2, fc2)
                    if c_nbrs_fi:
                        for fj in c_nbrs_fi:
                            frj, fcj = foes[fj]
                            reach_j = foe_reach[fj]
                            n_hit_j = sum(
                                1 for jr2, jc2 in reach_j
                                if _torus_dist2(fr2, fc2, jr2, jc2, rows, cols) <= ATTACK_RADIUS2
                            )
                            if n_hit_j == len(reach_j) or (
                                _torus_dist2(fr2, fc2, frj, fcj, rows, cols) <= ATTACK_RADIUS2
                                and n_hit_j * 2 > len(reach_j)
                            ):
                                sc_step += 1

                    if sc_step < min_step_for_fi:
                        min_step_for_fi = sc_step

                cross_cur = 0
                if c_nbrs_fi:
                    for fj in c_nbrs_fi:
                        frj, fcj = foes[fj]
                        reach_j = foe_reach[fj]
                        n_hit_j = sum(
                            1 for jr2, jc2 in reach_j
                            if _torus_dist2(fr, fc, jr2, jc2, rows, cols) <= ATTACK_RADIUS2
                        )
                        if n_hit_j == len(reach_j) or (
                            _torus_dist2(fr, fc, frj, fcj, rows, cols) <= ATTACK_RADIUS2
                            and n_hit_j * 2 > len(reach_j)
                        ):
                            cross_cur += 1

                if committed_dests is not None:
                    cur_sup = (1 if fd2 <= ATTACK_RADIUS2 else 0) + cross_cur
                    for j in nbr_allies:
                        jr2, jc2 = committed_dests[j]
                        if _torus_dist2(jr2, jc2, fr, fc, rows, cols) <= ATTACK_RADIUS2:
                            cur_sup += 1
                    if foe_cluster_sz[fi] == 1 and len(local_foes) == 1:
                        sup_c = max(cur_sup, min_step_for_fi)
                    else:
                        sup_c = min(cur_sup, min_step_for_fi) if fd2 <= ATTACK_RADIUS2 else min_step_for_fi
                elif allow_flank:
                    cur_flank = (1 if fd2 <= ATTACK_RADIUS2 else 0) + cross_cur
                    for j in nbr_allies:
                        if any(_torus_dist2(jr2, jc2, fr, fc, rows, cols) <= ATTACK_RADIUS2 for jr2, jc2 in ally_reach[j]):
                            cur_flank += 1
                    if foe_cluster_sz[fi] == 1 and len(local_foes) == 1:
                        sup_c = max(cur_flank, min_step_for_fi)
                    else:
                        sup_c = min(cur_flank, min_step_for_fi) if fd2 <= ATTACK_RADIUS2 else min_step_for_fi
                else:
                    sup_c = min_step_for_fi

                if sup_c < worst_sup_curr:
                    worst_sup_curr = sup_c
                if min_step_for_fi < worst_sup_step:
                    worst_sup_step = min_step_for_fi

            my_threat = len(threat_foes)
            is_raze = (nr, nc) in enemy_hills
            is_hold = 1 if k == HOLD else 0
            own_hill_pen = (
                2
                if (on_own_hill and is_hold)
                else (1 if ((not on_own_hill) and (nr, nc) in friendly_hills_set) else 0)
            )
            blocked_staging = hold_staging and (not on_own_hill) and dist_hill[nr, nc] < 7

            if my_threat == 0:
                step_onto_own = (not on_own_hill) and ((nr, nc) in friendly_hills_set)
                if is_raze:
                    tier = -1
                    tie1 = float(nd)
                elif at_bound and k == HOLD:
                    tier = 1
                    tie1 = float(nd)
                elif step_onto_own:
                    tier = 5
                    tie1 = float(nd)
                elif (nd < cur_d) and not blocked_staging:
                    tier = 1
                    tie1 = float(nd)
                elif (nd == cur_d and k != HOLD) and not blocked_staging:
                    tier = 2
                    tie1 = float(nd)
                elif (k != HOLD) and adj_occ_hill:
                    tier = 2
                    tie1 = float(nd)
                elif (k == HOLD) and (not on_own_hill) and (not adj_occ_hill):
                    tier = 3
                    tie1 = float(nd)
                elif (k != HOLD) and not blocked_staging:
                    tier = 3
                    tie1 = float(nd)
                else:
                    tier = 8 if on_own_hill else 4
                    tie1 = float(nd)
            else:
                if is_raze and worst_sup_curr > my_threat:
                    tier = -1
                    tie1 = float(nd)
                elif (
                    worst_sup_curr > my_threat
                    and (
                        (allies_near_dest > foes_near_dest and worst_sup_step >= my_threat)
                        or worst_sup_step > my_threat
                    )
                    and k != HOLD
                    and nd <= cur_d + 1
                    and not blocked_staging
                ):
                    tier = 0
                    tie1 = float(min_threat_d2 * 10 + nd)
                elif worst_sup_curr > my_threat and k != HOLD and not blocked_staging:
                    tier = 2
                    tie1 = float(nd)
                elif worst_sup_curr == my_threat:
                    if near_own_hill and task == TaskState.FORTIFY and k != HOLD and nd < cur_d and not is_raze:
                        tier = 2
                        tie1 = float(nd)
                    elif on_own_hill and k != HOLD:
                        tier = 5
                        tie1 = float(-min_threat_d2 * 10 + nd)
                    elif static_foes_cnt == 0:
                        tier = 4
                        tie1 = float(-min_threat_d2 * 10 + nd)
                    else:
                        tier = 8 if (on_own_hill and is_hold) else 5
                        tie1 = float(-min_threat_d2 * 10 + nd)
                else:
                    in_static_death = static_foes_cnt >= max(1, worst_sup_curr)
                    if on_own_hill and is_hold:
                        tier = 9
                    elif in_static_death:
                        tier = 8
                    elif k == HOLD or min_threat_d2 >= min_cur_foe_d2:
                        tier = 6
                    else:
                        tier = 7
                    tie1 = float(-min_threat_d2 * 100 + nd)

            scored_moves.append((tier, own_hill_pen, tie1, is_hold, k))
            top_tier_by_move[k] = tier

        scored_moves.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
        cand_seq = self._group_and_d4_sort_combat(
            scored_moves, d4_sig_cache, board_u8, ar, ac, rows, cols
        )
        if HOLD not in cand_seq:
            cand_seq.append(HOLD)
        return cand_seq, top_tier_by_move.get(cand_seq[0], 9)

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
        # 若视野中仅有单一敌方阵营（含 2p 或未出现多阵营），退化与父类完全一致，保证零回归
        raw_foes = obs.get("foes", [])
        distinct_raw_owners = {int(f[2]) if len(f) >= 3 else 1 for f in raw_foes}
        if len(distinct_raw_owners) <= 1:
            return super().orders(
                obs,
                water,
                seen,
                memory=memory,
                explored=explored,
                collect_telemetry=collect_telemetry,
                stall_counters=stall_counters,
                fair_mode=fair_mode,
            )

        if "size" in obs:
            rows, cols = int(obs["size"][0]), int(obs["size"][1])
        else:
            rows, cols = int(water.shape[0]), int(water.shape[1])
        mine = obs.get("mine")
        if not mine:
            self._turn_telemetry = []
            self._last_ant_tasks = {}
            return np.zeros(0, dtype=np.int64)

        total_ants = len(mine)
        ant_positions: list[tuple[int, int]] = [(int(m[0]), int(m[1])) for m in mine]
        water_bool = np.asarray(water, dtype=bool)
        seen_bool = np.asarray(seen, dtype=bool)

        vis_obs = obs.get("vis")
        if isinstance(vis_obs, dict) and "rle" in vis_obs:
            vis_raw = Board(rows, cols).rle(vis_obs["rle"]).astype(bool)
            current_vis = vis_raw if vis_raw.any() else (seen_bool & (~water_bool))
        else:
            current_vis = seen_bool & (~water_bool)

        if explored is None:
            explored_mask = seen_bool | current_vis
        else:
            explored_mask = np.asarray(explored, dtype=bool) | seen_bool | current_vis

        water_known = water_bool & explored_mask

        visible_food: list[tuple[int, int]] = []
        visible_food_set: set[tuple[int, int]] = set()
        for f in obs.get("food", []):
            fr, fc = int(f[0]), int(f[1])
            if 0 <= fr < rows and 0 <= fc < cols and current_vis[fr, fc] and (fr, fc) not in visible_food_set:
                visible_food_set.add((fr, fc))
                visible_food.append((fr, fc))

        mem_food: list[tuple[int, int]] = []
        mem_food_set: set[tuple[int, int]] = set()
        if memory:
            for item in memory.get("food_seen", ()):
                fr, fc = int(item[0]), int(item[1])
                coord = (fr, fc)
                if (
                    0 <= fr < rows
                    and 0 <= fc < cols
                    and (not current_vis[fr, fc])
                    and (not water_known[fr, fc])
                    and coord not in visible_food_set
                    and coord not in mem_food_set
                ):
                    mem_food_set.add(coord)
                    mem_food.append(coord)

        food_mask = np.zeros((rows, cols), dtype=bool)
        for fr, fc in visible_food:
            food_mask[fr, fc] = True

        passable_known = explored_mask & (~water_known) & (~food_mask)

        friendly_hills_set: set[tuple[int, int]] = set()
        vis_enemy_hills: set[tuple[int, int]] = set()
        for h in obs.get("hills", []):
            if len(h) >= 3:
                hc = (int(h[0]), int(h[1]))
                if 0 <= hc[0] < rows and 0 <= hc[1] < cols:
                    if int(h[2]) == 0:
                        friendly_hills_set.add(hc)
                    elif current_vis[hc[0], hc[1]]:
                        vis_enemy_hills.add(hc)

        mem_enemy_hills: set[tuple[int, int]] = set()
        if memory:
            for item in memory.get("hill_foe_seen", ()):
                hr, hc = int(item[0]), int(item[1])
                if (
                    0 <= hr < rows
                    and 0 <= hc < cols
                    and (not current_vis[hr, hc])
                    and (not water_known[hr, hc])
                ):
                    mem_enemy_hills.add((hr, hc))
        enemy_hills = vis_enemy_hills | mem_enemy_hills

        foes: list[tuple[int, int]] = []
        foe_owners: list[int] = []
        for f in raw_foes:
            fr, fc = int(f[0]), int(f[1])
            fo = int(f[2]) if len(f) >= 3 else 1
            if 0 <= fr < rows and 0 <= fc < cols and current_vis[fr, fc]:
                foes.append((fr, fc))
                foe_owners.append(fo)

        board_u8 = np.zeros((rows, cols), dtype=np.uint8)
        for ar, ac in ant_positions:
            board_u8[ar, ac] |= 1
        for fr, fc in foes:
            board_u8[fr, fc] |= 2
        board_u8[food_mask] |= 4
        board_u8[water_known] |= 8
        for hr, hc in friendly_hills_set:
            board_u8[hr, hc] |= 16
        for hr, hc in enemy_hills:
            board_u8[hr, hc] |= 32
        board_u8[explored_mask] |= 64
        for fr, fc in mem_food:
            board_u8[fr, fc] |= 128

        d4_sig_cache: dict[tuple[int, int], tuple[int, int]] = {}

        g_frontier = extract_exploration_frontier(explored_mask, water_known, rows, cols, food_mask)
        source_grid_frontier = np.zeros((rows, cols), dtype=np.int32)
        if g_frontier.any():
            source_grid_frontier[g_frontier] = SOURCE_FRONTIER_UNSEEN
            dist_frontier, meta_frontier = compute_geodesic_potential_field(
                sources={0: g_frontier},
                passable_mask=passable_known,
                rows=rows,
                cols=cols,
                max_depth=self.max_depth,
                return_meta=True,
                source_grid=source_grid_frontier,
                initial_source_type=SOURCE_FRONTIER_UNSEEN,
            )
        else:
            dist_frontier = np.full((rows, cols), FAR, dtype=np.int32)
            meta_frontier = self._empty_field_meta(rows, cols)

        hills_sources: dict[int, np.ndarray] = {}
        source_grid_hill = np.zeros((rows, cols), dtype=np.int32)
        if enemy_hills:
            for hr, hc in enemy_hills:
                if passable_known[hr, hc]:
                    foe_defs = sum(
                        1 for fr, fc in foes if _torus_dist2(fr, fc, hr, hc, rows, cols) <= 25
                    )
                    lvl = min(3, foe_defs) if current_vis[hr, hc] else 0
                    if lvl not in hills_sources:
                        hills_sources[lvl] = np.zeros((rows, cols), dtype=bool)
                    hills_sources[lvl][hr, hc] = True
                    source_grid_hill[hr, hc] = SOURCE_HILL_FOE
        if hills_sources:
            dist_hill, meta_hill = compute_geodesic_potential_field(
                sources=hills_sources,
                passable_mask=passable_known,
                rows=rows,
                cols=cols,
                max_depth=self.max_depth,
                return_meta=True,
                source_grid=source_grid_hill,
                initial_source_type=SOURCE_HILL_FOE,
            )
        else:
            dist_hill = np.full((rows, cols), FAR, dtype=np.int32)
            meta_hill = self._empty_field_meta(rows, cols)

        if enemy_hills and any(dist_hill[ar, ac] >= FAR for ar, ac in ant_positions):
            bridge_hill = self._bridge_frontier_toward_targets(
                sorted(enemy_hills), g_frontier, passable_known, rows, cols
            )
            dist_hill = np.minimum(dist_hill, bridge_hill)

        frontline_mask = np.zeros((rows, cols), dtype=bool)
        for hr, hc in enemy_hills:
            if passable_known[hr, hc]:
                frontline_mask[hr, hc] = True
        for fr, fc in foes:
            if passable_known[fr, fc] and dist_hill[fr, fc] <= 8:
                frontline_mask[fr, fc] = True
        if frontline_mask.any():
            dist_frontline = compute_geodesic_potential_field(
                sources={0: frontline_mask},
                passable_mask=passable_known,
                rows=rows,
                cols=cols,
                max_depth=self.max_depth,
                return_meta=False,
            )
        else:
            dist_frontline = dist_hill

        defense_ants: set[int] = set()
        ant_dist_map: dict[int, tuple[np.ndarray, FieldMetadata]] = {}
        ant_tasks: dict[int, TaskState] = {}

        if friendly_hills_set:
            hill_evals: list[tuple[int, int, int, tuple[int, int], np.ndarray, list[tuple[int, int]], list[int]]] = []
            for hr, hc in friendly_hills_set:
                if not passable_known[hr, hc]:
                    continue
                hill_src = np.zeros((rows, cols), dtype=bool)
                hill_src[hr, hc] = True
                d_from_h = compute_geodesic_potential_field(
                    sources={0: hill_src},
                    passable_mask=passable_known,
                    rows=rows,
                    cols=cols,
                    max_depth=self.hill_alert_radius + 2,
                    return_meta=False,
                )
                near_foes = [
                    (fr, fc)
                    for fr, fc in foes
                    if d_from_h[fr, fc] <= self.hill_alert_radius or _torus_dist2(fr, fc, hr, hc, rows, cols) <= 81
                ]
                local_allies = [
                    idx_a
                    for idx_a, (ar, ac) in enumerate(ant_positions)
                    if d_from_h[ar, ac] <= self.hill_alert_radius
                ]
                min_foe_d = min((int(d_from_h[fr, fc]) for fr, fc in near_foes), default=999)
                h_sig = self._build_d4_cell_signature(board_u8, hr, hc, rows, cols)[0]
                hill_evals.append((-len(near_foes), min_foe_d, h_sig, (hr, hc), d_from_h, near_foes, local_allies))

            hill_evals.sort(key=lambda item: (item[0], item[1], item[2]))
            for _neg_nf, _min_fd, _hsig, (hr, hc), d_from_h, near_foes, local_allies in hill_evals:
                avail = [idx_a for idx_a in local_allies if idx_a not in defense_ants]
                if not avail:
                    continue
                if near_foes:
                    critical_foes = [(fr, fc) for fr, fc in near_foes if int(d_from_h[fr, fc]) <= 5]
                    close_foes = [(fr, fc) for fr, fc in near_foes if int(d_from_h[fr, fc]) <= 7]
                    if critical_foes:
                        target_foes = critical_foes
                        needed = min(len(avail), len(critical_foes) + 1)
                    elif close_foes:
                        target_foes = close_foes
                        needed = min(len(avail), len(close_foes) + 1, 4)
                    else:
                        target_foes = []
                        needed = min(len(avail), 2, len(near_foes))

                    avail.sort(
                        key=lambda idx_a: (
                            0 if (critical_foes or not any(((ant_positions[idx_a][0] + dr) % rows, (ant_positions[idx_a][1] + dc) % cols) in visible_food_set for dr, dc in DELTAS)) else 1,
                            int(d_from_h[ant_positions[idx_a]]),
                            self._build_d4_cell_signature(
                                board_u8, ant_positions[idx_a][0], ant_positions[idx_a][1], rows, cols
                            )[0],
                        )
                    )
                    chosen = avail[:needed]
                    intercept_mask = np.zeros((rows, cols), dtype=bool)
                    for fr, fc in target_foes:
                        if passable_known[fr, fc] and (fr, fc) not in friendly_hills_set:
                            intercept_mask[fr, fc] = True
                        else:
                            for dr, dc in DELTAS:
                                nr, nc = (fr + dr) % rows, (fc + dc) % cols
                                if passable_known[nr, nc] and (nr, nc) not in friendly_hills_set:
                                    intercept_mask[nr, nc] = True
                    if not intercept_mask.any():
                        shield_mask = (d_from_h == 2) & passable_known
                        if shield_mask.any():
                            intercept_mask |= shield_mask
                    if not intercept_mask.any():
                        for dr, dc in DELTAS:
                            nr, nc = (hr + dr) % rows, (hc + dc) % cols
                            if passable_known[nr, nc] and (nr, nc) not in friendly_hills_set:
                                intercept_mask[nr, nc] = True
                    if intercept_mask.any():
                        d_int, m_int = compute_geodesic_potential_field(
                            sources={0: intercept_mask},
                            passable_mask=passable_known,
                            rows=rows,
                            cols=cols,
                            max_depth=self.hill_alert_radius + 4,
                            return_meta=True,
                            source_grid=np.zeros((rows, cols), dtype=np.int32),
                        )
                        for idx_a in chosen:
                            if d_int[ant_positions[idx_a]] < FAR:
                                defense_ants.add(idx_a)
                                ant_tasks[idx_a] = TaskState.FORTIFY
                                ant_dist_map[idx_a] = (d_int, m_int)
                elif len(local_allies) >= self.min_garrison_allies:
                    near_r8 = [
                        idx_a for idx_a in avail if d_from_h[ant_positions[idx_a]] <= self.guard_radius
                    ]
                    if near_r8:
                        def _garrison_key(idx_a: int) -> tuple[int, int, int]:
                            ar, ac = ant_positions[idx_a]
                            d_h = int(d_from_h[ar, ac])
                            on_h = 1 if (ar, ac) == (hr, hc) else 0
                            adj_fd = 1 if any(((ar + dr) % rows, (ac + dc) % cols) in visible_food_set for dr, dc in DELTAS) else 0
                            pref_d = 0 if d_h == 2 else (1 if d_h == 1 else d_h)
                            a_sig = d4_sig_cache.get((ar, ac))
                            if a_sig is None:
                                a_sig = self._build_d4_cell_signature(board_u8, ar, ac, rows, cols)
                                d4_sig_cache[(ar, ac)] = a_sig
                            return (on_h, adj_fd, pref_d * 100 + (a_sig[0] % 97))

                        near_r8.sort(key=_garrison_key)
                        guard_idx = near_r8[0]
                        ring_mask = (d_from_h == 2) & passable_known
                        if not ring_mask.any():
                            ring_mask = (d_from_h == 1) & passable_known
                        if ring_mask.any():
                            d_ring, m_ring = compute_geodesic_potential_field(
                                sources={0: ring_mask},
                                passable_mask=passable_known,
                                rows=rows,
                                cols=cols,
                                max_depth=self.guard_radius + 2,
                                return_meta=True,
                                source_grid=np.zeros((rows, cols), dtype=np.int32),
                            )
                            if d_ring[ant_positions[guard_idx]] < FAR:
                                defense_ants.add(guard_idx)
                                ant_tasks[guard_idx] = TaskState.FORTIFY
                                ant_dist_map[guard_idx] = (d_ring, m_ring)

        gather_candidates: list[int] = []
        opportunistic_raze_ants: set[int] = set()
        for idx_a in range(total_ants):
            if idx_a in defense_ants:
                continue
            ar, ac = ant_positions[idx_a]
            if dist_hill[ar, ac] <= 3:
                local_e = sum(1 for fr, fc in foes if _torus_dist2(ar, ac, fr, fc, rows, cols) <= 25)
                if local_e == 0:
                    opportunistic_raze_ants.add(idx_a)
                    continue
            gather_candidates.append(idx_a)

        bound_target, _bound_food, gather_fields, claimed_foods = self._compute_local_food_matching(
            candidate_ants=gather_candidates,
            visible_food=visible_food,
            mem_food=mem_food,
            ant_positions=ant_positions,
            water_bool=water_known,
            food_mask=food_mask,
            passable_known=passable_known,
            board_u8=board_u8,
            d4_sig_cache=d4_sig_cache,
            rows=rows,
            cols=cols,
        )
        for idx_a, (df_g, mf_g) in gather_fields.items():
            ant_tasks[idx_a] = TaskState.GATHER
            ant_dist_map[idx_a] = (df_g, mf_g)

        unclaimed_vis = [f for f in visible_food if f not in claimed_foods]
        unclaimed_mem = [f for f in mem_food if f not in claimed_foods]
        dist_food_unclaimed: np.ndarray | None = None
        meta_food_unclaimed: FieldMetadata | None = None
        if unclaimed_vis or unclaimed_mem:
            g_vis_un = extract_food_gathering_points(unclaimed_vis, water_known, rows, cols)
            g_mem_un = _extract_memory_food_gathering_points_clean(
                unclaimed_mem, water_known, food_mask, g_vis_un, rows, cols
            )
            src_un: dict[int, np.ndarray] = {}
            sg_un = np.zeros((rows, cols), dtype=np.int32)
            if g_vis_un.any():
                src_un[0] = g_vis_un
                sg_un[g_vis_un] = SOURCE_FOOD_VISIBLE
            if g_mem_un.any():
                src_un[1] = g_mem_un
                sg_un[g_mem_un & (sg_un == SOURCE_NONE)] = SOURCE_FOOD_MEMORY
            if src_un:
                dist_food_unclaimed, meta_food_unclaimed = compute_geodesic_potential_field(
                    sources=src_un,
                    passable_mask=passable_known,
                    rows=rows,
                    cols=cols,
                    max_depth=self.max_depth,
                    return_meta=True,
                    source_grid=sg_un,
                )
            if (dist_food_unclaimed is None or not (dist_food_unclaimed < FAR).any()) and (unclaimed_vis or unclaimed_mem):
                dist_food_unclaimed = self._bridge_frontier_toward_targets(
                    unclaimed_vis + unclaimed_mem, g_frontier, passable_known, rows, cols
                )
                meta_food_unclaimed = FieldMetadata(
                    frontier_size=0,
                    frontier_nonempty_at_limit=False,
                    source_grid=sg_un,
                )

        remaining_ants = [i for i in range(total_ants) if i not in defense_ants and i not in gather_fields]
        for idx_a in remaining_ants:
            if idx_a in opportunistic_raze_ants:
                ant_tasks[idx_a] = TaskState.ASSAULT
                ant_dist_map[idx_a] = (dist_hill, meta_hill)
                continue
            ar, ac = ant_positions[idx_a]
            d_f = int(dist_frontier[ar, ac])
            d_h = int(dist_hill[ar, ac])
            d_uf = int(dist_food_unclaimed[ar, ac]) if dist_food_unclaimed is not None else int(FAR)

            if d_h >= FAR:
                if d_uf < FAR and (d_f >= FAR or (d_uf <= 16 and d_uf <= d_f + 4) or d_uf + 4 <= d_f):
                    ant_tasks[idx_a] = TaskState.GATHER
                    ant_dist_map[idx_a] = (dist_food_unclaimed, meta_food_unclaimed if meta_food_unclaimed is not None else self._empty_field_meta(rows, cols))
                elif d_f < FAR:
                    ant_tasks[idx_a] = TaskState.EXPLORE
                    ant_dist_map[idx_a] = (dist_frontier, meta_frontier)
                else:
                    ant_tasks[idx_a] = TaskState.ASSAULT
                    ant_dist_map[idx_a] = (dist_hill, meta_hill)
            else:
                if d_f < FAR and d_f <= self.explore_horizon and d_f < d_h - 4 and d_uf >= d_f:
                    ant_tasks[idx_a] = TaskState.EXPLORE
                    ant_dist_map[idx_a] = (dist_frontier, meta_frontier)
                elif d_uf < FAR and d_uf + self.hill_lead < d_h:
                    ant_tasks[idx_a] = TaskState.GATHER
                    ant_dist_map[idx_a] = (dist_food_unclaimed, meta_food_unclaimed if meta_food_unclaimed is not None else self._empty_field_meta(rows, cols))
                else:
                    ant_tasks[idx_a] = TaskState.ASSAULT
                    f_field = dist_frontline if d_h <= 10 and dist_frontline[ar, ac] < FAR else dist_hill
                    ant_dist_map[idx_a] = (f_field, meta_hill)

        # Stage 5: 阵营感知聚火交战评估（同 owner 集群 + d2 <= 17 跨阵营候选对）
        width_grid = self._get_width_grid(water_known)
        n_foes = len(foes)
        foe_reach: list[list[tuple[int, int]]] = []
        ally_reach: list[list[tuple[int, int]]] = []
        ally_pinned: list[bool] = [False] * total_ants
        ant_arr = np.asarray(ant_positions, dtype=np.int32)
        dr_aa = np.abs(ant_arr[:, 0:1] - ant_arr[None, :, 0])
        dr_aa = np.minimum(dr_aa, rows - dr_aa)
        dc_aa = np.abs(ant_arr[:, 1:2] - ant_arr[None, :, 1])
        dc_aa = np.minimum(dc_aa, cols - dc_aa)
        d2_aa = dr_aa * dr_aa + dc_aa * dc_aa

        d2_af = np.empty((total_ants, n_foes), dtype=np.int32)
        foe_cluster_sz = [1] * n_foes
        cross_nbrs: list[list[int]] = [[] for _ in range(n_foes)]
        nearby_unpinned: list[list[int]] = [[] for _ in range(total_ants)]

        if n_foes > 0:
            foe_arr = np.asarray(foes, dtype=np.int32)
            foe_owner_arr = np.asarray(foe_owners, dtype=np.int32)
            dr_af = np.abs(ant_arr[:, 0:1] - foe_arr[None, :, 0])
            dr_af = np.minimum(dr_af, rows - dr_af)
            dc_af = np.abs(ant_arr[:, 1:2] - foe_arr[None, :, 1])
            dc_af = np.minimum(dc_af, cols - dc_af)
            d2_af = dr_af * dr_af + dc_af * dc_af

            dr_ff = np.abs(foe_arr[:, 0:1] - foe_arr[None, :, 0])
            dr_ff = np.minimum(dr_ff, rows - dr_ff)
            dc_ff = np.abs(foe_arr[:, 1:2] - foe_arr[None, :, 1])
            dc_ff = np.minimum(dc_ff, cols - dc_ff)
            d2_ff = dr_ff * dr_ff + dc_ff * dc_ff

            same_owner = foe_owner_arr[:, None] == foe_owner_arr[None, :]
            foe_cluster_sz = (same_owner & (d2_ff <= 20)).sum(axis=1).tolist()

            diff_owner_17 = (~same_owner) & (d2_ff <= 17)
            for fi in range(n_foes):
                cross_nbrs[fi] = [int(fj) for fj in np.flatnonzero(diff_owner_17[fi])]

            local_a_vec = (d2_aa <= 10).sum(axis=1)
            local_f_vec = (d2_af <= 13).sum(axis=1)
            ally_pinned = (local_f_vec > local_a_vec).tolist()
            unpinned_mask = ~np.asarray(ally_pinned, dtype=bool)

            for fi, (fr, fc) in enumerate(foes):
                reach = [(fr, fc)]
                for dr, dc in DELTAS:
                    nr, nc = (fr + dr) % rows, (fc + dc) % cols
                    if not water_known[nr, nc] and not food_mask[nr, nc]:
                        reach.append((nr, nc))
                foe_reach.append(reach)

            for ai, (ar, ac) in enumerate(ant_positions):
                a_reach = [(ar, ac)]
                for dr, dc in DELTAS:
                    nr, nc = (ar + dr) % rows, (ac + dc) % cols
                    if not water_known[nr, nc] and not food_mask[nr, nc]:
                        a_reach.append((nr, nc))
                ally_reach.append(a_reach)
                nbrs = np.flatnonzero(unpinned_mask & (d2_aa[ai] <= 36))
                nearby_unpinned[ai] = [int(j) for j in nbrs if int(j) != ai]

        candidate_sequences: list[list[int]] = []
        candidate_rejections_map: dict[int, dict[int, str]] = {i: {} for i in range(total_ants)}
        potentials = np.zeros(total_ants, dtype=np.int32)
        squad_tiers: list[int] = []

        unpinned_arr = ~np.asarray(ally_pinned, dtype=bool) if n_foes > 0 else np.ones(total_ants, dtype=bool)
        occupied_own_hills = friendly_hills_set & set(ant_positions)
        combat_verify_ctx: list[tuple[int, int, int, int, bool, bool, bool, TaskState, bool, bool, list[int], int, np.ndarray]] = []

        for i in range(total_ants):
            ar, ac = ant_positions[i]
            task = ant_tasks[i]
            on_own_hill = (ar, ac) in friendly_hills_set
            dist_field, _ = ant_dist_map[i]
            cur_d = int(dist_field[ar, ac])
            potentials[i] = cur_d
            rejections = candidate_rejections_map[i]

            if on_own_hill:
                squad_tiers.append(0)
            elif task == TaskState.FORTIFY:
                squad_tiers.append(1)
            elif task in (TaskState.GATHER, TaskState.ASSAULT):
                squad_tiers.append(2)
            else:
                squad_tiers.append(3)

            local_foes: list[int] = []
            if n_foes > 0:
                local_foes = [int(fi) for fi in np.flatnonzero(d2_af[i] <= THREAT_SCAN_RADIUS2)]

            hold_staging = False
            if n_foes > 0 and task == TaskState.ASSAULT and (not on_own_hill) and dist_hill[ar, ac] in (7, 8, 9, 10):
                allies_r6 = int((unpinned_arr & (d2_aa[i] <= 36)).sum())
                foes_r7 = int((d2_af[i] <= 49).sum())
                if foes_r7 > 0 and allies_r6 <= foes_r7:
                    hold_staging = True

            adj_occ_hill = (not on_own_hill) and any(
                ((ar + dr) % rows, (ac + dc) % cols) in occupied_own_hills for dr, dc in DELTAS
            )
            at_bound = (not on_own_hill) and (
                (i in bound_target and (ar, ac) == bound_target[i])
                or (task == TaskState.FORTIFY and cur_d == 0)
            )
            if at_bound and not local_foes:
                if adj_occ_hill:
                    yield_moves = [
                        k for k in range(4)
                        if (not water_known[(ar + DELTAS[k][0]) % rows, (ac + DELTAS[k][1]) % cols])
                        and (not food_mask[(ar + DELTAS[k][0]) % rows, (ac + DELTAS[k][1]) % cols])
                        and ((ar + DELTAS[k][0]) % rows, (ac + DELTAS[k][1]) % cols) not in friendly_hills_set
                    ]
                    yield_moves = self._d4_tie_break_actions(yield_moves, d4_sig_cache, board_u8, ar, ac, rows, cols)
                    candidate_sequences.append(yield_moves + [HOLD])
                else:
                    candidate_sequences.append([HOLD])
                continue

            can_repel = False
            if self.repulsion_weight > 0.0 and self.repulsion_cap > 0.0 and not local_foes:
                near_food_g = (task == TaskState.GATHER and cur_d <= 2)
                in_bottleneck = int(width_grid[ar, ac]) <= 2
                in_hill_zone = dist_hill[ar, ac] <= 14
                in_def = task == TaskState.FORTIFY
                can_repel = (not near_food_g) and (not in_bottleneck) and (not in_hill_zone) and (not in_def)

            if not local_foes:
                adj_to_own_hill = (not on_own_hill) and any(
                    ((ar + dr) % rows, (ac + dc) % cols) in friendly_hills_set for dr, dc in DELTAS
                )
                scored_no_foe: list[tuple[int, int, float, int]] = []
                for k in range(4):
                    dr, dc = DELTAS[k]
                    nr, nc = (ar + dr) % rows, (ac + dc) % cols
                    if water_known[nr, nc]:
                        rejections[k] = RejectionCode.WATER.value
                        continue
                    if food_mask[nr, nc]:
                        rejections[k] = RejectionCode.FOOD.value
                        continue
                    if hold_staging and (not on_own_hill) and dist_hill[nr, nc] < 7:
                        rejections[k] = RejectionCode.GRADIENT_NON_DECREASING.value
                        continue
                    nd = int(dist_field[nr, nc])
                    step_onto_own = 1 if ((not on_own_hill) and (nr, nc) in friendly_hills_set) else 0
                    if step_onto_own:
                        if nd <= cur_d or nd < FAR:
                            tier = 4
                        else:
                            rejections[k] = RejectionCode.GRADIENT_NON_DECREASING.value
                            continue
                    elif nd < cur_d:
                        tier = 0
                    elif nd == cur_d:
                        tier = 1
                    elif on_own_hill:
                        tier = 2
                    elif (adj_to_own_hill or adj_occ_hill) and (nd <= cur_d + 1 or adj_occ_hill):
                        tier = 2 if nd <= cur_d + 1 else 3
                    else:
                        rejections[k] = RejectionCode.GRADIENT_NON_DECREASING.value
                        continue

                    rep_cost = 0.0
                    if can_repel and int(width_grid[nr, nc]) > 2 and dist_hill[nr, nc] > 14:
                        rep_cost = self._compute_repulsion(nr, nc, i, ant_positions, passable_known, rows, cols)

                    scored_no_foe.append((tier, step_onto_own, round(float(nd) + rep_cost, 6), k))

                if scored_no_foe:
                    scored_no_foe.sort(key=lambda x: (x[0], x[1], x[2]))
                    cand_seq = self._group_and_d4_sort_no_foe(
                        scored_no_foe, d4_sig_cache, board_u8, ar, ac, rows, cols
                    )
                else:
                    cand_seq = []
                cand_seq.append(HOLD)
                candidate_sequences.append(cand_seq)
                continue

            near_own_hill = any(
                _torus_dist2(ar, ac, hr, hc, rows, cols) <= 16 for hr, hc in friendly_hills_set
            )
            min_cur_foe_d2 = int(d2_af[i, local_foes].min()) if local_foes else 999
            cand_seq, top_tier = self._evaluate_combat_candidates_owner_aware(
                ant_idx=i,
                ar=ar,
                ac=ac,
                cur_d=cur_d,
                on_own_hill=on_own_hill,
                adj_occ_hill=adj_occ_hill,
                at_bound=(at_bound and not adj_occ_hill),
                task=task,
                near_own_hill=near_own_hill,
                hold_staging=hold_staging,
                local_foes=local_foes,
                min_cur_foe_d2=min_cur_foe_d2,
                nbr_allies=nearby_unpinned[i],
                foes=foes,
                foe_owners=foe_owners,
                cross_nbrs=cross_nbrs,
                foe_reach=foe_reach,
                foe_cluster_sz=foe_cluster_sz,
                ally_reach=ally_reach,
                ant_positions=ant_positions,
                dist_field=dist_field,
                dist_hill=dist_hill,
                water_known=water_known,
                food_mask=food_mask,
                friendly_hills_set=friendly_hills_set,
                enemy_hills=enemy_hills,
                d4_sig_cache=d4_sig_cache,
                board_u8=board_u8,
                rows=rows,
                cols=cols,
                rejections=rejections,
                committed_dests=None,
            )
            candidate_sequences.append(cand_seq)
            if top_tier in (-1, 0, 2):
                combat_verify_ctx.append((
                    i, ar, ac, cur_d, on_own_hill, adj_occ_hill,
                    (at_bound and not adj_occ_hill), task, near_own_hill, hold_staging,
                    local_foes, min_cur_foe_d2, dist_field,
                ))

        if combat_verify_ctx:
            pass1_dests: list[tuple[int, int]] = []
            for idx_a, (ar, ac) in enumerate(ant_positions):
                a0 = candidate_sequences[idx_a][0]
                if a0 == HOLD:
                    pass1_dests.append((ar, ac))
                else:
                    dr, dc = DELTAS[a0]
                    pass1_dests.append(((ar + dr) % rows, (ac + dc) % cols))
            for ctx in combat_verify_ctx:
                i, ar, ac, cur_d, on_own_hill, aoh_flag, ab_flag, task, near_own_hill, hold_staging, local_foes, min_cur_foe_d2, dist_field = ctx
                verified_seq, _ = self._evaluate_combat_candidates_owner_aware(
                    ant_idx=i,
                    ar=ar,
                    ac=ac,
                    cur_d=cur_d,
                    on_own_hill=on_own_hill,
                    adj_occ_hill=aoh_flag,
                    at_bound=ab_flag,
                    task=task,
                    near_own_hill=near_own_hill,
                    hold_staging=hold_staging,
                    local_foes=local_foes,
                    min_cur_foe_d2=min_cur_foe_d2,
                    nbr_allies=nearby_unpinned[i],
                    foes=foes,
                    foe_owners=foe_owners,
                    cross_nbrs=cross_nbrs,
                    foe_reach=foe_reach,
                    foe_cluster_sz=foe_cluster_sz,
                    ally_reach=ally_reach,
                    ant_positions=ant_positions,
                    dist_field=dist_field,
                    dist_hill=dist_hill,
                    water_known=water_known,
                    food_mask=food_mask,
                    friendly_hills_set=friendly_hills_set,
                    enemy_hills=enemy_hills,
                    d4_sig_cache=d4_sig_cache,
                    board_u8=board_u8,
                    rows=rows,
                    cols=cols,
                    rejections=candidate_rejections_map[i],
                    committed_dests=pass1_dests,
                )
                candidate_sequences[i] = verified_seq

        spatial_keys = [
            self._build_d4_cell_signature(board_u8, ar, ac, rows, cols)[0]
            if (ar, ac) not in d4_sig_cache
            else d4_sig_cache[(ar, ac)][0]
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
            rejections_out=candidate_rejections_map,
        )

        self._last_ant_tasks = dict(ant_tasks)
        telemetry_records: list[TelemetryRecord] = []
        if collect_telemetry:
            ant_ids_raw = obs.get("ids")
            ant_ids = [int(x) for x in ant_ids_raw] if ant_ids_raw is not None else list(range(total_ants))
            for i in range(total_ants):
                ar, ac = ant_positions[i]
                dist_field, meta_field = ant_dist_map[i]
                pot_self = int(dist_field[ar, ac])
                has_reachable = bool((dist_field < FAR).any())
                is_stale = pot_self == int(FAR) and has_reachable
                telemetry_records.append(
                    evaluate_ant_telemetry(
                        ant_id=int(ant_ids[i]),
                        pos=(ar, ac),
                        dist=dist_field,
                        field_meta=meta_field,
                        candidate_rejections=candidate_rejections_map.get(i, {}),
                        action=int(out[i]),
                        visible_food=visible_food_set,
                        friendly_hills=friendly_hills_set,
                        is_stale=is_stale,
                    )
                )
        self._turn_telemetry = telemetry_records
        return out


# ---- 4. EXP-110（T05/T06）高速向量化 4p/6p 回放反事实审计 ----

_WASM_DECODE_JS = (
    "import { readFileSync } from 'node:fs';\n"
    "import { join, resolve } from 'node:path';\n"
    "import { pathToFileURL } from 'node:url';\n"
    "const args = JSON.parse(readFileSync(0, 'utf8'));\n"
    "const enginePath = join(resolve(args.dist_dir), 'viz', 'engine.js');\n"
    "const { allFrames } = await import(pathToFileURL(enginePath).href);\n"
    "for (const fp of args.paths) {\n"
    "  const replay = JSON.parse(readFileSync(fp, 'utf8'));\n"
    "  const frames = allFrames(replay);\n"
    "  process.stdout.write(JSON.stringify({\n"
    "    file: fp,\n"
    "    match_id: replay.match_id || '',\n"
    "    map_id: replay.map_id || (replay.map && replay.map.id) || '',\n"
    "    players: Number((replay.map && replay.map.players) || (replay.seats && replay.seats.length) || 0),\n"
    "    rows: Number((replay.map && replay.map.rows) || 0),\n"
    "    cols: Number((replay.map && replay.map.cols) || 0),\n"
    "    seed: replay.seed,\n"
    "    turns: Number(replay.turns ?? 0),\n"
    "    reason: replay.reason ?? null,\n"
    "    ranks: replay.engine_ranks || [],\n"
    "    scores: replay.scores || [],\n"
    "    seats: replay.seats || [],\n"
    "    deltas: replay.deltas || [],\n"
    "    frames: frames.map(f => ({\n"
    "      t: f.turn,\n"
    "      ants: f.ants,\n"
    "      food: f.food,\n"
    "      hills: f.hills,\n"
    "      water: f.water,\n"
    "      deaths: f.deaths,\n"
    "      razed: f.razed,\n"
    "      discovered: f.discovered,\n"
    "    })),\n"
    "  }) + '\\n');\n"
    "}\n"
)


def decode_replays_stream(
    replay_files: list[Path],
    dist_dir: Path | None = None,
    chunk_size: int = 40,
) -> Any:
    """流式调用官方 Wasm `replay-decode` 解码回放列表，单次仅缓冲少量对局以控制内存。"""
    resolved_dist = resolve_dist_dir(dist_dir)
    for start in range(0, len(replay_files), chunk_size):
        chunk = [str(p.resolve()) for p in replay_files[start : start + chunk_size]]
        payload = json.dumps({"dist_dir": str(resolved_dist), "paths": chunk})
        proc = subprocess.Popen(
            ["node", "--input-type=module", "-e", _WASM_DECODE_JS],
            cwd=str(_REPO_ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(payload)
        proc.stdin.close()
        for line in proc.stdout:
            s = line.strip()
            if s:
                yield json.loads(s)
        rc = proc.wait()
        if rc != 0:
            err = proc.stderr.read() if proc.stderr is not None else ""
            raise RuntimeError(f"Wasm 回放解码失败 (rc={rc}): {err}")


def _rle_to_bool_grid(runs: list[int], rows: int, cols: int) -> np.ndarray:
    flat = np.zeros(rows * cols, dtype=bool)
    idx = 0
    for i in range(0, len(runs) - 1, 2):
        v, n = int(runs[i]), int(runs[i + 1])
        if v:
            flat[idx : idx + n] = True
        idx += n
    return flat.reshape(rows, cols)


def _bool_grid_to_rle(mask: np.ndarray) -> dict[str, list[int]]:
    flat = mask.astype(np.uint8).ravel()
    if flat.size == 0:
        return {"rle": []}
    diffs = np.diff(flat)
    chg = np.flatnonzero(diffs != 0) + 1
    starts = np.insert(chg, 0, 0)
    ends = np.append(chg, flat.size)
    runs: list[int] = []
    for s_idx, e_idx in zip(starts, ends):
        runs.extend([int(flat[s_idx]), int(e_idx - s_idx)])
    return {"rle": runs}


def engine_battle_vectorized(
    ants: list[tuple[int, int, int, int]],
    rows: int,
    cols: int,
    collapse_other_than: int | None = None,
) -> tuple[set[tuple[int, int]], np.ndarray, np.ndarray]:
    """向量化计算与 `engine/src/turn.rs:147-184` 逐位等价的聚焦战斗死亡集合，严格以 `(owner, ant_id)` 为键。"""
    n = len(ants)
    if n == 0:
        return set(), np.zeros(0, dtype=np.int32), np.zeros((0, 0), dtype=bool)
    arr = np.asarray(ants, dtype=np.int32)
    r = arr[:, 0:1]
    c = arr[:, 1:2]
    owners = arr[:, 2]
    eff = owners if collapse_other_than is None else np.where(owners == int(collapse_other_than), 0, 1)
    dr = np.abs(r - r.T)
    dr = np.minimum(dr, rows - dr)
    dc = np.abs(c - c.T)
    dc = np.minimum(dc, cols - dc)
    d2 = dr * dr + dc * dc
    adj = (eff[:, None] != eff[None, :]) & (d2 <= ATTACK_RADIUS2)
    focus = adj.sum(axis=1).astype(np.int32)
    killer_le = adj & (focus[None, :] <= focus[:, None])
    dies = killer_le.any(axis=1)
    dead_keys = {(int(ants[i][2]), int(ants[i][3])) for i in np.flatnonzero(dies)}
    return dead_keys, focus, adj


def connected_components_from_adj(owners: np.ndarray, adj: np.ndarray) -> list[list[int]]:
    n = len(owners)
    seen = [False] * n
    comps: list[list[int]] = []
    for i in range(n):
        if seen[i] or not adj[i].any():
            continue
        comp = []
        stack = [i]
        seen[i] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in np.flatnonzero(adj[u]):
                vi = int(v)
                if not seen[vi]:
                    seen[vi] = True
                    stack.append(vi)
        comps.append(comp)
    return comps


def infer_focal_seat_from_replay(rec: dict[str, Any]) -> int:
    for idx, s in enumerate(rec.get("seats", [])):
        lbl = str(s.get("label", ""))
        if lbl in ("exp100_cal", "exp101_cal", "exp100_arb", "exp085_fix"):
            return int(s.get("seat", idx))
    return 0


def simulate_1step_focal_cf(
    ants_raw: list[list[int]],
    focal: int,
    focal_actions: np.ndarray,
    replay_acts: list[str],
    water: np.ndarray,
    food_set: set[tuple[int, int]],
    enemy_hills: set[tuple[int, int]],
    rows: int,
    cols: int,
    players: int,
) -> tuple[int, int]:
    """保持其余席位回放真实动作不变，单步模拟焦点席位行动后的存活数与主动摧毁敌方蚁穴数。"""
    by_seat: dict[int, list[tuple[int, int, int, int]]] = {s: [] for s in range(players)}
    for a in ants_raw:
        by_seat[int(a[2])].append((int(a[0]), int(a[1]), int(a[2]), int(a[3])))
    moved: list[tuple[int, int, int, int]] = []
    occ: dict[tuple[int, int], int] = {}
    for s in range(players):
        s_ants = sorted(by_seat[s], key=lambda x: (x[0] * cols + x[1], x[3]))
        s_ord = replay_acts[s] if s < len(replay_acts) else ""
        for idx_a, (r, c, ow, aid) in enumerate(s_ants):
            if s == focal:
                act_idx = int(focal_actions[idx_a]) if idx_a < len(focal_actions) else HOLD
                dr, dc = DELTAS[act_idx] if 0 <= act_idx < len(DELTAS) else (0, 0)
            else:
                ch = s_ord[idx_a] if idx_a < len(s_ord) else "-"
                dr, dc = MOVE_CHAR_TO_DELTA.get(ch, (0, 0))
            nr, nc = (r + dr) % rows, (c + dc) % cols
            if water[nr, nc] or (nr, nc) in food_set:
                nr, nc = r, c
            moved.append((nr, nc, ow, aid))
            occ[(nr, nc)] = occ.get((nr, nc), 0) + 1
    post = [a for a in moved if occ[(a[0], a[1])] == 1]
    dead_keys, _, _ = engine_battle_vectorized(post, rows, cols, collapse_other_than=None)
    survivors_focal = [(r, c) for r, c, ow, aid in post if ow == focal and (ow, aid) not in dead_keys]
    razes_focal = sum(1 for pos in survivors_focal if pos in enemy_hills)
    return len(survivors_focal), razes_focal


def run_exp110_replay_audit(
    replay_files: list[Path],
    dist_dir: Path | None = None,
    run_t06_teacher: bool = True,
    t06_max_turns_per_match: int | None = None,
    t06_max_matches: int | None = None,
    hill_lead: int = 8,
) -> dict[str, Any]:
    """在 4p/6p 回放集合上运行完整的 EXP-110（T05 + T06）反事实审计：
    - T05：向量化验证真实多阵营 `battle()` 与 `frames[t+1]['deaths']` 零偏差，量化受影响棋盘/对局、
      `M23/M24/M25` 存活翻转率及 `T04` 主动摧毁蚁穴差异；
    - T06：重建合法 `obs`（保留 `foes` `owner`），对比 `OwnerAwareTacticalV2Teacher` 与合并单阵营 `owner=1`
      的焦点估值误差 `M27`、关键战斗决策翻转率 `M28` 及单步反事实蚁穴摧毁与存活差值。
    """
    owner_teacher = OwnerAwareTacticalV2Teacher(hill_lead=hill_lead) if run_t06_teacher else None
    blind_teacher = TacticalV2Teacher(hill_lead=hill_lead) if run_t06_teacher else None
    n_files = len(replay_files)
    if not run_t06_teacher or n_files == 0:
        t06_indices: set[int] = set()
    elif t06_max_matches is None or t06_max_matches >= n_files:
        t06_indices = set(range(n_files))
    else:
        k_t06 = max(1, int(t06_max_matches))
        t06_indices = {int(i * n_files / k_t06) for i in range(k_t06)}

    stats: dict[str, Any] = {
        "matches": n_files,
        "maps": set(),
        "matches_4p": 0,
        "matches_6p": 0,
        "maps_4p": set(),
        "maps_6p": set(),
        "engine_battle_mismatches": 0,
        "turns_checked": 0,
        "focal_seat_turns": 0,
        "focal_multi_owner_vis_turns": 0,
        "focal_multi_owner_d2_17_turns": 0,
        "focal_multi_owner_tactical_turns": 0,
        "combat_components_total": 0,
        "combat_components_multi_foe": 0,
        "focal_combat_ants": 0,
        "focal_combat_ant_flips": 0,
        "visible_combat_ants": 0,
        "visible_combat_ant_flips": 0,
        "all_combat_ants": 0,
        "all_combat_ant_flips": 0,
        "multi_foe_comp_ants": 0,
        "multi_foe_comp_flips": 0,
        "affected_matches_flip": set(),
        "affected_maps_flip": set(),
        "affected_matches_focal_flip": set(),
        "affected_maps_focal_flip": set(),
        "affected_matches_d2_17": set(),
        "affected_maps_d2_17": set(),
        "active_hill_razes_actual": 0,
        "lone_survivor_credits_actual": 0,
        "hill_raze_flips_on_enemy_hill_all": 0,
        "hill_raze_flips_on_enemy_hill_focal": 0,
        "vis_foe_focus_samples": 0,
        "vis_foe_focus_mae_sum": 0.0,
        "vis_foe_focus_nonzero_err": 0,
        "t06_matches_evaluated": 0,
        "t06_turns_evaluated": 0,
        "t06_total_ant_decisions": 0,
        "t06_key_combat_ant_decisions": 0,
        "t06_ant_action_flips": 0,
        "t06_key_combat_action_flips": 0,
        "t06_turns_with_flip": 0,
        "t06_1step_survival_delta_owner_minus_blind": 0,
        "t06_1step_raze_delta_owner_minus_blind": 0,
        "t06_affected_matches": set(),
        "t06_affected_maps": set(),
        "t06_sample_flips": [],
    }

    for idx_rec, rec in enumerate(decode_replays_stream(replay_files, dist_dir=dist_dir)):
        use_t06_here = bool(owner_teacher is not None and blind_teacher is not None and idx_rec in t06_indices)
        if use_t06_here:
            stats["t06_matches_evaluated"] += 1
        mid = rec["match_id"] or Path(rec["file"]).stem
        map_id = rec["map_id"]
        rows, cols, players = int(rec["rows"]), int(rec["cols"]), int(rec["players"])
        stats["maps"].add(map_id)
        if players == 4:
            stats["matches_4p"] += 1
            stats["maps_4p"].add(map_id)
        elif players == 6:
            stats["matches_6p"] += 1
            stats["maps_6p"].add(map_id)

        focal = infer_focal_seat_from_replay(rec)
        frames = rec["frames"]
        deltas = {int(d["t"]): d["a"] for d in rec["deltas"]}
        water = _rle_to_bool_grid(frames[0]["water"]["rle"], rows, cols)
        b_helper = Board(rows, cols)

        known_mask_focal = np.zeros((rows, cols), dtype=bool)
        if frames and "discovered" in frames[0] and focal < len(frames[0]["discovered"]):
            for r, c in frames[0]["discovered"][focal]:
                known_mask_focal[int(r), int(c)] = True

        mem_state: dict[str, Any] | None = None
        if use_t06_here and owner_teacher is not None and blind_teacher is not None:
            owner_teacher.reset()
            blind_teacher.reset()

        t06_turns_this_match = 0
        for t in range(len(frames) - 1):
            f_now = frames[t]
            f_nxt = frames[t + 1]
            turn_num = int(f_now["t"])

            nxt_ant_pos_owner = {(int(a[0]), int(a[1]), int(a[2])) for a in f_nxt["ants"]}
            for rz in f_nxt.get("razed", []):
                rr, cc, _rowner, rby = int(rz[0]), int(rz[1]), int(rz[2]), int(rz[3])
                if (rr, cc, rby) in nxt_ant_pos_owner:
                    stats["active_hill_razes_actual"] += 1
                else:
                    stats["lone_survivor_credits_actual"] += 1

            focal_ants_raw = sorted(
                [(int(a[0]), int(a[1]), int(a[3])) for a in f_now["ants"] if int(a[2]) == focal],
                key=lambda item: (item[0] * cols + item[1], item[2]),
            )
            focal_mine = [(r, c) for r, c, _ in focal_ants_raw]
            focal_ids = [aid for _, _, aid in focal_ants_raw]

            vis_mask_now = (
                b_helper.dilate(b_helper.scatter(focal_mine), VIEW_RADIUS2).astype(bool)
                if focal_mine
                else np.zeros((rows, cols), dtype=bool)
            )
            if focal_mine:
                stats["focal_seat_turns"] += 1
                vis_foes = [
                    (int(a[0]), int(a[1]), (int(a[2]) + players - focal) % players)
                    for a in f_now["ants"]
                    if int(a[2]) != focal and vis_mask_now[int(a[0]), int(a[1])]
                ]
                distinct_owners = {fo for _, _, fo in vis_foes}
                has_pair_17 = False
                if len(distinct_owners) >= 2:
                    stats["focal_multi_owner_vis_turns"] += 1
                    has_tactical_pair = False
                    for i in range(len(vis_foes)):
                        for j in range(i + 1, len(vis_foes)):
                            if vis_foes[i][2] != vis_foes[j][2]:
                                if _torus_dist2(vis_foes[i][0], vis_foes[i][1], vis_foes[j][0], vis_foes[j][1], rows, cols) <= 17:
                                    has_pair_17 = True
                                    for ar, ac in focal_mine:
                                        if (
                                            _torus_dist2(ar, ac, vis_foes[i][0], vis_foes[i][1], rows, cols) <= 25
                                            or _torus_dist2(ar, ac, vis_foes[j][0], vis_foes[j][1], rows, cols) <= 25
                                        ):
                                            has_tactical_pair = True
                                            break
                                if has_tactical_pair:
                                    break
                        if has_tactical_pair:
                            break
                    if has_pair_17:
                        stats["focal_multi_owner_d2_17_turns"] += 1
                        stats["affected_matches_d2_17"].add(mid)
                        stats["affected_maps_d2_17"].add(map_id)
                    if has_tactical_pair:
                        stats["focal_multi_owner_tactical_turns"] += 1

                if vis_foes:
                    vis_all_ants = [(ar, ac, 0, idx) for idx, (ar, ac) in enumerate(focal_mine)] + [
                        (fr, fc, fo, 10000 + idx) for idx, (fr, fc, fo) in enumerate(vis_foes)
                    ]
                    _, focus_true_vis, _ = engine_battle_vectorized(vis_all_ants, rows, cols, collapse_other_than=None)
                    _, focus_merged_vis, _ = engine_battle_vectorized(vis_all_ants, rows, cols, collapse_other_than=0)
                    err_vec = np.abs(focus_true_vis[len(focal_mine) :] - focus_merged_vis[len(focal_mine) :])
                    stats["vis_foe_focus_samples"] += int(err_vec.size)
                    stats["vis_foe_focus_mae_sum"] += float(err_vec.sum())
                    stats["vis_foe_focus_nonzero_err"] += int((err_vec > 0).sum())

                # 重建合法观测并运行 T06 教师反事实对照（仅当抽中且存在 >= 2 阵营）
                if use_t06_here and owner_teacher is not None and blind_teacher is not None:
                    seen_water = water & known_mask_focal
                    obs_focal = {
                        "size": [rows, cols],
                        "mine": [[r, c] for r, c in focal_mine],
                        "ids": focal_ids,
                        "foes": [[fr, fc, fo] for fr, fc, fo in vis_foes],
                        "food": [
                            [int(fd[0]), int(fd[1])]
                            for fd in f_now.get("food", [])
                            if vis_mask_now[int(fd[0]), int(fd[1])]
                        ],
                        "hills": [
                            [int(h[0]), int(h[1]), (int(h[2]) + players - focal) % players]
                            for h in f_now.get("hills", [])
                            if vis_mask_now[int(h[0]), int(h[1])]
                        ],
                        "water": _bool_grid_to_rle(seen_water),
                        "vis": _bool_grid_to_rle(vis_mask_now),
                    }
                    if len(distinct_owners) >= 2 and (t06_max_turns_per_match is None or t06_turns_this_match < t06_max_turns_per_match):
                        t06_turns_this_match += 1
                        stats["t06_turns_evaluated"] += 1
                        obs_merged = apply_owner_transform_to_obs(obs_focal, mode="merge")
                        act_owner = owner_teacher.orders(
                            obs_focal, seen_water, vis_mask_now, memory=mem_state, explored=known_mask_focal
                        )
                        act_blind = blind_teacher.orders(
                            obs_merged, seen_water, vis_mask_now, memory=mem_state, explored=known_mask_focal
                        )
                        n_m = len(focal_mine)
                        stats["t06_total_ant_decisions"] += n_m
                        foe_arr_f = np.asarray([[fr, fc] for fr, fc, _ in vis_foes], dtype=np.int32)
                        mine_arr_f = np.asarray(focal_mine, dtype=np.int32)
                        dr_kc = np.abs(mine_arr_f[:, 0:1] - foe_arr_f[None, :, 0])
                        dr_kc = np.minimum(dr_kc, rows - dr_kc)
                        dc_kc = np.abs(mine_arr_f[:, 1:2] - foe_arr_f[None, :, 1])
                        dc_kc = np.minimum(dc_kc, cols - dc_kc)
                        in_key_combat = (dr_kc * dr_kc + dc_kc * dc_kc <= THREAT_SCAN_RADIUS2).any(axis=1)
                        stats["t06_key_combat_ant_decisions"] += int(in_key_combat.sum())

                        diff_mask = act_owner != act_blind
                        n_flips = int(diff_mask.sum())
                        if n_flips > 0:
                            stats["t06_ant_action_flips"] += n_flips
                            stats["t06_key_combat_action_flips"] += int((diff_mask & in_key_combat).sum())
                            stats["t06_turns_with_flip"] += 1
                            stats["t06_affected_matches"].add(mid)
                            stats["t06_affected_maps"].add(map_id)
                            acts_turn = deltas.get(turn_num)
                            if acts_turn is not None:
                                food_all_s = {(int(fd[0]), int(fd[1])) for fd in f_now.get("food", [])}
                                eh_focal_s = {(int(h[0]), int(h[1])) for h in f_now.get("hills", []) if int(h[2]) != focal}
                                r_o = simulate_1step_focal_cf(f_now["ants"], focal, act_owner, acts_turn, water, food_all_s, eh_focal_s, rows, cols, players)
                                r_b = simulate_1step_focal_cf(f_now["ants"], focal, act_blind, acts_turn, water, food_all_s, eh_focal_s, rows, cols, players)
                                stats["t06_1step_survival_delta_owner_minus_blind"] += r_o[0] - r_b[0]
                                stats["t06_1step_raze_delta_owner_minus_blind"] += r_o[1] - r_b[1]
                            if len(stats["t06_sample_flips"]) < 10:
                                first_i = int(np.flatnonzero(diff_mask)[0])
                                stats["t06_sample_flips"].append({
                                    "match_id": mid,
                                    "map_id": map_id,
                                    "turn": turn_num,
                                    "focal_seat": focal,
                                    "ant_pos": list(focal_mine[first_i]),
                                    "act_owner": MOVES[int(act_owner[first_i])],
                                    "act_merged": MOVES[int(act_blind[first_i])],
                                })
                    mem_state = remember(mem_state, obs_focal, mode="where")

            acts = deltas.get(turn_num)
            if acts is not None:
                food_set = {(int(x[0]), int(x[1])) for x in f_now["food"]}
                enemy_hills_by_seat: dict[int, set[tuple[int, int]]] = {s: set() for s in range(players)}
                for h in f_now.get("hills", []):
                    hr, hc, ho = int(h[0]), int(h[1]), int(h[2])
                    for s in range(players):
                        if s != ho:
                            enemy_hills_by_seat[s].add((hr, hc))

                by_seat: dict[int, list[tuple[int, int, int, int]]] = {s: [] for s in range(players)}
                for a in f_now["ants"]:
                    by_seat[int(a[2])].append((int(a[0]), int(a[1]), int(a[2]), int(a[3])))
                moved: list[tuple[int, int, int, int]] = []
                occ: dict[tuple[int, int], int] = {}
                for s in range(players):
                    seat_ants = sorted(by_seat[s], key=lambda x: (x[0] * cols + x[1], x[3]))
                    s_ord = acts[s] if s < len(acts) else ""
                    for idx_a, (r, c, owner, aid) in enumerate(seat_ants):
                        ch = s_ord[idx_a] if idx_a < len(s_ord) else "-"
                        if ch in MOVE_CHAR_TO_DELTA:
                            dr, dc = MOVE_CHAR_TO_DELTA[ch]
                            nr, nc = (r + dr) % rows, (c + dc) % cols
                            if water[nr, nc] or (nr, nc) in food_set:
                                nr, nc = r, c
                        else:
                            nr, nc = r, c
                        moved.append((nr, nc, owner, aid))
                        occ[(nr, nc)] = occ.get((nr, nc), 0) + 1
                post_move = [a for a in moved if occ[(a[0], a[1])] == 1]
                expected_dead = {(int(d["ant"][2]), int(d["ant"][3])) for d in f_nxt["deaths"] if d["by"]}
                got_dead, _, adj_true = engine_battle_vectorized(post_move, rows, cols, collapse_other_than=None)
                stats["turns_checked"] += 1
                if got_dead != expected_dead:
                    stats["engine_battle_mismatches"] += 1

                post_owners = np.asarray([a[2] for a in post_move], dtype=np.int32)
                comps = connected_components_from_adj(post_owners, adj_true)
                multi_foe_indices: set[int] = set()
                for comp in comps:
                    stats["combat_components_total"] += 1
                    comp_owners = {int(post_owners[u]) for u in comp}
                    if len(comp_owners) >= 3:
                        stats["combat_components_multi_foe"] += 1
                    if focal in comp_owners and len(comp_owners - {focal}) >= 2:
                        multi_foe_indices.update(comp)

                dead_cf, _, _ = engine_battle_vectorized(post_move, rows, cols, collapse_other_than=focal)
                flips = got_dead ^ dead_cf
                if flips:
                    stats["affected_matches_flip"].add(mid)
                    stats["affected_maps_flip"].add(map_id)

                has_facing = adj_true.any(axis=1)
                for idx_u, (ur, uc, uowner, uaid) in enumerate(post_move):
                    ant_key = (uowner, uaid)
                    in_battle = bool(has_facing[idx_u])
                    is_flip = ant_key in flips
                    if in_battle or is_flip:
                        stats["all_combat_ants"] += 1
                        if is_flip:
                            stats["all_combat_ant_flips"] += 1
                            if (ur, uc) in enemy_hills_by_seat[uowner]:
                                stats["hill_raze_flips_on_enemy_hill_all"] += 1
                        if uowner == focal:
                            stats["focal_combat_ants"] += 1
                            if is_flip:
                                stats["focal_combat_ant_flips"] += 1
                                stats["affected_matches_focal_flip"].add(mid)
                                stats["affected_maps_focal_flip"].add(map_id)
                                if (ur, uc) in enemy_hills_by_seat[uowner]:
                                    stats["hill_raze_flips_on_enemy_hill_focal"] += 1
                        if uowner == focal or vis_mask_now[ur, uc]:
                            stats["visible_combat_ants"] += 1
                            if is_flip:
                                stats["visible_combat_ant_flips"] += 1
                        if idx_u in multi_foe_indices:
                            stats["multi_foe_comp_ants"] += 1
                            if is_flip:
                                stats["multi_foe_comp_flips"] += 1

            if "discovered" in f_nxt and focal < len(f_nxt["discovered"]):
                for r, c in f_nxt["discovered"][focal]:
                    known_mask_focal[int(r), int(c)] = True

    out: dict[str, Any] = {
        k: (sorted(v) if isinstance(v, set) else v)
        for k, v in stats.items()
    }
    out["maps_count"] = len(stats["maps"])
    out["maps_4p_count"] = len(stats["maps_4p"])
    out["maps_6p_count"] = len(stats["maps_6p"])
    out["affected_matches_flip_count"] = len(stats["affected_matches_flip"])
    out["affected_maps_flip_count"] = len(stats["affected_maps_flip"])
    out["affected_matches_focal_flip_count"] = len(stats["affected_matches_focal_flip"])
    out["affected_maps_focal_flip_count"] = len(stats["affected_maps_focal_flip"])
    out["affected_matches_d2_17_count"] = len(stats["affected_matches_d2_17"])
    out["affected_maps_d2_17_count"] = len(stats["affected_maps_d2_17"])
    out["t06_affected_matches_count"] = len(stats["t06_affected_matches"])
    out["t06_affected_maps_count"] = len(stats["t06_affected_maps"])
    out["m23_multi_owner_vis_rate"] = round(stats["focal_multi_owner_vis_turns"] / max(1, stats["focal_seat_turns"]), 6)
    out["m23_multi_owner_d2_17_rate"] = round(stats["focal_multi_owner_d2_17_turns"] / max(1, stats["focal_seat_turns"]), 6)
    out["m23_multi_owner_tactical_rate"] = round(stats["focal_multi_owner_tactical_turns"] / max(1, stats["focal_seat_turns"]), 6)
    out["m24_multi_foe_comp_rate"] = round(stats["combat_components_multi_foe"] / max(1, stats["combat_components_total"]), 6)
    out["m25_focal_flip_rate"] = round(stats["focal_combat_ant_flips"] / max(1, stats["focal_combat_ants"]), 6)
    out["m25_visible_flip_rate"] = round(stats["visible_combat_ant_flips"] / max(1, stats["visible_combat_ants"]), 6)
    out["m25_all_combat_flip_rate"] = round(stats["all_combat_ant_flips"] / max(1, stats["all_combat_ants"]), 6)
    out["m25_multi_foe_comp_flip_rate"] = round(stats["multi_foe_comp_flips"] / max(1, stats["multi_foe_comp_ants"]), 6)
    out["m27_vis_foe_focus_mae"] = round(stats["vis_foe_focus_mae_sum"] / max(1, stats["vis_foe_focus_samples"]), 6)
    out["t06_action_flip_rate_all"] = round(stats["t06_ant_action_flips"] / max(1, stats["t06_total_ant_decisions"]), 6)
    out["t06_key_combat_action_flip_rate"] = round(stats["t06_key_combat_action_flips"] / max(1, stats["t06_key_combat_ant_decisions"]), 6)
    return out


def verify_m29_owner_permutation_invariance(
    model: nn.Module,
    observations: list[dict[str, Any]],
    seed: int = 20261227,
) -> dict[str, Any]:
    """执行 M29 敌方 owner 编号随机双射置换不变性实测，返回翻转率与最大 logit 偏差。"""
    rng = random.Random(seed)
    model.eval()
    total_ants = 0
    action_flips = 0
    max_logit_diff = 0.0
    cases_checked = 0

    with torch.no_grad():
        for obs in observations:
            mine = obs.get("mine", [])
            if not mine:
                continue
            rows, cols = int(obs["size"][0]), int(obs["size"][1])
            mem_planes = int(getattr(model, "memory_planes", WAVEFRONT_N_MEMORY))
            mem0 = torch.zeros((1, mem_planes, rows, cols), dtype=torch.int8)

            b0 = torch.from_numpy(encode_multifaction(obs))
            pol0, _ = model(b0, mem0)

            perm_vals = list(range(1, MAX_OWNER_SLOTS + 1))
            rng.shuffle(perm_vals)
            perm_map = {k: v for k, v in zip(range(1, MAX_OWNER_SLOTS + 1), perm_vals)}
            obs_p = apply_owner_transform_to_obs(obs, mode="permute", owner_perm=perm_map)
            bp = torch.from_numpy(encode_multifaction(obs_p))
            polp, _ = model(bp, mem0)

            rr = torch.tensor([int(p[0]) for p in mine], dtype=torch.long)
            cc = torch.tensor([int(p[1]) for p in mine], dtype=torch.long)
            l0 = pol0[0, :, rr, cc].T
            lp = polp[0, :, rr, cc].T
            a0 = l0.argmax(dim=-1)
            ap = lp.argmax(dim=-1)

            cases_checked += 1
            total_ants += len(mine)
            action_flips += int((a0 != ap).sum().item())
            max_logit_diff = max(max_logit_diff, float((l0 - lp).abs().max().item()))

    return {
        "cases_checked": cases_checked,
        "total_ant_decisions": total_ants,
        "action_flips": action_flips,
        "m29_flip_rate": round(action_flips / max(1, total_ants), 8),
        "max_logit_diff": max_logit_diff,
    }
