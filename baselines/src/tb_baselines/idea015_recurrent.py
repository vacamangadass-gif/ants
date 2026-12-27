# IDEA-015 参数共享循环卷积与神经规划架构模块（兼容 ONNX Opset 17 白名单与环面安全填充）

from __future__ import annotations

import math
from typing import Any

import onnx
from onnx import numpy_helper
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import nets
from .planes import N_MEMORY, N_MOVES, N_PLANES, WAVEFRONT_N_MEMORY


def resolve_step_dilations(
    steps: int,
    dilation_mode: str = "alt12",
    explicit_dilations: list[int] | tuple[int, ...] | None = None,
) -> list[int]:
    """生成循环规划步长对应的空洞率序列，严格限制单步空洞率不超过 8 以保证 24x24 棋盘环绕安全。"""
    if steps < 1:
        raise ValueError(f"循环步数 steps 必须 >= 1，当前为 {steps}")
    if explicit_dilations is not None:
        dils = [int(d) for d in explicit_dilations]
        if len(dils) != steps:
            raise ValueError(f"explicit_dilations 长度 ({len(dils)}) 必须等于 steps ({steps})")
    elif dilation_mode == "fixed1":
        dils = [1] * steps
    elif dilation_mode == "fixed2":
        dils = [2] * steps
    elif dilation_mode == "alt12":
        dils = [1 if (t % 2 == 0) else 2 for t in range(steps)]
    elif dilation_mode == "cycle124":
        pattern = (1, 2, 4)
        dils = [pattern[t % len(pattern)] for t in range(steps)]
    elif dilation_mode == "doubling_cap4":
        dils = [min(4, 1 << t) for t in range(steps)]
    else:
        raise ValueError(
            f"未知 dilation_mode '{dilation_mode}'（可选：fixed1, fixed2, alt12, cycle124, doubling_cap4）"
        )
    for d in dils:
        if d < 1 or d > 8:
            raise ValueError(f"单步空洞率 d={d} 超出 24x24 环面安全范围 [1, 8]")
    return dils


class D4TiedConv2d(nn.Module):
    """D4 二面体群等变 3x3 卷积层：按中心/正交/对角 3 条对称轨道绑定权重，仅使用 Concat 构造卷积核。"""

    def __init__(self, in_channels: int, out_channels: int, bias: bool = True):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.w_center = nn.Parameter(torch.empty(out_channels, in_channels, 1, 1))
        self.w_axial = nn.Parameter(torch.empty(out_channels, in_channels, 1, 1))
        self.w_diag = nn.Parameter(torch.empty(out_channels, in_channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # 维持与普通 3x3 卷积相同的 fan-in 尺度，避免初始化方差偏移
        bound = math.sqrt(6.0 / float(max(1, self.in_channels * 9)))
        with torch.no_grad():
            self.w_center.uniform_(-bound, bound)
            self.w_axial.uniform_(-bound, bound)
            self.w_diag.uniform_(-bound, bound)
            if self.bias is not None:
                self.bias.zero_()

    def kernel(self) -> torch.Tensor:
        row_outer = torch.cat([self.w_diag, self.w_axial, self.w_diag], dim=-1)
        row_mid = torch.cat([self.w_axial, self.w_center, self.w_axial], dim=-1)
        return torch.cat([row_outer, row_mid, row_outer], dim=-2)

    def forward(self, x: torch.Tensor, dilation: int = 1, weight: torch.Tensor | None = None) -> torch.Tensor:
        w = self.kernel() if weight is None else weight
        return F.conv2d(nets.wrap(x, dilation), w, self.bias, dilation=dilation)


class StandardWrapConv2d(nn.Module):
    """标准 3x3 环面卷积包装器，支持外部共享权重引用与跨步可变空洞率。"""

    def __init__(self, in_channels: int, out_channels: int, bias: bool = True):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=0, bias=bias)

    def kernel(self) -> torch.Tensor:
        return self.conv.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.conv.bias

    def forward(self, x: torch.Tensor, dilation: int = 1, weight: torch.Tensor | None = None) -> torch.Tensor:
        w = self.conv.weight if weight is None else weight
        return F.conv2d(nets.wrap(x, dilation), w, self.conv.bias, dilation=dilation)


def _make_spatial_conv(in_channels: int, out_channels: int, d4_tie: bool, bias: bool = True) -> nn.Module:
    if d4_tie:
        return D4TiedConv2d(in_channels, out_channels, bias=bias)
    return StandardWrapConv2d(in_channels, out_channels, bias=bias)


class D4EquivariantPolicyHead(nn.Module):
    """D4 等变动作输出头：通过旋转共享的 6 参数北向 3x3 模板生成 (N, E, S, W)，并由 1x1 卷积输出 STAY。"""

    def __init__(self, in_channels: int, moves: int = N_MOVES):
        super().__init__()
        if moves != 5:
            raise ValueError(f"D4EquivariantPolicyHead 仅支持 5 动作空间，当前 moves={moves}")
        self.in_channels = int(in_channels)
        self.top_mid = nn.Parameter(torch.empty(1, in_channels, 1, 1))
        self.top_side = nn.Parameter(torch.empty(1, in_channels, 1, 1))
        self.mid_mid = nn.Parameter(torch.empty(1, in_channels, 1, 1))
        self.mid_side = nn.Parameter(torch.empty(1, in_channels, 1, 1))
        self.bot_mid = nn.Parameter(torch.empty(1, in_channels, 1, 1))
        self.bot_side = nn.Parameter(torch.empty(1, in_channels, 1, 1))
        self.bias_dir = nn.Parameter(torch.zeros(1))
        self.stay_conv = nn.Conv2d(in_channels, 1, kernel_size=1)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = math.sqrt(6.0 / float(max(1, self.in_channels * 9)))
        with torch.no_grad():
            for p in (
                self.top_mid,
                self.top_side,
                self.mid_mid,
                self.mid_side,
                self.bot_mid,
                self.bot_side,
            ):
                p.uniform_(-bound, bound)
            self.bias_dir.zero_()

    def directional_kernels(self) -> torch.Tensor:
        r0_n = torch.cat([self.top_side, self.top_mid, self.top_side], dim=-1)
        r1_n = torch.cat([self.mid_side, self.mid_mid, self.mid_side], dim=-1)
        r2_n = torch.cat([self.bot_side, self.bot_mid, self.bot_side], dim=-1)
        w_n = torch.cat([r0_n, r1_n, r2_n], dim=-2)

        r0_w = torch.cat([self.top_side, self.mid_side, self.bot_side], dim=-1)
        r1_w = torch.cat([self.top_mid, self.mid_mid, self.bot_mid], dim=-1)
        w_w = torch.cat([r0_w, r1_w, r0_w], dim=-2)

        w_s = torch.cat([r2_n, r1_n, r0_n], dim=-2)

        r0_e = torch.cat([self.bot_side, self.mid_side, self.top_side], dim=-1)
        r1_e = torch.cat([self.bot_mid, self.mid_mid, self.top_mid], dim=-1)
        w_e = torch.cat([r0_e, r1_e, r0_e], dim=-2)

        return torch.cat([w_n, w_e, w_s, w_w], dim=0)

    def add_stay_bias(self, delta: float) -> None:
        if self.stay_conv.bias is None:
            raise RuntimeError("stay_conv 缺少 bias，无法施加 STAY 偏置")
        with torch.no_grad():
            self.stay_conv.bias[0] += float(delta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_dir = self.directional_kernels()
        b_dir = torch.cat([self.bias_dir, self.bias_dir, self.bias_dir, self.bias_dir], dim=0)
        dir_logits = F.conv2d(nets.wrap(x, 1), w_dir, b_dir, dilation=1)
        stay_logits = self.stay_conv(x)
        return torch.cat([dir_logits, stay_logits], dim=1)


class AdditiveRecurrentCell(nn.Module):
    """加性残差循环规划单元：h_{t+1} = h_t + ReLU(Conv3x3(wrap([h_t, x_inj], d_t)))。"""

    def __init__(self, channels: int, inj_channels: int, d4_tie: bool = False):
        super().__init__()
        self.channels = int(channels)
        self.inj_channels = int(inj_channels)
        self.spatial_conv = _make_spatial_conv(channels + inj_channels, channels, d4_tie=d4_tie)

    def prepare_static(self, x_inj: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # 在循环外提取单一共享卷积核张量，保证 ONNX 展开图内所有步引用同一权重副本
        return x_inj, self.spatial_conv.kernel()

    def step(
        self,
        h: torch.Tensor,
        static_ctx: tuple[torch.Tensor, torch.Tensor],
        dilation: int,
    ) -> torch.Tensor:
        x_inj, weight = static_ctx
        u = torch.cat([h, x_inj], dim=1)
        return h + F.relu(self.spatial_conv(u, dilation=dilation, weight=weight))


class GPPNRecurrentCell(nn.Module):
    """GPPN 空间门控循环规划单元：仅使用 ONNX 白名单算子 Conv, Sigmoid, Tanh, Mul, Add, Sub, Slice, Concat。"""

    def __init__(self, channels: int, inj_channels: int, d4_tie: bool = False):
        super().__init__()
        self.channels = int(channels)
        self.inj_channels = int(inj_channels)
        self.spatial_conv = _make_spatial_conv(channels + inj_channels, channels * 2, d4_tie=d4_tie)
        # 更新门初始偏置设为 -0.5，在初始阶段保留大部分主干残差记忆以稳定深步梯度
        if self.spatial_conv.bias is not None:
            with torch.no_grad():
                self.spatial_conv.bias[: self.channels].fill_(-0.5)
                self.spatial_conv.bias[self.channels :].zero_()

    def prepare_static(self, x_inj: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return x_inj, self.spatial_conv.kernel()

    def step(
        self,
        h: torch.Tensor,
        static_ctx: tuple[torch.Tensor, torch.Tensor],
        dilation: int,
    ) -> torch.Tensor:
        x_inj, weight = static_ctx
        u = torch.cat([h, x_inj], dim=1)
        zh = self.spatial_conv(u, dilation=dilation, weight=weight)
        z = torch.sigmoid(zh[:, : self.channels])
        h_cand = torch.tanh(zh[:, self.channels :])
        return (1.0 - z) * h + z * h_cand


class VINRecurrentCell(nn.Module):
    """无门控 VIN 动作值迭代对照单元：1x1 静态奖励投影 + 3x3 转移卷积 + 通道分组 ReduceMax。"""

    def __init__(
        self,
        channels: int,
        inj_channels: int,
        vin_actions: int = 4,
        d4_tie: bool = False,
    ):
        super().__init__()
        if vin_actions < 2:
            raise ValueError(f"vin_actions 必须 >= 2，当前为 {vin_actions}")
        self.channels = int(channels)
        self.inj_channels = int(inj_channels)
        self.vin_actions = int(vin_actions)
        q_channels = self.channels * self.vin_actions
        self.reward_proj = nn.Conv2d(inj_channels, q_channels, kernel_size=1)
        self.trans_conv = _make_spatial_conv(channels, q_channels, d4_tie=d4_tie, bias=False)

    def prepare_static(self, x_inj: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # 静态奖励项仅依赖 x_inj，在循环外一次投影供 K 步迭代复用
        return self.reward_proj(x_inj), self.trans_conv.kernel()

    def step(
        self,
        h: torch.Tensor,
        static_ctx: tuple[torch.Tensor, torch.Tensor],
        dilation: int,
    ) -> torch.Tensor:
        reward_q, weight = static_ctx
        q = self.trans_conv(h, dilation=dilation, weight=weight) + reward_q
        if self.channels == 1:
            return torch.amax(q, dim=1, keepdim=True)
        b, _, hh, ww = q.shape
        return q.reshape(b, self.channels, self.vin_actions, hh, ww).amax(dim=2)


def _build_recurrent_cell(
    cell_type: str,
    channels: int,
    inj_channels: int,
    vin_actions: int,
    d4_tie: bool,
) -> nn.Module:
    if cell_type == "additive":
        return AdditiveRecurrentCell(channels, inj_channels, d4_tie=d4_tie)
    if cell_type == "gppn":
        return GPPNRecurrentCell(channels, inj_channels, d4_tie=d4_tie)
    if cell_type == "vin":
        return VINRecurrentCell(channels, inj_channels, vin_actions=vin_actions, d4_tie=d4_tie)
    raise ValueError(f"未知 cell_type '{cell_type}'（可选：additive, gppn, vin）")


class RecurrentPlannerTrunk(nn.Module):
    """支持短程战术分支 + 长程参数共享循环规划分支的统一主干网络。

    `branch_mode` 支持 `'dual'`（完整双分支）、`'short_only'`（仅短程 d=1 分支）与 `'long_only'`（仅长程循环分支），
    供 T21 分支剥离消融与 EXP-150/151/152/153/154/155 实验统一复用。
    """

    def __init__(
        self,
        planes: int = N_PLANES,
        moves: int = N_MOVES,
        channels: int = 36,
        steps: int = 4,
        cell_type: str = "gppn",
        dilation_mode: str = "alt12",
        explicit_dilations: list[int] | tuple[int, ...] | None = None,
        inj_channels: int | None = None,
        branch_mode: str = "dual",
        short_channels: int = 16,
        short_layers: int = 2,
        out_channels: int | None = None,
        vin_actions: int = 4,
        d4_tie: bool = False,
        d4_head: bool | None = None,
    ):
        super().__init__()
        if branch_mode not in ("dual", "short_only", "long_only"):
            raise ValueError(f"未知 branch_mode '{branch_mode}'（可选：dual, short_only, long_only）")
        if short_layers < 1:
            raise ValueError(f"short_layers 必须 >= 1，当前为 {short_layers}")

        self.planes = int(planes)
        self.moves = int(moves)
        self.long_channels = int(channels)
        self.steps = int(steps)
        self.cell_type = str(cell_type)
        self.dilation_mode = str(dilation_mode)
        self.step_dilations = resolve_step_dilations(steps, dilation_mode, explicit_dilations)
        self.inj_channels = int(inj_channels) if inj_channels is not None else max(8, self.long_channels // 2)
        self.branch_mode = str(branch_mode)
        self.short_channels = int(short_channels)
        self.short_layers = int(short_layers)
        self.channels = int(out_channels) if out_channels is not None else self.long_channels
        self.vin_actions = int(vin_actions)
        self.d4_tie = bool(d4_tie)
        self.d4_head = bool(d4_tie) if d4_head is None else bool(d4_head)

        if self.branch_mode in ("dual", "short_only"):
            short_convs = [_make_spatial_conv(self.planes, self.short_channels, d4_tie=self.d4_tie)]
            for _ in range(self.short_layers - 1):
                short_convs.append(_make_spatial_conv(self.short_channels, self.short_channels, d4_tie=self.d4_tie))
            self.short_convs = nn.ModuleList(short_convs)
        else:
            self.short_convs = None

        if self.branch_mode in ("dual", "long_only"):
            self.stem = _make_spatial_conv(self.planes, self.long_channels, d4_tie=self.d4_tie)
            self.inj_proj = nn.Conv2d(self.long_channels, self.inj_channels, kernel_size=1)
            self.cell = _build_recurrent_cell(
                cell_type=self.cell_type,
                channels=self.long_channels,
                inj_channels=self.inj_channels,
                vin_actions=self.vin_actions,
                d4_tie=self.d4_tie,
            )
        else:
            self.stem = None
            self.inj_proj = None
            self.cell = None

        if self.branch_mode == "dual":
            fuse_in = self.short_channels + self.long_channels
        elif self.branch_mode == "short_only":
            fuse_in = self.short_channels
        else:
            fuse_in = self.long_channels

        self.mix = nn.Conv2d(fuse_in, self.channels, kernel_size=1)
        if self.d4_head:
            self.head = D4EquivariantPolicyHead(self.channels, moves=self.moves)
        else:
            self.head = nn.Conv2d(self.channels, self.moves, kernel_size=1)

    @property
    def reach(self) -> int:
        short_reach = self.short_layers if self.branch_mode in ("dual", "short_only") else 0
        long_reach = (1 + sum(self.step_dilations)) if self.branch_mode in ("dual", "long_only") else 0
        head_reach = 1 if self.d4_head else 0
        return max(short_reach, long_reach) + head_reach

    @property
    def dilations(self) -> list[int]:
        if self.branch_mode == "short_only":
            return [1] * self.short_layers
        return [1] + list(self.step_dilations)

    def _run_short(self, x: torch.Tensor) -> torch.Tensor:
        assert self.short_convs is not None
        y = x
        for conv in self.short_convs:
            y = F.relu(conv(y, dilation=1))
        return y

    def _run_long(self, x: torch.Tensor) -> torch.Tensor:
        assert self.stem is not None and self.inj_proj is not None and self.cell is not None
        h = F.relu(self.stem(x, dilation=1))
        x_inj = F.relu(self.inj_proj(h))
        static_ctx = self.cell.prepare_static(x_inj)
        for d in self.step_dilations:
            h = self.cell.step(h, static_ctx, dilation=d)
        return h

    def features(self, x: torch.Tensor) -> torch.Tensor:
        if self.branch_mode == "short_only":
            fused = self._run_short(x)
        elif self.branch_mode == "long_only":
            fused = self._run_long(x)
        else:
            f_short = self._run_short(x)
            f_long = self._run_long(x)
            fused = torch.cat([f_short, f_long], dim=1)
        return F.relu(self.mix(fused))

    def forward(self, board: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(board.float()))


class ZeroMemoryRecurrentPlanner(nn.Module):
    """零跨回合记忆应急包装器（0 B/cell）：仅接收 [B, 7, H, W] 棋盘输入，推演期执行掩码与空间碰撞仲裁。"""

    memory_ports = False
    memory_kind = None
    memory_planes = 0

    def __init__(
        self,
        trunk: nn.Module,
        arbitrate_rounds: int = 3,
        stay_detour_bias: float = 0.0,
    ):
        super().__init__()
        self.trunk = trunk
        self.channels = trunk.channels
        self.arbitrate_rounds = int(arbitrate_rounds)
        self.stay_detour_bias = float(stay_detour_bias)

    def raw_logits(self, board: torch.Tensor) -> torch.Tensor:
        f = self.trunk.features(board.float())
        return nets.apply_board_action_masks(self.trunk.head(f), board)

    def forward(self, board: torch.Tensor) -> torch.Tensor:
        logits = self.raw_logits(board)
        if not self.training:
            logits = nets.arbitrate_policy_logits(
                logits,
                board,
                rounds=self.arbitrate_rounds,
                stay_detour_bias=self.stay_detour_bias,
            )
        return logits


class WhereMemoryRecurrentPlanner(nn.Module):
    """2 通道可见性校正记忆与统一空间碰撞仲裁包装器（供 T18 2 B/cell 对照）。"""

    memory_ports = True
    memory_kind = "where"
    memory_planes = N_MEMORY

    def __init__(
        self,
        trunk: nn.Module,
        arbitrate_rounds: int = 3,
        stay_detour_bias: float = 0.0,
    ):
        super().__init__()
        self.where_mem = nets.WithMemory(trunk, mode="where")
        self.trunk = trunk
        self.channels = trunk.channels
        self.arbitrate_rounds = int(arbitrate_rounds)
        self.stay_detour_bias = float(stay_detour_bias)

    def forward_raw(self, board: torch.Tensor, memory_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw_logits, mem_next = self.where_mem(board, memory_in)
        logits = nets.apply_board_action_masks(raw_logits, board)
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


def build_idea015_model(
    cfg: dict[str, Any],
    memory: str | bool | None = "wavefront",
    arbitrate_rounds: int = 3,
    stay_detour_bias: float = 0.0,
    wf_k_steps: int = 8,
) -> nn.Module:
    """根据配置字典构建 IDEA-015 循环规划模型或前馈对照组，并统一挂载记忆与碰撞仲裁层。"""
    mkind = ("where" if memory is True else memory) if memory else None
    if isinstance(mkind, str) and mkind.lower() in ("none", "false", "0", "zero"):
        mkind = None
    if mkind == "wavefront":
        planes = N_PLANES + WAVEFRONT_N_MEMORY
    elif mkind == "where":
        planes = N_PLANES + N_MEMORY
    elif mkind is None:
        planes = N_PLANES
    else:
        raise ValueError(f"IDEA-015 暂不支持记忆模式 '{mkind}'（支持：wavefront, where, none）")

    arch = str(cfg.get("arch", "recurrent"))
    if arch == "res_trunk":
        trunk: nn.Module = nets.PerBlockResTrunk(
            channels=int(cfg["channels"]),
            blocks=int(cfg["blocks"]),
            planes=planes,
            dilate=bool(cfg.get("dilate", True)),
        )
    elif arch == "recurrent":
        trunk = RecurrentPlannerTrunk(
            planes=planes,
            channels=int(cfg["channels"]),
            steps=int(cfg["steps"]),
            cell_type=str(cfg.get("cell_type", "gppn")),
            dilation_mode=str(cfg.get("dilation_mode", "alt12")),
            explicit_dilations=cfg.get("explicit_dilations"),
            inj_channels=cfg.get("inj_channels"),
            branch_mode=str(cfg.get("branch_mode", "dual")),
            short_channels=int(cfg.get("short_channels", 16)),
            short_layers=int(cfg.get("short_layers", 2)),
            out_channels=cfg.get("out_channels"),
            vin_actions=int(cfg.get("vin_actions", 4)),
            d4_tie=bool(cfg.get("d4_tie", False)),
            d4_head=cfg.get("d4_head"),
        )
    else:
        raise ValueError(f"未知架构类型 '{arch}'（支持：recurrent, res_trunk）")

    if mkind == "wavefront":
        return nets.GeodesicWavefrontMemory(
            trunk,
            k_steps=wf_k_steps,
            arbitrate_rounds=arbitrate_rounds,
            stay_detour_bias=stay_detour_bias,
        )
    if mkind == "where":
        return WhereMemoryRecurrentPlanner(
            trunk,
            arbitrate_rounds=arbitrate_rounds,
            stay_detour_bias=stay_detour_bias,
        )
    return ZeroMemoryRecurrentPlanner(
        trunk,
        arbitrate_rounds=arbitrate_rounds,
        stay_detour_bias=stay_detour_bias,
    )


def apply_stay_logit_bias(model: nn.Module, bias_delta: float) -> None:
    """对策略输出 STAY 通道（索引 4）施加零开销偏置校准，兼容标准 1x1 头与 D4 等变头。"""
    if bias_delta == 0.0:
        return
    base_head = getattr(getattr(model, "trunk", model), "head", None)
    if isinstance(base_head, D4EquivariantPolicyHead):
        base_head.add_stay_bias(bias_delta)
        return
    if base_head is None or getattr(base_head, "bias", None) is None or base_head.bias.shape[0] <= 4:
        raise ValueError("当前模型 head 不支持 STAY 偏置校准")
    with torch.no_grad():
        base_head.bias[4] += float(bias_delta)


def inspect_onnx_sharing(onnx_path) -> dict[str, Any]:
    """解析导出后 ONNX 计算图，精确审计初始化器单副本共享、Cast 映射与各算子分布。"""
    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)
    g = model.graph

    opset_imports = {e.domain: int(e.version) for e in model.opset_import}
    opset = opset_imports.get("", opset_imports.get("ai.onnx"))

    init_bytes = 0
    fp16_inits = []
    fp32_inits = []
    other_inits = []
    for init in g.initializer:
        arr = numpy_helper.to_array(init)
        init_bytes += int(arr.nbytes)
        if str(arr.dtype) == "float16":
            fp16_inits.append(init.name)
        elif str(arr.dtype) == "float32":
            fp32_inits.append(init.name)
        else:
            other_inits.append(init.name)

    init_names = {init.name for init in g.initializer}
    cast_outputs: dict[str, str] = {}
    cast_from_init: dict[str, list[str]] = {}
    concat_producers: dict[str, list[str]] = {}
    op_counts: dict[str, int] = {}
    conv_weight_inputs: list[str] = []

    for node in g.node:
        op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1
        if node.op_type == "Cast" and node.input and node.output:
            cast_outputs[node.output[0]] = node.input[0]
            if node.input[0] in init_names:
                cast_from_init.setdefault(node.input[0], []).append(node.output[0])
        elif node.op_type == "Concat" and node.output:
            concat_producers[node.output[0]] = list(node.input)
        elif node.op_type == "Conv" and len(node.input) >= 2:
            conv_weight_inputs.append(node.input[1])

    # 统计每个权重量在全部 Conv 节点中的复用次数，验证循环展开是否实现真单副本共享
    weight_reuse_counts: dict[str, int] = {}
    for w_name in conv_weight_inputs:
        weight_reuse_counts[w_name] = weight_reuse_counts.get(w_name, 0) + 1

    duplicate_casts = {k: v for k, v in cast_from_init.items() if len(v) > 1}
    shared_conv_weights = {k: v for k, v in weight_reuse_counts.items() if v > 1}

    return {
        "opset": opset,
        "node_count": len(g.node),
        "initializer_count": len(g.initializer),
        "fp16_initializer_count": len(fp16_inits),
        "fp32_initializer_count": len(fp32_inits),
        "other_initializer_count": len(other_inits),
        "initializer_nbytes": init_bytes,
        "cast_node_count": op_counts.get("Cast", 0),
        "duplicate_init_casts": duplicate_casts,
        "single_copy_cast_verified": (len(duplicate_casts) == 0 and len(fp32_inits) == 0),
        "conv_count": len(conv_weight_inputs),
        "unique_conv_weight_tensors": len(weight_reuse_counts),
        "shared_conv_weight_reuses": shared_conv_weights,
        "max_weight_reuse": max(weight_reuse_counts.values(), default=0),
        "op_counts": dict(sorted(op_counts.items())),
        "inputs": [i.name for i in g.input],
        "outputs": [o.name for o in g.output],
    }
