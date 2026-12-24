from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import os
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import nets
from ..collect import update_explored_from_obs
from ..env import Env, orders_from_indices
from ..export import budget, classes
from ..planes import MEMORY, N_MOVES, N_PLANES, MOVES, encode, encode_memory, remember
from .bc import device

ANT_BUCKET = 256


def _bucket(n: int, q: int = ANT_BUCKET) -> int:
    return max(q, -(-n // q) * q)


def _autocast(dev: torch.device, enabled: bool):
    if not enabled:
        return contextlib.nullcontext()
    return torch.autocast(dev.type, dtype=torch.float16)


@dataclass
class RewardConfig:
    score: float = 1.0
    rival: float = 0.0
    ants: float = 0.02
    win: float = 2.0
    gamma: float = 0.997
    lam: float = 0.95
    shaping_weight: float = 0.0
    cf_weight: float = 0.0
    hill_raze: float = 0.0
    hill_lost: float = 0.0
    rival_mode: str = "mean"
    board_balance: str = "none"


def rank_quantile_outcome(ranks: list[int], seat: int) -> float:
    """将多人排名映射为对称零和胜负分 1 - 2 * avg_rank / (P - 1)，正确处理并列。"""
    p = len(ranks)
    if p <= 1:
        return 0.0
    my_rank = ranks[seat]
    strictly_better = sum(1.0 for x in ranks if x < my_rank)
    tied = sum(1.0 for x in ranks if x == my_rank)
    avg_rank = strictly_better + 0.5 * max(0.0, tied - 1.0)
    return 1.0 - 2.0 * avg_rank / float(p - 1)


class PotentialShaping:
    def __init__(self, gamma: float = 0.997):
        self.gamma = gamma

    def compute_potential(self, obs: dict) -> float:
        mine = np.asarray(obs["mine"], dtype=np.int32).reshape(-1, 2)
        n_ants = len(mine)
        if n_ants == 0:
            return 0.0

        rows, cols = obs["size"]
        food = np.asarray(obs["food"], dtype=np.int32).reshape(-1, 2)
        food_potential = 0.0
        if len(food) > 0:
            dr = np.abs(mine[:, None, 0] - food[None, :, 0])
            dc = np.abs(mine[:, None, 1] - food[None, :, 1])
            dr = np.minimum(dr, rows - dr)
            dc = np.minimum(dc, cols - dc)
            dist_food = dr + dc
            min_dist = dist_food.min(axis=1)
            food_potential = float(np.sum(1.0 / (1.0 + min_dist)))

        congestion_penalty = 0.0
        if n_ants > 1:
            dr_ants = np.abs(mine[:, None, 0] - mine[None, :, 0])
            dc_ants = np.abs(mine[:, None, 1] - mine[None, :, 1])
            dr_ants = np.minimum(dr_ants, rows - dr_ants)
            dc_ants = np.minimum(dc_ants, cols - dc_ants)
            dist_ants = dr_ants + dc_ants
            close_pairs = int(np.sum((dist_ants > 0) & (dist_ants <= 1))) // 2
            congestion_penalty = float(close_pairs)

        enemy_hills = [h for h in obs.get("hills", []) if h[2] != 0]
        advance_potential = 0.0
        if len(enemy_hills) > 0:
            hills_arr = np.asarray([[h[0], h[1]] for h in enemy_hills], dtype=np.int32)
            dr_hill = np.abs(mine[:, None, 0] - hills_arr[None, :, 0])
            dc_hill = np.abs(mine[:, None, 1] - hills_arr[None, :, 1])
            dr_hill = np.minimum(dr_hill, rows - dr_hill)
            dc_hill = np.minimum(dc_hill, cols - dc_hill)
            dist_hill = dr_hill + dc_hill
            min_hill_dist = dist_hill.min(axis=1)
            advance_potential = float(np.sum(1.0 / (1.0 + min_hill_dist)))

        phi = 0.5 * float(n_ants) + 1.0 * food_potential - 0.2 * congestion_penalty + 0.5 * advance_potential
        return phi

    def step_shaping(self, phi_cur: float, phi_nxt: float, is_terminal: bool) -> float:
        if is_terminal:
            target_phi = 0.0
        else:
            target_phi = phi_nxt
        return self.gamma * target_phi - phi_cur


class CounterfactualCreditAssigner:
    DIR_DELTAS = [(-1, 0), (0, 1), (1, 0), (0, -1), (0, 0)]

    def evaluate_actions(self, obs: dict, water_mask: np.ndarray, food_set: set[tuple[int, int]]) -> np.ndarray:
        mine = np.asarray(obs["mine"], dtype=np.int32).reshape(-1, 2)
        n_ants = len(mine)
        if n_ants == 0:
            return np.zeros((0, 5), dtype=np.float32)

        rows, cols = obs["size"]
        values = np.zeros((n_ants, 5), dtype=np.float32)

        for a_idx, (dr, dc) in enumerate(self.DIR_DELTAS):
            for i in range(n_ants):
                nr = (mine[i, 0] + dr) % rows
                nc = (mine[i, 1] + dc) % cols
                if water_mask[nr, nc]:
                    values[i, a_idx] -= 1.0
                    continue

                is_adjacent_food = False
                for f_dr, f_dc in [(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)]:
                    check_r = (nr + f_dr) % rows
                    check_c = (nc + f_dc) % cols
                    if (check_r, check_c) in food_set:
                        is_adjacent_food = True
                        break

                if is_adjacent_food:
                    values[i, a_idx] += 1.5

                if a_idx == 4:
                    values[i, a_idx] -= 0.05
                else:
                    values[i, a_idx] += 0.05

        return values

    def assign_credit(
        self,
        action_values: np.ndarray,
        chosen_actions: np.ndarray,
        action_probs: np.ndarray,
        team_advantage: float,
        cf_weight: float = 0.5,
    ) -> np.ndarray:
        n_ants = len(chosen_actions)
        if n_ants == 0:
            return np.zeros(0, dtype=np.float32)

        counterfactual_baseline = np.sum(action_probs * action_values, axis=1)
        chosen_values = action_values[np.arange(n_ants), chosen_actions]
        marginal_contribution = chosen_values - counterfactual_baseline
        individual_advantages = team_advantage + cf_weight * marginal_contribution
        return individual_advantages.astype(np.float32)


class CentralizedCritic(nn.Module):
    def __init__(self, in_channels: int = 28, privileged_dim: int = 8):
        super().__init__()
        self.in_channels = in_channels
        self.privileged_dim = privileged_dim
        self.conv_pool = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=1),
            nn.ReLU(),
        )
        self.value_head = nn.Sequential(
            nn.Linear(32 * 2 + privileged_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, features: torch.Tensor, privileged: torch.Tensor) -> torch.Tensor:
        reduced = self.conv_pool(features)
        mean_pooled = reduced.mean(dim=(2, 3))
        max_pooled = reduced.amax(dim=(2, 3))
        combined = torch.cat([mean_pooled, max_pooled, privileged.float()], dim=1)
        return self.value_head(combined).squeeze(-1)


class CriticNet(nn.Module):
    """独立状态的环面卷积 Critic 编码器：与 Actor 参数彻底解耦，防止早期价值误差破坏预训练策略主干。"""

    def __init__(self, in_channels: int = N_PLANES + 6, channels: int = 40, privileged_dim: int = 11):
        super().__init__()
        self.in_channels = in_channels
        self.channels = channels
        self.privileged_dim = privileged_dim
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, kernel_size=3, padding=1, padding_mode="circular"),
            nn.ReLU(),
        )
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(channels, channels, kernel_size=3, padding=1, padding_mode="circular"),
                    nn.ReLU(),
                    nn.Conv2d(
                        channels,
                        channels,
                        kernel_size=3,
                        padding=2,
                        dilation=2,
                        padding_mode="circular",
                    ),
                    nn.ReLU(),
                )
                for _ in range(2)
            ]
        )
        self.value_head = nn.Sequential(
            nn.Linear(channels * 2 + privileged_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, board_and_mem: torch.Tensor, privileged: torch.Tensor) -> torch.Tensor:
        x = board_and_mem.float()
        if x.shape[1] > 9:
            # 将 wavefront int8 记忆特征缩放到约 [-1, 1]，与 0/1 观测平面保持同量级
            x = torch.cat([x[:, :N_PLANES], x[:, N_PLANES:] / 127.0], dim=1)
        h = self.stem(x)
        for blk in self.blocks:
            h = h + blk(h)
        mean_pooled = h.mean(dim=(2, 3))
        max_pooled = h.amax(dim=(2, 3))
        combined = torch.cat([mean_pooled, max_pooled, privileged.float()], dim=1)
        return self.value_head(combined).squeeze(-1)


def _actor_step_raw(
    actor: nn.Module,
    board: torch.Tensor,
    memory_in: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """调用 Actor 原始策略输出 `(logits, mem_next_i8)`；对 wavefront 架构优先调用 forward_raw。"""
    if memory_in is not None and hasattr(actor, "forward_raw"):
        logits, mem_next = actor.forward_raw(board, memory_in)
        return logits, mem_next
    if memory_in is not None:
        out = actor(board, memory_in)
        if isinstance(out, tuple):
            return out[0], out[1]
        return out, None
    out = actor(board)
    if isinstance(out, tuple):
        return out[0], out[1]
    return out, None


class ActorCriticWithSeparateCritic(nn.Module):
    """独立 Critic 封装的 Actor-Critic，支持 wavefront int8 记忆与旧版 where/无记忆主干。"""

    def __init__(
        self,
        actor: nn.Module,
        critic: CriticNet | None = None,
        privileged_dim: int = 11,
        critic_channels: int = 40,
    ):
        super().__init__()
        self.actor = actor
        mem_planes = int(getattr(actor, "memory_planes", 2 if getattr(actor, "memory_ports", False) else 0))
        if critic is None:
            self.critic = CriticNet(
                in_channels=N_PLANES + mem_planes,
                channels=critic_channels,
                privileged_dim=privileged_dim,
            )
        else:
            self.critic = critic

    def actor_parameters(self):
        return self.actor.parameters()

    def critic_parameters(self):
        return self.critic.parameters()

    def step_actor_raw(
        self, board: torch.Tensor, memory_in: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return _actor_step_raw(self.actor, board, memory_in)

    def forward_actor_raw(self, board: torch.Tensor, memory_in: torch.Tensor | None = None) -> torch.Tensor:
        logits, _ = _actor_step_raw(self.actor, board, memory_in)
        return logits

    def forward_critic(
        self,
        board: torch.Tensor,
        memory_in: torch.Tensor | None,
        privileged: torch.Tensor,
    ) -> torch.Tensor:
        if memory_in is not None:
            cat = torch.cat([board.float(), memory_in.float()], dim=1)
        else:
            cat = board.float()
        return self.critic(cat, privileged)

    def forward(
        self,
        board: torch.Tensor,
        privileged: torch.Tensor | None = None,
        memory_in: torch.Tensor | None = None,
    ):
        logits, _ = _actor_step_raw(self.actor, board, memory_in)
        if privileged is not None:
            values = self.forward_critic(board, memory_in, privileged)
            return logits, values
        return logits


class MAPPOActorCritic(nn.Module):
    def __init__(self, trunk: nn.Module, privileged_dim: int = 8):
        super().__init__()
        self.trunk = trunk
        self.base_trunk = getattr(trunk, "trunk", trunk)
        self.critic = CentralizedCritic(self.base_trunk.channels, privileged_dim=privileged_dim)

    def actor_parameters(self):
        return self.trunk.parameters()

    def critic_parameters(self):
        return self.critic.parameters()

    def forward_actor(self, board: torch.Tensor) -> torch.Tensor:
        f = self.base_trunk.features(board.float())
        return self.base_trunk.head(f)

    def forward_critic(self, board: torch.Tensor, privileged: torch.Tensor) -> torch.Tensor:
        f = self.base_trunk.features(board.float())
        return self.critic(f, privileged)

    def forward(self, board: torch.Tensor, privileged: torch.Tensor | None = None):
        f = self.base_trunk.features(board.float())
        logits = self.base_trunk.head(f)
        if privileged is not None:
            values = self.critic(f, privileged)
            return logits, values
        return logits


@dataclass
class MAPPOTrajectory:
    obs: list[dict] = field(default_factory=list)
    boards: list[np.ndarray] = field(default_factory=list)
    privileged: list[np.ndarray] = field(default_factory=list)
    actions: list[np.ndarray] = field(default_factory=list)
    action_probs: list[np.ndarray] = field(default_factory=list)
    logp: list[np.ndarray] = field(default_factory=list)
    action_values: list[np.ndarray] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    potentials: list[float] = field(default_factory=list)
    memories: list[np.ndarray] = field(default_factory=list)
    last_score: int = 0
    last_rival: float = 0.0
    last_ants: int = 0
    primed: bool = False
    finished: bool = False
    bootstrap_value: float | None = None


def extract_privileged_vector(
    obs: dict, scores: list[int] | None, seat: int, turn: int, max_turns: int = 300
) -> np.ndarray:
    own_score = float(scores[seat]) if scores else 1.0
    rival_score = float(max(s for i, s in enumerate(scores) if i != seat)) if scores and len(scores) > 1 else 1.0
    score_diff = own_score - rival_score
    own_ants = float(len(obs.get("mine", [])))
    rival_ants = float(len(obs.get("foes", [])))
    ant_diff = own_ants - rival_ants
    food_count = float(len(obs.get("food", [])))
    turn_ratio = float(turn) / float(max(1, max_turns))
    return np.array([
        own_score,
        rival_score,
        score_diff,
        own_ants,
        rival_ants,
        ant_diff,
        food_count,
        turn_ratio,
    ], dtype=np.float32)


def extract_privileged_vector_v2(
    obs: dict,
    scores: list[int] | None,
    seat: int,
    turn: int,
    max_turns: int = 500,
    seat_count: int = 2,
) -> np.ndarray:
    """扩展特权价值特征（11 维），包含对手均值分、可视蚁丘统计与席位数缩放，供独立 Critic 使用。"""
    own_score = float(scores[seat]) if scores else 1.0
    if scores and len(scores) > 1:
        others = [float(s) for i, s in enumerate(scores) if i != seat]
        rival_score = sum(others) / float(len(others))
        actual_p = len(scores)
    else:
        rival_score = 1.0
        actual_p = max(2, seat_count)
    own_ants = float(len(obs.get("mine", [])))
    rival_ants = float(len(obs.get("foes", [])))
    food_count = float(len(obs.get("food", [])))
    hills = obs.get("hills", [])
    own_hills = float(sum(1 for h in hills if h[2] == 0))
    foe_hills = float(sum(1 for h in hills if h[2] != 0))
    return np.array([
        own_score,
        rival_score,
        own_score - rival_score,
        own_ants / 50.0,
        rival_ants / 50.0,
        (own_ants - rival_ants) / 50.0,
        food_count / 30.0,
        float(turn) / float(max(1, max_turns)),
        own_hills / 4.0,
        foe_hills / 4.0,
        1.0 / float(max(2, actual_p)),
    ], dtype=np.float32)


def gae(rewards: list[float], values: list[float], bootstrap: float, gamma: float, lam: float):
    adv, out = [], 0.0
    nxt = bootstrap
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * nxt - values[t]
        out = delta + gamma * lam * out
        adv.append(out)
        nxt = values[t]
    adv.reverse()
    returns = [a + v for a, v in zip(adv, values)]
    return adv, returns


class _AntIndex:
    def __init__(self, seats, indices):
        mine = [np.asarray(seats[i].obs["mine"], dtype=np.int64).reshape(-1, 2) for i in indices]
        self.counts = [len(m) for m in mine]
        self.n = sum(self.counts)
        idx = np.zeros((3, _bucket(self.n)), dtype=np.int64)
        if self.n:
            idx[0, : self.n] = np.repeat(np.arange(len(mine)), self.counts)
            idx[1:, : self.n] = np.concatenate(mine).T
        self._idx = torch.from_numpy(idx)
        self.board, self.r, self.c = self._idx

    def to(self, dev):
        self._idx = self._idx.to(dev)
        self.board, self.r, self.c = self._idx
        return self


class TorchPolicyOpponentDriver:
    """用冻结或历史快照 PyTorch 策略（支持 wavefront/where 原生记忆）驱动混合对手席位。"""

    def __init__(self, model: nn.Module, dev: torch.device, name: str = "torch_opp", stochastic: bool = False):
        self.model = model
        self.dev = dev
        self.name = name
        self.stochastic = stochastic
        self.memory_mode: str = getattr(model, "memory_kind", "where" if getattr(model, "memory_ports", False) else "none")
        self.memory_planes: int = int(getattr(model, "memory_planes", 6 if self.memory_mode == "wavefront" else 2))

    @torch.no_grad()
    def act_with_state(
        self,
        obs: dict,
        board_7: np.ndarray,
        mem_state: np.ndarray | None,
        rng: np.random.Generator,
    ) -> tuple[str, np.ndarray | None]:
        rows, cols = int(obs["size"][0]), int(obs["size"][1])
        mine = obs.get("mine", [])
        b_t = torch.from_numpy(board_7).to(self.dev)
        if self.memory_mode != "none":
            if mem_state is None or mem_state.shape[2:] != (rows, cols):
                mem_arr = np.zeros((1, self.memory_planes, rows, cols), dtype=np.int8)
            else:
                mem_arr = mem_state
            m_t = torch.from_numpy(mem_arr).to(self.dev)
            out = self.model(b_t, m_t)
            logits, next_mem_t = (out[0], out[1]) if isinstance(out, tuple) else (out, m_t)
            next_mem = next_mem_t.detach().cpu().to(torch.int8).numpy()
        else:
            logits = self.model(b_t)
            if isinstance(logits, tuple):
                logits = logits[0]
            next_mem = None

        if not mine:
            return "", next_mem
        pts = np.asarray(mine, dtype=np.int64).reshape(-1, 2)
        rr = torch.from_numpy(pts[:, 0]).to(self.dev)
        cc = torch.from_numpy(pts[:, 1]).to(self.dev)
        ant_logits = logits[0, :, rr, cc].T.float()
        if self.stochastic:
            probs = torch.softmax(ant_logits, dim=-1).cpu().numpy()
            cdf = np.cumsum(probs, axis=1)
            u = rng.random(len(pts)) * cdf[:, -1]
            picks = np.minimum((cdf <= u[:, None]).sum(axis=1), N_MOVES - 1)
        else:
            picks = ant_logits.argmax(dim=-1).cpu().numpy()
        order_str = orders_from_indices(picks, [len(pts)])[0]
        return order_str, next_mem


def _resolve_model_dir(name_or_path: str, models_dir: Path | None = None) -> Path:
    p = Path(name_or_path)
    if p.exists():
        return p
    repo_root = Path(__file__).resolve().parents[4]
    candidates = []
    if models_dir is not None:
        candidates.append(Path(models_dir) / name_or_path)
    env_models = os.environ.get("TB_MODELS_DIR")
    if env_models:
        candidates.append(Path(env_models) / name_or_path)
    candidates.append(repo_root / "models" / name_or_path)
    # 在 git worktree 中未放置 untracked models/ 时，回退主仓目录
    if repo_root.parent.parent.name == "worktrees":
        candidates.append(Path("/home/host/project/ants/models") / name_or_path)
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"未找到对手模型 '{name_or_path}'，已检查路径: {[str(c) for c in candidates]}")


def build_opponent_drivers(
    specs: list[str],
    dev: torch.device,
    anchor_model: nn.Module | None = None,
    models_dir: Path | None = None,
) -> list:
    """根据对手名单构造 MAPPO 混合联赛对手驱动列表。"""
    from ..dagger import ONNXOpponentDriver, TeacherOpponentDriver, build_teacher_by_name

    drivers = []
    for raw in specs:
        s = raw.strip()
        if not s:
            continue
        if s in ("anchor", "self_anchor"):
            if anchor_model is None:
                raise ValueError("启用 anchor 对手时必须提供 anchor_model")
            drivers.append(TorchPolicyOpponentDriver(anchor_model, dev=dev, name="anchor"))
        elif s in ("tactical_v2", "greedy", "frontier", "defensive", "swarm_greedy", "explorer"):
            t = build_teacher_by_name(s)
            drivers.append(TeacherOpponentDriver(t, name=s))
        else:
            mdir = _resolve_model_dir(s, models_dir=models_dir)
            if mdir.is_file() and mdir.suffix == ".pt":
                ckpt = torch.load(mdir, map_location="cpu", weights_only=True)
                ck_spec = dict(ckpt["spec"]) if (isinstance(ckpt, dict) and "spec" in ckpt) else {"arch": "res_trunk", "channels": 40, "blocks": 3}
                ck_mem = ckpt.get("memory", "wavefront") if isinstance(ckpt, dict) else "wavefront"
                if ck_mem is True:
                    ck_mem = "where"
                elif ck_mem is False:
                    ck_mem = "none"
                opp_net = nets.build(ck_spec, memory=ck_mem).to(dev)
                state_dict = ckpt["trunk"] if (isinstance(ckpt, dict) and "trunk" in ckpt) else ckpt
                opp_net.load_state_dict(state_dict)
                opp_net.eval()
                drivers.append(TorchPolicyOpponentDriver(opp_net, dev=dev, name=mdir.stem))
            else:
                drivers.append(ONNXOpponentDriver(mdir, name=s))
    return drivers


class MAPPORunner:
    def __init__(
        self,
        model: nn.Module,
        env: Env,
        dev: torch.device,
        reward_config: RewardConfig,
        seed: int = 0,
        amp: bool = False,
        memory_mode: str | None = None,
        opponent_drivers: list | None = None,
        max_turns: int = 300,
        privileged_dim: int | None = None,
    ):
        self.model = model
        self.env = env
        self.dev = dev
        self.reward = reward_config
        self.amp = amp
        self.max_turns = max_turns
        self.rng = np.random.default_rng(seed)
        self.step = env.reset()
        self.open: dict[tuple[int, int], MAPPOTrajectory] = {}
        self.memories: dict[tuple[int, int], np.ndarray] = {}
        self.opp_memories: dict[tuple[int, int], object] = {}
        self.opp_explored: dict[tuple[int, int], np.ndarray] = {}
        self.done: list[MAPPOTrajectory] = []
        self.returns: list[float] = []
        self.potential_shaping = PotentialShaping(gamma=reward_config.gamma)
        self.credit_assigner = CounterfactualCreditAssigner()

        self.separate_critic = isinstance(model, ActorCriticWithSeparateCritic)
        if privileged_dim is not None:
            self.privileged_dim = int(privileged_dim)
        else:
            critic_mod = getattr(model, "critic", None)
            self.privileged_dim = int(getattr(critic_mod, "privileged_dim", 11 if self.separate_critic else 8))

        actor = getattr(model, "actor", getattr(model, "trunk", model))
        if memory_mode is not None:
            self.memory_mode = memory_mode
        elif getattr(actor, "memory_kind", None) == "wavefront" or hasattr(actor, "forward_raw"):
            self.memory_mode = "wavefront"
        elif getattr(actor, "memory_ports", False):
            self.memory_mode = "where"
        else:
            self.memory_mode = "none"

        default_planes = 6 if self.memory_mode == "wavefront" else (2 if self.memory_mode != "none" else 0)
        self.memory_planes = int(getattr(actor, "memory_planes", default_planes))
        self.opponent_drivers = list(opponent_drivers) if opponent_drivers else []

    def _is_learner_seat(self, ep: int, seat: int, scores: list[int] | None) -> bool:
        if not self.opponent_drivers:
            return True
        p = len(scores) if scores else 2
        return seat == (ep % max(1, p))

    def _opp_driver_for(self, ep: int, seat: int):
        return self.opponent_drivers[(ep + seat) % len(self.opponent_drivers)]

    def _extract_priv(self, obs: dict, scores: list[int] | None, seat: int, turn: int) -> np.ndarray:
        if self.privileged_dim == 11:
            seat_count = len(scores) if scores else 2
            return extract_privileged_vector_v2(
                obs, scores, seat, turn, max_turns=self.max_turns, seat_count=seat_count
            )
        return extract_privileged_vector(obs, scores, seat, turn, max_turns=self.max_turns)

    def _compute_rival(self, scores: list[int], seat_idx: int) -> float:
        others = [float(s) for i, s in enumerate(scores) if i != seat_idx]
        if not others:
            return 0.0
        if self.reward.rival_mode == "max":
            return max(others)
        return sum(others) / float(len(others))

    def _close_eliminated(self, key: tuple[int, int], outcome: float) -> None:
        self.memories.pop(key, None)
        traj = self.open.pop(key, None)
        if traj is None or not traj.obs:
            return
        while len(traj.rewards) < len(traj.obs):
            traj.rewards.append(0.0)
        traj.rewards[-1] += self.reward.win * outcome
        traj.finished = True
        traj.bootstrap_value = 0.0
        self.done.append(traj)
        self.returns.append(float(sum(traj.rewards)))

    @torch.no_grad()
    def _act_step(
        self,
        boards: np.ndarray,
        privileged: np.ndarray,
        rows: _AntIndex,
        mem_in: np.ndarray | None = None,
    ):
        t_boards = torch.from_numpy(boards).to(self.dev)
        t_priv = torch.from_numpy(privileged).to(self.dev)
        t_mem = torch.from_numpy(mem_in).to(self.dev) if mem_in is not None else None
        next_mem_np: np.ndarray | None = None
        with _autocast(self.dev, self.amp):
            if self.separate_critic:
                logits, next_mem_t = self.model.step_actor_raw(t_boards, t_mem)
                values = self.model.forward_critic(t_boards, t_mem, t_priv)
                if next_mem_t is not None:
                    next_mem_np = next_mem_t.detach().cpu().to(torch.int8).numpy()
            else:
                logits, values = self.model(t_boards, t_priv)

        per_ant = logits[rows.board, :, rows.r, rows.c].float()
        logp_all = torch.log_softmax(per_ant, dim=-1)
        probs_all = torch.softmax(per_ant, dim=-1)
        host_logp = logp_all.cpu().numpy()
        host_probs = probs_all.cpu().numpy()
        host_values = values.float().cpu().numpy()

        picks = np.zeros(rows.n, dtype=np.int64)
        ant_logp = np.zeros(rows.n, dtype=np.float32)
        ant_probs = np.zeros((rows.n, N_MOVES), dtype=np.float32)

        if rows.n > 0:
            sub_logp = host_logp[: rows.n]
            sub_probs = host_probs[: rows.n]
            cdf = np.cumsum(sub_probs, axis=1)
            u = self.rng.random(rows.n) * cdf[:, -1]
            picks = np.minimum((cdf <= u[:, None]).sum(axis=1), N_MOVES - 1)
            ant_logp = sub_logp[np.arange(rows.n), picks]
            ant_probs = sub_probs

        return picks, ant_logp, ant_probs, host_values, next_mem_np

    @torch.no_grad()
    def act(self, boards: np.ndarray, privileged: np.ndarray, rows: _AntIndex):
        picks, ant_logp, ant_probs, host_values, _ = self._act_step(boards, privileged, rows, mem_in=None)
        return picks, ant_logp, ant_probs, host_values

    def _act_opponent(self, drv, seat, b7: np.ndarray) -> str:
        key = (seat.ep, seat.seat)
        rows_h, cols_w = seat.obs["size"]
        if isinstance(drv, TorchPolicyOpponentDriver):
            mem_prev = self.opp_memories.get(key)
            if not isinstance(mem_prev, np.ndarray) or mem_prev.shape[2:] != (rows_h, cols_w):
                mem_prev = None
            order_str, next_mem = drv.act_with_state(seat.obs, b7, mem_prev, self.rng)
            if next_mem is not None:
                self.opp_memories[key] = next_mem
            return order_str

        mem_dict = self.opp_memories.get(key)
        if not isinstance(mem_dict, dict):
            mem_dict = None
        if getattr(drv, "_accepts_explored", False):
            self.opp_explored[key] = update_explored_from_obs(self.opp_explored.get(key), seat.obs)
            order_str, _ = drv.act(seat.obs, mem_dict, explored=self.opp_explored[key])
        else:
            order_str, _ = drv.act(seat.obs, mem_dict)
        opp_mode = getattr(drv, "memory_mode", "where")
        self.opp_memories[key] = remember(mem_dict, seat.obs, mode=("where" if opp_mode == "wavefront" else opp_mode))
        return order_str

    def collect(self, steps: int) -> dict:
        self.done, self.returns = [], []
        for _ in range(steps):
            actions: list[str | None] = [None] * len(self.step.seats)

            for group in self.step.groups:
                learner_pos: list[int] = []
                learner_indices: list[int] = []
                for k, idx in enumerate(group.indices):
                    seat = self.step.seats[idx]
                    scores = self.step.scores.get(seat.ep)
                    if self._is_learner_seat(seat.ep, seat.seat, scores):
                        learner_pos.append(k)
                        learner_indices.append(idx)
                    else:
                        drv = self._opp_driver_for(seat.ep, seat.seat)
                        actions[idx] = self._act_opponent(drv, seat, group.boards[k : k + 1])

                if not learner_indices:
                    continue

                priv_list = []
                board_list = []
                mem_list = []
                rows_h, cols_w = group.size
                for k, idx in zip(learner_pos, learner_indices):
                    seat = self.step.seats[idx]
                    scores = self.step.scores.get(seat.ep)
                    priv_list.append(self._extract_priv(seat.obs, scores, seat.seat, seat.turn))

                    key = (seat.ep, seat.seat)
                    b7 = group.boards[k : k + 1]
                    if self.memory_mode == "none":
                        board_list.append(b7)
                    else:
                        if key not in self.memories or self.memories[key].shape[2:] != (rows_h, cols_w):
                            self.memories[key] = np.zeros((1, self.memory_planes, rows_h, cols_w), dtype=np.int8)
                        mem = self.memories[key]
                        if self.separate_critic:
                            board_list.append(b7)
                            mem_list.append(mem.copy())
                        else:
                            # 旧版 MAPPOActorCritic 期望 9 通道 [b7, mem] 且使用 where 规则推进
                            board_list.append(np.concatenate([b7, mem], axis=1))
                            seen = b7[:, [2, 5]]
                            vis = (b7[:, 6:7] != 0)
                            self.memories[key] = np.where(vis, seen, mem).astype(np.int8)

                group_priv = np.stack(priv_list, axis=0)
                group_boards = np.concatenate(board_list, axis=0)
                group_mem = np.concatenate(mem_list, axis=0) if mem_list else None

                rows = _AntIndex(self.step.seats, learner_indices).to(self.dev)
                picks, ant_logp, ant_probs, values, next_mem_np = self._act_step(
                    group_boards, group_priv, rows, mem_in=group_mem
                )
                orders = orders_from_indices(picks, rows.counts)

                at = 0
                for g_i, i in enumerate(learner_indices):
                    n = rows.counts[g_i]
                    actions[i] = orders[g_i]
                    seat = self.step.seats[i]
                    key = (seat.ep, seat.seat)
                    if next_mem_np is not None:
                        self.memories[key] = next_mem_np[g_i : g_i + 1].copy()
                    seat_picks = picks[at : at + n]
                    seat_logp = ant_logp[at : at + n]
                    seat_probs = ant_probs[at : at + n]

                    if self.reward.cf_weight != 0.0:
                        water_mask = self._get_water_mask(seat.obs)
                        food_set = {tuple(f) for f in seat.obs.get("food", [])}
                        action_values = self.credit_assigner.evaluate_actions(seat.obs, water_mask, food_set)
                    else:
                        action_values = np.zeros((n, N_MOVES), dtype=np.float32)

                    self._record(
                        seat,
                        group_boards[g_i : g_i + 1],
                        group_priv[g_i : g_i + 1],
                        seat_picks,
                        seat_logp,
                        seat_probs,
                        action_values,
                        float(values[g_i]),
                        mem_in=(group_mem[g_i : g_i + 1] if group_mem is not None else None),
                    )
                    at += n

            prev = self.step
            self.step = self.env.step([a if a is not None else "" for a in actions])
            self._reward(prev)
            self._close(self.step.ended)

        # 为滚动窗口截断时仍存活的未结束轨迹计算真实 V(s_T)，修复旧版 traj.values[-1] 错位自举
        if self.open and self.step.groups:
            self._compute_open_bootstraps()

        return {
            "episodes": len(self.returns),
            "mean_return": float(np.mean(self.returns)) if self.returns else 0.0,
        }

    @torch.no_grad()
    def _compute_open_bootstraps(self) -> None:
        for group in self.step.groups:
            keys: list[tuple[int, int]] = []
            priv_list = []
            board_list = []
            mem_list = []
            rows_h, cols_w = group.size
            for k, idx in enumerate(group.indices):
                seat = self.step.seats[idx]
                key = (seat.ep, seat.seat)
                if key not in self.open or not self.open[key].obs:
                    continue
                keys.append(key)
                scores = self.step.scores.get(seat.ep)
                priv_list.append(self._extract_priv(seat.obs, scores, seat.seat, seat.turn))
                b7 = group.boards[k : k + 1]
                if self.memory_mode == "none":
                    board_list.append(b7)
                else:
                    if key in self.memories and self.memories[key].shape[2:] == (rows_h, cols_w):
                        mem = self.memories[key]
                    else:
                        mem = np.zeros((1, self.memory_planes, rows_h, cols_w), dtype=np.int8)
                    if self.separate_critic:
                        board_list.append(b7)
                        mem_list.append(mem)
                    else:
                        board_list.append(np.concatenate([b7, mem], axis=1))
            if not keys:
                continue
            t_boards = torch.from_numpy(np.concatenate(board_list, axis=0)).to(self.dev)
            t_priv = torch.from_numpy(np.stack(priv_list, axis=0)).to(self.dev)
            t_mem = torch.from_numpy(np.concatenate(mem_list, axis=0)).to(self.dev) if mem_list else None
            with _autocast(self.dev, self.amp):
                if self.separate_critic:
                    v_next = self.model.forward_critic(t_boards, t_mem, t_priv)
                else:
                    v_next = self.model(t_boards, t_priv)[1]
            v_np = v_next.float().cpu().numpy()
            for j, key in enumerate(keys):
                self.open[key].bootstrap_value = float(v_np[j])

    def _get_water_mask(self, obs: dict) -> np.ndarray:
        rows, cols = obs["size"]
        mask = np.zeros((rows, cols), dtype=bool)
        water_spec = obs.get("water", {})
        if "rle" in water_spec:
            rle = water_spec["rle"]
            flat = np.zeros(rows * cols, dtype=bool)
            idx = 0
            val = False
            for count in rle:
                if val:
                    flat[idx : idx + count] = True
                idx += count
                val = not val
            mask = flat.reshape(rows, cols)
        return mask

    def _record(
        self,
        seat,
        board,
        priv,
        picks,
        logp,
        probs,
        action_values,
        value,
        mem_in: np.ndarray | None = None,
    ) -> None:
        key = (seat.ep, seat.seat)
        traj = self.open.setdefault(key, MAPPOTrajectory())
        if not traj.obs:
            traj.last_ants = len(seat.obs["mine"])
        traj.obs.append(seat.obs)
        traj.boards.append(board)
        traj.privileged.append(priv)
        traj.actions.append(picks.copy())
        traj.logp.append(logp.copy())
        traj.action_probs.append(probs.copy())
        traj.action_values.append(action_values.copy())
        traj.values.append(value)
        if mem_in is not None:
            traj.memories.append(mem_in.copy())
        if self.reward.shaping_weight != 0.0:
            phi = self.potential_shaping.compute_potential(seat.obs)
        else:
            phi = 0.0
        traj.potentials.append(phi)

    def _reward(self, prev) -> None:
        r = self.reward
        next_seats = {(s.ep, s.seat): s for s in self.step.seats}
        ended_scores = {e.ep: e.scores for e in self.step.ended}
        ended_eps = set(ended_scores)
        for seat in prev.seats:
            key = (seat.ep, seat.seat)
            if key not in next_seats and seat.ep not in ended_eps:
                self.opp_memories.pop(key, None)
                self.opp_explored.pop(key, None)
            traj = self.open.get(key)
            if traj is None or len(traj.rewards) >= len(traj.obs):
                continue
            scores = self.step.scores.get(seat.ep) or ended_scores.get(seat.ep)
            if scores is None:
                traj.rewards.append(0.0)
                continue
            mine = scores[seat.seat]
            rival = self._compute_rival(scores, seat.seat)
            ants = len(next_seats[key].obs["mine"]) if key in next_seats else 0
            if not traj.primed:
                traj.last_score, traj.last_rival, traj.last_ants = mine, rival, len(seat.obs["mine"])
                traj.primed = True

            ds = mine - traj.last_score
            hill_bonus = 0.0
            if (r.hill_raze != 0.0 or r.hill_lost != 0.0) and ds != 0:
                if ds > 0:
                    n_lost = 1 if (ds % 2 == 1) else 0
                    n_razed = (ds + n_lost) // 2
                else:
                    n_razed = 0
                    n_lost = -ds
                hill_bonus = r.hill_raze * float(n_razed) - r.hill_lost * float(n_lost)

            env_reward = (
                r.score * ds
                - r.rival * (rival - traj.last_rival)
                + r.ants * (ants - traj.last_ants)
                + hill_bonus
            )
            traj.last_score, traj.last_rival, traj.last_ants = mine, rival, ants

            if r.shaping_weight != 0.0:
                cur_idx = len(traj.rewards)
                phi_cur = traj.potentials[cur_idx]
                if key in next_seats:
                    phi_nxt = self.potential_shaping.compute_potential(next_seats[key].obs)
                    shaping_r = self.potential_shaping.step_shaping(phi_cur, phi_nxt, is_terminal=False)
                else:
                    shaping_r = self.potential_shaping.step_shaping(phi_cur, 0.0, is_terminal=True)
                total_r = env_reward + r.shaping_weight * shaping_r
            else:
                total_r = env_reward
            traj.rewards.append(float(total_r))

            # 多人局中途被淘汰且整局未结束时立刻结算，防止悬挂至终局后才释放
            if key not in next_seats and seat.ep not in ended_eps:
                self._close_eliminated(key, outcome=-1.0)

    def _close(self, ended) -> None:
        for e in ended:
            for seat in range(e.seat_count):
                key = (e.ep, seat)
                self.opp_memories.pop(key, None)
                self.opp_explored.pop(key, None)
                self.memories.pop(key, None)
                traj = self.open.pop(key, None)
                if traj is None or not traj.obs:
                    continue
                outcome = rank_quantile_outcome(e.ranks, seat)
                while len(traj.rewards) < len(traj.obs):
                    traj.rewards.append(0.0)

                traj.rewards[-1] += self.reward.win * outcome
                traj.finished = True
                traj.bootstrap_value = 0.0
                self.done.append(traj)
                self.returns.append(float(sum(traj.rewards)))

    def harvest(self) -> list[MAPPOTrajectory]:
        batch = list(self.done)
        for key, traj in list(self.open.items()):
            if len(traj.rewards) >= len(traj.obs) and traj.obs:
                batch.append(traj)
                self.open[key] = MAPPOTrajectory(
                    last_score=traj.last_score,
                    last_rival=traj.last_rival,
                    last_ants=traj.last_ants,
                    primed=True,
                )
        return batch


@dataclass
class _MAPPOMinibatch:
    boards: torch.Tensor
    privileged: torch.Tensor
    mem_in: torch.Tensor | None
    board_counts: torch.Tensor
    board: torch.Tensor
    r: torch.Tensor
    c: torch.Tensor
    act: torch.Tensor
    ret: torch.Tensor
    old_lp: torch.Tensor
    adv: torch.Tensor
    mask: torch.Tensor
    n: int


class _MAPPOGroup:
    def __init__(self, samples, members: list[int], dev):
        self.n = len(members)
        mine = [np.asarray(samples[i]["obs"]["mine"], dtype=np.int64).reshape(-1, 2) for i in members]
        self.counts = np.array([len(m) for m in mine], dtype=np.int64)
        self.starts = np.cumsum(self.counts) - self.counts
        rc = np.concatenate(mine)
        self.r, self.c = rc[:, 0], rc[:, 1]
        self.act = np.concatenate([samples[i]["actions"] for i in members]).astype(np.int64)
        self.old_lp = np.concatenate([samples[i]["logp"] for i in members]).astype(np.float32)
        self.adv = np.concatenate([samples[i]["individual_adv"] for i in members]).astype(np.float32)
        self.ret = np.array([samples[i]["ret"] for i in members], dtype=np.float32)

        self.boards = torch.from_numpy(np.concatenate([samples[i]["board"] for i in members], 0)).to(dev)
        self.privileged = torch.from_numpy(np.concatenate([samples[i]["privileged"] for i in members], 0)).to(dev)
        self.has_mem = samples[members[0]].get("mem") is not None
        if self.has_mem:
            self.mems = torch.from_numpy(np.concatenate([samples[i]["mem"] for i in members], 0)).to(dev)
        else:
            self.mems = None

    def minibatches(self, order: np.ndarray, size: int, dev):
        for start in range(0, len(order), size):
            sel = order[start : start + size]
            cnt = self.counts[sel]
            n = int(cnt.sum())
            m = _bucket(n)
            ant = np.arange(n) + np.repeat(self.starts[sel] - (np.cumsum(cnt) - cnt), cnt)

            ib = np.zeros(len(sel) + 4 * m, dtype=np.int64)
            ib[: len(sel)] = sel
            per = ib[len(sel) :].reshape(4, m)
            per[0, :n] = np.repeat(np.arange(len(sel)), cnt)
            per[1, :n] = self.r[ant]
            per[2, :n] = self.c[ant]
            per[3, :n] = self.act[ant]

            fb = np.zeros(len(sel) + 3 * m, dtype=np.float32)
            fb[: len(sel)] = self.ret[sel]
            fper = fb[len(sel) :].reshape(3, m)
            fper[0, :n] = self.old_lp[ant]
            fper[1, :n] = self.adv[ant]
            fper[2, :n] = 1.0

            ib_t = torch.from_numpy(ib).to(dev)
            fb_t = torch.from_numpy(fb).to(dev)

            b_len = len(sel)
            board, r, c, act = ib_t[b_len:].view(4, m)
            old_lp, adv, mask = fb_t[b_len:].view(3, m)

            yield _MAPPOMinibatch(
                self.boards.index_select(0, ib_t[:b_len]),
                self.privileged.index_select(0, ib_t[:b_len]),
                self.mems.index_select(0, ib_t[:b_len]) if self.mems is not None else None,
                torch.from_numpy(cnt.astype(np.float32)).to(dev),
                board,
                r,
                c,
                act,
                fb_t[:b_len],
                old_lp,
                adv,
                mask,
                n,
            )


def _step_optimizer(opt: torch.optim.Optimizer, params, scaler: torch.amp.GradScaler | None = None) -> None:
    if scaler is None:
        torch.nn.utils.clip_grad_norm_(params, 0.5)
        opt.step()
    else:
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 0.5)
        scaler.step(opt)


def update_mappo(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    batch: list[MAPPOTrajectory],
    r: RewardConfig,
    dev: torch.device,
    epochs: int,
    clip: float,
    entropy: float,
    minibatch: int,
    amp: bool = False,
    scaler: torch.amp.GradScaler | None = None,
    *,
    anchor_model: nn.Module | None = None,
    kl_coef: float = 0.0,
    target_kl: float = 0.0,
    critic_only: bool = False,
    critic_opt: torch.optim.Optimizer | None = None,
    board_balance: str | None = None,
) -> dict:
    samples = []
    credit_assigner = CounterfactualCreditAssigner()
    balance_mode = r.board_balance if board_balance is None else board_balance

    for traj in batch:
        if not traj.obs:
            continue
        if traj.finished:
            bootstrap = 0.0
        elif traj.bootstrap_value is not None:
            bootstrap = traj.bootstrap_value
        else:
            bootstrap = traj.values[-1]
        team_advs, rets = gae(traj.rewards, traj.values, bootstrap, r.gamma, r.lam)
        has_mem = len(traj.memories) == len(traj.obs)
        for t in range(len(traj.obs)):
            if len(traj.actions[t]) == 0:
                continue

            if r.cf_weight != 0.0:
                ind_adv = credit_assigner.assign_credit(
                    traj.action_values[t],
                    traj.actions[t],
                    traj.action_probs[t],
                    team_advs[t],
                    cf_weight=r.cf_weight,
                )
            else:
                ind_adv = np.full(len(traj.actions[t]), float(team_advs[t]), dtype=np.float32)

            samples.append({
                "obs": traj.obs[t],
                "board": traj.boards[t],
                "privileged": traj.privileged[t],
                "mem": traj.memories[t] if has_mem else None,
                "actions": traj.actions[t],
                "logp": traj.logp[t],
                "team_adv": team_advs[t],
                "individual_adv": ind_adv,
                "ret": rets[t],
            })

    if not samples:
        return {"samples": 0}

    all_ind_adv = np.concatenate([s["individual_adv"] for s in samples])
    std = float(all_ind_adv.std())
    mean = float(all_ind_adv.mean())
    if std > 1e-8:
        for s in samples:
            s["individual_adv"] = (s["individual_adv"] - mean) / (std + 1e-8)

    by_size: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i, s in enumerate(samples):
        by_size[tuple(s["obs"]["size"])].append(i)

    groups = [_MAPPOGroup(samples, members, dev) for members in by_size.values()]
    is_sep = isinstance(model, ActorCriticWithSeparateCritic)

    rows = []
    early_stopped = False
    for _ in range(epochs):
        if early_stopped:
            break
        for group in groups:
            if early_stopped:
                break
            for mb in group.minibatches(np.random.permutation(group.n), minibatch, dev):
                if critic_only:
                    with _autocast(dev, amp):
                        if is_sep:
                            values = model.forward_critic(mb.boards, mb.mem_in, mb.privileged)
                        else:
                            _, values = model(mb.boards, mb.privileged)
                    value_loss = F.mse_loss(values.float(), mb.ret)
                    active_opt = critic_opt if critic_opt is not None else opt
                    active_params = list(model.critic_parameters()) if hasattr(model, "critic_parameters") else list(model.critic.parameters())
                    active_opt.zero_grad(set_to_none=True)
                    if scaler is None:
                        value_loss.backward()
                        _step_optimizer(active_opt, active_params, None)
                    else:
                        scaler.scale(value_loss).backward()
                        _step_optimizer(active_opt, active_params, scaler)
                        scaler.update()
                    zero_t = torch.zeros((), device=dev, dtype=torch.float32)
                    rows.append(torch.stack([zero_t, value_loss.detach(), zero_t, zero_t, zero_t, zero_t, zero_t]))
                    continue

                with _autocast(dev, amp):
                    if is_sep:
                        logits = model.forward_actor_raw(mb.boards, mb.mem_in)
                        values = model.forward_critic(mb.boards, mb.mem_in, mb.privileged)
                    else:
                        logits, values = model(mb.boards, mb.privileged)

                per_ant = logits[mb.board, :, mb.r, mb.c].float()
                logp = torch.log_softmax(per_ant, dim=-1)
                new_lp = logp.gather(1, mb.act.unsqueeze(1)).squeeze(1)

                ratio = torch.exp(new_lp - mb.old_lp)
                log_ratio = new_lp - mb.old_lp
                approx_ant = ((ratio - 1.0) - log_ratio) * mb.mask
                mean_approx_kl = approx_ant.sum() / max(1, mb.n)
                board_kl = torch.zeros(mb.boards.shape[0], dtype=torch.float32, device=dev)
                if mb.n > 0:
                    board_kl.index_add_(0, mb.board[: mb.n], approx_ant[: mb.n].float())
                mean_joint_kl = board_kl.mean()

                if target_kl > 0.0 and float(mean_joint_kl.detach().item()) > target_kl:
                    early_stopped = True
                    break

                # 按棋盘蚂蚁数平衡权重，抑制大蚁群局面在策略梯度中过度主导
                if balance_mode == "sqrt":
                    per_board_w = 1.0 / mb.board_counts.clamp(min=1.0).sqrt()
                    ant_w = per_board_w[mb.board] * mb.mask
                elif balance_mode == "inv":
                    per_board_w = 1.0 / mb.board_counts.clamp(min=1.0)
                    ant_w = per_board_w[mb.board] * mb.mask
                else:
                    ant_w = mb.mask
                ant_w_sum = ant_w.sum().clamp(min=1e-8)

                surr1 = ratio * mb.adv
                surr2 = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * mb.adv
                policy_loss = -(torch.min(surr1, surr2) * ant_w).sum() / ant_w_sum
                value_loss = F.mse_loss(values.float(), mb.ret)

                probs = logp.exp()
                p_log_p = torch.where(probs > 1e-12, probs * logp, torch.zeros_like(logp))
                ent = (-p_log_p.sum(-1) * ant_w).sum() / ant_w_sum

                if anchor_model is not None and kl_coef > 0.0:
                    with torch.no_grad():
                        anchor_logits, _ = _actor_step_raw(anchor_model, mb.boards, mb.mem_in)
                        anchor_per_ant = anchor_logits[mb.board, :, mb.r, mb.c].float()
                        anchor_probs = torch.softmax(anchor_per_ant, dim=-1)
                        anchor_logp = torch.log_softmax(anchor_per_ant, dim=-1)
                    valid_mask = anchor_probs > 1e-12
                    safe_anchor_lp = torch.where(valid_mask, anchor_logp, torch.zeros_like(anchor_logp))
                    safe_logp = torch.where(valid_mask, logp.clamp(min=-50.0), torch.zeros_like(logp))
                    kl_per_ant = torch.where(
                        valid_mask,
                        anchor_probs * (safe_anchor_lp - safe_logp),
                        torch.zeros_like(anchor_probs),
                    ).sum(dim=-1)
                    anchor_kl = (kl_per_ant * ant_w).sum() / ant_w_sum
                else:
                    anchor_kl = torch.zeros((), device=dev, dtype=torch.float32)

                loss = policy_loss + 0.5 * value_loss - entropy * ent + kl_coef * anchor_kl

                if critic_opt is not None and hasattr(model, "actor_parameters"):
                    actor_params = list(model.actor_parameters())
                    critic_params = list(model.critic_parameters())
                    opt.zero_grad(set_to_none=True)
                    critic_opt.zero_grad(set_to_none=True)
                    if scaler is None:
                        loss.backward()
                        _step_optimizer(opt, actor_params, None)
                        _step_optimizer(critic_opt, critic_params, None)
                    else:
                        scaler.scale(loss).backward()
                        _step_optimizer(opt, actor_params, scaler)
                        _step_optimizer(critic_opt, critic_params, scaler)
                        scaler.update()
                else:
                    opt.zero_grad(set_to_none=True)
                    if scaler is None:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                        opt.step()
                    else:
                        scaler.scale(loss).backward()
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                        scaler.step(opt)
                        scaler.update()

                clipped = (((ratio - 1.0).abs() > clip).float() * mb.mask).sum() / max(1, mb.n)
                rows.append(
                    torch.stack([
                        policy_loss,
                        value_loss,
                        ent,
                        clipped,
                        anchor_kl,
                        mean_approx_kl,
                        mean_joint_kl,
                    ]).detach()
                )

    if not rows:
        return {"samples": len(samples), "early_stopped": early_stopped}

    means = torch.stack(rows).cpu().numpy().astype(np.float64).mean(axis=0)
    return dict(
        zip(("policy", "value", "entropy", "clipped", "anchor_kl", "approx_kl", "joint_kl"), map(float, means))
    ) | {
        "samples": len(samples),
        "adv_mean": mean,
        "adv_std": std,
        "early_stopped": early_stopped,
    }


def _save_mappo_checkpoint(
    out_dir: Path,
    name: str,
    model: nn.Module,
    spec: dict,
    memory_mode: str,
    metrics: dict,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    actor = model.actor if isinstance(model, ActorCriticWithSeparateCritic) else model.trunk
    mem_val: bool | str = memory_mode if memory_mode in ("wavefront", "max", "learned") else (memory_mode == "where")
    ckpt_path = out_dir / name
    torch.save(
        {
            "trunk": actor.state_dict(),
            "critic": model.critic.state_dict() if hasattr(model, "critic") else None,
            "spec": spec,
            "memory": mem_val,
            "metrics": metrics,
        },
        ckpt_path,
    )
    return ckpt_path


def _is_board_json(path: Path) -> bool:
    if path.name == "manifest.json":
        return False
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        return False
    return all(k in obj for k in ("rows", "cols", "players", "water", "hills"))


def _expand_map_specs(maps_spec: str) -> list[str]:
    expanded: list[str] = []
    for raw in maps_spec.split(","):
        s = raw.strip()
        if not s:
            continue
        p = Path(s)
        if p.is_dir():
            boards = [str(f) for f in sorted(p.glob("*.json")) if _is_board_json(f)]
            if not boards:
                raise FileNotFoundError(f"棋盘目录 {p} 中未发现合法棋盘 JSON 文件")
            expanded.extend(boards)
        else:
            expanded.append(s)
    return expanded


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Ants MAPPO 微调训练入口（支持独立 Critic 与防遗忘 KL 约束）")
    p.add_argument("--class", dest="cls", default="micro", choices=list(classes()))
    p.add_argument("--arch", default=None, choices=list(nets.ARCHS))
    p.add_argument("--channels", type=int, default=None)
    p.add_argument("--blocks", type=int, default=None)
    p.add_argument("--memory", default="wavefront", choices=["none", "where", "max", "wavefront"])
    p.add_argument("--init", type=Path, required=True, help="初始化 Actor 检查点 (.pt)")
    p.add_argument("--anchor-weights", type=Path, default=None, help="冻结 KL 锚点 Actor 检查点 (.pt)")
    p.add_argument("--separate-critic", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--critic-channels", type=int, default=40)
    p.add_argument("--critic-warmup-iters", type=int, default=3)
    p.add_argument("--kl-coef", type=float, default=0.05)
    p.add_argument("--target-kl", type=float, default=0.25)
    p.add_argument("--board-balance", default="sqrt", choices=["none", "sqrt", "inv"])
    p.add_argument("--shaping-weight", type=float, default=0.0)
    p.add_argument("--cf-weight", type=float, default=0.0)
    p.add_argument("--win-reward", type=float, default=2.0)
    p.add_argument("--score-reward", type=float, default=1.0)
    p.add_argument("--ants-reward", type=float, default=0.02)
    p.add_argument("--maps", default=None, help="逗号分隔棋盘路径或目录")
    p.add_argument("--opponents", default="anchor", help="逗号分隔混合对手规格 (如 anchor,exp085_fix,tactical_v2)")
    p.add_argument("--models-dir", type=Path, default=None)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--rollout", type=int, default=64)
    p.add_argument("--waves", type=int, default=2)
    p.add_argument("--matches-per-wave", type=int, default=4)
    p.add_argument("--max-turns", type=int, default=500)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch", type=int, default=32)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--entropy", type=float, default=0.005)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--critic-lr", type=float, default=3e-4)
    p.add_argument("--snapshot-interval", type=int, default=0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = device()

    ckpt = torch.load(args.init, map_location="cpu", weights_only=True)
    spec = dict(budget(args.cls))
    if isinstance(ckpt, dict) and "spec" in ckpt:
        spec.update(ckpt["spec"])
    if args.arch is not None:
        spec["arch"] = args.arch
    if args.channels is not None:
        spec["channels"] = int(args.channels)
    if args.blocks is not None:
        spec["blocks"] = int(args.blocks)
    if spec.get("arch") in ("trunk", "percell", "res_trunk"):
        spec.pop("stride", None)

    mem_arg: bool | str = False if args.memory == "none" else args.memory
    actor = nets.build(spec, memory=mem_arg).to(dev)
    state_dict = ckpt["trunk"] if (isinstance(ckpt, dict) and "trunk" in ckpt) else ckpt
    actor.load_state_dict(state_dict)

    anchor_path = args.anchor_weights or (args.init if args.kl_coef > 0.0 else None)
    anchor_model: nn.Module | None = None
    if anchor_path is not None:
        ackpt = torch.load(anchor_path, map_location="cpu", weights_only=True)
        aspec = dict(spec)
        if isinstance(ackpt, dict) and "spec" in ackpt:
            aspec.update(ackpt["spec"])
            if aspec.get("arch") in ("trunk", "percell", "res_trunk"):
                aspec.pop("stride", None)
        anchor_model = nets.build(aspec, memory=mem_arg).to(dev)
        ast = ackpt["trunk"] if (isinstance(ackpt, dict) and "trunk" in ackpt) else ackpt
        anchor_model.load_state_dict(ast)
        anchor_model.eval()
        for p_a in anchor_model.parameters():
            p_a.requires_grad_(False)

    if args.separate_critic:
        model: nn.Module = ActorCriticWithSeparateCritic(
            actor, privileged_dim=11, critic_channels=args.critic_channels
        ).to(dev)
        priv_dim = 11
    else:
        model = MAPPOActorCritic(actor, privileged_dim=8).to(dev)
        priv_dim = 8

    actor_params = list(model.actor_parameters())
    critic_params = list(model.critic_parameters())
    actor_opt = torch.optim.AdamW(actor_params, lr=args.lr, weight_decay=0.0)
    critic_opt = torch.optim.AdamW(critic_params, lr=args.critic_lr, weight_decay=1e-4)

    opp_specs = [s.strip() for s in args.opponents.split(",") if s.strip()]
    opp_drivers = build_opponent_drivers(opp_specs, dev=dev, anchor_model=anchor_model, models_dir=args.models_dir) if opp_specs else []

    map_arg = _expand_map_specs(args.maps) if args.maps else None

    reward_cfg = RewardConfig(
        score=args.score_reward,
        rival=0.0,
        ants=args.ants_reward,
        win=args.win_reward,
        shaping_weight=args.shaping_weight,
        cf_weight=args.cf_weight,
        board_balance=args.board_balance,
    )

    env = Env(
        waves=args.waves,
        matches_per_wave=args.matches_per_wave,
        max_turns=args.max_turns,
        maps=map_arg,
        seed=args.seed,
    )
    runner = MAPPORunner(
        model,
        env,
        dev,
        reward_cfg,
        seed=args.seed,
        memory_mode=args.memory,
        opponent_drivers=opp_drivers,
        max_turns=args.max_turns,
        privileged_dim=priv_dim,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    history: list[dict] = []
    best_ret = -float("inf")
    total_iters = args.critic_warmup_iters + args.iters

    try:
        for it in range(1, total_iters + 1):
            is_warmup = it <= args.critic_warmup_iters
            t0 = time.monotonic()
            stats = runner.collect(args.rollout)
            batch = runner.harvest()
            upd = update_mappo(
                model,
                actor_opt,
                batch,
                reward_cfg,
                dev,
                epochs=args.epochs,
                clip=args.clip,
                entropy=args.entropy,
                minibatch=args.minibatch,
                anchor_model=anchor_model,
                kl_coef=args.kl_coef,
                target_kl=args.target_kl,
                critic_only=is_warmup,
                critic_opt=critic_opt,
                board_balance=args.board_balance,
            )
            dt = time.monotonic() - t0
            rec = {"iter": it, "warmup": is_warmup, "sec": round(dt, 2), **stats, **upd}
            history.append(rec)
            print(
                f"iter={it:3d} {'[warmup]' if is_warmup else '[ppo]   '} "
                f"eps={stats['episodes']} ret={stats['mean_return']:+.3f} "
                f"pi={upd.get('policy', 0.0):.4f} v={upd.get('value', 0.0):.4f} "
                f"kl={upd.get('anchor_kl', 0.0):.4f} jkl={upd.get('joint_kl', 0.0):.4f} ({dt:.1f}s)"
            )
            _save_mappo_checkpoint(args.out, "latest.pt", model, spec, args.memory, rec)
            if not is_warmup and stats["episodes"] > 0 and stats["mean_return"] >= best_ret:
                best_ret = stats["mean_return"]
                _save_mappo_checkpoint(args.out, "best.pt", model, spec, args.memory, rec)
            if (
                not is_warmup
                and args.snapshot_interval > 0
                and ((it - args.critic_warmup_iters) % args.snapshot_interval == 0)
            ):
                snap_actor = copy.deepcopy(actor).eval()
                for sp in snap_actor.parameters():
                    sp.requires_grad_(False)
                runner.opponent_drivers.append(
                    TorchPolicyOpponentDriver(snap_actor, dev=dev, name=f"snap_{it}")
                )
    finally:
        env.close()

    if not (args.out / "best.pt").exists():
        _save_mappo_checkpoint(args.out, "best.pt", model, spec, args.memory, history[-1] if history else {})
    (args.out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
