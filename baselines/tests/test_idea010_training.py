from __future__ import annotations

import gzip
import json
import math
import multiprocessing as mp
import random
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tb_baselines import nets
from tb_baselines.collect import collect, update_explored_from_obs
from tb_baselines.dagger import (
    DatasetAggregator,
    InformationAlignmentGate,
    STRIDE,
    StudentDriver,
    TeacherOpponentDriver,
    rollout_iteration,
)
from tb_baselines.env import Env, Group, Seat, Step
from tb_baselines.planes import MEMORY, MOVES, N_MOVES, N_PLANES, encode, remember
from tb_baselines.train import bc
from tb_baselines.train.mappo import (
    ActorCriticWithSeparateCritic,
    CriticNet,
    MAPPORunner,
    MAPPOTrajectory,
    RewardConfig,
    TorchPolicyOpponentDriver,
    _AntIndex,
    gae,
    rank_quantile_outcome,
    update_mappo,
)
from tools.run_exp100_pipeline import (
    BUCKET_SHARES,
    _merge_bucket_shards,
    build_parser as build_exp100_parser,
    compute_bucket_quotas,
)


# 契约一致的真实 wavefront nn.Module（零 mock）：实现 memory_planes=6、step_memory_i8、forward_raw、forward
class ContractWavefrontNet(nn.Module):
    memory_ports = True
    memory_kind = "wavefront"
    memory_planes = 6

    def __init__(self, hidden: int = 16):
        super().__init__()
        self.conv = nn.Conv2d(N_PLANES + self.memory_planes, hidden, kernel_size=3, padding=1, padding_mode="circular")
        self.head = nn.Conv2d(hidden, N_MOVES, kernel_size=1)

    @torch.no_grad()
    def step_memory_i8(self, board: torch.Tensor, memory_in: torch.Tensor) -> torch.Tensor:
        mem = memory_in.to(torch.int32)
        decayed = torch.clamp((mem * 3) // 4, min=-120, max=120)
        food_sig = (board[:, 2:3].to(torch.int32) * 32)
        hill_sig = (board[:, 5:6].to(torch.int32) * 40)
        ant_sig = (board[:, 0:1].to(torch.int32) * 20)
        foe_sig = (board[:, 1:2].to(torch.int32) * 25)
        water_sig = (board[:, 3:4].to(torch.int32) * 15)
        vis_sig = (board[:, 6:7].to(torch.int32) * 18)
        inject = torch.cat([food_sig, hill_sig, ant_sig, foe_sig, water_sig, vis_sig], dim=1)
        nxt = torch.clamp(decayed + inject, min=-127, max=127)
        return nxt.to(torch.int8)

    def forward_raw(self, board: torch.Tensor, memory_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mem_next = self.step_memory_i8(board, memory_in)
        x = torch.cat([board.float(), memory_in.float() / 127.0], dim=1)
        logits = self.head(torch.relu(self.conv(x)))
        # 对水域方向（不含静止 HOLD）施加掩码，检验稀疏概率下锚点 KL 数值稳定性
        water = board[:, 3].float()
        h_dim = board.shape[-2]
        w_dim = board.shape[-1]
        water_n = torch.roll(water, shifts=1, dims=-2)
        water_e = torch.roll(water, shifts=-1, dims=-1)
        water_s = torch.roll(water, shifts=-1, dims=-2)
        water_w = torch.roll(water, shifts=1, dims=-1)
        dir_mask = torch.stack(
            [water_n, water_e, water_s, water_w, torch.zeros_like(water)],
            dim=1,
        )
        masked_logits = logits - dir_mask * 1e9
        return masked_logits, mem_next

    def forward(self, board: torch.Tensor, memory_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, mem_next = self.forward_raw(board, memory_in)
        if not self.training:
            # 模拟推理期 ONNX 仲裁器微调输出分布，确保 DAgger 推演与 raw 训练头有清晰区分
            arbitrated = logits.clone()
            arbitrated[:, 4] = arbitrated[:, 4] - 0.5
            return arbitrated, mem_next
        return logits, mem_next


# 契约一致的真实教师策略（零 mock）：接受可选 explored 掩码并返回确定性合法动作
class ContractTeacher:
    hill_lead: int = 8

    def __init__(self):
        self.explored_log: list[tuple[int, int]] = []

    def orders(self, obs, water, seen, memory=None, explored=None) -> np.ndarray:
        mine = obs.get("mine", [])
        if explored is not None:
            self.explored_log.append((int(np.asarray(explored).sum()), len(mine)))
        if not mine:
            return np.zeros(0, dtype=np.int64)
        rows_h, cols_w = obs["size"]
        deltas = [(-1, 0), (0, 1), (1, 0), (0, -1), (0, 0)]
        picks = np.empty(len(mine), dtype=np.int64)
        for i, (r, c) in enumerate(mine):
            chosen = 4
            for a_idx, (dr, dc) in enumerate(deltas[:4]):
                nr = (r + dr) % rows_h
                nc = (c + dc) % cols_w
                if not water[nr, nc]:
                    chosen = a_idx
                    break
            picks[i] = chosen
        return picks


def _make_synthetic_obs(rows: int, cols: int, mine: list[list[int]], food: list[list[int]], vis_all: bool = True) -> dict:
    rle = [1, rows * cols] if vis_all else [0, rows * cols]
    return {
        "size": [rows, cols],
        "mine": mine,
        "ids": list(range(len(mine))),
        "foes": [],
        "food": food,
        "hills": [[1, 1, 0]],
        "water": {"rle": [0, rows * cols]},
        "vis": {"rle": rle},
    }


def _write_synthetic_jsonl_gz(path: Path, row_specs: list[tuple[int, int, int, dict, str, dict | None]]) -> None:
    header = {
        "kind": "teacher-rollout",
        "engine_digest": "sha256:819166e7918117a1cbbd67dc042e7368a076a2dd45cea5122683983912d591e1",
        "evaluator": "datalogic 5.7",
        "teacher_remembers": True,
        "memory": [m.name for m in MEMORY],
        "memory_mode": "where",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=1) as f:
        f.write(json.dumps(header) + "\n")
        for ep, seat, turn, obs, act, mem in row_specs:
            row = {"o": obs, "k": [ep, seat, turn], "m": mem or {}, "a": act}
            f.write(json.dumps(row, separators=(",", ":")) + "\n")


# 1. BC 测试：按 ep 分组划分集、8 重 D4 环面非方图等变性、EMA/Warmup-Cosine/WeightDecay/fp32/Wavefront 预计算/fork Pool
def test_bc_episode_split_zero_leakage(tmp_path: Path) -> None:
    obs = _make_synthetic_obs(24, 24, [[2, 3], [4, 5]], [[2, 4]])
    specs = []
    for ep in range(20):
        for seat in (0, 1):
            for turn in range(3):
                specs.append((ep, seat, turn, obs, "NE", None))
    data_path = tmp_path / "split.jsonl.gz"
    _write_synthetic_jsonl_gz(data_path, specs)

    rows = bc.Rows(data_path)
    train_idx, val_idx = bc.episode_split_indices(rows, holdout=0.2, rng=random.Random(42))
    train_eps = {rows.keys[i][0] for i in train_idx}
    val_eps = {rows.keys[i][0] for i in val_idx}
    assert len(train_idx) + len(val_idx) == len(rows)
    assert len(val_eps) == 4
    assert train_eps.isdisjoint(val_eps)


def test_bc_d4_nonsquare_torus_equivariance() -> None:
    # 非方棋盘 (26, 36) 与全部 5 类动作 (N, E, S, W, -) 的精确群等变校验
    h, w = 26, 36
    deltas = [(-1, 0), (0, 1), (1, 0), (0, -1), (0, 0)]
    mine_cells = [(3, 7), (10, 29), (21, 14), (17, 2), (6, 20)]
    obs = _make_synthetic_obs(h, w, [list(pt) for pt in mine_cells], [[3, 8], [18, 22]])
    b0 = torch.from_numpy(encode(obs))
    mem0 = torch.arange(6 * h * w, dtype=torch.int8).reshape(1, 6, h, w)
    b = torch.zeros(len(mine_cells), dtype=torch.long)
    r = torch.tensor([p[0] for p in mine_cells], dtype=torch.long)
    c = torch.tensor([p[1] for p in mine_cells], dtype=torch.long)
    y = torch.tensor([0, 1, 2, 3, 4], dtype=torch.long)

    # 先放一颗目标食物/靶点在原棋盘各蚂蚁动作一步后的位置，再用通道 2 验证空间与动作置换一致
    target_board = b0.clone()
    target_board[0, 2] = 0
    for i, (rr, cc) in enumerate(mine_cells):
        dr, dc = deltas[int(y[i].item())]
        target_board[0, 2, (rr + dr) % h, (cc + dc) % w] = 1

    for op_idx in range(8):
        bk, mk, rk, ck, yk = bc.apply_d4_batch(target_board, mem0, r, c, y, op_idx)
        _, _, hk, wk = bk.shape
        if op_idx in (1, 3, 6, 7):
            assert (hk, wk) == (w, h)
        else:
            assert (hk, wk) == (h, w)
        for i in range(len(mine_cells)):
            rr_k = int(rk[i].item())
            cc_k = int(ck[i].item())
            assert bk[0, 0, rr_k, cc_k].item() == 1
            # 记忆通道应作为标量平面同步几何迁移到新坐标
            assert torch.equal(mk[0, :, rr_k, cc_k], mem0[0, :, r[i], c[i]])
            dr_k, dc_k = deltas[int(yk[i].item())]
            assert bk[0, 2, (rr_k + dr_k) % hk, (cc_k + dc_k) % wk].item() == 1


def test_bc_wavefront_precompute_and_training_mechanics(tmp_path: Path) -> None:
    # 打乱轨迹顺序，检验 precompute_wavefront_memory 因果排序还原与 forward_raw 训练端到端闭环
    h, w = 24, 28
    obs_seq = [
        _make_synthetic_obs(h, w, [[5 + t, 8]], [[5 + t, 9]], vis_all=(t % 2 == 0))
        for t in range(4)
    ]
    ordered = [
        (0, 0, 0, obs_seq[0], "E", None),
        (0, 0, 1, obs_seq[1], "S", None),
        (0, 0, 2, obs_seq[2], "W", None),
        (0, 0, 3, obs_seq[3], "-", None),
        (1, 1, 0, obs_seq[0], "N", None),
        (1, 1, 1, obs_seq[2], "E", None),
    ]
    shuffled = [ordered[3], ordered[5], ordered[0], ordered[2], ordered[4], ordered[1]]
    data_path = tmp_path / "shuffled_wf.jsonl.gz"
    _write_synthetic_jsonl_gz(data_path, shuffled)

    rows = bc.Rows(data_path)
    net = ContractWavefrontNet().eval()
    rows.wavefront_planes = 6
    rows.wavefront_mem_zlib = bc.precompute_wavefront_memory(rows, net.step_memory_i8, 6)

    # 手工从 t=0 逐步推演验证与预计算 zlib 压缩内存字节逐比特等价
    for ep_target, seat_target in ((0, 0), (1, 1)):
        seq_items = sorted(
            [(rows.keys[i][2], i) for i in range(len(rows)) if rows.keys[i][:2] == (ep_target, seat_target)]
        )
        mem = torch.zeros((1, 6, h, w), dtype=torch.int8)
        for turn_val, r_idx in seq_items:
            raw_bytes = bc.zlib.decompress(rows.wavefront_mem_zlib[r_idx])
            loaded = torch.from_numpy(np.frombuffer(raw_bytes, dtype=np.int8).reshape(1, 6, h, w).copy())
            assert torch.equal(loaded, mem), f"turn {turn_val} precomputed memory mismatch"
            b_t = torch.from_numpy(encode(rows.parse(r_idx)["o"]))
            mem = net.step_memory_i8(b_t, mem)

    # 验证 board_balance 权重比例、ModelEMA 切换还原与 D4 训练闭环
    obs_multi = _make_synthetic_obs(h, w, [[2, 2], [2, 4], [4, 2], [4, 4]], [[3, 3]])
    rows_bal = bc.Rows(data_path)
    rows_bal.wavefront_planes = 6
    rows_bal.wavefront_mem_zlib = rows.wavefront_mem_zlib
    _, _, _, _, _, _, w_sqrt = bc._prepare_batch_np(
        bc.Rows(tmp_path / "bal.jsonl.gz") if False else rows_bal,
        [0, 1],
        memory="wavefront",
        board_balance="sqrt",
        return_weights=True,
    )
    assert np.allclose(w_sqrt, 1.0)

    bal_path = tmp_path / "bal.jsonl.gz"
    _write_synthetic_jsonl_gz(
        bal_path,
        [
            (0, 0, 0, _make_synthetic_obs(24, 24, [[1, 1]], [[1, 2]]), "E", None),
            (1, 0, 0, _make_synthetic_obs(24, 24, [[1, 1], [3, 3], [5, 5], [7, 7]], [[1, 2]]), "EEEE", None),
        ],
    )
    bal_rows = bc.Rows(bal_path)
    _, _, _, _, _, _, w_inv = bc._prepare_batch_np(bal_rows, [0, 1], memory="where", board_balance="inv", return_weights=True)
    assert math.isclose(float(w_inv[0]), 1.0, rel_tol=1e-6)
    assert math.isclose(float(w_inv[1]), 0.25, rel_tol=1e-6)

    # 验证 fp32 训练、EMA 与 D4 联合运行（包括非方转置分支）
    net.train()
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in net.parameters() if p.ndim >= 2], "weight_decay": 1e-4},
            {"params": [p for p in net.parameters() if p.ndim < 2], "weight_decay": 0.0},
        ],
        lr=1e-2,
    )
    ema = bc.ModelEMA(net, decay=0.9)
    orig_w = net.conv.weight.detach().clone()
    chunks = bc.batches(rows, list(range(len(rows))), size=3, rng=random.Random(1), shuffle=True)
    loss_val, acc_val, seen_n = bc.run_epoch(
        net,
        rows,
        chunks,
        torch.device("cpu"),
        opt=opt,
        memory="wavefront",
        ema=ema,
        augment_d4=True,
        aug_rng=random.Random(7),
        board_balance="sqrt",
        amp=False,
    )
    assert seen_n == 6 and math.isfinite(loss_val) and 0.0 <= acc_val <= 1.0
    assert net.conv.weight.dtype == torch.float32
    assert not torch.equal(net.conv.weight, orig_w)

    online_w = net.conv.weight.detach().clone()
    with ema.average_scope(net):
        assert torch.allclose(net.conv.weight, ema.shadow["conv.weight"])
        assert not torch.allclose(net.conv.weight, online_w)
    assert torch.allclose(net.conv.weight, online_w)


def test_bc_main_cli_real_collect_and_mp_pool(tmp_path: Path) -> None:
    d_path = tmp_path / "mini_collect.jsonl.gz"
    stats = collect(
        out=d_path,
        seat_turns=40,
        waves=1,
        matches_per_wave=2,
        max_turns=30,
        seed=5,
        maps="basic-tiny-2p",
        remembers=True,
        teacher="tactical",
        hill_lead=6,
        memory_mode="where",
    )
    assert stats["rows"] >= 40
    out_dir = tmp_path / "bc_run"
    bc.main([
        "--class", "micro",
        "--arch", "trunk",
        "--channels", "16",
        "--blocks", "1",
        "--memory", "where",
        "--data", str(d_path),
        "--epochs", "2",
        "--batch", "8",
        "--lr", "2e-3",
        "--warmup-frac", "0.1",
        "--ema-decay", "0.95",
        "--board-balance", "sqrt",
        "--augment-d4",
        "--workers", "0",
        "--seed", "3",
        "--out", str(out_dir),
    ])
    ckpt = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=True)
    hist = json.loads((out_dir / "history.json").read_text(encoding="utf-8"))
    assert ckpt["memory"] is True
    assert ckpt["augment_d4"] is True
    assert ckpt["board_balance"] == "sqrt"
    assert hist["warmup_frac"] == 0.1
    assert all(v.dtype == torch.float32 for v in ckpt["trunk"].values() if v.is_floating_point())

    # 直接验证 where 模式下 mp.Pool("fork") 预取结果与单进程完全一致
    rows = bc.Rows(d_path)
    chunks = bc.batches(rows, list(range(min(len(rows), 16))), size=4, rng=random.Random(0), shuffle=False)
    bc._FORK_CTX = (rows, "where", "sqrt", True)
    pool = mp.get_context("fork").Pool(processes=2)
    try:
        fork_items = list(pool.imap(bc._prepare_fork_batch_np, chunks))
    finally:
        pool.close()
        pool.join()
        bc._FORK_CTX = None
    seq_items = [bc._prepare_batch_np(rows, ch, memory="where", board_balance="sqrt", return_weights=True) for ch in chunks]
    assert len(fork_items) == len(seq_items)
    for fi, si in zip(fork_items, seq_items):
        for arr_f, arr_s in zip(fi, si):
            assert np.array_equal(arr_f, arr_s)


# 2. collect & dagger 测试：explored 因果传递、StudentDriver wavefront rollout 与 zero double-offset 聚合
def test_dagger_explored_wavefront_rollout_and_no_double_offset(tmp_path: Path) -> None:
    obs0 = _make_synthetic_obs(24, 24, [[4, 4]], [[4, 5]], vis_all=False)
    obs0["vis"]["rle"] = [1, 24, 0, 24 * 23]
    obs1 = _make_synthetic_obs(24, 24, [[4, 5]], [[4, 6]], vis_all=False)
    obs1["vis"]["rle"] = [0, 24, 1, 24, 0, 24 * 22]

    exp0 = update_explored_from_obs(None, obs0)
    exp1 = update_explored_from_obs(exp0, obs1)
    assert int(exp0.sum()) == 24
    assert int(exp1.sum()) == 48

    teacher = ContractTeacher()
    gate = InformationAlignmentGate(teacher)
    assert gate._accepts_explored is True
    moves, order_str = gate.label(obs0, None, explored=exp1)
    assert len(moves) == 1 and len(order_str) == 1
    assert teacher.explored_log[-1] == (48, 1)

    # 挂载真实 ContractWavefrontNet 到 StudentDriver 验证 wavefront rollout（使用仲裁器 forward 而非 forward_raw）
    student = StudentDriver(weights_path=None, cls="micro", arch="trunk", channels=16, blocks=1, memory="where", device="cpu")
    wf_net = ContractWavefrontNet().eval()
    student.model = wf_net
    student.memory_mode = "wavefront"
    student.memory_planes = 6

    delta_path = tmp_path / "wf_delta.jsonl.gz"
    r_stats = rollout_iteration(
        student_driver=student,
        gate=gate,
        out_path=delta_path,
        seat_turns=24,
        k_iter=1,
        offset_stride=STRIDE,
        waves=1,
        matches_per_wave=2,
        max_turns=25,
        maps="basic-tiny-2p",
        seed=9,
        opponent_drivers=[TeacherOpponentDriver(teacher, name="contract_teacher")],
    )
    assert r_stats["rows"] >= 24
    with gzip.open(delta_path, "rt", encoding="utf-8") as f:
        hdr = json.loads(f.readline())
        first_row = json.loads(f.readline())
    assert hdr["memory_mode"] == "wavefront"
    assert first_row["k"][0] >= STRIDE

    # 检验 DatasetAggregator 在部分已带 episode_offset=100_000 时绝不会双重累加到 200_000
    part_a = tmp_path / "part_a.jsonl.gz"
    part_b = tmp_path / "part_b.jsonl.gz"
    base_hdr = {
        "kind": "dagger-rollout",
        "engine_digest": "sha256:819166e7918117a1cbbd67dc042e7368a076a2dd45cea5122683983912d591e1",
        "evaluator": "datalogic 5.7",
        "teacher_remembers": True,
        "memory": ["food_seen", "hill_foe_seen"],
        "memory_mode": "wavefront",
        "episode_offset": 100_000,
    }
    obs_tiny = _make_synthetic_obs(24, 24, [[2, 2]], [[2, 3]])
    for p, ep_vals in ((part_a, [100_000, 100_001]), (part_b, [100_000, 100_001])):
        with gzip.open(p, "wt", encoding="utf-8", compresslevel=1) as f:
            f.write(json.dumps(base_hdr) + "\n")
            for epv in ep_vals:
                f.write(json.dumps({"o": obs_tiny, "k": [epv, 0, 0], "m": {}, "a": "N"}) + "\n")

    agg_out = tmp_path / "agg_out.jsonl.gz"
    DatasetAggregator(stride=100_000).merge([part_a, part_b], agg_out, iteration=1)
    with gzip.open(agg_out, "rt", encoding="utf-8") as f:
        _ = json.loads(f.readline())
        merged_eps = [json.loads(line)["k"][0] for line in f]
    assert merged_eps == [0, 1, 100_000, 100_001]


# 3. MAPPO 测试：独立 Critic、critic_only 隔离、冻结锚点 KL、joint_kl 早停、真实 bootstrap、淘汰立刻结算、棋盘均衡与 wavefront
def test_mappo_rank_quantile_and_4p_elimination() -> None:
    assert rank_quantile_outcome([0, 1], 0) == 1.0
    assert rank_quantile_outcome([0, 1], 1) == -1.0
    assert rank_quantile_outcome([0, 0], 0) == 0.0
    assert rank_quantile_outcome([0, 0], 1) == 0.0
    assert math.isclose(rank_quantile_outcome([0, 1, 2, 3], 0), 1.0)
    assert math.isclose(rank_quantile_outcome([0, 1, 2, 3], 1), 1.0 / 3.0)
    assert math.isclose(rank_quantile_outcome([0, 1, 2, 3], 2), -1.0 / 3.0)
    assert math.isclose(rank_quantile_outcome([0, 1, 2, 3], 3), -1.0)

    # 模拟 4p 对局中途席位 2 被淘汰（ep=7 未出现在 step.ended），验证立即结算与记忆清理
    obs_alive = _make_synthetic_obs(24, 24, [[5, 5]], [[5, 6]])
    obs_dead = _make_synthetic_obs(24, 24, [], [])
    runner = MAPPORunner.__new__(MAPPORunner)
    runner.reward = RewardConfig(score=1.0, rival=0.0, ants=0.02, win=2.0, shaping_weight=0.0, cf_weight=0.0)
    runner.open = {}
    runner.memories = {(7, 2): np.ones((1, 6, 24, 24), dtype=np.int8)}
    runner.opp_memories = {}
    runner.opp_explored = {}
    runner.done = []
    runner.returns = []
    runner.potential_shaping = None

    traj = MAPPOTrajectory(
        obs=[obs_alive],
        boards=[encode(obs_alive)],
        privileged=[np.zeros((1, 11), dtype=np.float32)],
        actions=[np.array([0], dtype=np.int64)],
        action_probs=[np.full((1, 5), 0.2, dtype=np.float32)],
        logp=[np.array([math.log(0.2)], dtype=np.float32)],
        action_values=[np.zeros((1, 5), dtype=np.float32)],
        values=[0.5],
        last_score=1,
        last_rival=1.0,
        last_ants=1,
        primed=True,
    )
    runner.open[(7, 2)] = traj
    prev_step = Step(
        seats=[
            Seat(ep=7, seat=0, wave=0, match=0, turn=4, obs=obs_alive),
            Seat(ep=7, seat=2, wave=0, match=0, turn=4, obs=obs_alive),
        ],
        groups=[],
        scores={7: [1, 1, 1, 1]},
        ended=[],
        turn=4,
    )
    runner.step = Step(
        seats=[Seat(ep=7, seat=0, wave=0, match=0, turn=5, obs=obs_alive)],
        groups=[],
        scores={7: [3, 1, 0, 1]},
        ended=[],
        turn=5,
    )
    runner._reward(prev_step)
    assert (7, 2) not in runner.open
    assert (7, 2) not in runner.memories
    assert len(runner.done) == 1
    assert runner.done[0].finished is True
    assert runner.done[0].bootstrap_value == 0.0
    # 失去 1 丘(-1.0) + 1 蚁(-0.02) + 中途淘汰终局惩罚(-2.0) = -3.02
    assert math.isclose(runner.done[0].rewards[-1], -3.02, rel_tol=1e-6)
    _ = obs_dead


def test_mappo_separate_critic_kl_bootstrap_and_board_balance() -> None:
    actor = ContractWavefrontNet()
    anchor = ContractWavefrontNet()
    anchor.load_state_dict(actor.state_dict())
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    critic = CriticNet(in_channels=N_PLANES + 6, channels=16, privileged_dim=11)
    ac = ActorCriticWithSeparateCritic(actor, critic=critic)
    teacher = ContractTeacher()
    opp_drivers = [
        TeacherOpponentDriver(teacher, name="contract_teacher"),
        TorchPolicyOpponentDriver(anchor, dev=torch.device("cpu"), name="anchor"),
    ]

    with Env(waves=1, matches_per_wave=2, max_turns=25, maps="basic-tiny-2p", seed=11) as env:
        runner = MAPPORunner(
            ac,
            env,
            torch.device("cpu"),
            RewardConfig(score=1.0, rival=0.0, ants=0.02, win=2.0, shaping_weight=0.0, cf_weight=0.0, board_balance="sqrt"),
            seed=11,
            memory_mode="wavefront",
            opponent_drivers=opp_drivers,
            max_turns=25,
            privileged_dim=11,
        )
        stats = runner.collect(4)
        assert runner.open or runner.done
        # 校验未完结轨迹获得了真实的 V(s_T) 自举估值而非错位的 traj.values[-1]
        for open_traj in runner.open.values():
            assert open_traj.finished is False
            assert open_traj.bootstrap_value is not None
        batch = runner.harvest()

    assert len(batch) > 0
    assert len(batch[0].memories) == len(batch[0].obs)

    actor_opt = torch.optim.AdamW(ac.actor_parameters(), lr=1e-3)
    critic_opt = torch.optim.AdamW(ac.critic_parameters(), lr=1e-3)
    actor_before = {k: v.detach().clone() for k, v in ac.actor.state_dict().items()}
    critic_before = {k: v.detach().clone() for k, v in ac.critic.state_dict().items()}

    # critic_only=True 期间 Actor 参数零梯度且权重逐比特不变
    warm_metrics = update_mappo(
        ac,
        actor_opt,
        batch,
        RewardConfig(board_balance="sqrt"),
        torch.device("cpu"),
        epochs=2,
        clip=0.2,
        entropy=0.005,
        minibatch=4,
        critic_only=True,
        critic_opt=critic_opt,
    )
    assert math.isfinite(warm_metrics["value"])
    for k, v in ac.actor.state_dict().items():
        assert torch.equal(v, actor_before[k])
    for p in ac.actor_parameters():
        assert p.grad is None
    assert any(not torch.equal(v, critic_before[k]) for k, v in ac.critic.state_dict().items())

    # 当 actor == anchor 时，anchor_kl 严格接近 0 且无 NaN（含水域掩码 logits）
    ppo_metrics = update_mappo(
        ac,
        actor_opt,
        batch,
        RewardConfig(board_balance="sqrt"),
        torch.device("cpu"),
        epochs=1,
        clip=0.2,
        entropy=0.005,
        minibatch=max(len(batch) * 8, 64),
        anchor_model=anchor,
        kl_coef=0.1,
        target_kl=0.5,
        critic_only=False,
        critic_opt=critic_opt,
    )
    assert math.isfinite(ppo_metrics["anchor_kl"])
    assert ppo_metrics["anchor_kl"] < 1e-6

    # 扰动 actor 参数后：先用宽松 target_kl 验证 anchor_kl > 0，再用极小 target_kl 验证 early_stopped 生效
    with torch.no_grad():
        for p in ac.actor_parameters():
            p.add_(0.25)
    kl_metrics = update_mappo(
        ac,
        actor_opt,
        batch,
        RewardConfig(board_balance="sqrt"),
        torch.device("cpu"),
        epochs=1,
        clip=0.2,
        entropy=0.005,
        minibatch=max(len(batch) * 8, 64),
        anchor_model=anchor,
        kl_coef=0.1,
        target_kl=10.0,
        critic_only=False,
        critic_opt=critic_opt,
    )
    assert kl_metrics["anchor_kl"] > 1e-3
    assert kl_metrics["early_stopped"] is False

    stop_metrics = update_mappo(
        ac,
        actor_opt,
        batch,
        RewardConfig(board_balance="sqrt"),
        torch.device("cpu"),
        epochs=3,
        clip=0.2,
        entropy=0.005,
        minibatch=2,
        anchor_model=anchor,
        kl_coef=0.1,
        target_kl=1e-7,
        critic_only=False,
        critic_opt=critic_opt,
    )
    assert stop_metrics["early_stopped"] is True
    _ = stats


def test_mappo_board_balance_loss_scaling() -> None:
    # 验证 inv/sqrt/none 棋盘均衡加权对头偏置梯度比例的精确控制（none 9:1, sqrt 3:1, inv 1:1）
    obs_1 = _make_synthetic_obs(24, 24, [[2, 2]], [[2, 3]])
    obs_9 = _make_synthetic_obs(
        24,
        24,
        [[2, 2], [2, 4], [2, 6], [4, 2], [4, 4], [4, 6], [6, 2], [6, 4], [6, 6]],
        [[2, 3]],
    )

    def _make_traj(obs_d: dict, n_ants: int, act_idx: int, rew: float) -> MAPPOTrajectory:
        return MAPPOTrajectory(
            obs=[obs_d],
            boards=[encode(obs_d)],
            privileged=[np.zeros((1, 11), dtype=np.float32)],
            actions=[np.full(n_ants, act_idx, dtype=np.int64)],
            action_probs=[np.full((n_ants, 5), 0.2, dtype=np.float32)],
            logp=[np.full(n_ants, math.log(0.2), dtype=np.float32)],
            action_values=[np.zeros((n_ants, 5), dtype=np.float32)],
            values=[0.0],
            rewards=[rew],
            memories=[np.zeros((1, 6, 24, 24), dtype=np.int8)],
            finished=True,
        )

    # 4 局均衡设计使得 20 只蚂蚁全局优势均值为 0，1-蚁(+10, N) 与 9-蚁(+10, E) 拥有完全相同的归一化优势 +1.0
    trajs = [
        _make_traj(obs_1, 1, 0, +10.0),
        _make_traj(obs_1, 1, 2, -10.0),
        _make_traj(obs_9, 9, 1, +10.0),
        _make_traj(obs_9, 9, 2, -10.0),
    ]

    ratios: dict[str, float] = {}
    for mode in ("none", "sqrt", "inv"):
        net = ContractWavefrontNet()
        with torch.no_grad():
            for p in net.parameters():
                p.zero_()
        ac = ActorCriticWithSeparateCritic(net, critic=CriticNet(in_channels=13, channels=8, privileged_dim=11))
        opt = torch.optim.SGD(ac.actor_parameters(), lr=1.0)
        before_bias = net.head.bias.detach().clone()
        update_mappo(
            ac,
            opt,
            trajs,
            RewardConfig(board_balance=mode),
            torch.device("cpu"),
            epochs=1,
            clip=0.2,
            entropy=0.0,
            minibatch=16,
        )
        delta_bias = (net.head.bias.detach() - before_bias).abs()
        # delta[1] 来自 9-蚁棋盘(E), delta[0] 来自 1-蚁棋盘(N)，因为 SGD lr=1 且其余参数为 0，步长精确反映梯度比
        ratios[mode] = float(delta_bias[1].item() / max(float(delta_bias[0].item()), 1e-12))

    assert math.isclose(ratios["none"], 9.0, rel_tol=1e-4)
    assert math.isclose(ratios["sqrt"], 3.0, rel_tol=1e-4)
    assert math.isclose(ratios["inv"], 1.0, rel_tol=1e-4)


# 4. EXP-100 管线编排工具自检：分桶配额、碎片打包零碰撞、CLI 参数解析
def test_exp100_pipeline_quotas_shard_merge_and_cli(tmp_path: Path) -> None:
    quotas = compute_bucket_quotas(250_000)
    assert len(quotas) == len(BUCKET_SHARES) == 6
    assert sum(q for _, q in quotas) == 250_000

    obs = _make_synthetic_obs(24, 24, [[2, 2]], [[2, 3]])
    s0 = tmp_path / "s0.jsonl.gz"
    s1 = tmp_path / "s1.jsonl.gz"
    _write_synthetic_jsonl_gz(s0, [(0, 0, 0, obs, "N", None), (2, 0, 0, obs, "E", None)])
    _write_synthetic_jsonl_gz(s1, [(0, 0, 0, obs, "S", None), (1, 1, 0, obs, "W", None)])

    merged = tmp_path / "packed.jsonl.gz"
    info = _merge_bucket_shards([s0, s1], merged)
    assert info["rows"] == 4
    with gzip.open(merged, "rt", encoding="utf-8") as f:
        hdr = json.loads(f.readline())
        eps = [json.loads(line)["k"][0] for line in f]
    assert "episode_offset" not in hdr
    # s0 最大 ep=2，s1 自动紧接从 ep=3 开始编号，打包为 [0, 2, 3, 4] 严格互不重叠
    assert eps == [0, 2, 3, 4]

    parsed = build_exp100_parser().parse_args(["--smoke", "--run-ppo", "--out-root", "runs/smoke_alias_check"])
    assert parsed.smoke is True
    assert parsed.run_ppo is True
    assert parsed.resume is False
    assert parsed.work_root == Path("runs/smoke_alias_check")
    parsed_resume = build_exp100_parser().parse_args(["--resume"])
    assert parsed_resume.resume is True

    from tb_baselines.train.mappo import _expand_map_specs

    map_dir = tmp_path / "proc_maps"
    map_dir.mkdir(parents=True, exist_ok=True)
    (map_dir / "manifest.json").write_text(json.dumps({"count": 1, "maps": []}), encoding="utf-8")
    (map_dir / "board_a.json").write_text(
        json.dumps({"rows": 24, "cols": 24, "players": 2, "water": [0, 576], "hills": [[1, 1], [13, 13]]}),
        encoding="utf-8",
    )
    expanded = _expand_map_specs(str(map_dir))
    assert expanded == [str(map_dir / "board_a.json")]


def test_export_recipe_accepts_mappo_list_history(tmp_path: Path) -> None:
    from tb_baselines.export import recipe

    run_dir = tmp_path / "ppo_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    weights = run_dir / "best.pt"
    weights.write_bytes(b"")
    # 模拟 mappo.py 写出的列表形态 history.json（由迭代统计字典构成的 JSON 列表）
    (run_dir / "history.json").write_text(
        json.dumps(
            [
                {"iter": 1, "warmup": True, "policy": 0.0, "value": 0.12},
                {"iter": 2, "warmup": False, "policy": -0.02, "value": 0.08, "anchor_kl": 0.001},
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
    repro = recipe(weights, ["--class", "micro", "--out", "models/exp101"])
    assert "tb_baselines.export" in repro


def test_bc_bounded_mp_batches_caps_inflight() -> None:
    class _TrackedResult:
        def __init__(self, tracker: _TrackedPool, payload):
            self._tracker = tracker
            self._payload = payload

        def get(self):
            self._tracker.in_flight -= 1
            return self._payload

    class _TrackedPool:
        def __init__(self):
            self.in_flight = 0
            self.max_seen = 0
            self.submitted: list = []

        def apply_async(self, fn, args):
            assert fn is bc._prepare_fork_batch_np
            chunk = args[0]
            self.in_flight += 1
            if self.in_flight > self.max_seen:
                self.max_seen = self.in_flight
            self.submitted.append(chunk[0])
            payload = (np.array([chunk[0]], dtype=np.int64), None)
            return _TrackedResult(self, payload)

    pool = _TrackedPool()
    chunks = [[i] for i in range(10)]
    results = list(bc._bounded_mp_batches(pool, chunks, max_in_flight=3))

    assert pool.max_seen == 3
    assert pool.in_flight == 0
    assert pool.submitted == list(range(10))
    assert len(results) == 10
    for idx, (t, m) in enumerate(results):
        assert isinstance(t, torch.Tensor)
        assert int(t.item()) == idx
        assert m is None

