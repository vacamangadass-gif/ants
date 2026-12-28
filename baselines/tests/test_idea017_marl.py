# IDEA-017 仲裁感知多智能体强化学习单元测试套件（零 Mock 真实契约与数学性质校验）。

from __future__ import annotations

import gzip
import itertools
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BASELINES_SRC = _REPO_ROOT / "baselines" / "src"
if str(_BASELINES_SRC) not in sys.path:
    sys.path.insert(0, str(_BASELINES_SRC))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tb_baselines import nets
from tb_baselines.dagger import InformationAlignmentGate
from tb_baselines.env import Env
from tb_baselines.export import classes
from tb_baselines.idea017_marl import (
    MISSING,
    Idea017MAPPORunner,
    RankingTrajectory,
    arbitrate_from_rankings,
    audit_exp101_history,
    board_topology_fingerprint,
    bootstrap_paired_ci,
    collect_exp172_paired_datasets,
    compute_legal_action_mask,
    decompose_exp170_m72,
    evaluate_blind_multiseed,
    evaluate_onnx_vs_opponent_cli,
    export_idea017_model,
    holm_bonferroni,
    load_board_entries,
    load_rows_with_wf_sidecar,
    load_wavefront_actor,
    plackett_luce_log_prob,
    sample_plackett_luce_rankings,
    select_best_val_checkpoint,
    split_heldout_val_and_blind,
    summarize_env_match_records,
    train_exp172_finetune_bc,
    train_idea017_rl,
    update_ranking_mappo,
)
from tb_baselines.planes import N_MOVES, N_PLANES, encode
from tb_baselines.train.mappo import ActorCriticWithSeparateCritic, RewardConfig, _AntIndex
from tools.run_idea017 import _check_exp173_gate, _resolve_asset, _run_rl_multiseed, build_parser


def _main_asset_root() -> Path:
    env_root = os.environ.get("ANTS_MAIN_ROOT")
    if env_root and Path(env_root).exists():
        return Path(env_root)
    host_root = Path("/home/host/project/ants")
    if host_root.exists():
        return host_root
    return _REPO_ROOT


def _make_dummy_wavefront_pt(path: Path) -> Path:
    spec = dict(classes()["micro"])
    spec.update({"arch": "res_trunk", "channels": 8, "blocks": 1})
    spec.pop("stride", None)
    model = nets.build(spec, memory="wavefront")
    with torch.no_grad():
        # 赋予各向异性的初始偏置，使测试蚂蚁主动离穴探索并在短回合内自然产生交战与仲裁冲突
        model.trunk.head.weight.zero_()
        model.trunk.head.bias.copy_(torch.tensor([1.0, 1.5, 0.5, 0.2, -3.0], dtype=torch.float32))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "trunk": model.state_dict(),
            "spec": spec,
            "memory": "wavefront",
            "class": "micro",
        },
        path,
    )
    return path


def test_plackett_luce_exact_normalization_and_masking() -> None:
    # 验证全排列 (k=5, 120 种) 与部分掩码支持集 (k=3, 6 种) 的 Plackett-Luce 分布概率之和严格为 1.0
    logits_full = torch.tensor([[1.4, -0.7, 0.3, 2.1, -1.2]], dtype=torch.float32)
    mask_full = torch.ones((1, 5), dtype=torch.bool)
    perms_5 = torch.tensor(list(itertools.permutations(range(5))), dtype=torch.int64)
    lps_5 = plackett_luce_log_prob(logits_full.expand(len(perms_5), -1), perms_5, mask_full.expand(len(perms_5), -1))
    assert math.isclose(float(torch.exp(lps_5).sum().item()), 1.0, rel_tol=1e-5, abs_tol=1e-5)

    logits_sub = torch.tensor([[0.8, -1e4, -0.4, -1e4, 1.1]], dtype=torch.float32, requires_grad=True)
    mask_sub = torch.tensor([[True, False, True, False, True]], dtype=torch.bool)
    legal_items = [0, 2, 4]
    illegal_tail = [1, 3]
    perms_3 = torch.tensor([list(p) + illegal_tail for p in itertools.permutations(legal_items)], dtype=torch.int64)
    lps_3 = plackett_luce_log_prob(logits_sub.expand(len(perms_3), -1), perms_3, mask_sub.expand(len(perms_3), -1))
    total_p = torch.exp(lps_3).sum()
    assert math.isclose(float(total_p.item()), 1.0, rel_tol=1e-5, abs_tol=1e-5)
    lps_3.sum().backward()
    assert logits_sub.grad is not None and torch.isfinite(logits_sub.grad).all()
    assert float(logits_sub.grad[0, 1].item()) == 0.0
    assert float(logits_sub.grad[0, 3].item()) == 0.0

    # 仅 STAY 合法 (k=1) 时应返回严格 0.0 对数概率与有限零梯度
    logits_k1 = torch.tensor([[-1e4, -1e4, -1e4, -1e4, 0.5]], dtype=torch.float32, requires_grad=True)
    mask_k1 = torch.tensor([[False, False, False, False, True]], dtype=torch.bool)
    r_k1 = torch.tensor([[4, 0, 1, 2, 3]], dtype=torch.int64)
    lp_k1 = plackett_luce_log_prob(logits_k1, r_k1, mask_k1)
    assert math.isclose(float(lp_k1.item()), 0.0, abs_tol=1e-6)
    lp_k1.sum().backward()
    assert torch.isfinite(logits_k1.grad).all()


def test_plackett_luce_gumbel_topk_empirical_frequency() -> None:
    torch.manual_seed(1234)
    logits = torch.tensor([[1.1, -1e4, -0.3, -1e4, 0.4]], dtype=torch.float32)
    mask = torch.tensor([[True, False, True, False, True]], dtype=torch.bool)
    n_samples = 24000
    r, lps = sample_plackett_luce_rankings(logits.expand(n_samples, -1), mask.expand(n_samples, -1))
    assert r.shape == (n_samples, 5)
    assert torch.isfinite(lps).all()

    r_np = r.numpy()
    counts: dict[tuple[int, ...], int] = {}
    for row in r_np:
        key = tuple(int(x) for x in row[:3])
        counts[key] = counts.get(key, 0) + 1
        assert set(row[3:]) == {1, 3}

    max_err = 0.0
    for perm in itertools.permutations([0, 2, 4]):
        rank_t = torch.tensor([list(perm) + [1, 3]], dtype=torch.int64)
        exact_p = float(torch.exp(plackett_luce_log_prob(logits, rank_t, mask)).item())
        emp_p = counts.get(perm, 0) / float(n_samples)
        max_err = max(max_err, abs(exact_p - emp_p))
    assert max_err < 0.015


def test_arbitrate_from_rankings_collision_free_and_exact_ratio() -> None:
    # 两只邻近己方蚂蚁同时优先向 (4, 5) 移动：验证仲裁后消除同格碰撞，且 PPO 比率在 theta==theta_old 时严格为 1.0
    obs = {
        "size": [12, 12],
        "mine": [[4, 4], [4, 6]],
        "ids": [1, 2],
        "foes": [],
        "food": [],
        "hills": [[1, 1, 0], [10, 10, 1]],
        "water": {"rle": [0, 144]},
        "vis": {"rle": [1, 144]},
    }
    board_np = encode(obs)
    board_t = torch.from_numpy(board_np)
    legal_grid = compute_legal_action_mask(board_t)

    # 构造原首选均指向 (4, 5) 的排序：蚂蚁 0 选 E(1), 次选 N(0); 蚂蚁 1 选 W(3), 次选 S(2)
    raw_logits = torch.zeros((1, 5, 12, 12), dtype=torch.float32)
    raw_logits[0, :, 4, 4] = torch.tensor([1.0, 3.0, 0.2, 0.1, -0.5])
    raw_logits[0, :, 4, 6] = torch.tensor([0.1, 0.2, 1.0, 2.0, -0.5])

    seat_stub = type("S", (), {"obs": obs})()
    rows = _AntIndex([seat_stub], [0])
    per_ant_raw = raw_logits[rows.board[: rows.n], :, rows.r[: rows.n], rows.c[: rows.n]]
    per_ant_legal = legal_grid[rows.board[: rows.n], :, rows.r[: rows.n], rows.c[: rows.n]]
    rankings = torch.tensor([[1, 0, 2, 3, 4], [3, 2, 0, 1, 4]], dtype=torch.int64)

    a_exec, a_prop = arbitrate_from_rankings(
        raw_logits,
        rankings,
        per_ant_legal,
        board_t,
        rows,
        rounds=3,
        stay_detour_bias=6.0,
    )
    assert list(a_prop) == [1, 3]
    # 蚂蚁 0 优先级 3.0 > 蚂蚁 1 优先级 2.0，因此蚂蚁 0 保持向 E(1) 移入 (4,5)，蚂蚁 1 退让至次选 S(2) 移入 (5,6)
    assert int(a_exec[0]) == 1
    assert int(a_exec[1]) == 2
    assert int(a_exec[1]) != int(a_prop[1])

    # 验证更新期严格在 rankings 上计算 Plackett-Luce 对数概率，与 a_exec 改写无关，theta==theta_old 时比率为 1.0
    spec = dict(classes()["micro"])
    spec.update({"arch": "res_trunk", "channels": 16, "blocks": 2})
    spec.pop("stride", None)
    actor = nets.build(spec, memory="wavefront")
    model = ActorCriticWithSeparateCritic(actor, privileged_dim=11, critic_channels=16)
    mem_np = np.zeros((1, 6, 12, 12), dtype=np.int8)
    with torch.no_grad():
        raw_out = model.forward_actor_raw(board_t, torch.from_numpy(mem_np))
        ant_logits = raw_out[0, :, torch.tensor([4, 4]), torch.tensor([4, 6])].T.float()
        ant_legal = legal_grid[0, :, torch.tensor([4, 4]), torch.tensor([4, 6])].T
        old_lp = plackett_luce_log_prob(ant_logits, rankings, ant_legal).cpu().numpy()

    traj = RankingTrajectory(
        obs=[obs],
        boards=[board_np],
        privileged=[np.zeros((1, 11), dtype=np.float32)],
        rankings=[rankings.numpy()],
        legal_masks=[ant_legal.numpy()],
        logp=[old_lp],
        exec_actions=[a_exec],
        prop_actions=[a_prop],
        values=[0.1],
        rewards=[1.0],
        memories=[mem_np],
        finished=True,
        bootstrap_value=0.0,
    )
    a_opt = torch.optim.AdamW(list(model.actor_parameters()), lr=1e-3)
    c_opt = torch.optim.AdamW(list(model.critic_parameters()), lr=1e-3)
    upd = update_ranking_mappo(
        model,
        a_opt,
        c_opt,
        [traj],
        RewardConfig(),
        torch.device("cpu"),
        policy_space="plackett_luce_arbitrated",
        epochs=1,
        minibatch=1,
    )
    assert math.isfinite(upd["policy"])
    assert math.isfinite(upd["value"])
    assert upd["approx_kl"] < 1e-3


def test_topology_fingerprint_d4_torus_invariance_and_splits() -> None:
    grid = np.zeros((24, 24), dtype=np.int64)
    grid[3:6, 8:10] = 1
    grid[15:18, 20:22] = 1

    def _to_rle(arr: np.ndarray) -> list[int]:
        flat = arr.ravel().tolist()
        out = []
        cur, cnt = flat[0], 1
        for v in flat[1:]:
            if v == cur:
                cnt += 1
            else:
                out.extend([int(cur), cnt])
                cur, cnt = v, 1
        out.extend([int(cur), cnt])
        return out

    hills = [[2, 2, 0], [14, 14, 1]]
    b0 = {"rows": 24, "cols": 24, "players": 2, "water": {"rle": _to_rle(grid)}, "hills": hills}
    # 环面平移 (7, 11) + 旋转 90 度应产生完全相同的拓扑指纹
    rolled = np.roll(np.rot90(grid, 1), shift=(7, 11), axis=(0, 1))
    hills_rot = [[((23 - c) + 7) % 24, (r + 11) % 24, o] for r, c, o in hills]
    b1 = {"rows": 24, "cols": 24, "players": 2, "water": {"rle": _to_rle(rolled)}, "hills": hills_rot}
    assert board_topology_fingerprint(b0) == board_topology_fingerprint(b1)

    asset_root = _main_asset_root()
    live_dir = asset_root / "runs/eval_repro_audit/live_season_maps"
    proc_dir = asset_root / "data/proc_maps_60"
    ood_dir = asset_root / "runs/eval_repro_audit/ood_maps"
    if live_dir.exists() and proc_dir.exists():
        splits = split_heldout_val_and_blind(live_dir, proc_dir=proc_dir, ood_dir=ood_dir if ood_dir.exists() else None)
        val_h = {b.topo_hash for b in splits["val"]}
        blind_h = {b.topo_hash for b in splits["blind"]}
        train_h = {b.topo_hash for b in load_board_entries(proc_dir)}
        assert len(splits["val"]) >= 20
        assert len(splits["blind"]) >= 20
        assert train_h.isdisjoint(val_h)
        assert train_h.isdisjoint(blind_h)
        assert val_h.isdisjoint(blind_h)


def _synthetic_exp170_summary(rank_pct_val: float, coll_rate: float, flip_rate: float) -> dict:
    recs = []
    for idx in range(8):
        mid = f"map_{idx}"
        fam = "cave" if idx % 2 == 0 else "maze"
        rp = rank_pct_val / 100.0
        all_ord = 1000
        coll = int(round(coll_rate * all_ord))
        flips = int(round(flip_rate * all_ord))
        recs.append({
            "map_id": mid,
            "players": 2,
            "hills_per_seat": 1,
            "terrain": fam,
            "seed": 100 + idx,
            "focal_seat": 0,
            "rot": 0,
            "turns": 400,
            "max_turns": 1000,
            "reason": "lone_survivor",
            "rank": 1 if rp > 0.5 else 2,
            "rank_pct": rp,
            "win": rp > 0.5,
            "draw": abs(rp - 0.5) < 1e-6,
            "loss": rp < 0.5,
            "score": 3 if rp > 0.5 else 0,
            "opp_mean_score": 0 if rp > 0.5 else 3,
            "active_hill_razes": 1 if rp > 0.5 else 0,
            "lone_survivor_credits": 0,
            "combat_kills": MISSING,
            "combat_deaths": MISSING,
            "all_orders": all_ord,
            "hold_orders": 40,
            "blocked_orders": 0,
            "on_own_hill_steps": 20,
            "on_own_hill_hold": 0,
            "raw_illegal_orders": 0,
            "prop_vs_arb_flips": flips,
            "detour_flips": flips,
            "yield_stay_flips": 0,
            "exec_vs_prop_flips": flips,
            "friendly_coll_ants": coll,
            "friendly_coll_cells": coll // 2,
            "osc2_steps": 50,
            "osc2_elig": 800,
            "idle3_steps": 10,
            "idle3_elig": 800,
            "score_at_500": MISSING,
            "leader_at_500": MISSING,
            "late_all_orders": MISSING,
            "late_hold_orders": MISSING,
            "late_coll_ants": MISSING,
            "late_osc2_steps": MISSING,
            "late_osc2_elig": MISSING,
        })
    return summarize_env_match_records(recs)


def test_exp170_m72_decomposition_and_trigger_verdict() -> None:
    # 情况 A：仲裁开启带来 +15 pp 主效应且无仲裁时碰撞升高 -> trigger_exp173 必须为 True
    runs_pos = {}
    for samp in ("softmax", "argmax"):
        for arb in (False, True):
            for bmode in ("uncal", "cal"):
                for hz in (500, 1000):
                    rp = 65.0 if arb else 50.0
                    coll = 0.0002 if arb else 0.0040
                    runs_pos[("exp100_k4", samp, arb, bmode, hz)] = _synthetic_exp170_summary(rp, coll, 0.025 if arb else 0.0)
    res_pos = decompose_exp170_m72(runs_pos, ["exp100_k4"])
    assert res_pos["trigger_exp173"] is True
    assert math.isclose(
        res_pos["m72_decomposition"]["exp100_k4"]["main_effects"]["arbitration_on_minus_off"]["weighted_rank_delta_pp"],
        15.0,
        abs_tol=1e-4,
    )

    # 情况 B：差距全部由视界与偏置解释，仲裁主效应为 0 -> trigger_exp173 必须为 False
    runs_neg = {}
    for samp in ("softmax", "argmax"):
        for arb in (False, True):
            for bmode in ("uncal", "cal"):
                for hz in (500, 1000):
                    rp = 50.0 + (10.0 if hz == 1000 else 0.0) + (5.0 if bmode == "cal" else 0.0)
                    runs_neg[("exp100_k4", samp, arb, bmode, hz)] = _synthetic_exp170_summary(rp, 0.0003, 0.002 if arb else 0.0)
    res_neg = decompose_exp170_m72(runs_neg, ["exp100_k4"])
    assert res_neg["trigger_exp173"] is False


def test_exp171_history_and_val_selection_guardrail() -> None:
    hist_path = _main_asset_root() / "runs/exp101/history.json"
    if hist_path.exists():
        audit = audit_exp101_history(hist_path)
        assert audit["total_iters"] == 33
        assert audit["ppo_iters"] == 30
        assert audit["total_ppo_episodes"] == 42
        assert audit["best_train_return_iter"] == 13
        assert audit["final_iter"] == 33

    # 验证 select_best_val_checkpoint 优先选择满足 HOLD<=8% 护栏的最高验证分检查点
    cands = [
        {"iter": 5, "val_eval": {"weighted_rank_pct": 92.0, "overall": {"hold_rate": 0.12, "on_own_hill_hold_rate": 0.01, "mean_score": 3.0, "friendly_collision_rate": 0.001}}},
        {"iter": 10, "val_eval": {"weighted_rank_pct": 85.0, "overall": {"hold_rate": 0.04, "on_own_hill_hold_rate": 0.00, "mean_score": 2.5, "friendly_collision_rate": 0.001}}},
        {"iter": 15, "val_eval": {"weighted_rank_pct": 88.0, "overall": {"hold_rate": 0.05, "on_own_hill_hold_rate": 0.00, "mean_score": 2.8, "friendly_collision_rate": 0.001}}},
    ]
    picked = select_best_val_checkpoint(cands)
    assert picked["iter"] == 15


def test_exp172_matched_collection_and_causal_bc(tmp_path: Path) -> None:
    pt = _make_dummy_wavefront_pt(tmp_path / "init.pt")
    tiny_map = str(_REPO_ROOT / "maps" / "basic-tiny-2p.json")
    data_out = tmp_path / "exp172_data"
    summary = collect_exp172_paired_datasets(
        pt,
        maps=[tiny_map],
        out_dir=data_out,
        dev=torch.device("cpu"),
        stay_logit_bias=-0.75,
        max_turns=60,
        target_rows=6,
        waves=2,
        matches_per_wave=2,
        seed=42,
    )
    assert summary["matched_steps"] > 0
    tgt_path = Path(summary["targeted_path"])
    rnd_path = Path(summary["random_path"])
    assert tgt_path.exists() and rnd_path.exists()

    tgt_rows = load_rows_with_wf_sidecar(tgt_path)
    rnd_rows = load_rows_with_wf_sidecar(rnd_path)
    assert len(tgt_rows) == len(rnd_rows) == summary["matched_steps"]
    assert tgt_rows.wavefront_mem_zlib is not None and len(tgt_rows.wavefront_mem_zlib) == len(tgt_rows)

    # 检验写出的每一行严格符合 InformationAlignmentGate 白名单（无未来动作或特权键）
    with gzip.open(tgt_path, "rt", encoding="utf-8") as f:
        f.readline()
        for line in f:
            row = json.loads(line)
            assert set(row["o"].keys()) == InformationAlignmentGate.ALLOWED_OBS_KEYS
            assert set(row["m"].keys()) <= InformationAlignmentGate.ALLOWED_MEM_KEYS

    bc_res = train_exp172_finetune_bc(
        tgt_path,
        init_weights_path=pt,
        out_dir=tmp_path / "exp172_bc",
        dev=torch.device("cpu"),
        epochs=1,
        batch_size=4,
        seed=7,
    )
    assert Path(bc_res["best_pt"]).exists()
    assert math.isfinite(bc_res["epochs"][0]["train_loss"])


def test_exp173_gate_and_end_to_end_rl_smoke(tmp_path: Path) -> None:
    rep_false = tmp_path / "exp170_m72_report.json"
    rep_false.write_text(json.dumps({"trigger_exp173": False, "trigger_exp173_verdict": "NO_TRIGGER"}), encoding="utf-8")
    with pytest.raises(SystemExit):
        _check_exp173_gate(rep_false, override_gate=False)
    assert _check_exp173_gate(rep_false, override_gate=True)["triggered"] is True

    rep_true = tmp_path / "exp170_true.json"
    rep_true.write_text(json.dumps({"trigger_exp173": True, "trigger_exp173_verdict": "TRIGGER"}), encoding="utf-8")
    assert _check_exp173_gate(rep_true, override_gate=False)["triggered"] is True

    # 端到端 CPU 冒烟：Plackett-Luce 排序空间仲裁感知 PPO + 验证选优检查点导出
    pt = _make_dummy_wavefront_pt(tmp_path / "init.pt")
    tiny_map_path = _REPO_ROOT / "maps" / "basic-tiny-2p.json"
    val_boards = load_board_entries(tiny_map_path.parent)[:1]
    rl_out = tmp_path / "rl_smoke"
    res = train_idea017_rl(
        init_weights=pt,
        maps_spec=str(tiny_map_path),
        val_boards=val_boards,
        out_dir=rl_out,
        dev=torch.device("cpu"),
        policy_space="plackett_luce_arbitrated",
        opponent_specs=["anchor"],
        val_opponent_weights=pt,
        critic_warmup_iters=1,
        iters=1,
        rollout=4,
        waves=1,
        matches_per_wave=1,
        max_turns=12,
        epochs=1,
        minibatch=2,
        val_interval=1,
        seed=11,
    )
    assert Path(res["best_val_match_pt"]).exists()
    assert Path(res["best_train_return_pt"]).exists()
    assert Path(res["latest_pt"]).exists()
    assert (rl_out / "history.json").exists()
    assert len(res["history"]) == 2
    assert math.isfinite(res["history"][1]["policy"])
    assert math.isfinite(res["history"][1]["value"])

    # 验证 tools/run_idea017.py 参数解析覆盖全部 Stage 1 & Stage 2 子命令
    parser = build_parser()
    for sub_cmd in ("exp170", "exp171", "exp172-collect", "exp172-train", "exp173-train", "exp174-train", "stage1"):
        parsed = parser.parse_args([sub_cmd])
        assert parsed.cmd == sub_cmd


def test_bootstrap_holm_and_missing_marker() -> None:
    empty_ci = bootstrap_paired_ci([])
    assert empty_ci["mean"] == MISSING
    assert empty_ci["ci95"] == [MISSING, MISSING]

    ci = bootstrap_paired_ci([2.0, 3.0, 4.0, 5.0, 6.0], n_boot=500, seed=1)
    assert ci["ci95"][0] > 0.0
    assert holm_bonferroni([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]


def test_onnx_cli_eval_and_portable_root(tmp_path: Path) -> None:
    # 验证可移植路径解析与真实 tinybrains <match> ONNX 评估流水线（缺省字段如实标记为 "缺失"）
    tiny_map = _resolve_asset("maps/basic-tiny-2p.json")
    assert tiny_map.exists()
    pt = _make_dummy_wavefront_pt(tmp_path / "m.pt")
    m_dir = tmp_path / "onnx_model"
    export_idea017_model(pt, m_dir, stay_logit_bias=-0.75, method="test_onnx_cli")
    assert (m_dir / "model.onnx").exists()
    assert (m_dir / "manifest.json").exists()

    boards = [b for b in load_board_entries(tiny_map.parent) if b.players == 2][:1]
    res = evaluate_onnx_vs_opponent_cli(
        m_dir,
        [m_dir],
        boards,
        tmp_path / "cli_work",
        max_turns=8,
        seed_base=20269900,
        flips_2p=(0, 1),
        workers=1,
    )
    assert res["overall"]["matches"] == 2
    assert res["overall"]["prop_vs_arb_flip_rate"] == MISSING
    assert isinstance(res["overall"]["hold_rate"], float)
    assert isinstance(res["overall"]["combat_kills"], float)


def test_rl_multiseed_single_bias_consistency_across_val_blind_and_onnx(tmp_path: Path) -> None:
    # 回归测试（#56）：train_stay_logit_bias=-0.75, eval_stay_logit_bias=-0.75 时，
    # train_idea017_rl 验证加载、_run_rl_multiseed 盲测调用与 export_idea017_model 导出 ONNX 的候选策略 logits 必须严格一致
    from types import SimpleNamespace

    pt = _make_dummy_wavefront_pt(tmp_path / "init.pt")
    tiny_src = json.loads((_REPO_ROOT / "maps" / "basic-tiny-2p.json").read_text(encoding="utf-8"))
    proc_dir = tmp_path / "proc"
    live_dir = tmp_path / "live"
    ood_dir = tmp_path / "ood"
    proc_dir.mkdir()
    live_dir.mkdir()
    ood_dir.mkdir()

    # 构造拓扑互不相同的 train / val / blind 三分棋盘（满足 +12,+12 平移对称且 RLE 长度=576）
    (proc_dir / "small-open-2p-1h.json").write_text(json.dumps(tiny_src), encoding="utf-8")
    live_map_a = dict(tiny_src)
    live_map_a["id"] = "tiny-cave-2p-1h"
    live_map_a["water"] = [0, 576]
    (live_dir / "tiny-cave-2p-1h.json").write_text(json.dumps(live_map_a), encoding="utf-8")
    live_map_b = dict(tiny_src)
    live_map_b["id"] = "tiny-maze-2p-1h"
    live_map_b["water"] = [1, 2, 0, 298, 1, 2, 0, 274]
    (live_dir / "tiny-maze-2p-1h.json").write_text(json.dumps(live_map_b), encoding="utf-8")

    out_dir = tmp_path / "rl_run"
    models_out = tmp_path / "models_out"
    args = SimpleNamespace(
        out_dir=out_dir,
        init_pt=pt,
        proc_maps=proc_dir,
        live_maps=live_dir,
        ood_maps=ood_dir,
        models_root=tmp_path,
        models_out_root=models_out,
        cpu=True,
        opponents="anchor",
        seeds="11",
        train_stay_logit_bias=-0.75,
        eval_stay_logit_bias=-0.75,
        critic_warmup_iters=0,
        iters=1,
        rollout=4,
        waves=1,
        matches_per_wave=1,
        max_turns=6,
        epochs=1,
        minibatch=2,
        lr=0.0,
        critic_lr=0.0,
        kl_coef=0.0,
        target_kl=0.0,
        val_interval=1,
        export_models=True,
        seed=20261227,
    )
    rep = _run_rl_multiseed(args, policy_space="plackett_luce_arbitrated", exp_tag="exp173")
    best_val_pt = out_dir / "exp173_s11" / "best_val_match.pt"
    assert best_val_pt.exists()

    # 1) 验证 train_stay_logit_bias=-0.75 已烘焙入 best_val_match.pt，且相对偏置 0.0 与基线加载 -0.75 严格等价
    ref_actor, _ = load_wavefront_actor(pt, torch.device("cpu"), stay_logit_bias=-0.75, arbitrate_rounds=3, stay_detour_bias=6.0)
    val_actor, _ = load_wavefront_actor(best_val_pt, torch.device("cpu"), stay_logit_bias=0.0, arbitrate_rounds=3, stay_detour_bias=6.0)
    dbl_actor, _ = load_wavefront_actor(best_val_pt, torch.device("cpu"), stay_logit_bias=-0.75, arbitrate_rounds=3, stay_detour_bias=6.0)

    h, w = int(tiny_src["rows"]), int(tiny_src["cols"])
    board = torch.zeros((1, N_PLANES, h, w), dtype=torch.int8)
    board[0, 6] = 1
    board[0, 0, 5, 5] = 1
    mem = torch.zeros((1, 6, h, w), dtype=torch.int8)
    with torch.no_grad():
        ref_logits, _ = ref_actor(board, mem)
        val_logits, _ = val_actor(board, mem)
        dbl_logits, _ = dbl_actor(board, mem)
    assert torch.allclose(ref_logits, val_logits, atol=1e-5)
    assert float((val_logits[0, 4, 5, 5] - dbl_logits[0, 4, 5, 5]).item()) > 0.7

    # 2) 验证 export_idea017_model 导出的 ONNX 推理输出与上述验证 logits 严格一致
    onnx_dir = models_out / "idea017_exp173_s11"
    sess = ort.InferenceSession(str(onnx_dir / "model.onnx"), providers=["CPUExecutionProvider"])
    ort_logits, _ = sess.run(None, {"board": board.numpy(), "memory_in": mem.numpy()})
    assert np.allclose(ort_logits, val_logits.numpy(), atol=1e-4)

    # 3) 验证 _run_rl_multiseed 产生的盲测结果与 rel_eval_bias=0.0 的 evaluate_blind_multiseed 严格一致
    blind_boards = split_heldout_val_and_blind(live_dir, proc_dir=proc_dir, ood_dir=ood_dir)["blind"]
    expected_blind = evaluate_blind_multiseed(
        [(11, best_val_pt)],
        baseline_weights_path=pt,
        blind_boards=blind_boards,
        dev=torch.device("cpu"),
        cand_stay_logit_bias=0.0,
        base_stay_logit_bias=-0.75,
        max_turns=6,
        seed_base=args.seed + 9000,
    )
    assert rep["blind_eval"]["per_seed"]["11"]["overall"] == expected_blind["per_seed"]["11"]["overall"]
    assert rep["blind_eval"]["candidate_weighted_rank_pct_mean"] == expected_blind["candidate_weighted_rank_pct_mean"]


def test_categorical_raw_padded_minibatch_finite_and_trainable(tmp_path: Path) -> None:
    # 回归测试（#104）：验证 categorical_raw 在 _bucket 填充行（mask=0）下不出现 -inf*0=NaN，且训练更新后损失与权重保持有限
    pt = _make_dummy_wavefront_pt(tmp_path / "cat_init.pt")
    actor, _ = load_wavefront_actor(pt, torch.device("cpu"), stay_logit_bias=-0.75)
    for p in actor.parameters():
        p.requires_grad_(True)
    actor.train()
    anchor, _ = load_wavefront_actor(pt, torch.device("cpu"), stay_logit_bias=-0.75)
    model = ActorCriticWithSeparateCritic(actor, privileged_dim=11, critic_channels=40)
    a_opt = torch.optim.AdamW(list(model.actor_parameters()), lr=1e-3)
    c_opt = torch.optim.AdamW(list(model.critic_parameters()), lr=1e-3)

    h, w = 24, 24
    board = np.zeros((1, N_PLANES, h, w), dtype=np.int8)
    board[0, 6] = 1
    mine = [[5, 5], [5, 8], [8, 5]]  # 3 蚁 < 256，强制触发 _bucket 填充 253 行
    for r, c in mine:
        board[0, 0, r, c] = 1
    mem_np = np.zeros((1, 6, h, w), dtype=np.int8)
    priv_np = np.zeros((1, 11), dtype=np.float32)

    board_t = torch.from_numpy(board)
    mem_t = torch.from_numpy(mem_np)
    with torch.no_grad():
        logits = model.forward_actor_raw(board_t, mem_t)
        per_ant = logits[0, :, [5, 5, 8], [5, 8, 5]].T.float()
        legal = compute_legal_action_mask(board_t)[0, :, [5, 5, 8], [5, 8, 5]].T
        masked_cat = torch.where(legal, per_ant, torch.full_like(per_ant, -float("inf")))
        logp_all = torch.log_softmax(masked_cat, dim=-1)
        picks = np.array([0, 1, 4], dtype=np.int64)
        old_lp = logp_all.numpy()[np.arange(3), picks].astype(np.float32)

    rankings = np.tile(np.array([0, 1, 2, 3, 4], dtype=np.int64), (3, 1))
    for i, pk in enumerate(picks):
        if pk != 0:
            rankings[i, pk] = 0
            rankings[i, 0] = pk

    traj = RankingTrajectory(
        obs=[{"size": [h, w], "mine": mine}],
        boards=[board],
        privileged=[priv_np],
        exec_actions=[picks],
        prop_actions=[picks],
        rankings=[rankings],
        legal_masks=[legal.numpy()],
        logp=[old_lp],
        values=[0.2],
        rewards=[1.0],
        memories=[mem_np],
        finished=True,
        bootstrap_value=0.0,
    )
    upd = update_ranking_mappo(
        model,
        a_opt,
        c_opt,
        [traj],
        RewardConfig(),
        torch.device("cpu"),
        policy_space="categorical_raw",
        epochs=2,
        minibatch=1,
        anchor_model=anchor,
        kl_coef=0.05,
        target_kl=0.5,
    )
    assert math.isfinite(upd["policy"])
    assert math.isfinite(upd["value"])
    assert math.isfinite(upd["anchor_kl"])
    assert math.isfinite(upd["joint_kl"])
    for name, p in model.named_parameters():
        assert torch.isfinite(p).all(), f"参数 {name} 出现非有限值"

    # 端到端 CPU 冒烟：覆盖 EXP-174 categorical_raw 的 warmup + PPO 迭代与保存检查点有限性
    tiny_map_path = _REPO_ROOT / "maps" / "basic-tiny-2p.json"
    val_boards = load_board_entries(tiny_map_path.parent)[:1]
    rl_out = tmp_path / "cat_raw_smoke"
    res = train_idea017_rl(
        init_weights=pt,
        maps_spec=str(tiny_map_path),
        val_boards=val_boards,
        out_dir=rl_out,
        dev=torch.device("cpu"),
        policy_space="categorical_raw",
        opponent_specs=["anchor"],
        val_opponent_weights=pt,
        critic_warmup_iters=1,
        iters=2,
        rollout=4,
        waves=1,
        matches_per_wave=1,
        max_turns=12,
        epochs=1,
        minibatch=2,
        val_interval=1,
        seed=23,
    )
    assert len(res["history"]) == 3
    for h_rec in res["history"][1:]:
        assert math.isfinite(h_rec["policy"])
        assert math.isfinite(h_rec["value"])
        assert math.isfinite(h_rec["anchor_kl"])
    ckpt_saved = torch.load(res["best_val_match_pt"], map_location="cpu", weights_only=True)
    for k_t, t_val in ckpt_saved["trunk"].items():
        assert torch.isfinite(t_val).all(), f"保存权重 {k_t} 出现非有限值"
