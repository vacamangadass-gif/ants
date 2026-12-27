# IDEA-019 多任务辅助学习与世界状态预测完整单元与集成测试套件。

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_BASELINES_SRC = _REPO_ROOT / "baselines" / "src"
if str(_BASELINES_SRC) not in sys.path:
    sys.path.insert(0, str(_BASELINES_SRC))

from tb_baselines import nets, planes
from tb_baselines.idea019_auxworld import (
    AUX_HEAD_METADATA,
    AUX_HEAD_NAMES,
    EXP100_CAL_BYTES,
    EXP100_CAL_NODES,
    EXP100_CAL_PARAMS,
    EXPECTED_ENGINE_DIGEST,
    AuxWorldModelWrapper,
    StatefulONNXOpponent,
    analyze_combat_and_siege_metrics,
    audit_auxiliary_dataset,
    bootstrap_paired_ci,
    compute_aux_loss,
    compute_binary_calibration_metrics,
    decode_replay_frames,
    extract_episode_aux_records,
    holm_bonferroni,
    load_exp100_cal_policy,
    resolve_asset_path,
    resolve_dist_dir,
    resolve_registry_path,
    verify_stripped_export,
)
from tools import run_idea019


def _resolve_main_asset(rel: str) -> Path:
    return resolve_asset_path(rel, work_root=_REPO_ROOT)


def test_t04_active_raze_vs_lone_survivor_tail_separation_real_replays() -> None:
    r_2h = _resolve_main_asset(
        "runs/exp101/live76_cal_vs_100arb_replays/h2h-2p-smallwide-cave-2p-2h-exp101_cal-vs-exp100_arb-f1.json"
    )
    r_1h = _resolve_main_asset(
        "runs/exp101/live76_cal_vs_100arb_replays/h2h-2p-smallwide-cave-2p-1h-exp100_cal-vs-exp100_arb-f1.json"
    )
    dist_dir = resolve_dist_dir(work_root=_REPO_ROOT)
    decoded = list(decode_replay_frames([r_2h, r_1h], dist_dir=dist_dir, batch_size=2))
    assert len(decoded) == 2

    # 2h lone_survivor: 1 主动踩穴 + 1 孤存尾账
    _, rep_2h, frames_2h = decoded[0]
    assert rep_2h["reason"] == "lone_survivor"
    recs_2h, st_2h = extract_episode_aux_records(rep_2h, frames_2h, ep_id=10)
    assert st_2h["t04_active_razes"] == 1
    assert st_2h["excluded_tail_credits"] == 1
    assert st_2h["raze32_false_positive_flips"] > 0
    assert len(recs_2h) > 0

    m_2h = analyze_combat_and_siege_metrics(rep_2h, frames_2h)
    assert sum(s["m11_active_hill_razes"] for s in m_2h["seats"]) == 1
    assert sum(s["m14_tail_credits"] for s in m_2h["seats"]) == 1

    # 1h lone_survivor: 0 主动踩穴 + 1 孤存尾账，raze_32 必须严格全零
    _, rep_1h, frames_1h = decoded[1]
    assert rep_1h["reason"] == "lone_survivor"
    recs_1h, st_1h = extract_episode_aux_records(rep_1h, frames_1h, ep_id=11)
    assert st_1h["t04_active_razes"] == 0
    assert st_1h["excluded_tail_credits"] == 1
    assert st_1h["raze32_pos"] == 0
    assert st_1h["raze32_false_positive_flips"] > 0
    assert all(val == 0 for r in recs_1h for val in r["aux"]["raze_32"])


def test_zero_future_leakage_into_board_and_memory_in() -> None:
    r_4p = _resolve_main_asset(
        "runs/exp101/live76_cal_vs_100arb_replays/live-4p-large-cave-4p-2h-t0-exp100_cal.json"
    )
    dist_dir = resolve_dist_dir(work_root=_REPO_ROOT)
    _, rep, frames = next(decode_replay_frames([r_4p], dist_dir=dist_dir, batch_size=1))

    t_pivot = min(15, len(frames) - 3)
    mutated_frames = copy.deepcopy(frames)
    rep_mut = copy.deepcopy(rep)
    players = int(rep["map"]["players"])
    # 篡改 t_pivot 之后的全部帧与动作增量：清空后续存活蚂蚁并在 t_pivot+1 伪造主动破穴
    for k in range(t_pivot + 1, len(mutated_frames)):
        mutated_frames[k]["ants"] = []
        mutated_frames[k]["deaths"] = []
        mutated_frames[k]["razed"] = []
        if k < len(rep_mut["deltas"]):
            rep_mut["deltas"][k]["a"] = [""] * players
    if frames[t_pivot]["ants"]:
        sample_ant = frames[t_pivot]["ants"][0]
        mutated_frames[t_pivot + 1]["ants"] = [list(sample_ant)]
        mutated_frames[t_pivot + 1]["razed"] = [[sample_ant[0], sample_ant[1], (sample_ant[2] + 1) % players, sample_ant[2]]]
        if t_pivot + 1 < len(rep_mut["deltas"]):
            acts_mut = [""] * players
            acts_mut[int(sample_ant[2])] = "-"
            rep_mut["deltas"][t_pivot + 1]["a"] = acts_mut

    recs_orig, _ = extract_episode_aux_records(rep, frames, ep_id=0, include_observations=True)
    recs_mut, _ = extract_episode_aux_records(rep_mut, mutated_frames, ep_id=0, include_observations=True)

    # 在 t <= t_pivot 的全部回合内，board 与 where 记忆及因果 wavefront 记忆必须逐比特相同
    wf_model = nets.GeodesicWavefrontMemory(
        nets.PerBlockResTrunk(channels=8, blocks=1, planes=13),
        k_steps=8,
        arbitrate_rounds=3,
    ).eval()

    by_key_orig = {tuple(r["k"]): r for r in recs_orig if r["k"][2] <= t_pivot}
    by_key_mut = {tuple(r["k"]): r for r in recs_mut if r["k"][2] <= t_pivot}
    assert set(by_key_orig.keys()) == set(by_key_mut.keys())

    for key, r0 in by_key_orig.items():
        r1 = by_key_mut[key]
        assert np.array_equal(planes.encode(r0["o"]), planes.encode(r1["o"]))
        assert r0["m"] == r1["m"]
        h, w = r0["o"]["size"]
        m_prev = torch.zeros((1, 6, h, w), dtype=torch.int8)
        m_next_0 = wf_model.step_memory_i8(torch.from_numpy(planes.encode(r0["o"])), m_prev)
        m_next_1 = wf_model.step_memory_i8(torch.from_numpy(planes.encode(r1["o"])), m_prev)
        assert torch.equal(m_next_0, m_next_1)

    # 确认未来篡改确实仅作用于未来标签而非输入
    raze_orig_pivot = [r["aux"]["raze_32"] for r in recs_orig if r["k"][2] == t_pivot]
    raze_mut_pivot = [r["aux"]["raze_32"] for r in recs_mut if r["k"][2] == t_pivot]
    assert raze_orig_pivot != raze_mut_pivot


def test_episode_grouped_split_zero_leakage_and_multifaction_control_masking() -> None:
    r_2p = _resolve_main_asset(
        "runs/exp101/live76_cal_vs_100arb_replays/h2h-2p-smallwide-cave-2p-2h-exp101_cal-vs-exp100_arb-f1.json"
    )
    r_4p = _resolve_main_asset(
        "runs/exp101/live76_cal_vs_100arb_replays/live-4p-large-cave-4p-2h-t0-exp100_cal.json"
    )
    r_6p = _resolve_main_asset(
        "runs/exp101/live76_cal_vs_100arb_replays/live-6p-medium-mazeb-6p-2h-t0-exp100_arb.json"
    )
    dist_dir = resolve_dist_dir(work_root=_REPO_ROOT)

    all_recs = []
    all_stats = []
    for ep_idx, (_, rep, frames) in enumerate(decode_replay_frames([r_2p, r_4p, r_6p], dist_dir=dist_dir, batch_size=3)):
        recs, st = extract_episode_aux_records(rep, frames, ep_id=ep_idx, include_observations=False)
        all_recs.extend(recs)
        all_stats.append(st)

    audit = audit_auxiliary_dataset(all_recs, all_stats, holdout=0.33, seed=20261227)
    split_info = audit["episode_split_audit"]
    assert split_info["zero_train_val_leakage"] is True
    assert split_info["episode_overlap_count"] == 0
    assert split_info["train_episodes"] >= 1 and split_info["val_episodes"] >= 1
    assert AUX_HEAD_METADATA["multifaction_8"]["study_control"] == "representation_only_study_control"

    for rec in all_recs:
        ax = rec["aux"]
        if rec["players"] == 2:
            assert all(m == 0 for m in ax["mf_mask_8"])
        else:
            assert all(m == 1 for m in ax["mf_mask_8"])
        for c8, kd_pos, kd_mask in zip(ax["combat_contact_8"], ax["combat_kd_pos_8"], ax["combat_kd_mask_8"]):
            assert kd_mask == c8
            if c8 == 0:
                assert kd_pos == 0


def test_aux_world_model_wrapper_features_active_ant_mask_and_m70_math() -> None:
    torch.manual_seed(42)
    policy = nets.build({"arch": "res_trunk", "channels": 16, "blocks": 2, "dilate": True}, memory="wavefront")
    wrapper = AuxWorldModelWrapper(policy, active_heads=AUX_HEAD_NAMES)
    wrapper.eval()

    board = torch.zeros((2, 7, 24, 24), dtype=torch.int8)
    board[:, 6, 2:10, 2:10] = 1
    board[0, 0, 4, 4] = 1
    board[1, 0, 6, 7] = 1
    mem_in = torch.zeros((2, 6, 24, 24), dtype=torch.int8)

    with torch.no_grad():
        p_wrap = wrapper(board, mem_in)
        p_aux, mem_aux, aux_dict = wrapper.forward_aux(board, mem_in, arbitrate=True)
        p_strip = wrapper.strip_for_export()(board, mem_in)

    assert torch.equal(p_wrap[0], p_strip[0])
    assert torch.equal(p_wrap[1], p_strip[1])
    assert float((p_aux - p_strip[0]).abs().max().item()) == 0.0
    assert torch.equal(mem_aux, p_strip[1])
    assert set(aux_dict.keys()) == set(AUX_HEAD_NAMES)

    # 验证辅助头梯度仅来自活跃己方蚂蚁格，非蚂蚁背景格变化不改变辅助损失
    b_idx = torch.tensor([0, 1], dtype=torch.long)
    r_idx = torch.tensor([4, 6], dtype=torch.long)
    c_idx = torch.tensor([4, 7], dtype=torch.long)
    tgt = torch.tensor([[1.0, 1.0, 0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=torch.float32)
    msk = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 0.0, 1.0, 0.0, 0.0]], dtype=torch.float32)
    w_ant = torch.ones(2, dtype=torch.float32)

    base_map = {k: torch.zeros((2, v["channels"], 24, 24), dtype=torch.float32, requires_grad=True) for k, v in AUX_HEAD_METADATA.items()}
    pert_map = {}
    for k, t in base_map.items():
        cloned = t.detach().clone()
        cloned[:, :, 0:2, 0:2] = 99.0
        cloned.requires_grad_(True)
        pert_map[k] = cloned

    loss_a, _ = compute_aux_loss(base_map, b_idx, r_idx, c_idx, tgt, msk, w_ant)
    loss_b, _ = compute_aux_loss(pert_map, b_idx, r_idx, c_idx, tgt, msk, w_ant)
    assert float((loss_a - loss_b).abs().item()) == 0.0
    loss_a.backward()
    assert float(base_map["surv_1"].grad[:, :, 0:2, 0:2].abs().max().item()) == 0.0

    # 验证 M70 AUROC / Brier 纯 NumPy 计算精度
    perfect_y = np.array([0, 0, 1, 1], dtype=np.float64)
    perfect_p = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float64)
    m_perf = compute_binary_calibration_metrics(perfect_y, perfect_p)
    assert m_perf["auroc"] == 1.0
    assert abs(m_perf["brier"] - 0.025) < 1e-6

    tied_y = np.array([0, 1, 0, 1], dtype=np.float64)
    tied_p = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float64)
    m_tied = compute_binary_calibration_metrics(tied_y, tied_p)
    assert m_tied["auroc"] == 0.5
    assert abs(m_tied["brier"] - 0.25) < 1e-6

    single_class = compute_binary_calibration_metrics(np.ones(4), np.full(4, 0.8))
    assert single_class["auroc"] == "缺失"


def test_exp192_clean_stripped_export_exact_budget_nodes_m74_m75(tmp_path: Path) -> None:
    weights_pt = _resolve_main_asset("runs/exp100/k4/best.pt")
    ref_obs = _resolve_main_asset("dist/reference/observations.json")
    base_model = _resolve_main_asset("models/exp100_cal")
    registry_path = resolve_registry_path(work_root=_REPO_ROOT)

    policy = load_exp100_cal_policy(
        weights_pt,
        stay_detour_bias=6.0,
        stay_logit_bias=-0.75,
        arbitrate_rounds=3,
        device="cpu",
    )
    wrapper = AuxWorldModelWrapper(policy, active_heads=AUX_HEAD_NAMES)
    # 10 字符目录名保证 manifest.json 字节数与 exp100_cal 严格同为 1206 B
    out_dir = tmp_path / "idea019_92"
    match_dir = tmp_path / "m75_match"

    report = verify_stripped_export(
        wrapper=wrapper,
        out_dir=out_dir,
        reference_obs_path=ref_obs,
        registry_path=registry_path,
        baseline_model_dir=base_model,
        parity_map="basic-tiny-2p",
        parity_turns=40,
        seed=20261227,
        match_work_dir=match_dir,
    )
    assert report["ok"] is True
    assert report["engine_digest"] == EXPECTED_ENGINE_DIGEST
    assert report["size_metric_bytes"] == EXP100_CAL_BYTES
    assert report["nodes"] == EXP100_CAL_NODES
    assert report["params"] == EXP100_CAL_PARAMS
    assert report["memory"]["bytes_at_max"] == 89_280
    assert report["memory"]["round_trip"]["failed"] == 0
    assert report["m74"]["wrapped_vs_stripped_pytorch_max_abs_diff"] == 0.0
    assert report["m74"]["stripped_onnx_vs_baseline_onnx_max_abs_diff"] == 0.0
    assert report["m74"]["ref_pt_vs_ort_action_flips"] == 0
    assert report["m74"]["ref_pt_vs_ort_mem_i8_diffs"] == 0
    assert report["m75"]["ort_vs_tract_flips"] == 0
    assert report["m75"]["fp16_matched_pytorch_vs_tract_flips"] == 0
    assert report["m75"]["mem_i8_diff_fp16_pytorch_vs_ort"] == 0


def test_stage2_cli_matched_steps_and_exp193_blind_eval_smoke(tmp_path: Path) -> None:
    train_maps_dir = tmp_path / "train_maps"
    train_maps_dir.mkdir(parents=True, exist_ok=True)
    for m_rel in ("maps/basic-tiny-2p.json", "maps/basic-small-3p.json"):
        src = _resolve_main_asset(m_rel)
        (train_maps_dir / src.name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    aux_ds = tmp_path / "aux_smoke.jsonl.gz"
    run_idea019.main([
        "collect-aux",
        "--maps-dir", str(train_maps_dir),
        "--target-rows", "24",
        "--waves", "1",
        "--matches-per-wave", "2",
        "--max-turns", "30",
        "--opponents",
        "--out", str(aux_ds),
    ])
    assert aux_ds.exists()

    exp191_report = tmp_path / "exp191_smoke.json"
    summary = run_idea019.main([
        "exp191",
        "--data", str(aux_ds),
        "--variants", "no_aux", "only_surv1", "multi_head", "multifaction_control",
        "--seeds", "0",
        "--epochs", "1",
        "--batch", "8",
        "--holdout", "0.3",
        "--device", "cpu",
        "--runs-dir", str(tmp_path / "exp191_runs"),
        "--out-report", str(exp191_report),
        "--skip-export",
    ])
    assert summary["episode_split"]["zero_leakage"] is True
    assert summary["t22_matched_budget_check"]["strictly_matched"] is True
    assert summary["variants"]["no_aux"]["runs"][0]["m70"]["surv_1"] == "缺失"
    assert summary["variants"]["no_aux"]["runs"][0]["m71"] == "缺失"
    assert summary["variants"]["multi_head"]["runs"][0]["m71"] != "缺失"

    # 验证盲测棋盘与训练棋盘重叠拦截
    blind_maps_dir = tmp_path / "blind_maps"
    blind_maps_dir.mkdir(parents=True, exist_ok=True)
    m_tiny = _resolve_main_asset("maps/basic-tiny-2p.json")
    (blind_maps_dir / m_tiny.name).write_text(m_tiny.read_text(encoding="utf-8"), encoding="utf-8")

    exp100_cal = _resolve_main_asset("models/exp100_cal")
    exp085_fix = _resolve_main_asset("models/exp085_fix")
    exp033 = _resolve_main_asset("models/exp033")

    with pytest.raises(ValueError, match="重叠泄漏"):
        run_idea019.main([
            "exp193",
            "--candidates", str(exp100_cal),
            "--baseline", str(exp033),
            "--maps", str(blind_maps_dir),
            "--train-maps-dir", str(train_maps_dir),
            "--opponents", str(exp085_fix),
            "--out", str(tmp_path / "bad_eval.json"),
        ])

    # 在严格隔离棋盘上跑通 exp193 盲测聚合与 M11/M16/M31-M34/M70-M71 计算
    isolated_blind = tmp_path / "isolated_blind"
    isolated_blind.mkdir(parents=True, exist_ok=True)
    m_rooms = _resolve_main_asset("benchmarks/maps_2p/small-rooms-2p-1h.json")
    (isolated_blind / m_rooms.name).write_text(m_rooms.read_text(encoding="utf-8"), encoding="utf-8")

    rep_193 = run_idea019.main([
        "exp193",
        "--candidates", str(exp100_cal),
        "--baseline", str(exp033),
        "--maps", str(isolated_blind),
        "--train-maps-dir", str(train_maps_dir),
        "--opponents", str(exp085_fix),
        "--max-turns", "25",
        "--trials-2p", "1",
        "--workers", "1",
        "--exp191-summary", str(exp191_report),
        "--replays-dir", str(tmp_path / "exp193_replays"),
        "--out", str(tmp_path / "exp193_smoke.json"),
    ])
    assert rep_193["matches_played"] == 2
    assert "exp100_cal" in rep_193["models"]
    assert "exp033" in rep_193["models"]
    assert rep_193["m70_m71_from_exp191"] != "缺失"
    ci_res = bootstrap_paired_ci([0.6, 0.7], [0.4, 0.5], n_boot=500, seed=0)
    assert len(ci_res["ci95_pp"]) == 2
    hb_res = holm_bonferroni({"a": 0.01, "b": 0.04})
    assert hb_res["a"]["adjusted_p"] <= hb_res["b"]["adjusted_p"]


def test_collect_aux_with_stateful_onnx_opponents_and_memory_isolation(tmp_path: Path) -> None:
    exp100_cal = _resolve_main_asset("models/exp100_cal")
    exp085_fix = _resolve_main_asset("models/exp085_fix")

    # 1. 验证单个 StatefulONNXOpponent 实例在不同 (ep, seat) 间显式维护各自独立的 6 通道 int8 记忆
    opp_wf = StatefulONNXOpponent(exp100_cal)
    assert opp_wf.uses_memory is True
    assert opp_wf.mem_channels == 6
    obs_a = {
        "size": [24, 24],
        "mine": [[4, 4]],
        "ids": [0],
        "foes": [],
        "food": [[4, 5]],
        "hills": [[4, 4, 0], [10, 10, 1]],
        "water": {"rle": [0, 24 * 24]},
        "vis": {"rle": [1, 24 * 24]},
    }
    obs_b = {
        "size": [24, 24],
        "mine": [[12, 12]],
        "ids": [0],
        "foes": [],
        "food": [],
        "hills": [[12, 12, 0]],
        "water": {"rle": [0, 24 * 24]},
        "vis": {"rle": [1, 24 * 24]},
    }
    _, mem_a = opp_wf.act(obs_a, None)
    _, mem_b = opp_wf.act(obs_b, None)
    assert mem_a is not None and mem_b is not None
    assert mem_a.shape == (1, 6, 24, 24) and mem_a.dtype == np.int8
    assert int(mem_a[0, 1, 10, 10]) == 1 and int(mem_b[0, 1, 10, 10]) == 0

    opp_w2 = StatefulONNXOpponent(exp085_fix)
    assert opp_w2.uses_memory is True
    assert opp_w2.mem_channels == 2
    _, mem2_a = opp_w2.act(obs_a, None)
    assert mem2_a is not None and mem2_a.shape == (1, 2, 24, 24)

    # 2. 端到端运行 collect-aux 携带 6 通道 exp100_cal 与 2 通道 exp085_fix 对手
    maps_dir = tmp_path / "maps_multi"
    maps_dir.mkdir(parents=True, exist_ok=True)
    for m_rel in ("maps/basic-tiny-2p.json", "maps/basic-small-3p.json"):
        src = _resolve_main_asset(m_rel)
        (maps_dir / src.name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    aux_with_opp = tmp_path / "aux_with_opps.jsonl.gz"
    audit = run_idea019.main([
        "collect-aux",
        "--maps-dir", str(maps_dir),
        "--opponents", str(exp100_cal), str(exp085_fix),
        "--target-rows", "30",
        "--waves", "1",
        "--matches-per-wave", "2",
        "--max-turns", "25",
        "--out", str(aux_with_opp),
    ])
    assert aux_with_opp.exists()
    assert audit["overall"]["rows"] >= 30
    assert audit["episode_split_audit"]["zero_train_val_leakage"] is True
    assert run_idea019._DEFAULT_ANTS_ROOT.exists()


def test_exp193_groups_batches_by_seat_count_across_mixed_boards(tmp_path: Path) -> None:
    # 1. 验证 _build_exp193_batch_tasks 将 2p/3p/4p/6p/8p 行严格按 seat_count 分桶且限制并发 <= 2
    synth_rows = [
        {"id": f"m-{sc}p-{i}", "seat_count": sc}
        for sc in (2, 3, 4, 6, 8)
        for i in range(3)
    ]
    tasks, actual_workers = run_idea019._build_exp193_batch_tasks(
        synth_rows,
        replays_dir=tmp_path,
        max_turns=10,
        registry_path="dummy.toml",
        workers=4,
    )
    assert actual_workers == 2
    assert len(tasks) == 10
    seen_ids: list[str] = []
    for tag, chunk, _, _, _ in tasks:
        sc_set = {int(r["seat_count"]) for r in chunk}
        assert len(sc_set) == 1
        sc_only = next(iter(sc_set))
        assert tag.startswith(f"{sc_only}p_w")
        seen_ids.extend(r["id"] for r in chunk)
    assert sorted(seen_ids) == sorted(r["id"] for r in synth_rows)

    # 2. 使用真实 tinybrains 端到端验证混合 2p (不同尺寸)/4p/6p 棋盘在 workers=2 下成功执行
    train_maps_dir = tmp_path / "train_maps"
    train_maps_dir.mkdir(parents=True, exist_ok=True)
    for m_rel in ("maps/basic-tiny-2p.json", "maps/basic-small-3p.json"):
        src = _resolve_main_asset(m_rel)
        (train_maps_dir / src.name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    mixed_blind = tmp_path / "mixed_blind"
    mixed_blind.mkdir(parents=True, exist_ok=True)
    for m_rel in (
        "benchmarks/maps_2p/tiny-open-2p-1h.json",
        "benchmarks/maps_2p/small-rooms-2p-1h.json",
        "maps/basic-medium-4p.json",
        "maps/basic-large-6p.json",
    ):
        src = _resolve_main_asset(m_rel)
        (mixed_blind / src.name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    exp100_cal = _resolve_main_asset("models/exp100_cal")
    exp085_fix = _resolve_main_asset("models/exp085_fix")
    exp033 = _resolve_main_asset("models/exp033")

    rep_mixed = run_idea019.main([
        "exp193",
        "--candidates", str(exp100_cal),
        "--baseline", str(exp033),
        "--maps", str(mixed_blind),
        "--train-maps-dir", str(train_maps_dir),
        "--opponents", str(exp085_fix),
        "--max-turns", "15",
        "--trials-2p", "1",
        "--trials-multiseat", "1",
        "--workers", "2",
        "--replays-dir", str(tmp_path / "mixed_replays"),
        "--out", str(tmp_path / "exp193_mixed.json"),
    ])
    assert rep_mixed["maps_count"] == 4
    assert rep_mixed["matches_played"] == 8
    assert rep_mixed["models"]["exp100_cal"]["matches"] == 4
    assert rep_mixed["models"]["exp033"]["matches"] == 4
    assert "exp100_cal" in rep_mixed["comparisons"]
