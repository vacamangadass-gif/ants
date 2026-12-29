# 验证 tools/metrics_m81.py：T04 主动摧毁与孤存尾账分离、观测重建、三段遥测、M25 多阵营聚焦、Bootstrap/LOFO/Holm-Bonferroni 与 L1-L7 缺失标注。

from __future__ import annotations

import gzip
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import metrics_m81
from tb_baselines import nets
from tb_baselines.planes import MOVES, encode

CLI = os.environ.get("TINYBRAINS") or shutil.which("tinybrains") or "/home/linuxbrew/.linuxbrew/bin/tinybrains"


def _resolve_registry() -> str:
    local = REPO_ROOT / "baselines" / "games.toml"
    if local.is_file() and (REPO_ROOT / "dist" / "tb-ants.wasm").is_file():
        return str(local.resolve())
    return "/home/host/project/ants/baselines/games.toml"


def _resolve_dist_dir() -> Path:
    local = REPO_ROOT / "dist"
    if (local / "viz" / "engine.js").is_file():
        return local
    return Path("/home/host/project/ants/dist")


def _play_single_match(row: dict, out_dir: Path, max_turns: int = 80) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    batch_file = out_dir / f"_batch_{row['id']}.json"
    batch_file.write_text(
        json.dumps({"game": "ants", "vars": {"max_turns": max_turns}, "rows": [row]}),
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["TINYBRAINS_REGISTRY"] = _resolve_registry()
    res = subprocess.run([CLI, str(batch_file), "--out", str(out_dir)], cwd=str(REPO_ROOT), capture_output=True, text=True, env=env)
    batch_file.unlink(missing_ok=True)
    assert res.returncode == 0, f"tinybrains 执行失败: {res.stderr or res.stdout}"
    return out_dir / f"{row['id']}.json"


def test_t04_active_raze_vs_lone_survivor_separation() -> None:
    tmp_dir = REPO_ROOT / "runs" / "phase0_diag" / "tmp" / "test_t04_sep"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # 构造带 2 座蚁穴的 24x10 真实 Wasm 回放（平移对称 dr=0, dc=5）：
    # seat 0 蚁穴 [10,2],[14,2]；seat 1 蚁穴 [10,7],[14,7]
    # t=0: s0 向 E 至 (10,3)；s1 双蚁向 E 至 (10,8),(14,8)
    # t=1: s0 向 E 至 (10,4)；s1 向内收拢至 (11,8),(13,8)
    # t=2: s0 向 E 至 (10,5)；s1 原地待命
    # t=3: s0 向 E 至 (10,6)；s1 向 E 避战至 (11,9),(13,9)（距离平方 1+9=10 > 5）
    # t=4: s0 踏入 (10,7) 主动摧毁敌方蚁穴；s1 双蚁于 (12,9) 对撞全灭，同回合触发 lone_survivor 划归 (14,7)
    deltas = [
        {"t": 0, "a": ["E-", "EE"]},
        {"t": 1, "a": ["E-", "SN"]},
        {"t": 2, "a": ["E-", "--"]},
        {"t": 3, "a": ["E-", "EE"]},
        {"t": 4, "a": ["E-", "SN"]},
    ]

    replay_payload = {
        "match_id": "t04-mixed-final-turn",
        "seed": 1,
        "max_turns": 40,
        "turns": 5,
        "reason": "lone_survivor",
        "engine_ranks": [1, 2],
        "scores": [4, -2],
        "map": {
            "id": "sym-24x10-2h",
            "players": 2,
            "rows": 24,
            "cols": 10,
            "symmetry": {"dr": 0, "dc": 5},
            "water": [0, 240],
            "hills": [[10, 2], [10, 7], [14, 2], [14, 7]],
            "food": [],
            "food_target": 0,
        },
        "seats": [
            {"seat": 0, "label": "s0", "strikes": 0, "forfeit": False},
            {"seat": 1, "label": "s1", "strikes": 0, "forfeit": False},
        ],
        "deltas": deltas,
    }
    replay_file = tmp_dir / "t04_mixed.json"
    replay_file.write_text(json.dumps(replay_payload), encoding="utf-8")

    decoded = metrics_m81.decode_replays_wasm([replay_file], dist_dir=_resolve_dist_dir(), mode="full")
    replay_obj, frames = decoded[0]["replay"], decoded[0]["frames"]
    razed_frames = [f for f in frames if f.get("razed")]
    classified = metrics_m81.classify_replay_razings(replay_obj, razed_frames)

    s0 = classified["per_seat"][0]
    s1 = classified["per_seat"][1]
    assert s0["active_hills_razed_m11"] == 1
    assert s0["lone_survivor_hills_credited_m14"] == 1
    assert s0["total_hills_razed"] == 2
    assert s1["active_hills_lost"] == 1
    assert s1["lone_survivor_hills_lost"] == 1
    assert len(classified["events"]) == 2
    kinds_by_pos = {tuple(ev["pos"]): ev["kind"] for ev in classified["events"]}
    assert kinds_by_pos[(10, 7)] == "active_raze"
    assert kinds_by_pos[(14, 7)] == "lone_survivor"

    # 同时验证真实 2p-2h lone_survivor 对局回放的 M11/M14 守恒拆分
    real_replay = REPO_ROOT / "runs" / "exp101" / "live76_cal_vs_100arb_replays" / "h2h-2p-smallwide-cave-2p-2h-exp101_cal-vs-exp100_arb-f1.json"
    real_dec = metrics_m81.decode_replays_wasm([real_replay], dist_dir=_resolve_dist_dir(), mode="razings_only")[0]
    real_cls = metrics_m81.classify_replay_razings(real_dec, real_dec["razing_frames"])
    for s_info in real_cls["per_seat"].values():
        assert s_info["active_hills_razed_m11"] + s_info["lone_survivor_hills_credited_m14"] == s_info["total_hills_razed"]
    assert sum(s["lone_survivor_hills_credited_m14"] for s in real_cls["per_seat"].values()) >= 1
    shutil.rmtree(tmp_dir, ignore_errors=True)


def test_observation_reconstruction_and_three_stage_telemetry_on_real_match() -> None:
    tmp_dir = REPO_ROOT / "runs" / "phase0_diag" / "tmp" / "test_obs_recon"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    models_root = REPO_ROOT / "models"
    row = {
        "id": "recon-2p-tiny",
        "seed": 424242,
        "map": str((REPO_ROOT / "maps" / "basic-tiny-2p.json").resolve()),
        "seat_count": 2,
        "seats": [
            {"seat": 0, "label": "exp100_cal", "weights": str(models_root / "exp100_cal" / "model.onnx"), "manifest": str(models_root / "exp100_cal" / "manifest.json")},
            {"seat": 1, "label": "exp100_arb", "weights": str(models_root / "exp100_arb" / "model.onnx"), "manifest": str(models_root / "exp100_arb" / "manifest.json")},
        ],
    }
    replay_path = _play_single_match(row, tmp_dir, max_turns=45)
    replay_obj, frames = metrics_m81.decode_single_replay_wasm(replay_path, dist_dir=_resolve_dist_dir())

    # 用重构的 obs 驱动 runs/exp100/k4/best.pt（带 detour=6.0, stay_bias=-0.75），验证与真实回放 deltas 逐蚂蚁 100% 吻合
    obs_seq = metrics_m81.reconstruct_observation_sequence(replay_obj, frames, seat=0)
    ckpt = torch.load(REPO_ROOT / "runs" / "exp100" / "k4" / "best.pt", map_location="cpu", weights_only=True)
    model = nets.build(ckpt["spec"], memory="wavefront").eval()
    model.arbitrate_rounds = 3
    model.stay_detour_bias = 6.0
    model.load_state_dict(ckpt["trunk"])
    with torch.no_grad():
        model.trunk.head.bias[4] -= 0.75

    # 同时用导出的 ONNX 模型对比重构 obs 的推理一致性
    ort_sess = ort.InferenceSession(str(models_root / "exp100_cal" / "model.onnx"), providers=["CPUExecutionProvider"])
    h, w = int(frames[0]["size"][0]), int(frames[0]["size"][1])
    mem_pt = torch.zeros((1, 6, h, w), dtype=torch.int8)
    mem_ort = np.zeros((1, 6, h, w), dtype=np.int8)

    raw_traces: dict[tuple[int, int], list[dict]] = {}
    matched_ort_exec = 0
    matched_pt_ort = 0
    total_checked_orders = 0
    for t in range(min(len(obs_seq), len(replay_obj["deltas"]))):
        obs = obs_seq[t]
        board_np = encode(obs)
        board_t = torch.from_numpy(board_np)
        with torch.no_grad():
            raw_logits, mem_next_pt = model.forward_raw(board_t, mem_pt)
            arb_logits, _ = model.forward(board_t, mem_pt)
            mem_pt = mem_next_pt
        ort_logits, mem_ort = ort_sess.run(None, {"board": board_np, "memory_in": mem_ort})

        exec_expected = replay_obj["deltas"][t]["a"][0]
        trace_list = []
        for idx_a, (r, c) in enumerate(obs["mine"]):
            raw_vec = raw_logits[0, :, r, c].tolist()
            raw_idx = int(np.argmax(raw_vec))
            pt_arb_idx = int(torch.argmax(arb_logits[0, :, r, c]).item())
            ort_idx = int(np.argmax(ort_logits[0, :, r, c]))
            total_checked_orders += 1
            if pt_arb_idx == ort_idx:
                matched_pt_ort += 1
            if idx_a < len(exec_expected) and MOVES[ort_idx] == exec_expected[idx_a]:
                matched_ort_exec += 1
            trace_list.append({
                "ant_id": obs["ids"][idx_a],
                "raw_logits": [round(float(v), 5) for v in raw_vec],
                "raw_argmax": MOVES[raw_idx],
                "masked_order": MOVES[raw_idx],
                "exec_order": MOVES[ort_idx],
            })
        raw_traces[(t, 0)] = trace_list

    # 验证从 Wasm 帧序列重构出的观测输入到 ORT 模型与真实回放 delta 100% 一致，且 PyTorch fp32 与 ORT fp16 高度吻合
    assert total_checked_orders > 0
    assert matched_ort_exec == total_checked_orders
    assert matched_pt_ort / total_checked_orders >= 0.98

    # 验证黑盒模式（不传 raw_traces）必须显式标注 "缺失"，而白盒模式完整计算三段指标
    blackbox_res = metrics_m81.analyze_replay_three_stage(replay_obj, frames, raw_traces=None)
    assert blackbox_res["per_seat"][0]["raw_orders_total"] == metrics_m81.MISSING
    assert blackbox_res["per_seat"][0]["raw_blocked_rate"] == metrics_m81.MISSING
    assert blackbox_res["per_seat"][1]["raw_orders_total"] == metrics_m81.MISSING

    whitebox_res = metrics_m81.analyze_replay_three_stage(replay_obj, frames, raw_traces=raw_traces)
    assert whitebox_res["per_seat"][0]["raw_orders_total"] > 0
    assert whitebox_res["per_seat"][0]["raw_blocked_rate"] != metrics_m81.MISSING
    assert whitebox_res["per_seat"][1]["raw_orders_total"] == metrics_m81.MISSING

    shutil.rmtree(tmp_dir, ignore_errors=True)


def test_multifaction_focus_counterexample_and_components() -> None:
    # 规约基线一精确反例：A(5,5,owner=0,id=0), B(5,7,owner=1,id=0), C(6,8,owner=2,id=0)，同时检验各席位复用 ant_id=0 不冲突
    ants = [
        [5, 5, 0, 0],
        [5, 7, 1, 0],
        [6, 8, 2, 0],
    ]
    water = np.zeros((16, 16), dtype=bool)
    res_true = metrics_m81.compute_focus_battle_outcomes(ants, 16, 16, merge_foes_for_seat=None)
    res_merged = metrics_m81.compute_focus_battle_outcomes(ants, 16, 16, merge_foes_for_seat=0)

    # 真实分阵营：focus=(1,2,1)，仅 B 阵亡，A 与 C 存活
    assert res_true[(0, 0)]["focus"] == 1 and res_true[(0, 0)]["dies"] is False
    assert res_true[(1, 0)]["focus"] == 2 and res_true[(1, 0)]["dies"] is True
    assert res_true[(2, 0)]["focus"] == 1 and res_true[(2, 0)]["dies"] is False

    # 合并敌方阵营（owner=1,2 合并）：focus=(1,1,0)，A 与 B 双双阵亡
    assert res_merged[(0, 0)]["focus"] == 1 and res_merged[(0, 0)]["dies"] is True
    assert res_merged[(1, 0)]["focus"] == 1 and res_merged[(1, 0)]["dies"] is True

    comps = metrics_m81.extract_combat_components(ants, water, 16, 16)
    assert len(comps) == 1
    assert comps[0]["distinct_owners"] == 3
    assert comps[0]["seat_stats"][0]["is_multifaction"] is True
    assert comps[0]["seat_stats"][0]["survival_flips_m25"] == 1


def test_bootstrap_lofo_holm_and_l1_to_l7_writers() -> None:
    cand_by_map = {f"maze-{i}": [1.0] for i in range(6)} | {f"cave-{i}": [0.2] for i in range(6)}
    base_by_map = {f"maze-{i}": [0.5] for i in range(6)} | {f"cave-{i}": [0.8] for i in range(6)}
    families = {f"maze-{i}": "maze" for i in range(6)} | {f"cave-{i}": "cave" for i in range(6)}

    boot = metrics_m81.paired_map_clustered_bootstrap_ci(cand_by_map, base_by_map, n_boot=10_000, seed=123)
    assert boot["n_maps"] == 12
    assert boot["n_boot"] == 10_000
    assert boot["ci95"][0] <= boot["mean"] <= boot["ci95"][1]

    deltas = {m: cand_by_map[m][0] - base_by_map[m][0] for m in cand_by_map}
    lofo = metrics_m81.leave_one_family_out(deltas, families)
    assert lofo["sign_consistent"] is False
    assert abs(lofo["by_excluded_family"]["cave"]["mean"] - 0.5) < 1e-6
    assert abs(lofo["by_excluded_family"]["maze"]["mean"] - (-0.6)) < 1e-6

    hb = metrics_m81.holm_bonferroni({"h1": 0.01, "h2": 0.04, "h3": 0.03}, alpha=0.05)
    assert hb["adjusted_p_values"] == {"h1": 0.03, "h2": 0.06, "h3": 0.06}
    assert hb["rejected"] == {"h1": True, "h2": False, "h3": False}

    # 验证 L1–L7 写入器将缺失值写入为 "缺失" 且不静默填 0
    out_dir = REPO_ROOT / "runs" / "phase0_diag" / "tmp" / "test_l1_l7"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    metrics_m81.write_l1_suite_report(out_dir / "suite_report.json", {"suite_id": "s1"})
    l1 = json.loads((out_dir / "suite_report.json").read_text(encoding="utf-8"))
    metrics_m81.validate_no_silent_zero_missing(l1, ["maps_hash", "seat_weights", "seed_base", "opponents", "gate_thresholds"])

    metrics_m81.write_l3_turn_telemetry_gz(out_dir / "turn_telemetry.jsonl.gz", [{"match_id": "m1", "turn": 0, "seat": 0}])
    with gzip.open(out_dir / "turn_telemetry.jsonl.gz", "rt", encoding="utf-8") as f:
        l3_row = json.loads(f.readline())
    assert l3_row["hive"] == metrics_m81.MISSING

    m81_empty = metrics_m81.build_empty_m81_skeleton()
    assert len(m81_empty) == 81
    assert all(v == metrics_m81.MISSING for v in m81_empty.values())
    shutil.rmtree(out_dir, ignore_errors=True)
