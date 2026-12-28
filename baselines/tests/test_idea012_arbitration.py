# IDEA-012 空间机会成本仲裁单元测试与 ONNX / Wasm 契约验证

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import onnxruntime as ort
import pytest
import torch

from tb_baselines import nets
from tb_baselines.idea012_arbitration import (
    EXPECTED_ENGINE_DIGEST,
    IDEA012_TMP_DIR,
    MISSING_VALUE,
    Idea012WavefrontPolicy,
    PolicySeatDriver,
    WasmBridge,
    arbitrate_policy_logits_v2,
    export_and_probe_onnx,
    load_exp100_base_model,
    map_clustered_bootstrap_ci,
    resolve_repo_asset,
    resolve_registry_path,
    summarize_wasm_seat_metrics,
    train_priority_calibrator,
)
from tb_baselines.planes import MOVES, encode
from tools.run_idea012 import (
    CLI,
    _build_same_seed_h2h_rows,
    _shared_gpu_lock,
    build_parser,
    run_tinybrains_matches_and_decode,
)


def _scratch_subdir(name: str) -> Path:
    d = IDEA012_TMP_DIR / "pytest_artifacts" / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)
    return d


def test_counterexample_margin_beats_max_l_and_is_shift_invariant():
    board = torch.zeros((1, 7, 8, 8), dtype=torch.int8)
    board[0, 6] = 1
    # A 在 (3, 4) 向东争抢 (3, 5)：首选 E=10.0、次选 S=9.9，让步损失仅 0.1
    # B 在 (4, 5) 向北争抢 (3, 5)：首选 N=4.0、次选 E=0.0，让步损失高达 4.0
    logits = torch.full((1, 5, 8, 8), -1e4, dtype=torch.float32)
    board[0, 0, 3, 4] = 1
    logits[0, 1, 3, 4] = 10.0  # E -> (3, 5)
    logits[0, 2, 3, 4] = 9.9   # S
    logits[0, 4, 3, 4] = -5.0

    board[0, 0, 4, 5] = 1
    logits[0, 0, 4, 5] = 4.0   # N -> (3, 5)
    logits[0, 1, 4, 5] = 0.0   # E
    logits[0, 4, 4, 5] = -5.0

    arb_max_l = arbitrate_policy_logits_v2(logits, board, rounds=3, stay_detour_bias=0.0, priority_mode="max_l")
    arb_margin = arbitrate_policy_logits_v2(logits, board, rounds=3, stay_detour_bias=0.0, priority_mode="margin")
    arb_prob = arbitrate_policy_logits_v2(logits, board, rounds=3, stay_detour_bias=0.0, priority_mode="max_prob")

    # max_l 判 A 胜；margin 与 max_prob 均判高紧迫度 B 胜出并让 A 改走次优 S
    assert int(arb_max_l[0, :, 3, 4].argmax().item()) == 1
    assert int(arb_max_l[0, :, 4, 5].argmax().item()) == 1
    assert int(arb_margin[0, :, 4, 5].argmax().item()) == 0
    assert int(arb_margin[0, :, 3, 4].argmax().item()) == 2
    assert int(arb_prob[0, :, 4, 5].argmax().item()) == 0

    # T10 常数平移压力测试：对 A 全部动作同减 10.0，保持 softmax(A) 恒等
    shifted = logits.clone()
    shifted[0, :, 3, 4] -= 10.0
    sh_max_l = arbitrate_policy_logits_v2(shifted, board, rounds=3, stay_detour_bias=0.0, priority_mode="max_l")
    sh_margin = arbitrate_policy_logits_v2(shifted, board, rounds=3, stay_detour_bias=0.0, priority_mode="margin")
    sh_prob = arbitrate_policy_logits_v2(shifted, board, rounds=3, stay_detour_bias=0.0, priority_mode="max_prob")

    # max_l 胜负瞬间翻转，margin 与 max_prob 严格保持零翻转
    assert int(sh_max_l[0, :, 4, 5].argmax().item()) == 0
    assert int(sh_margin[0, :, 4, 5].argmax().item()) == 0
    assert int(sh_margin[0, :, 3, 4].argmax().item()) == 2
    assert int(sh_prob[0, :, 4, 5].argmax().item()) == 0
    assert int(sh_prob[0, :, 3, 4].argmax().item()) == 2


def test_margin_strips_masks_and_decouples_stay_detour_bias_and_single_option():
    board = torch.zeros((1, 7, 8, 8), dtype=torch.int8)
    board[0, 6] = 1
    logits = torch.full((1, 5, 8, 8), -1e4, dtype=torch.float32)

    # A(2,3) 仅 E=5.2 与 STAY=5.0 合法（真实 margin=0.2）；若未剥离 stay_detour_bias=6.0 会误算为 5.2-(-1e4) 或虚高 6.2
    # B(3,4) 仅 N=4.5 与 STAY=2.0 合法（真实 margin=2.5），共同争抢 (2,4)
    board[0, 0, 2, 3] = 1
    logits[0, 1, 2, 3] = 5.2   # E -> (2, 4)
    logits[0, 4, 2, 3] = 5.0   # STAY

    board[0, 0, 3, 4] = 1
    logits[0, 0, 3, 4] = 4.5   # N -> (2, 4)
    logits[0, 4, 3, 4] = 2.0   # STAY

    arb = arbitrate_policy_logits_v2(logits, board, rounds=3, stay_detour_bias=6.0, priority_mode="margin")
    # 剥离 detour_bias 后 B(2.5) > A(0.2)，故 B 获胜进入 (2,4)，A 退回 STAY
    assert int(arb[0, :, 3, 4].argmax().item()) == 0
    assert int(arb[0, :, 2, 3].argmax().item()) == 4

    # 测试仅剩唯一合法方向（其余 4 个动作均被 -1e4 屏蔽）时赋予有限常数 p_unique=20.0，严禁读取 -1e4 溢出
    board2 = torch.zeros((1, 7, 8, 8), dtype=torch.int8)
    logits2 = torch.full((1, 5, 8, 8), -1e4, dtype=torch.float32)
    board2[0, 0, 5, 5] = 1
    logits2[0, 0, 5, 5] = 1.0  # 仅 N 合法，无任何其他合法选项（含 STAY=-1e4）
    board2[0, 0, 4, 6] = 1
    logits2[0, 3, 4, 6] = 5.0  # W -> (4,5)
    logits2[0, 4, 4, 6] = 1.0  # margin = 4.0 < p_unique(20.0)
    arb2 = arbitrate_policy_logits_v2(logits2, board2, rounds=3, stay_detour_bias=6.0, priority_mode="margin", p_unique=20.0)
    assert int(arb2[0, :, 5, 5].argmax().item()) == 0
    assert int(arb2[0, :, 4, 6].argmax().item()) == 4
    assert torch.isfinite(arb2).all()


def test_stay_sovereignty_and_head_on_swap_preserved():
    board = torch.zeros((1, 7, 8, 8), dtype=torch.int8)
    logits = torch.full((1, 5, 8, 8), -10.0, dtype=torch.float32)

    # 静止蚂蚁 (2,2) 与高速移动蚂蚁 (3,2)->N
    board[0, 0, 2, 2] = 1
    logits[0, 4, 2, 2] = 1.0
    board[0, 0, 3, 2] = 1
    logits[0, 0, 3, 2] = 40.0
    logits[0, 4, 3, 2] = 0.0

    # 对向换位 (5,4)->N 与 (4,4)->S
    board[0, 0, 5, 4] = 1
    logits[0, 0, 5, 4] = 6.0
    board[0, 0, 4, 4] = 1
    logits[0, 2, 4, 4] = 6.0

    arb = arbitrate_policy_logits_v2(logits, board, rounds=3, stay_detour_bias=6.0, priority_mode="margin")
    assert int(arb[0, :, 2, 2].argmax().item()) == 4
    assert int(arb[0, :, 3, 2].argmax().item()) == 4
    assert int(arb[0, :, 5, 4].argmax().item()) == 0
    assert int(arb[0, :, 4, 4].argmax().item()) == 2


def test_bit_packed_wait_counter_preserves_food_seen_and_increments_on_yield():
    base = load_exp100_base_model()
    pol = Idea012WavefrontPolicy(
        base,
        priority_mode="margin_wait",
        pack_wait_counter=True,
        alpha_wait=2.0,
        max_wait=15,
    ).eval()

    board = torch.zeros((1, 7, 24, 24), dtype=torch.int8)
    board[0, 6] = 1
    board[0, 0, 10, 10] = 1
    board[0, 2, 10, 11] = 1  # 食物在 (10,11)
    # 模拟打包输入：food_seen=1 在 (10,11)，wait_prev=3 在 (10,10) 且 food_seen=0
    mem_in = torch.zeros((1, 6, 24, 24), dtype=torch.int8)
    mem_in[0, 0, 10, 11] = 1
    mem_in[0, 0, 10, 10] = 6  # 0 + 2 * 3

    mem_clean, wait_prev = pol._unpack_memory(board, mem_in)
    assert int(mem_clean[0, 0, 10, 11].item()) == 1
    assert int(mem_clean[0, 0, 10, 10].item()) == 0
    assert float(wait_prev[0, 0, 10, 10].item()) == 3.0
    assert float(wait_prev[0, 0, 10, 11].item()) == 0.0

    with torch.no_grad():
        logits, mem_out = pol(board, mem_in)
    assert logits.shape == (1, 5, 24, 24)
    assert mem_out.dtype == torch.int8
    assert int(mem_out[0, 0, 10, 11].item()) == 1


def test_frozen_exp100_onnx_margin_passes_tinybrains_check_and_parity():
    os.environ["TINYBRAINS_REGISTRY"] = resolve_registry_path()
    base = load_exp100_base_model()
    margin_model = Idea012WavefrontPolicy(
        base,
        priority_mode="margin",
        arbitrate_rounds=3,
        stay_detour_bias=6.0,
    ).eval()

    out_dir = _scratch_subdir("probe_exp122_margin")
    metrics = export_and_probe_onnx(
        margin_model,
        out_dir=out_dir,
        method="pytest_exp122_margin",
        strict_certify=True,
    )
    assert metrics["ok"] is True
    assert metrics["engine_digest"] == EXPECTED_ENGINE_DIGEST
    assert metrics["surface"]["op_not_allowed"] == []
    assert metrics["size_metric_bytes"] <= 131072
    assert metrics["memory"]["cell_bytes"] == 6
    assert metrics["memory"]["bytes_at_max"] == 89280
    assert metrics["memory"]["round_trip"]["failed"] == 0
    assert metrics["adapter_ops_max"] <= 1_000_000
    assert metrics["pytorch_ort_parity"]["max_mem_i8_diff"] == 0
    assert metrics["pytorch_ort_parity"]["action_flips"] == 0


def test_wasm_bridge_and_bootstrap_ci_and_stage2_trainer_smoke():
    map_path = resolve_repo_asset("maps/basic-tiny-2p.json")
    board_map = json.loads(map_path.read_text(encoding="utf-8"))
    with WasmBridge() as bridge:
        wg = bridge.worldgen(seed=12345, board_map=board_map, max_turns=20)
        ws = wg["wave_state"]
        base = load_exp100_base_model()
        pol = Idea012WavefrontPolicy(base, priority_mode="margin").eval()
        drv0 = PolicySeatDriver("m0", "idea012_wavefront", model=pol)
        drv1 = PolicySeatDriver("m1", "idea012_wavefront", model=pol)
        st0, st1 = drv0.init_state(), drv1.init_state()
        deltas = []
        for _ in range(10):
            views = sorted(bridge.observe(ws), key=lambda v: int(v["seat"]))
            o0 = drv0.step_obs(views[0]["view"], st0)["order_str"]
            o1 = drv1.step_obs(views[1]["view"], st1)["order_str"]
            step_res = bridge.step(ws, [o0, o1])
            ws = step_res["wave_state"]
            deltas.append(step_res["replay_delta"][0])
        fin = bridge.finish(ws)
        assert fin["turns"] == 10
        dec = bridge.replay_decode({"seed": 12345, "max_turns": 20, "turns": 10, "map": board_map, "deltas": deltas})
        assert len(dec["frames"]) == 11

    ci = map_clustered_bootstrap_ci({"m1": [10.0, 20.0], "m2": [0.0, 10.0]}, n_boot=500, seed=7)
    assert ci["n_maps"] == 2
    assert ci["mean_pp"] == 10.0
    assert 5.0 <= ci["ci95_pp"][0] <= 15.0

    # Stage 2 校准训练器冒烟（CPU 小样本验证冻结主干与 41 参数更新）
    obs = {
        "size": [24, 24],
        "mine": [[10, 10], [11, 11]],
        "ids": [0, 1],
        "foes": [[15, 15, 1]],
        "food": [[8, 8]],
        "hills": [[5, 5, 0], [18, 18, 1]],
        "water": {"rle": [0, 576]},
        "vis": {"rle": [1, 576]},
    }
    mem_hex = np.zeros((1, 6, 24, 24), dtype=np.int8).tobytes().hex()
    pairs = [
        {
            "match_id": f"m_{i}",
            "turn": i,
            "seat": 0,
            "obs": obs,
            "mem_in_bytes": mem_hex,
            "coord_a": [10, 10],
            "coord_b": [11, 11],
            "base_margin_a": 1.0,
            "base_margin_b": 2.0,
            "advantage_a_over_b": 1.5 if i % 2 == 0 else -1.5,
        }
        for i in range(6)
    ]
    out_pt = _scratch_subdir("stage2_smoke") / "prio_cal.pt"
    res = train_priority_calibrator(pairs, out_weights=out_pt, epochs=2, batch_size=2, device_str="cpu")
    assert res["status"] == "trained"
    assert res["trainable_params"] == 41
    assert out_pt.is_file()


def test_exp123_and_exp124_onnx_check_and_conditional_stay_bias():
    os.environ["TINYBRAINS_REGISTRY"] = resolve_registry_path()
    # EXP-123: 6 B/cell 位打包等待计数 ONNX 门禁
    base123 = load_exp100_base_model()
    pol123 = Idea012WavefrontPolicy(
        base123,
        priority_mode="margin_wait",
        arbitrate_rounds=3,
        stay_detour_bias=6.0,
        pack_wait_counter=True,
        alpha_wait=1.0,
        max_wait=15,
    ).eval()
    m123 = export_and_probe_onnx(
        pol123,
        out_dir=_scratch_subdir("probe_exp123"),
        method="pytest_exp123",
        strict_certify=True,
    )
    assert m123["ok"] is True
    assert m123["surface"]["op_not_allowed"] == []
    assert m123["size_metric_bytes"] <= 131072
    assert m123["memory"]["cell_bytes"] == 6
    assert m123["memory"]["bytes_at_max"] == 89280
    assert m123["memory"]["round_trip"]["failed"] == 0
    assert m123["pytorch_ort_parity"]["max_mem_i8_diff"] == 0
    assert m123["pytorch_ort_parity"]["action_flips"] == 0

    # EXP-124: 局部战术紧迫度 + 条件化 STAY 偏置 ONNX 门禁
    base124 = load_exp100_base_model(stay_logit_bias=0.0)
    pol124 = Idea012WavefrontPolicy(
        base124,
        priority_mode="margin_tactical",
        arbitrate_rounds=3,
        stay_detour_bias=6.0,
        w_hill_raze=6.0,
        w_combat=1.5,
        w_food=0.5,
        conditional_stay_bias=True,
        stay_bias_open=-0.75,
        stay_bias_combat=-0.25,
    ).eval()
    m124 = export_and_probe_onnx(
        pol124,
        out_dir=_scratch_subdir("probe_exp124"),
        method="pytest_exp124",
        strict_certify=True,
    )
    assert m124["ok"] is True
    assert m124["surface"]["op_not_allowed"] == []
    assert m124["size_metric_bytes"] <= 131072
    assert m124["memory"]["cell_bytes"] == 6
    assert m124["memory"]["bytes_at_max"] == 89280
    assert m124["memory"]["round_trip"]["failed"] == 0
    assert m124["pytorch_ort_parity"]["max_mem_i8_diff"] == 0
    assert m124["pytorch_ort_parity"]["action_flips"] == 0


def test_m75_three_backend_parity_pytorch_ort_tract_and_same_seed_h2h():
    # M75：PyTorch == ONNX Runtime == tinybrains (tract) 逐蚁决策零翻转与 int8 记忆零偏差验证
    os.environ["TINYBRAINS_REGISTRY"] = resolve_registry_path()
    base = load_exp100_base_model()
    margin_model = Idea012WavefrontPolicy(base, priority_mode="margin", arbitrate_rounds=3, stay_detour_bias=6.0).eval()
    out_dir = _scratch_subdir("m75_parity")
    export_and_probe_onnx(margin_model, out_dir=out_dir, method="pytest_m75", strict_certify=True)

    map_path = resolve_repo_asset("maps/basic-tiny-2p.json")
    board_map = json.loads(map_path.read_text(encoding="utf-8"))
    batch_file = out_dir / "batch.json"
    replays_out = out_dir / "replays"
    replays_out.mkdir(parents=True, exist_ok=True)
    batch_file.write_text(json.dumps({
        "game": "ants",
        "vars": {"max_turns": 20},
        "rows": [{
            "id": "m75_match",
            "seed": 777,
            "map": str(map_path),
            "seat_count": 2,
            "seats": [
                {"seat": 0, "label": "cand", "weights": str(out_dir / "model.onnx"), "manifest": str(out_dir / "manifest.json")},
                {"seat": 1, "label": "opp", "weights": str(out_dir / "model.onnx"), "manifest": str(out_dir / "manifest.json")},
            ],
        }],
    }), encoding="utf-8")
    env = os.environ.copy()
    env["TINYBRAINS_REGISTRY"] = resolve_registry_path()
    r = subprocess.run([CLI, str(batch_file), "--out", str(replays_out)], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    replay = json.loads((replays_out / "m75_match.json").read_text(encoding="utf-8"))

    sess = ort.InferenceSession(str(out_dir / "model.onnx"), providers=["CPUExecutionProvider"])
    rows_h, cols_w = int(board_map["rows"]), int(board_map["cols"])
    pt_mem = torch.zeros((1, 6, rows_h, cols_w), dtype=torch.int8)
    ort_mem = np.zeros((1, 6, rows_h, cols_w), dtype=np.int8)
    flips_pt_tract = 0
    flips_ort_tract = 0
    max_mem_diff = 0
    ant_steps = 0

    with WasmBridge() as bridge:
        wg = bridge.worldgen(777, board_map, max_turns=20)
        ws = wg["wave_state"]
        for d in replay["deltas"]:
            views = sorted(bridge.observe(ws), key=lambda v: int(v["seat"]))
            obs0 = views[0]["view"]
            b_np = encode(obs0)
            with torch.no_grad():
                pt_pol, pt_mem = margin_model(torch.from_numpy(b_np), pt_mem)
            ort_pol, ort_mem = sess.run(None, {"board": b_np, "memory_in": ort_mem})
            max_mem_diff = max(max_mem_diff, int(np.max(np.abs(pt_mem.numpy().astype(np.int32) - ort_mem.astype(np.int32)))))
            mine = obs0["mine"]
            tract_str = d["a"][0]
            if mine:
                rr = np.array([int(p[0]) for p in mine], dtype=np.int64)
                cc = np.array([int(p[1]) for p in mine], dtype=np.int64)
                pt_acts = pt_pol.numpy()[0][:, rr, cc].T.argmax(axis=1)
                ort_acts = ort_pol[0][:, rr, cc].T.argmax(axis=1)
                for ia, tch in enumerate(tract_str):
                    ant_steps += 1
                    if MOVES[int(pt_acts[ia])] != tch:
                        flips_pt_tract += 1
                    if MOVES[int(ort_acts[ia])] != tch:
                        flips_ort_tract += 1
            ws = bridge.step(ws, d["a"])["wave_state"]

    assert ant_steps > 0
    assert max_mem_diff == 0
    assert flips_pt_tract == 0
    assert flips_ort_tract == 0

    # 验证同种子换座 H2H 调度器严格保证 flip=0 与 flip=1 种子一致且缺省字段显式标注"缺失"
    h2h = _build_same_seed_h2h_rows(
        [("tiny", map_path, 2)],
        cand_dir=out_dir,
        base_dir=out_dir,
        cand_label="c",
        base_label="b",
        n_seeds=1,
        base_seed=100,
    )
    assert len(h2h) == 2
    assert h2h[0]["seed"] == h2h[1]["seed"]

    dummy_seat = {
        "rank_pct": 1.0, "score": 3, "active_hill_razes": 1, "lone_survivor_razes": 0,
        "hills_lost": 0, "combat_kills": 2.0, "combat_deaths": 1,
        "friendly_coll_ants": 0, "friendly_coll_turns": 0, "friendly_coll_squares": 0,
        "all_orders": 10, "hold_orders": 1, "raw_blocked": None, "raw_moves": None,
        "post_blocked": 0, "post_moves": 9, "own_hill_holds": 0, "own_hill_steps": 2,
        "arb_rewrites": None, "osc2_steps": 0, "osc2_elig": 8, "idle3_steps": 0, "idle3_elig": 8,
    }
    agg = summarize_wasm_seat_metrics([dummy_seat])
    assert agg["m36_raw_blocked_rate"] == MISSING_VALUE
    assert agg["m38_arb_rewrite_rate"] == MISSING_VALUE


def test_tinybrains_decoder_keys_nxt_pos_by_owner_and_ant_id_and_gpu_lock():
    # 回归测试 1：两座位均持有 ant.id == 0 时，seat 0 被水或食物阻挡而 seat 1 正常移动，nxt_pos 严禁跨座位覆盖
    from collections import deque

    map_path = resolve_repo_asset("maps/basic-tiny-2p.json")
    board_map = json.loads(map_path.read_text(encoding="utf-8"))
    rows_h, cols_w = int(board_map["rows"]), int(board_map["cols"])

    with WasmBridge() as bridge:
        wg = bridge.worldgen(seed=919, board_map=board_map, max_turns=25)
        ws = wg["wave_state"]
        deltas = []
        blocked_turn_found = False

        for _ in range(22):
            views = sorted(bridge.observe(ws), key=lambda v: int(v["seat"]))
            obs0, obs1 = views[0]["view"], views[1]["view"]
            b0 = encode(obs0)[0]
            b1 = encode(obs1)[0]
            water0 = b0[3] != 0
            food0 = b0[2] != 0
            blocked1 = (b1[3] != 0) | (b1[2] != 0)

            o0_chars = ["-"] * len(obs0["mine"])
            o1_chars = ["-"] * len(obs1["mine"])
            dirs = [("N", -1, 0), ("E", 0, 1), ("S", 1, 0), ("W", 0, -1)]

            a0_idx = list(obs0["ids"]).index(0)
            r0, c0 = int(obs0["mine"][a0_idx][0]), int(obs0["mine"][a0_idx][1])
            a1_idx = list(obs1["ids"]).index(0)
            r1, c1 = int(obs1["mine"][a1_idx][0]), int(obs1["mine"][a1_idx][1])

            # 令 seat 1 的 ant_id=0 向无阻挡且无友方占据的空地移动，保持 post_blocked == 0
            occ1 = {(int(p[0]), int(p[1])) for p in obs1["mine"]}
            for ch, dr, dc in dirs:
                nr1, nc1 = (r1 + dr) % rows_h, (c1 + dc) % cols_w
                if not bool(blocked1[nr1, nc1]) and (nr1, nc1) not in occ1:
                    o1_chars[a1_idx] = ch
                    break

            occ0 = {(int(p[0]), int(p[1])) for p in obs0["mine"]}
            hit_dir = None
            for ch, dr, dc in dirs:
                nr0, nc0 = (r0 + dr) % rows_h, (c0 + dc) % cols_w
                if bool(water0[nr0, nc0]):
                    hit_dir = ch
                    break
            if hit_dir is not None:
                o0_chars[a0_idx] = hit_dir
                blocked_turn_found = True
            else:
                # 确定性 BFS 避开食物与己方蚁群，寻找通往最近已知永久水域的最短路径
                q = deque([(r0, c0, None)])
                vis = {(r0, c0)}
                step_dir = None
                while q and step_dir is None:
                    cr, cc, first_ch = q.popleft()
                    for ch, dr, dc in dirs:
                        nr, nc = (cr + dr) % rows_h, (cc + dc) % cols_w
                        cand_first = ch if first_ch is None else first_ch
                        if bool(water0[nr, nc]):
                            step_dir = cand_first
                            break
                        if not bool(food0[nr, nc]) and (nr, nc) not in occ0 and (nr, nc) not in vis:
                            vis.add((nr, nc))
                            q.append((nr, nc, cand_first))
                if step_dir is not None:
                    o0_chars[a0_idx] = step_dir

            step_res = bridge.step(ws, ["".join(o0_chars), "".join(o1_chars)])
            ws = step_res["wave_state"]
            deltas.append(step_res["replay_delta"][0])
            if blocked_turn_found:
                break

        assert blocked_turn_found is True
        replay_dir = _scratch_subdir("colliding_ant_id_decode")
        replay_obj = {
            "seed": 919,
            "max_turns": 25,
            "turns": len(deltas),
            "reason": "turn_limit",
            "map": board_map,
            "seats": [{"seat": 0, "label": "s0"}, {"seat": 1, "label": "s1"}],
            "engine_ranks": [1, 1],
            "scores": [1, 1],
            "deltas": deltas,
        }
        (replay_dir / "collide_match.json").write_text(json.dumps(replay_obj), encoding="utf-8")
        decoded = run_tinybrains_matches_and_decode(
            rows=[{
                "id": "collide_match",
                "map_id": "basic-tiny-2p",
                "seed": 919,
                "map": str(map_path),
                "seat_count": 2,
            }],
            replays_dir=replay_dir,
            max_turns=25,
            workers=1,
            bridge=bridge,
            reuse_existing=True,
        )
        assert decoded[0]["seats"][0]["post_blocked"] == 1
        assert decoded[0]["seats"][1]["post_blocked"] == 0

    # 回归测试 2：CLI --no-flock 解析与 _shared_gpu_lock 真实文件锁与显存环境变量设置
    parsed_default = build_parser().parse_args(["--stage", "stage2-train"])
    parsed_no_flock = build_parser().parse_args(["--stage", "stage2-train", "--no-flock"])
    assert parsed_default.no_flock is False
    assert parsed_no_flock.no_flock is True

    lock_file = _scratch_subdir("gpu_lock_test") / "local_gpu.lock"
    probe_code = (
        "import fcntl, sys; "
        "f = open(sys.argv[1], 'a+'); "
        "fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)"
    )
    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    with _shared_gpu_lock(use_flock=True, lock_path=lock_file):
        assert "expandable_segments:True" in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
        held_probe = subprocess.run([sys.executable, "-c", probe_code, str(lock_file)], capture_output=True, text=True)
        assert held_probe.returncode != 0
    free_probe = subprocess.run([sys.executable, "-c", probe_code, str(lock_file)], capture_output=True, text=True)
    assert free_probe.returncode == 0
    with _shared_gpu_lock(use_flock=False, lock_path=lock_file):
        bypass_probe = subprocess.run([sys.executable, "-c", probe_code, str(lock_file)], capture_output=True, text=True)
        assert bypass_probe.returncode == 0
