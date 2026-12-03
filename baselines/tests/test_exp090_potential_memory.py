# EXP-090 连续测地进攻势能记忆模块与训练/推理集成单元测试套件。

from __future__ import annotations

import gzip
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from tb_baselines import export as tb_export
from tb_baselines import nets
from tb_baselines.dagger import (
    EXPECTED_DIGEST,
    DatasetAggregator,
    InformationAlignmentGate,
    StudentDriver,
    rollout_iteration,
)
from tb_baselines.env import Env, Group, Seat, Step
from tb_baselines.planes import MEMORY, MOVES, encode_batch, remember
from tb_baselines.potential_memory import (
    ALL_POTENTIAL_MODES,
    POTENTIAL_KINDS,
    compute_potential_field,
    dequantize_potential_i8,
    dequantize_potential_memory,
    encode_potential_memory,
    extract_vis_mask,
    extract_water_mask,
    quantize_potential_i8,
    torus_geodesic_distances,
    update_explored,
)
from tb_baselines.train import bc

ROOT = Path(__file__).resolve().parents[2]
SCRATCH_DIR = ROOT / "runs" / "test_exp090_scratch"


def _encode_rle(mask: np.ndarray) -> list[int]:
    flat = np.asarray(mask, dtype=np.int8).ravel()
    if flat.size == 0:
        return []
    runs: list[int] = []
    cur = int(flat[0])
    cnt = 1
    for v in flat[1:]:
        iv = int(v)
        if iv == cur:
            cnt += 1
        else:
            runs.extend([cur, cnt])
            cur = iv
            cnt = 1
    runs.extend([cur, cnt])
    return runs


def _make_obs(
    rows: int,
    cols: int,
    vis_mask: np.ndarray | None = None,
    water_mask: np.ndarray | None = None,
    mine: list[list[int]] | None = None,
    foes: list[list[int]] | None = None,
    food: list[list[int]] | None = None,
    hills: list[list[int]] | None = None,
    ids: list[int] | None = None,
) -> dict:
    vis = np.zeros((rows, cols), dtype=bool) if vis_mask is None else np.asarray(vis_mask, dtype=bool)
    water = np.zeros((rows, cols), dtype=bool) if water_mask is None else np.asarray(water_mask, dtype=bool)
    mine_list = mine if mine is not None else []
    ids_list = ids if ids is not None else list(range(1, len(mine_list) + 1))
    return {
        "size": [rows, cols],
        "mine": mine_list,
        "foes": foes if foes is not None else [],
        "food": food if food is not None else [],
        "hills": hills if hills is not None else [],
        "water": {"rle": _encode_rle(water)},
        "vis": {"rle": _encode_rle(vis)},
        "ids": ids_list,
    }


@pytest.fixture
def work_dir():
    if SCRATCH_DIR.exists():
        shutil.rmtree(SCRATCH_DIR, ignore_errors=True)
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["TINYBRAINS_REGISTRY"] = str((ROOT / "baselines" / "games.toml").resolve())
    try:
        yield SCRATCH_DIR
    finally:
        if SCRATCH_DIR.exists():
            shutil.rmtree(SCRATCH_DIR, ignore_errors=True)


# 1. remember 与已摧毁敌丘清除 / 迷雾敌丘保留语义测试
def test_remember_razed_hill_cleared_and_fogged_hill_preserved():
    rows, cols = 8, 8
    vis = np.ones((rows, cols), dtype=bool)
    # 两个历史记忆中的敌丘：(1, 1) 进入视野但已被摧毁；(6, 6) 仍在迷雾中
    vis[6, 6] = False
    state = {"food_seen": [[2, 2], [6, 5]], "hill_foe_seen": [[1, 1], [6, 6]]}
    # (2, 2) 仍在视野内且有食物；(6, 5) 位于迷雾中但这里设定 (6, 5) 也在迷雾外且无食物
    vis[6, 5] = False
    obs = _make_obs(rows, cols, vis_mask=vis, food=[[2, 2]], hills=[[0, 0, 0]])

    mem = encode_potential_memory(state, obs, explored=vis, kind="linear")
    assert mem.shape == (1, 2, rows, cols)
    assert mem.dtype == np.float32
    # 通道 0 为二值 food_seen
    assert set(np.unique(mem[0, 0]).tolist()).issubset({0.0, 1.0})
    assert mem[0, 0, 2, 2] == 1.0
    assert mem[0, 0, 6, 5] == 1.0

    # (1, 1) 被视野观测到已摧毁，必须清零，且如果没有其他已知敌丘，仅仅 (6, 6) 保留在迷雾中
    # 由于 (6, 6) 本身在 vis=False 中，只有在 explored 包含 (6, 6) 时才能发散势能
    explored = np.ones((rows, cols), dtype=bool)
    mem_explored = encode_potential_memory(state, obs, explored=explored, kind="linear")
    assert mem_explored[0, 1, 6, 6] == pytest.approx(1.0)
    # 确认 (1, 1) 处势能值为零（已从 H_foe 清除，到 (6, 6) 的距离大于 0）
    assert mem_explored[0, 1, 1, 1] < 1.0

    # 如果 (6, 6) 也被视野看到且已不在 obs["hills"]，则整张势能图全零
    vis_all = np.ones((rows, cols), dtype=bool)
    mem_all_razed = encode_potential_memory(state, _make_obs(rows, cols, vis_mask=vis_all), explored=vis_all, kind="linear")
    assert float(mem_all_razed[0, 1].sum()) == 0.0

    # 验证 quantize_i8=True 时通道 0 为 {0, 1}
    mem_q = encode_potential_memory(state, obs, explored=explored, kind="linear", quantize_i8=True)
    assert mem_q.dtype == np.int8
    assert set(np.unique(mem_q[0, 0]).tolist()).issubset({0, 1})


# 2. 零迷雾泄漏与水域阻挡测试
def test_zero_fog_leak_and_water_blocking():
    rows, cols = 9, 9
    explored = np.zeros((rows, cols), dtype=bool)
    water = np.zeros((rows, cols), dtype=bool)

    # 起点在 (4, 1)，敌丘在 (4, 3)。直连短路径 (4, 2) 是水域（且外围还有未探索区）
    # 绕行已探索陆地路径：(4,1) -> (3,1) -> (2,1) -> (2,2) -> (2,3) -> (3,3) -> (4,3)，距离为 6
    detour = [(4, 1), (3, 1), (2, 1), (2, 2), (2, 3), (3, 3), (4, 3)]
    for r, c in detour:
        explored[r, c] = True
    # 在 (4, 2) 放置水域，即便被探索也不可通行
    explored[4, 2] = True
    water[4, 2] = True
    # (5, 1) -> (5, 2) -> (5, 3) 保持未探索（explored=False），绝不可被 BFS 穿越
    vis = explored.copy()
    obs = _make_obs(rows, cols, vis_mask=vis, water_mask=water, hills=[[4, 3, 1]])

    known_passable = explored & (~water)
    dist = torus_geodesic_distances([[4, 3]], known_passable)
    assert dist[4, 3] == 0
    assert dist[4, 1] == 6
    assert dist[4, 2] == -1
    assert dist[5, 2] == -1

    phi = compute_potential_field(dist, kind="linear")
    assert phi[4, 2] == 0.0
    assert phi[5, 2] == 0.0
    assert phi[4, 1] == pytest.approx(0.0)
    assert phi[3, 1] == pytest.approx(1.0 - 5.0 / 6.0)

    mem = encode_potential_memory(None, obs, explored=explored, kind="inv", kappa=0.1)
    assert mem[0, 1, 4, 2] == 0.0
    assert mem[0, 1, 5, 2] == 0.0
    assert mem[0, 1, 4, 1] == pytest.approx(1.0 / (1.0 + 0.1 * 6.0), rel=1e-5)

    # 未探索的敌丘坐标不得产生任何势能
    unseen_explored = np.ones((rows, cols), dtype=bool)
    unseen_explored[0, 0] = False
    dist_unseen_seed = torus_geodesic_distances([[0, 0]], unseen_explored)
    assert np.all(dist_unseen_seed == -1)
    assert float(compute_potential_field(dist_unseen_seed, kind="inv").sum()) == 0.0


# 3. 环面跨边界 BFS 测试
def test_torus_wrapping_geodesic_bfs():
    rows, cols = 10, 12
    explored = np.ones((rows, cols), dtype=bool)
    obs = _make_obs(rows, cols, vis_mask=explored, hills=[[0, 0, 1]])

    dist = torus_geodesic_distances([[0, 0]], explored)
    assert dist[0, 0] == 0
    assert dist[rows - 1, 0] == 1
    assert dist[0, cols - 1] == 1
    assert dist[rows - 1, cols - 1] == 2

    mem = encode_potential_memory(None, obs, explored=explored, kind="inv", kappa=0.1)
    expected_d1 = np.float32(1.0 / (1.0 + 0.1 * 1.0))
    assert mem[0, 1, rows - 1, 0] == pytest.approx(expected_d1, rel=1e-6)
    assert mem[0, 1, 0, cols - 1] == pytest.approx(expected_d1, rel=1e-6)


# 4. 三种势能公式、单调性、边界条件（空 H_foe / D_max=0）与 128x128 耗时测试
def test_potential_formulas_monotonicity_edge_cases_and_speed():
    rows, cols = 8, 8
    empty_obs = _make_obs(rows, cols, vis_mask=np.ones((rows, cols), dtype=bool))
    for kind in POTENTIAL_KINDS:
        mem_empty = encode_potential_memory(None, empty_obs, explored=None, kind=kind)
        assert mem_empty.shape == (1, 2, rows, cols)
        assert mem_empty.dtype == np.float32
        assert float(mem_empty[0, 1].sum()) == 0.0

    # D_max == 0 孤立单格测试：所有三种模式必须返回源格 1.0，其余 0.0，无 NaN/Inf
    single_dist = np.full((rows, cols), -1, dtype=np.int32)
    single_dist[3, 4] = 0
    for kind in POTENTIAL_KINDS:
        phi_single = compute_potential_field(single_dist, kind=kind, kappa=0.1)
        assert not np.isnan(phi_single).any()
        assert not np.isinf(phi_single).any()
        assert phi_single[3, 4] == pytest.approx(1.0)
        assert float(phi_single.sum()) == pytest.approx(1.0)

    # 精确数值与严格单调性检验
    chain_dist = np.full((1, 6), -1, dtype=np.int32)
    for d in range(5):
        chain_dist[0, d] = d
    d_max = 4

    phi_lin = compute_potential_field(chain_dist, kind="linear")
    for d in range(5):
        assert phi_lin[0, d] == pytest.approx(max(0.0, 1.0 - d / d_max), abs=1e-6)
    assert phi_lin[0, 5] == 0.0
    assert np.all(np.diff(phi_lin[0, :5]) < 0.0)

    phi_log = compute_potential_field(chain_dist, kind="log")
    for d in range(5):
        assert phi_log[0, d] == pytest.approx(1.0 - math.log1p(d) / math.log1p(d_max), abs=1e-6)
    assert phi_log[0, 5] == 0.0
    assert np.all(np.diff(phi_log[0, :5]) < 0.0)

    for kappa in (0.05, 0.1, 0.2):
        phi_inv = compute_potential_field(chain_dist, kind="inv", kappa=kappa)
        for d in range(5):
            assert phi_inv[0, d] == pytest.approx(1.0 / (1.0 + kappa * d), abs=1e-6)
        assert phi_inv[0, 5] == 0.0
        assert np.all(np.diff(phi_inv[0, :5]) < 0.0)

    # 非法输入快速失败
    with pytest.raises(ValueError):
        compute_potential_field(chain_dist, kind="invalid")
    with pytest.raises(ValueError):
        compute_potential_field(chain_dist, kind="inv", kappa=0.0)
    with pytest.raises(ValueError):
        compute_potential_field(chain_dist, kind="inv", kappa=-0.1)

    # 128x128 全波前耗尽耗时基准检查
    big_passable = np.ones((128, 128), dtype=bool)
    big_passable[64, ::2] = False
    t0 = time.perf_counter()
    big_dist = torus_geodesic_distances([[0, 0]], big_passable)
    big_phi = compute_potential_field(big_dist, kind="inv", kappa=0.1)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert big_phi.shape == (128, 128)
    assert elapsed_ms < 50.0


# 5. int8 [0, 127] 量化与 /127.0 反量化往返测试
def test_int8_quantization_round_trip():
    rows, cols = 8, 8
    explored = np.ones((rows, cols), dtype=bool)
    obs = _make_obs(rows, cols, vis_mask=explored, food=[[2, 3]], hills=[[0, 0, 1]])

    mem_f32 = encode_potential_memory(None, obs, explored=explored, kind="inv", kappa=0.1, quantize_i8=False)
    mem_i8 = encode_potential_memory(None, obs, explored=explored, kind="inv", kappa=0.1, quantize_i8=True)
    assert mem_i8.dtype == np.int8
    assert int(mem_i8[0, 1].min()) >= 0
    assert int(mem_i8[0, 1].max()) <= 127
    assert set(np.unique(mem_i8[0, 0]).tolist()) == {0, 1}

    restored = dequantize_potential_memory(mem_i8)
    assert restored.dtype == np.float32
    assert np.array_equal(restored[:, 0], mem_f32[:, 0])
    max_err = float(np.max(np.abs(restored[:, 1] - mem_f32[:, 1])))
    assert max_err <= (0.5 / 127.0 + 1e-6)
    assert np.allclose(dequantize_potential_i8(quantize_potential_i8(mem_f32[0, 1])), restored[0, 1])


# 6. bc.py 预计算 explored 因果性与乱序批次一致测试
def test_bc_precomputed_explored_causality_and_end_to_end(work_dir: Path):
    data_path = work_dir / "synthetic_bc.jsonl.gz"
    rows, cols = 24, 24
    header = {
        "kind": "dagger-rollout",
        "engine_digest": EXPECTED_DIGEST,
        "evaluator": "datalogic 5.7",
        "teacher_remembers": True,
        "memory_mode": "where",
        "memory": ["food_seen", "hill_foe_seen"],
    }

    # 构造 2 场对局 x 2 席位 x 4 回合，且故意打乱写入行顺序
    records: list[tuple[tuple[int, int, int], dict, np.ndarray]] = []
    expected_explored_by_key: dict[tuple[int, int, int], np.ndarray] = {}
    for ep in (10, 20):
        for seat in (0, 1):
            cum_exp = np.zeros((rows, cols), dtype=bool)
            mem_state: dict | None = None
            for turn in (0, 1, 2, 3):
                vis = np.zeros((rows, cols), dtype=bool)
                # 每个 (ep, seat, turn) 仅仅点亮互不重叠的特征区域，检验无跨席位、跨对局、跨未来回合泄漏
                r_band = (ep // 10 - 1) * 4 + seat * 2
                c_col = turn * 2
                vis[r_band : r_band + 2, c_col : c_col + 2] = True
                # 第 0 回合在 (r_band, 0) 放置敌丘，随后保持可见或进入迷雾
                hills = [[r_band, 0, 1]] if turn == 0 else []
                obs = _make_obs(
                    rows,
                    cols,
                    vis_mask=vis,
                    mine=[[r_band, c_col]],
                    hills=hills,
                    ids=[turn + 1],
                )
                cum_exp = cum_exp | vis
                expected_explored_by_key[(ep, seat, turn)] = cum_exp.copy()
                records.append(
                    (
                        (ep, seat, turn),
                        {
                            "o": obs,
                            "k": [ep, seat, turn],
                            "m": mem_state or {},
                            "a": "E",
                        },
                        cum_exp.copy(),
                    )
                )
                mem_state = remember(mem_state, obs, mode="where")

    # 逆序打乱写入 JSONL
    reversed_records = list(reversed(records))
    with gzip.open(data_path, "wt", encoding="utf-8") as f:
        f.write(json.dumps(header) + "\n")
        for _, row_obj, _ in reversed_records:
            f.write(json.dumps(row_obj, separators=(",", ":")) + "\n")

    ds = bc.Rows(data_path)
    ds.explored_packed = bc.precompute_explored(ds)
    rng = random.Random(42)
    chunks = bc.batches(ds, list(range(len(ds))), size=4, rng=rng, shuffle=True)

    for chunk in chunks:
        _, mem_t, _, _, _, _ = bc._prepare_cpu_batch(
            ds, chunk, memory=True, potential_memory="inv", potential_kappa=0.1
        )
        assert mem_t is not None
        assert mem_t.dtype == torch.float32
        for pos, row_idx in enumerate(chunk):
            parsed = ds.parse(row_idx)
            ep, seat, turn = parsed["k"]
            exp_gt = expected_explored_by_key[(ep, seat, turn)]
            ref = encode_potential_memory(
                parsed.get("m"), parsed["o"], exp_gt, kind="inv", kappa=0.1
            )
            assert np.allclose(mem_t[pos].numpy(), ref[0], atol=1e-6)
            # 确认未来回合 turn+1 像素在当前回合尚未探索，势能严格为 0
            if turn < 3:
                r_band = (ep // 10 - 1) * 4 + seat * 2
                future_c = (turn + 1) * 2
                assert float(mem_t[pos, 1, r_band, future_c]) == 0.0

    # 端到端运行 bc.main（potential_memory='inv' 与 legacy 'none'）
    run_inv = work_dir / "run_inv"
    bc.main([
        "--class", "micro",
        "--potential-memory", "inv",
        "--potential-kappa", "0.1",
        "--data", str(data_path),
        "--epochs", "1",
        "--batch", "4",
        "--holdout", "0.25",
        "--seed", "1",
        "--out", str(run_inv),
    ])
    ckpt_inv = torch.load(run_inv / "best.pt", map_location="cpu", weights_only=True)
    assert ckpt_inv["memory"] is True
    assert ckpt_inv["potential_memory"] == "inv"
    assert ckpt_inv["potential_kappa"] == pytest.approx(0.1)
    hist_inv = json.loads((run_inv / "history.json").read_text(encoding="utf-8"))
    assert hist_inv["memory"] is True
    assert hist_inv["potential_memory"] == "inv"
    assert hist_inv["potential_kappa"] == pytest.approx(0.1)

    run_none = work_dir / "run_none"
    bc.main([
        "--class", "micro",
        "--memory",
        "--potential-memory", "none",
        "--data", str(data_path),
        "--epochs", "1",
        "--batch", "4",
        "--holdout", "0.25",
        "--seed", "1",
        "--out", str(run_none),
    ])
    ckpt_none = torch.load(run_none / "best.pt", map_location="cpu", weights_only=True)
    assert ckpt_none["memory"] is True
    assert ckpt_none["potential_memory"] == "none"


# 7. dagger.py 集成测试（InformationAlignmentGate, StudentDriver, rollout_iteration）
def test_dagger_integration_and_gate_preservation(work_dir: Path):
    assert InformationAlignmentGate.ALLOWED_MEM_KEYS == frozenset({"food_seen", "hill_foe_seen"})

    driver_pot = StudentDriver(cls="micro", potential_memory="inv", potential_kappa=0.1, device="cpu")
    driver_legacy = StudentDriver(cls="micro", potential_memory="none", device="cpu")
    assert driver_legacy.potential_memory == "none"

    vis = np.ones((24, 24), dtype=bool)
    obs = _make_obs(24, 24, vis_mask=vis, mine=[[5, 5], [6, 6]], hills=[[10, 10, 1]], ids=[1, 2])
    mem = {"food_seen": [], "hill_foe_seen": [[10, 10]]}

    order_str, acts = driver_pot.act(obs, mem, explored=vis)
    assert len(order_str) == 2
    assert len(acts) == 2
    assert all(ch in MOVES for ch in order_str)

    step = Step(
        seats=[Seat(ep=0, seat=0, wave=0, match=0, turn=0, obs=obs)],
        groups=[Group(size=(24, 24), indices=[0], boards=encode_batch([obs]))],
        scores={0: [1, 1]},
        ended=[],
        turn=0,
        observations=[obs],
    )
    orders_step, moves_step = driver_pot.predict_step(
        step, {(0, 0): mem}, explored_by_seat={(0, 0): vis}
    )
    assert len(orders_step) == 1 and len(orders_step[0]) == 2
    assert len(moves_step) == 1 and len(moves_step[0]) == 2

    # 真实环境 rollout_iteration 冒烟验证：验证写入磁盘的数据集严格保持离散 header 与 allowed memory keys
    if shutil.which("tinybrains"):
        out_gz = work_dir / "dagger_smoke.jsonl.gz"
        gate = InformationAlignmentGate(hill_lead=6)
        stats = rollout_iteration(
            student_driver=driver_pot,
            gate=gate,
            out_path=out_gz,
            seat_turns=4,
            k_iter=1,
            waves=1,
            matches_per_wave=1,
            max_turns=20,
            seed=1,
            maps=str(ROOT / "maps" / "basic-tiny-2p.json"),
        )
        assert stats["rows"] == 4
        assert stats["potential_memory"] == "inv"
        with gzip.open(out_gz, "rt", encoding="utf-8") as f:
            hdr = json.loads(f.readline())
            DatasetAggregator().validate_headers([hdr], [out_gz])
            for line in f:
                row = json.loads(line)
                assert set(row["m"].keys()) <= InformationAlignmentGate.ALLOWED_MEM_KEYS


# 8. ch=28, b=3 ONNX 导出与 tinybrains check 准入测试
def test_micro_onnx_export_and_tinybrains_check_admission(work_dir: Path):
    data_path = work_dir / "bc_export_smoke.jsonl.gz"
    header = {
        "kind": "dagger-rollout",
        "engine_digest": EXPECTED_DIGEST,
        "evaluator": "datalogic 5.7",
        "teacher_remembers": True,
        "memory_mode": "where",
        "memory": ["food_seen", "hill_foe_seen"],
    }
    vis = np.ones((24, 24), dtype=bool)
    with gzip.open(data_path, "wt", encoding="utf-8") as f:
        f.write(json.dumps(header) + "\n")
        for turn in range(4):
            obs = _make_obs(24, 24, vis_mask=vis, mine=[[5, 5 + turn]], hills=[[10, 10, 1]], ids=[turn + 1])
            f.write(json.dumps({"o": obs, "k": [0, 0, turn], "m": {}, "a": "E"}, separators=(",", ":")) + "\n")

    run_lin = work_dir / "run_lin_export"
    bc.main([
        "--class", "micro",
        "--potential-memory", "linear",
        "--data", str(data_path),
        "--epochs", "1",
        "--batch", "2",
        "--holdout", "0.25",
        "--seed", "1",
        "--out", str(run_lin),
    ])

    ckpt = torch.load(run_lin / "best.pt", map_location="cpu", weights_only=True)
    spec = tb_export.classes()["micro"]
    model = nets.build(spec, memory="where")
    model.load_state_dict(ckpt["trunk"])
    assert nets.policy_params(model) == 24_505

    out_dir = work_dir / "exp090_export_test"
    metrics = tb_export.export(
        model,
        name="micro",
        out=out_dir,
        method="EXP-090 unit check",
        repro="pytest test_exp090_potential_memory",
    )
    assert metrics["params"] == 24_577
    assert metrics["nodes"] == 50
    assert metrics["opset"] == 17
    assert metrics["size_metric_bytes"] <= 131_072
    assert set(metrics["operators"]) == {
        "Cast",
        "Concat",
        "Constant",
        "Conv",
        "Equal",
        "Gather",
        "Not",
        "Relu",
        "Slice",
        "Where",
    }
    assert "Max" not in metrics["operators"]

    said = tb_export.verdict(out_dir / "model.onnx", out_dir / "manifest.json")
    assert said["ok"] is True
    assert said["graph"]["parameters"] == 24_577
    assert said["infer_us_max"] <= 700_000
    rt = said["memory"]["round_trip"]
    assert rt["checked"] == 202
    assert rt["failed"] == 0
