# EXP-092 攻防转换加权、collect/dagger/bc 集成与门禁判定单元测试套件。

from __future__ import annotations

import gzip
import json
import os
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tb_baselines import export as tb_export
from tb_baselines import nets
from tb_baselines.collect import TEACHER_DESCRIPTIONS, collect
from tb_baselines.dagger import (
    EXPECTED_DIGEST,
    InformationAlignmentGate,
    StateTracker,
    StudentDriver,
    build_teacher_by_name,
    rollout_iteration,
)
from tb_baselines.planes import MEMORY, remember
from tb_baselines.potential_memory import classify_attack_transition, update_explored
from tb_baselines.role_teacher import RoleTurnTelemetry, ThreeRoleTeacher
from tb_baselines.teacher import Teacher, known
from tb_baselines.train import bc

ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from run_exp092_dagger import evaluate_exp092_gate  # noqa: E402

SCRATCH_DIR = ROOT / "runs" / "test_exp092_scratch"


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
def work_dir(request) -> Path:
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in request.node.name)
    d = SCRATCH_DIR / safe
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)
    yield d
    shutil.rmtree(d, ignore_errors=True)
    if SCRATCH_DIR.exists() and not any(SCRATCH_DIR.iterdir()):
        SCRATCH_DIR.rmdir()


def test_transition_detector_hill_discovery_and_zero_fog_leak():
    rows, cols = 12, 12
    vis = np.zeros((rows, cols), dtype=bool)
    vis[2, 2] = True

    # 迷雾格 (9, 9) 即使出现敌丘坐标也必须被严格忽略，杜绝迷雾泄漏
    obs_fog = _make_obs(rows, cols, vis_mask=vis, mine=[[2, 2]], hills=[[9, 9, 1]])
    w, reason, assault = classify_attack_transition(obs_fog, memory=None)
    assert w == pytest.approx(1.0)
    assert reason == ""
    assert assault is False

    # 仅仅可见格发现新敌丘（此前不在 hill_foe_seen 中）触发条件 (a)
    vis[8, 8] = True
    obs_disc = _make_obs(rows, cols, vis_mask=vis, mine=[[2, 2]], hills=[[8, 8, 1]])
    w, reason, assault = classify_attack_transition(obs_disc, memory=None, transition_weight=3.0)
    assert w == pytest.approx(3.0)
    assert reason == "hill_discovery"
    assert assault is False

    # 同一敌丘已在记忆中且己方蚂蚁数量 < 16 时，不重复触发 hill_discovery
    mem_known = {"food_seen": [], "hill_foe_seen": [[8, 8]]}
    w2, reason2, assault2 = classify_attack_transition(obs_disc, memory=mem_known, transition_weight=3.0)
    assert w2 == pytest.approx(1.0)
    assert reason2 == ""
    assert assault2 is False

    # 如果历史记忆敌丘当前处于视野内但已消失（被摧毁），即使达到 16 只蚂蚁也不应触发总攻
    ants_16 = [[0, c] for c in range(12)] + [[1, c] for c in range(4)]
    obs_razed = _make_obs(rows, cols, vis_mask=vis, mine=ants_16, hills=[])
    w3, reason3, assault3 = classify_attack_transition(obs_razed, memory=mem_known, n_assault=16)
    assert w3 == pytest.approx(1.0)
    assert reason3 == ""
    assert assault3 is False


def test_transition_detector_full_army_assault_causality(work_dir: Path):
    rows, cols = 12, 12
    vis_all = np.ones((rows, cols), dtype=bool)
    vis_only_ants = np.zeros((rows, cols), dtype=bool)
    ants_16 = [[0, c] for c in range(12)] + [[1, c] for c in range(4)]
    for r, c in ants_16:
        vis_only_ants[r, c] = True

    # 条件 (b)：迷雾中保有非水域已知敌丘，且己方蚂蚁数量 >= 16，触发 full_assault
    mem_fog_hill = {"food_seen": [], "hill_foe_seen": [[10, 10]]}
    obs_16 = _make_obs(rows, cols, vis_mask=vis_only_ants, mine=ants_16, hills=[])
    w, reason, assault = classify_attack_transition(obs_16, memory=mem_fog_hill, n_assault=16)
    assert w == pytest.approx(3.0)
    assert reason == "full_assault"
    assert assault is True

    # 同时满足首次发现敌丘与 >= 16 只蚂蚁时，合并为 hill_discovery+full_assault
    obs_both = _make_obs(rows, cols, vis_mask=vis_all, mine=ants_16, hills=[[10, 10, 1]])
    w_b, reason_b, assault_b = classify_attack_transition(obs_both, memory=None, n_assault=16)
    assert w_b == pytest.approx(3.0)
    assert reason_b == "hill_discovery+full_assault"
    assert assault_b is True

    # 验证 bc.precompute_explored_and_weights 按照 (ep, seat) 严格因果隔离，无跨席位或未来回合泄漏
    header = {
        "kind": "teacher-rollout",
        "engine_digest": EXPECTED_DIGEST,
        "evaluator": "datalogic 5.7",
        "memory": [m.name for m in MEMORY],
        "memory_mode": "where",
        "teacher_remembers": True,
    }
    obs_ep1_t0 = _make_obs(rows, cols, vis_mask=vis_all, mine=[[0, 0]], hills=[[10, 10, 1]])
    obs_ep1_t1 = _make_obs(rows, cols, vis_mask=vis_only_ants, mine=ants_16, hills=[])
    obs_ep2_t0 = _make_obs(rows, cols, vis_mask=vis_only_ants, mine=ants_16, hills=[])

    row_objs = [
        {"o": obs_ep2_t0, "k": [2, 0, 0], "m": {}, "a": "-" * 16},
        {"o": obs_ep1_t1, "k": [1, 0, 1], "m": {"food_seen": [], "hill_foe_seen": [[10, 10]]}, "a": "-" * 16},
        {"o": obs_ep1_t0, "k": [1, 0, 0], "m": {}, "a": "-"},
    ]
    data_path = work_dir / "causal_isolation.jsonl.gz"
    with gzip.open(data_path, "wt", encoding="utf-8") as f:
        f.write(json.dumps(header) + "\n")
        for r in row_objs:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")

    ds = bc.Rows(data_path)
    packed, weights = bc.precompute_explored_and_weights(
        ds, compute_explored=True, sample_weight_key=None, transition_weight=3.0
    )
    assert packed is not None and weights is not None
    # row 0 为 ep=2 (无敌丘)，权重必须为 1.0；row 1 与 row 2 为 ep=1，分别为 full_assault 与 hill_discovery，均为 3.0
    assert float(weights[0]) == pytest.approx(1.0)
    assert float(weights[1]) == pytest.approx(3.0)
    assert float(weights[2]) == pytest.approx(3.0)


def test_role_teacher_assault_telemetry_exposure():
    teacher = ThreeRoleTeacher(hill_lead=6)
    obs_empty = _make_obs(16, 16, mine=[])
    water, seen = known(obs_empty)
    mv_empty = teacher.orders(obs_empty, water, seen)
    assert len(mv_empty) == 0
    tel_empty = teacher.export_role_telemetry()
    assert isinstance(tel_empty, RoleTurnTelemetry)
    d_empty = tel_empty.to_exp091_dict()
    assert d_empty["hill_reachable_any"] is False
    assert d_empty["striker_commit"] is False
    assert d_empty["in_assault"] is False

    vis = np.ones((16, 16), dtype=bool)
    ants_18 = [[2, c] for c in range(12)] + [[3, c] for c in range(6)]
    obs_assault = _make_obs(
        16,
        16,
        vis_mask=vis,
        mine=ants_18,
        hills=[[2, 0, 0], [12, 12, 1]],
    )
    water2, seen2 = known(obs_assault)
    mv2 = teacher.orders(obs_assault, water2, seen2, memory=None, explored=vis)
    assert len(mv2) == 18
    d2 = teacher.export_exp091_telemetry()
    assert d2["hill_reachable_any"] is True
    assert d2["striker_commit"] is True
    assert d2["in_assault"] is True


@pytest.mark.skipif(
    not (os.environ.get("TINYBRAINS") or shutil.which("tinybrains")),
    reason="no `tinybrains` on PATH",
)
def test_collect_role_teacher_with_transition_weights(work_dir: Path):
    assert "role" in TEACHER_DESCRIPTIONS
    out_default = work_dir / "role_default.jsonl.gz"
    stats_default = collect(
        out=out_default,
        seat_turns=12,
        waves=1,
        matches_per_wave=1,
        max_turns=25,
        seed=7,
        maps="basic-tiny-2p",
        remembers=True,
        teacher="role",
        hill_lead=6,
        memory_mode="where",
        transition_weight=1.0,
    )
    assert stats_default["rows"] == 12
    assert "transition_weight" not in stats_default
    with gzip.open(out_default, "rt", encoding="utf-8") as f:
        header_d = json.loads(f.readline())
        assert "three-role spatial coordination" in header_d["teacher"]
        assert header_d["teacher_type"] == "role"
        for line in f:
            row = json.loads(line)
            assert set(row.keys()) == {"o", "k", "m", "a"}

    out_weighted = work_dir / "role_weighted.jsonl.gz"
    stats_weighted = collect(
        out=out_weighted,
        seat_turns=12,
        waves=1,
        matches_per_wave=1,
        max_turns=25,
        seed=7,
        maps="basic-tiny-2p",
        remembers=True,
        teacher="role",
        hill_lead=6,
        memory_mode="where",
        transition_weight=3.0,
    )
    assert stats_weighted["rows"] == 12
    assert stats_weighted["transition_weight"] == pytest.approx(3.0)
    with gzip.open(out_weighted, "rt", encoding="utf-8") as f:
        header_w = json.loads(f.readline())
        assert header_w["transition_weight"] == pytest.approx(3.0)
        for line in f:
            row = json.loads(line)
            assert {"o", "k", "m", "a", "w", "transition_reason"} <= set(row.keys())
            assert row["w"] in (1.0, 3.0)


def test_bc_weighted_loss_parity_and_backward_compat(work_dir: Path):
    rows, cols = 24, 24
    vis = np.ones((rows, cols), dtype=bool)
    header = {
        "kind": "teacher-rollout",
        "engine_digest": EXPECTED_DIGEST,
        "evaluator": "datalogic 5.7",
        "memory": [m.name for m in MEMORY],
        "memory_mode": "where",
        "teacher_remembers": True,
    }
    obs0 = _make_obs(rows, cols, vis_mask=vis, mine=[[2, 2]], hills=[[18, 18, 1]])
    obs1 = _make_obs(rows, cols, vis_mask=vis, mine=[[4, 4]], hills=[[18, 18, 1]])
    # 人造对称批次：row0 权重 3.0，row1 权重 1.0，各 1 只蚂蚁
    raw_rows = [
        {"o": obs0, "k": [0, 0, 0], "m": {}, "a": "N", "w": 3.0, "transition_reason": "hill_discovery"},
        {"o": obs1, "k": [1, 0, 0], "m": {"food_seen": [], "hill_foe_seen": [[18, 18]]}, "a": "S", "w": 1.0, "transition_reason": ""},
    ]
    data_path = work_dir / "weighted.jsonl.gz"
    with gzip.open(data_path, "wt", encoding="utf-8") as f:
        f.write(json.dumps(header) + "\n")
        for r in raw_rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")

    ds = bc.Rows(data_path)
    # 1. 向后兼容：precompute_explored 与 _prepare_cpu_batch 默认返回 6 元组
    ds.explored_packed = bc.precompute_explored(ds)
    t6 = bc._prepare_cpu_batch(ds, [0, 1], memory=True, potential_memory="linear", potential_kappa=0.1)
    assert len(t6) == 6

    # 2. 7 元组与 _prepare_fork_batch_np 一致性
    exp_packed, weights = bc.precompute_explored_and_weights(
        ds, compute_explored=True, sample_weight_key="w"
    )
    ds.explored_packed = exp_packed
    ds.sample_weights = weights
    t7_cpu = bc._prepare_cpu_batch(
        ds, [0, 1], memory=True, potential_memory="linear", potential_kappa=0.1, return_weights=True
    )
    assert len(t7_cpu) == 7
    assert t7_cpu[6].tolist() == pytest.approx([3.0, 1.0])

    prev_ctx = bc._FORK_CTX
    try:
        bc._FORK_CTX = (ds, True, "linear", 0.1, True)
        t7_fork = bc._prepare_fork_batch_np([0, 1])
    finally:
        bc._FORK_CTX = prev_ctx
    assert len(t7_fork) == 7
    assert np.allclose(t7_fork[0], t7_cpu[0].numpy())
    assert np.allclose(t7_fork[1], t7_cpu[1].numpy())
    assert np.allclose(t7_fork[6], t7_cpu[6].numpy())

    # 3. 3.0x 梯度比例精确性校验
    logits = torch.zeros((2, 5), dtype=torch.float32, requires_grad=True)
    targets = torch.tensor([0, 2], dtype=torch.long)
    w_vec = t7_cpu[6]
    per_ant = F.cross_entropy(logits, targets, reduction="none")
    mean_w = float(w_vec.mean().item())
    weighted_loss = (per_ant * (w_vec / mean_w)).mean()
    weighted_loss.backward()
    grad_row0_norm = float(logits.grad[0].abs().sum().item())
    grad_row1_norm = float(logits.grad[1].abs().sum().item())
    assert grad_row0_norm / grad_row1_norm == pytest.approx(3.0, rel=1e-6)

    # 4. 端到端 bc.main 记录权重元数据
    out_run = work_dir / "bc_out"
    bc.main([
        "--class", "micro",
        "--potential-memory", "linear",
        "--sample-weight-key", "w",
        "--data", str(data_path),
        "--epochs", "1",
        "--batch", "2",
        "--holdout", "0.5",
        "--seed", "1",
        "--out", str(out_run),
    ])
    ckpt = torch.load(out_run / "best.pt", map_location="cpu", weights_only=True)
    assert ckpt["sample_weight_key"] == "w"
    assert ckpt["weighted_rows"] == 1
    hist = json.loads((out_run / "history.json").read_text(encoding="utf-8"))
    assert hist["sample_weight_key"] == "w"
    assert hist["weighted_rows"] == 1


def test_dagger_rollout_transition_agreement_and_gate_preservation(work_dir: Path):
    assert InformationAlignmentGate.ALLOWED_MEM_KEYS == frozenset({"food_seen", "hill_foe_seen"})
    assert InformationAlignmentGate.ALLOWED_OBS_KEYS == frozenset({
        "size", "mine", "foes", "food", "hills", "water", "vis", "ids"
    })

    # StateTracker 过渡一致率统计与向后兼容调用
    tracker = StateTracker()
    obs_a = _make_obs(10, 10, mine=[[1, 1], [2, 2]])
    assert tracker.record_step(obs_a, None, [0, 1], [0, 2]) is True
    assert tracker.record_step(obs_a, None, [0, 1], [0, 1], is_transition=True, is_onset=True) is False
    assert tracker.record_step(obs_a, None, [0, 1], [1, 1], is_transition=True, is_onset=False) is False
    m = tracker.metrics()
    assert m["total_ant_decisions"] == 6
    assert m["total_ant_disagreements"] == 2
    assert m["overall_agreement"] == pytest.approx(4 / 6, abs=1e-4)
    assert m["attack_transition_agreement"] == pytest.approx(3 / 4, abs=1e-4)
    assert m["onset_agreement"] == pytest.approx(1.0, abs=1e-4)
    assert m["transition_steps"] == 2
    assert m["transition_ant_decisions"] == 4
    assert m["transition_disagreed_ants"] == 1

    # Gate 对 default 与 role 教师的 explored 转发兼容性
    gate_default = InformationAlignmentGate(teacher=Teacher(hill_lead=6))
    gate_role = InformationAlignmentGate(teacher=build_teacher_by_name("role", hill_lead=6))
    vis = np.ones((12, 12), dtype=bool)
    obs_g = _make_obs(12, 12, vis_mask=vis, mine=[[2, 2]], hills=[[8, 8, 1]])
    mv_d, ord_d = gate_default.label(obs_g, memory=None, explored=vis)
    mv_r, ord_r = gate_role.label(obs_g, memory=None, explored=vis)
    assert len(mv_d) == 1 and len(ord_d) == 1
    assert len(mv_r) == 1 and len(ord_r) == 1

    if not (os.environ.get("TINYBRAINS") or shutil.which("tinybrains")):
        return

    driver = StudentDriver(cls="micro", potential_memory="linear", device="cpu")
    out_def = work_dir / "roll_def.jsonl.gz"
    stats_def = rollout_iteration(
        student_driver=driver,
        gate=gate_role,
        out_path=out_def,
        seat_turns=8,
        k_iter=1,
        waves=1,
        matches_per_wave=1,
        max_turns=20,
        seed=11,
        maps="basic-tiny-2p",
        teacher_type="role",
        transition_weight=1.0,
    )
    assert "overall_agreement" in stats_def
    assert "attack_transition_agreement" in stats_def
    with gzip.open(out_def, "rt", encoding="utf-8") as f:
        _ = json.loads(f.readline())
        for line in f:
            assert set(json.loads(line).keys()) == {"o", "k", "m", "a"}

    out_w = work_dir / "roll_w.jsonl.gz"
    stats_w = rollout_iteration(
        student_driver=driver,
        gate=gate_role,
        out_path=out_w,
        seat_turns=8,
        k_iter=1,
        waves=1,
        matches_per_wave=1,
        max_turns=20,
        seed=11,
        maps="basic-tiny-2p",
        teacher_type="role",
        transition_weight=3.0,
    )
    assert stats_w["transition_weight"] == pytest.approx(3.0)
    with gzip.open(out_w, "rt", encoding="utf-8") as f:
        hdr = json.loads(f.readline())
        assert hdr["transition_weight"] == pytest.approx(3.0)
        for line in f:
            assert {"o", "k", "m", "a", "w", "transition_reason"} <= set(json.loads(line).keys())


def test_exp092_gate_and_export_contract(work_dir: Path):
    base_admission = {
        "ok": True,
        "params_onnx": 24_577,
        "nodes": 50,
        "opset": 17,
        "size_metric_bytes": 53_445,
        "infer_us_max": 32_000,
        "probe_median_ms": 25.0,
        "memory_round_trip": {"checked": 202, "failed": 0},
    }
    res_pass = evaluate_exp092_gate(0.92, base_admission, threshold=0.92, post_k8_attack_transition_agreement=0.925)
    assert res_pass["gate_pass"] is True

    res_fail_low = evaluate_exp092_gate(0.9199, base_admission, threshold=0.92, post_k8_attack_transition_agreement=0.95)
    assert res_fail_low["gate_pass"] is False

    res_fail_post = evaluate_exp092_gate(0.93, base_admission, threshold=0.92, post_k8_attack_transition_agreement=0.919)
    assert res_fail_post["gate_pass"] is False

    bad_latency = dict(base_admission, probe_median_ms=30.1)
    assert evaluate_exp092_gate(0.95, bad_latency)["gate_pass"] is False

    bad_size = dict(base_admission, size_metric_bytes=131_073)
    assert evaluate_exp092_gate(0.95, bad_size)["gate_pass"] is False

    bad_params = dict(base_admission, params_onnx=48_517)
    assert evaluate_exp092_gate(0.95, bad_params)["gate_pass"] is False

    # 验证 ch=28, b=3 micro 模型导出契约（24,577 ONNX 参数 / <= 131,072 B / 202/202 往返）
    spec = dict(tb_export.classes()["micro"])
    if spec.get("arch") in ("trunk", "percell"):
        spec.pop("stride", None)
    net = nets.build(spec, memory="where")
    assert nets.policy_params(net) == 24_505

    if shutil.which("tinybrains") or os.environ.get("TINYBRAINS"):
        export_dir = work_dir / "micro_export"
        metrics = tb_export.export(
            net,
            "micro",
            export_dir,
            method="EXP-092 unit export parity check",
            repro="python -m tb_baselines.export --class micro --memory where",
        )
        assert metrics["params"] == 24_577
        assert metrics["size_metric_bytes"] <= 131_072
        rt = metrics["memory"]["round_trip"]
        assert rt["checked"] == 202 and rt["failed"] == 0
        said = tb_export.verdict(export_dir / "model.onnx", export_dir / "manifest.json")
        assert said["ok"] is True
