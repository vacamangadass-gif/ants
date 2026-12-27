# IDEA-014 单元测试套件：
# 覆盖合规静态检查、Wasm 回放解码与 T04/M48-M54 组件重构、
# TemporalSyncTacticalV2Teacher D4 等变性与零迷雾泄漏、
# ConditionalSyncBufferGate ONNX 导出与三端一致性、T15/T16/T13 物理检查及 Stage 2 CLI 冒烟。

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import onnxruntime as ort
import pytest
import torch

from tb_baselines.idea014_siege import (
    ConditionalSyncBufferGate,
    EXPECTED_ENGINE_DIGEST,
    TemporalSyncTacticalV2Teacher,
    _FrozenONNXPolicy,
    analyze_replay_siege_components,
    build_dual_flank_siege_map,
    cluster_bootstrap_ci,
    decode_replays_wasm,
    load_exp100_pytorch_model,
    resolve_registry,
    resolve_tinybrains_cli,
    run_exp141_lag_scan,
    run_exp142_freeze_perturbation,
    verify_onnx_export_and_check,
)
from tb_baselines.tactical_v2_teacher import TacticalV2Teacher
from tb_baselines.teacher import DELTAS, HOLD

REPO_ROOT = Path(__file__).resolve().parents[2]
_HOST_MAIN_REPO = Path("/home/host/project/ants")
MAIN_REPO = _HOST_MAIN_REPO if _HOST_MAIN_REPO.is_dir() else REPO_ROOT
SCRATCH_ROOT = MAIN_REPO / "runs" / "idea014" / "tmp" / "pytest_artifacts"

_D4_TRANSFORMS: tuple[tuple[str, int, bool, tuple[int, int, int, int, int]], ...] = (
    ("id", 0, False, (0, 1, 2, 3, 4)),
    ("r90", 1, False, (3, 0, 1, 2, 4)),
    ("r180", 2, False, (2, 3, 0, 1, 4)),
    ("r270", 3, False, (1, 2, 3, 0, 4)),
    ("fliplr", 0, True, (0, 3, 2, 1, 4)),
    ("r90_fliplr", 1, True, (1, 0, 3, 2, 4)),
    ("r180_fliplr", 2, True, (2, 1, 0, 3, 4)),
    ("r270_fliplr", 3, True, (3, 2, 1, 0, 4)),
)


def _d4_coord(r: int, c: int, h: int, w: int, rot_k: int, flip_lr: bool) -> tuple[int, int, int, int]:
    rr, cc = int(r), int(c)
    ch, cw = int(h), int(w)
    for _ in range(rot_k % 4):
        rr, cc = cw - 1 - cc, rr
        ch, cw = cw, ch
    if flip_lr:
        cc = cw - 1 - cc
    return rr, cc, ch, cw


def _d4_grid(grid: np.ndarray, rot_k: int, flip_lr: bool) -> np.ndarray:
    out = np.rot90(grid, k=rot_k)
    if flip_lr:
        out = np.fliplr(out)
    return np.ascontiguousarray(out)


def _make_obs(
    rows: int,
    cols: int,
    *,
    mine: list[tuple[int, int]],
    foes: list[tuple[int, int, int]] | None = None,
    food: list[tuple[int, int]] | None = None,
    hills: list[tuple[int, int, int]] | None = None,
    water: np.ndarray | None = None,
    seen: np.ndarray | None = None,
    explored: np.ndarray | None = None,
    memory: dict | None = None,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, dict]:
    water_arr = np.zeros((rows, cols), dtype=bool) if water is None else np.asarray(water, dtype=bool).copy()
    seen_arr = np.ones((rows, cols), dtype=bool) if seen is None else np.asarray(seen, dtype=bool).copy()
    explored_arr = seen_arr.copy() if explored is None else np.asarray(explored, dtype=bool).copy()

    obs = {
        "size": [int(rows), int(cols)],
        "mine": [[int(r), int(c)] for r, c in mine],
        "foes": [[int(r), int(c), int(o)] for r, c, o in (foes or [])],
        "food": [[int(r), int(c)] for r, c in (food or [])],
        "hills": [[int(r), int(c), int(o)] for r, c, o in (hills or [])],
        "water": [[int(r), int(c)] for r, c in np.argwhere(water_arr)],
        "vis": ["".join("1" if seen_arr[r, c] else "0" for c in range(cols)) for r in range(rows)],
        "ids": list(range(len(mine))),
    }
    mem = {"food_seen": [], "hill_foe_seen": []} if memory is None else memory
    return obs, water_arr, seen_arr, explored_arr, mem


def test_code_hygiene_no_forbidden_patterns() -> None:
    owned_files = [
        REPO_ROOT / "baselines" / "src" / "tb_baselines" / "idea014_siege.py",
        REPO_ROOT / "tools" / "run_idea014.py",
        REPO_ROOT / "baselines" / "tests" / "test_idea014_siege.py",
    ]
    tmp_token = "/" + "tmp"
    imp_err = "except " + "ImportError"
    mod_err = "except " + "ModuleNotFoundError"
    for fp in owned_files:
        text = fp.read_text(encoding="utf-8")
        first_line = text.splitlines()[0] if text.splitlines() else ""
        assert not first_line.startswith("#!"), f"{fp} 不允许包含 shebang"
        assert not first_line.startswith('"""') and not first_line.startswith("'''"), f"{fp} 文件开头不允许包含 docstring"
        assert tmp_token not in text, f"{fp} 不允许读写或引用 {tmp_token}"
        assert imp_err not in text and mod_err not in text, f"{fp} 不允许使用 try-except import"


def test_wasm_replay_decode_and_t04_combat_component_audit() -> None:
    replay_path = MAIN_REPO / "runs" / "exp101" / "live76_cal_vs_100arb_replays" / "h2h-2p-mediumwide-cave-2p-2h-exp100_cal-vs-exp100_arb-f0.json"
    if not replay_path.is_file():
        pytest.skip("历史回放目录不可用")
    decoded = decode_replays_wasm([replay_path])
    item = decoded[str(replay_path.resolve())]
    rec = analyze_replay_siege_components(item, focal_seat=0, match_id=replay_path.stem)

    assert rec["M11_active_hill_razes"] >= 0
    assert rec["M14_lone_survivor_tail_razes"] >= 0
    assert rec["M40_own_hill_holds"] == 0
    assert rec["M31_total_episodes"] >= 1
    assert rec["topology"]["is_multi_entrance"] is True

    ci_missing = cluster_bootstrap_ci({})
    assert ci_missing["mean"] == "缺失"
    assert ci_missing["ci95"] == ["缺失", "缺失"]

    # 多席位同编号 ant_id 冲突回归检查：seat 1 id=0 在战斗连通分量内，seat 2 id=0 在远处分量外
    syn_item = {
        "replay": {"map_id": "syn-multiseat", "map": {"id": "syn-multiseat"}, "deltas": [{"t": 0, "a": ["--", "-", "-"]}]},
        "frames": [
            {
                "turn": 0,
                "size": [24, 24],
                "water": {"rle": [576]},
                "hills": [[2, 2, 0], [18, 18, 1], [20, 20, 2]],
                "ants": [[5, 5, 0, 0], [5, 6, 0, 1], [5, 7, 1, 0], [18, 18, 2, 0]],
                "food": [],
            },
            {
                "turn": 1,
                "size": [24, 24],
                "water": {"rle": [576]},
                "hills": [[2, 2, 0], [18, 18, 1], [20, 20, 2]],
                "ants": [[5, 5, 0, 0], [5, 6, 0, 1]],
                "deaths": [
                    {"ant": [5, 7, 1, 0], "by": [[5, 6, 0, 1]]},
                    {"ant": [18, 18, 2, 0], "by": [[18, 17, 0, 9]]},
                ],
                "food": [],
            },
        ],
    }
    syn_rec = analyze_replay_siege_components(syn_item, focal_seat=0, match_id="syn-multiseat")
    assert float(syn_rec["M33_formation_stats"]["2v1"][1]) == 1.0


@pytest.mark.parametrize("shape", [(24, 24), (20, 28)])
def test_temporal_sync_teacher_d4_equivariance_and_zero_fog_leak(shape: tuple[int, int]) -> None:
    h, w = shape
    water = np.zeros((h, w), dtype=bool)
    water[5:9, 7] = True
    water[11, 12:16] = True
    seen = np.ones((h, w), dtype=bool)
    seen[:, w - 4 :] = False
    explored = seen.copy()

    mine = [(6, 10), (11, 9), (12, 10), (14, 10)]
    hills = [(6, 10, 0), (15, 13, 1)]
    foes = [(14, 13, 1)]
    mem = {"food_seen": [], "hill_foe_seen": [[15, 13, 1]]}

    obs, water_a, seen_a, exp_a, mem_a = _make_obs(
        h, w, mine=mine, foes=foes, hills=hills, water=water, seen=seen, explored=explored, memory=mem
    )
    teacher = TemporalSyncTacticalV2Teacher(hill_lead=8, sync_window=3, max_sync_wait=2)
    base_act = teacher.orders(obs, water_a, seen_a, memory=mem_a, explored=exp_a)

    for name, rot_k, flip_lr, perm in _D4_TRANSFORMS:
        w_t = _d4_grid(water_a, rot_k, flip_lr)
        s_t = _d4_grid(seen_a, rot_k, flip_lr)
        e_t = _d4_grid(exp_a, rot_k, flip_lr)
        ht, wt = w_t.shape
        mine_t = [(_d4_coord(r, c, h, w, rot_k, flip_lr)[0], _d4_coord(r, c, h, w, rot_k, flip_lr)[1]) for r, c in mine]
        foes_t = [(_d4_coord(r, c, h, w, rot_k, flip_lr)[0], _d4_coord(r, c, h, w, rot_k, flip_lr)[1], o) for r, c, o in foes]
        hills_t = [(_d4_coord(r, c, h, w, rot_k, flip_lr)[0], _d4_coord(r, c, h, w, rot_k, flip_lr)[1], o) for r, c, o in hills]
        mem_t = {
            "food_seen": [],
            "hill_foe_seen": [
                [_d4_coord(r, c, h, w, rot_k, flip_lr)[0], _d4_coord(r, c, h, w, rot_k, flip_lr)[1], o]
                for r, c, o in mem_a["hill_foe_seen"]
            ],
        }
        obs_t, wa_t, sa_t, ea_t, ma_t = _make_obs(
            ht, wt, mine=mine_t, foes=foes_t, hills=hills_t, water=w_t, seen=s_t, explored=e_t, memory=mem_t
        )
        t_agent = TemporalSyncTacticalV2Teacher(hill_lead=8, sync_window=3, max_sync_wait=2)
        got = t_agent.orders(obs_t, wa_t, sa_t, memory=ma_t, explored=ea_t)
        expected = np.asarray([perm[int(base_act[i])] for i in range(len(mine))], dtype=np.int64)
        assert np.array_equal(got, expected), f"D4 {name} 破坏等变性: {got} != {expected}"

    # 零迷雾泄漏检验：在未探索迷雾区填充水墙与虚拟敌方蚁丘，输出必须完全不变
    water_fog = water_a.copy()
    water_fog[:, w - 3 :] = True
    obs_fog, wf_a, sf_a, ef_a, mf_a = _make_obs(
        h, w, mine=mine, foes=foes, hills=hills + [(2, w - 2, 1)], water=water_fog, seen=seen_a, explored=exp_a, memory=mem_a
    )
    got_fog = TemporalSyncTacticalV2Teacher(hill_lead=8).orders(obs_fog, wf_a, sf_a, memory=mf_a, explored=ef_a)
    assert np.array_equal(got_fog, base_act)


def test_temporal_sync_teacher_waits_for_backup_in_buffer() -> None:
    # 构造 1v1 临界接战缓冲场景：先锋位于 (10, 11)（距敌丘 6 步、敌方位于 (10, 16)），
    # 友军增援位于 (10, 9)（落后 2 步），验证 TemporalSyncTacticalV2Teacher 暂缓孤军前冲并在己方蚁穴绝不驻留
    h, w = 24, 24
    obs, water_a, seen_a, exp_a, mem_a = _make_obs(
        h,
        w,
        mine=[(6, 6), (10, 9), (10, 11)],
        foes=[(10, 16, 1)],
        hills=[(6, 6, 0), (10, 17, 1)],
    )
    base_t = TacticalV2Teacher(hill_lead=8)
    sync_t = TemporalSyncTacticalV2Teacher(hill_lead=8, sync_window=3, max_sync_wait=2)
    base_act = base_t.orders(obs, water_a, seen_a, memory=mem_a, explored=exp_a)
    sync_act = sync_t.orders(obs, water_a, seen_a, memory=mem_a, explored=exp_a)

    # 己方蚁穴 (6, 6) 上的蚂蚁绝不驻留
    assert int(sync_act[0]) != HOLD
    # 先锋 (10, 11) 在原有策略会继续向东踏入近防危险区，而同步教师触发条件等待 (HOLD) 等待 (10, 9) 增援汇聚
    assert int(base_act[2]) != HOLD
    assert int(sync_act[2]) == HOLD
    assert 2 in sync_t.get_last_sync_waits()


def test_conditional_sync_buffer_gate_onnx_and_parity() -> None:
    weights_pt = MAIN_REPO / "runs" / "exp100" / "k4" / "best.pt"
    if not weights_pt.is_file():
        pytest.skip("runs/exp100/k4/best.pt 不存在")
    reg = resolve_registry()
    pt_base = load_exp100_pytorch_model(weights_pt, stay_detour_bias=6.0, stay_logit_bias=-0.75)
    gate_mod = ConditionalSyncBufferGate(pt_base, sync_stay_bonus=1.5).eval()

    out_dir = SCRATCH_ROOT / "test_sync_gate_model"
    verdict = verify_onnx_export_and_check(
        module=gate_mod,
        out_dir=out_dir,
        method="pytest ConditionalSyncBufferGate",
        registry_path=reg,
    )
    assert verdict["ok"] is True
    assert verdict["size_metric_bytes"] <= 131_072
    assert verdict["cell_bytes"] == 6
    assert verdict["bytes_at_max"] <= 89_280
    assert verdict["round_trip_failed"] == 0
    assert verdict["engine_digest"] == EXPECTED_ENGINE_DIGEST

    sess = ort.InferenceSession(str(out_dir / "model.onnx"), providers=["CPUExecutionProvider"])
    for h, w in ((24, 24), (36, 36), (120, 124)):
        b_np = np.zeros((1, 7, h, w), dtype=np.int8)
        b_np[0, 0, 10, 9] = 1
        b_np[0, 0, 10, 12] = 1
        b_np[0, 1, 10, 15] = 1
        b_np[0, 4, 4, 4] = 1
        b_np[0, 0, 4, 4] = 1
        b_np[0, 6, 2:18, 2:18] = 1
        m_np = np.zeros((1, 6, h, w), dtype=np.int8)

        with torch.no_grad():
            pol_pt, mem_pt = gate_mod(torch.from_numpy(b_np), torch.from_numpy(m_np))
            mask = gate_mod._compute_sync_mask(torch.from_numpy(b_np)).numpy()
        pol_ort, mem_ort = sess.run(None, {"board": b_np, "memory_in": m_np})

        assert mask[0, 0, 10, 12] == 1.0
        assert mask[0, 0, 4, 4] == 0.0
        ant_pts = [(10, 9), (10, 12), (4, 4)]
        rr = np.asarray([p[0] for p in ant_pts], dtype=np.int64)
        cc = np.asarray([p[1] for p in ant_pts], dtype=np.int64)
        assert np.array_equal(pol_pt.numpy()[0][:, rr, cc].argmax(axis=0), pol_ort[0][:, rr, cc].argmax(axis=0))
        assert float(np.max(np.abs(pol_pt.numpy()[0][:, rr, cc] - pol_ort[0][:, rr, cc]))) < 2e-2
        assert np.array_equal(mem_pt.numpy(), mem_ort)
    for mname, exp_ch in (("exp100_arb", 2), ("exp100_cal", 6)):
        mdir = MAIN_REPO / "models" / mname
        if (mdir / "model.onnx").is_file():
            pol = _FrozenONNXPolicy(model_dir=mdir)
            assert pol.mem_channels == exp_ch
            fake_obs = {
                "size": [24, 24],
                "hills": [[5, 5, 0], [18, 18, 1]],
                "mine": [[5, 5], [6, 5]],
                "foes": [[18, 18, 1]],
                "food": [],
                "water": {"rle": [576]},
                "vis": {"rle": [576]},
            }
            acts = pol.act(fake_obs, seat=0)
            assert len(acts) == 2 and all(0 <= a <= 4 for a in acts)


def test_t15_dual_flank_maps_valid_and_t16_regroup() -> None:
    cli = resolve_tinybrains_cli()
    reg = resolve_registry()
    SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    map_files: list[str] = []
    for force_n in (2, 3):
        for lag in (0, 1, 2, 3, 4):
            b = build_dual_flank_siege_map(lag=lag, force_n=force_n)
            mp = SCRATCH_ROOT / f"{b['id']}.json"
            mp.write_text(json.dumps(b), encoding="utf-8")
            map_files.append(str(mp))

    tb_home = SCRATCH_ROOT / "tb_home"
    tb_home.mkdir(parents=True, exist_ok=True)
    sub_env = os.environ.copy()
    sub_env["TINYBRAINS_REGISTRY"] = str(reg)
    sub_env["TINYBRAINS_HOME"] = str(tb_home)
    sub_env["TMPDIR"] = str(SCRATCH_ROOT)

    chk = subprocess.run(
        [cli, "maps", "check", *map_files],
        env=sub_env,
        capture_output=True,
        text=True,
    )
    assert chk.returncode == 0, f"tinybrains maps check 失败: {chk.stderr or chk.stdout}"

    r141 = run_exp141_lag_scan(
        out_dir=SCRATCH_ROOT / "t15_smoke",
        lags=(0, 3),
        forces=(2, 3),
        seeds=(11,),
        policies=("controlled_push", "temporal_sync"),
        registry_path=reg,
    )
    assert r141["curve"]["controlled_push"]["0"]["active_raze_conversion"] == 1.0
    assert r141["curve"]["controlled_push"]["0"]["active_raze_conversion"] > r141["curve"]["controlled_push"]["3"]["active_raze_conversion"]
    assert r141["curve"]["temporal_sync"]["3"]["active_raze_conversion"] >= r141["curve"]["controlled_push"]["3"]["active_raze_conversion"]

    r142 = run_exp142_freeze_perturbation(
        out_dir=SCRATCH_ROOT / "t16_smoke",
        seeds=(21,),
        policies=("tactical_v2", "temporal_sync"),
        registry_path=reg,
    )
    assert r142["summary"]["temporal_sync"]["post_freeze_regroup_rate"] == 1.0
    assert r142["summary"]["temporal_sync"]["post_freeze_wait_mean"] >= 1.0
    assert r142["summary"]["temporal_sync"]["post_freeze_raze_rate"] >= r142["summary"]["tactical_v2"]["post_freeze_raze_rate"]


def test_stage2_cli_smoke_end_to_end() -> None:
    reg = resolve_registry()
    smoke_out = SCRATCH_ROOT / "stage2_cli_smoke"
    cmd = [
        sys.executable,
        str((REPO_ROOT / "tools" / "run_idea014.py").resolve()),
        "stage2",
        "--smoke",
        "--cpu",
        "--no-flock",
        "--skip-eval",
        "--out-dir",
        str(smoke_out),
        "--models-root",
        str(SCRATCH_ROOT / "smoke_models"),
        "--registry",
        str(reg),
    ]
    tb_home = SCRATCH_ROOT / "tb_home"
    tb_home.mkdir(parents=True, exist_ok=True)
    sub_env = os.environ.copy()
    sub_env["TINYBRAINS_REGISTRY"] = str(reg)
    sub_env["TINYBRAINS_HOME"] = str(tb_home)
    sub_env["TMPDIR"] = str(SCRATCH_ROOT)
    sub_env["PYTHONPATH"] = f"{REPO_ROOT / 'baselines' / 'src'}:{REPO_ROOT}:{MAIN_REPO / 'tools'}"
    res = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=sub_env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"Stage 2 smoke CLI 失败:\n{res.stderr}\n{res.stdout}"
    summary_path = smoke_out / "exp144_summary.json"
    assert summary_path.is_file()
    doc = json.loads(summary_path.read_text(encoding="utf-8"))
    assert doc["smoke"] is True
    assert len(doc["seeds"]) == 1
    assert doc["seeds"][0]["verdict"]["ok"] is True
    assert doc["seeds"][0]["parity"]["pt_vs_ort_action_flips"] == 0
    assert doc["seeds"][0]["parity"]["tract_round_trip_failed"] == 0
