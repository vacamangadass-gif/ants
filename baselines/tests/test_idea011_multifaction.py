# IDEA-011 多阵营关系感知与战术博弈单元测试与集成验证套件：
# 覆盖 Datalogic 适配器逐比特一致性、Deep Sets F_cross 置换不变性/2p零值/D4等变性、
# OwnerAwareTacticalV2Teacher 2p等价性/多阵营反例/无未来偷窥、EXP-113 ONNX门禁、
# EXP-110 向量化战斗一致校验与 T04 区分，以及 Stage 2 CLI（EXP-111/EXP-112）冒烟验证。

import json
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import onnxruntime as ort
import pytest
import torch

_TESTS_DIR = Path(__file__).resolve().parent
_BASELINES_SRC = _TESTS_DIR.parent / "src"
_REPO_ROOT = _TESTS_DIR.parents[1]
for _p in (_BASELINES_SRC, _REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from tb_baselines import export, planes
from tb_baselines.idea011_multifaction import (
    EXPECTED_ENGINE_DIGEST,
    MULTIFACTION_BOARD_PLANES,
    OwnerAwareTacticalV2Teacher,
    apply_owner_transform_to_obs,
    build_idea011_model,
    compute_f_cross_numpy,
    decode_replays_stream,
    encode_multifaction,
    encode_multifaction_batch,
    engine_battle_vectorized,
    export_idea011_model,
    resolve_dist_dir,
    run_exp110_replay_audit,
    verify_m29_owner_permutation_invariance,
)
from tb_baselines.planes import Board, MOVES, N_PLANES, WAVEFRONT_N_MEMORY, remember
from tb_baselines.tactical_v2_teacher import TacticalV2Teacher
from tb_baselines.teacher import known
from tools import run_idea011


def _empty_rle(rows: int, cols: int) -> dict[str, list[int]]:
    return {"rle": [0, rows * cols]}


def _full_vis_rle(rows: int, cols: int) -> dict[str, list[int]]:
    return {"rle": [1, rows * cols]}


def _make_obs(
    rows: int = 24,
    cols: int = 24,
    mine: list[list[int]] | None = None,
    foes: list[list[int]] | None = None,
    food: list[list[int]] | None = None,
    hills: list[list[int]] | None = None,
    vis: np.ndarray | None = None,
    water: np.ndarray | None = None,
) -> dict:
    mine_l = mine if mine is not None else [[rows // 2, cols // 2]]
    if vis is None:
        vis_rle = _full_vis_rle(rows, cols)
    else:
        flat = vis.astype(np.uint8).ravel()
        diffs = np.diff(flat)
        chg = np.flatnonzero(diffs != 0) + 1
        starts = np.insert(chg, 0, 0)
        ends = np.append(chg, flat.size)
        runs: list[int] = []
        for s_i, e_i in zip(starts, ends):
            runs.extend([int(flat[s_i]), int(e_i - s_i)])
        vis_rle = {"rle": runs}
    if water is None:
        water_rle = _empty_rle(rows, cols)
    else:
        flat_w = water.astype(np.uint8).ravel()
        diffs_w = np.diff(flat_w)
        chg_w = np.flatnonzero(diffs_w != 0) + 1
        starts_w = np.insert(chg_w, 0, 0)
        ends_w = np.append(chg_w, flat_w.size)
        runs_w: list[int] = []
        for s_i, e_i in zip(starts_w, ends_w):
            runs_w.extend([int(flat_w[s_i]), int(e_i - s_i)])
        water_rle = {"rle": runs_w}
    return {
        "size": [rows, cols],
        "mine": mine_l,
        "ids": list(range(len(mine_l))),
        "foes": foes if foes is not None else [],
        "food": food if food is not None else [],
        "hills": hills if hills is not None else [],
        "water": water_rle,
        "vis": vis_rle,
    }


def _d4_transform_coord(r: int, c: int, rows: int, cols: int, op_idx: int) -> tuple[int, int, int, int]:
    if op_idx == 0:
        return r, c, rows, cols
    if op_idx == 1:
        return (cols - 1) - c, r, cols, rows
    if op_idx == 2:
        return (rows - 1) - r, (cols - 1) - c, rows, cols
    if op_idx == 3:
        return c, (rows - 1) - r, cols, rows
    if op_idx == 4:
        return r, (cols - 1) - c, rows, cols
    if op_idx == 5:
        return (rows - 1) - r, c, rows, cols
    if op_idx == 6:
        return c, r, cols, rows
    if op_idx == 7:
        return (cols - 1) - c, (rows - 1) - r, cols, rows
    raise ValueError(op_idx)


def test_fcross_2p_zero_and_numpy_pytorch_parity() -> None:
    obs_2p = _make_obs(
        rows=24,
        cols=24,
        mine=[[4, 4]],
        foes=[[5, 5, 1], [5, 6, 1], [6, 5, 1], [23, 23, 1]],
    )
    fc_np_2p = compute_f_cross_numpy(obs_2p)
    assert fc_np_2p.shape == (1, 1, 24, 24)
    assert float(np.max(np.abs(fc_np_2p))) == 0.0

    model = build_idea011_model(use_fcross=True, channels=40, blocks=3).eval()
    b_2p = torch.from_numpy(encode_multifaction(obs_2p))
    with torch.no_grad():
        fc_pt_2p = model.compute_f_cross(b_2p)
    assert float(fc_pt_2p.abs().max().item()) == 0.0

    # 多阵营稠密簇应严格满足 0.25 * clamp(0.5 * ((sum n_k)^2 - sum n_k^2), max=8)
    obs_mf = _make_obs(
        rows=24,
        cols=28,
        mine=[[12, 12]],
        foes=[
            [0, 0, 1],
            [0, 1, 2],
            [23, 27, 3],
            [1, 0, 4],
            [10, 10, 2],
            [10, 11, 2],
            [11, 12, 5],
            [11, 13, 6],
        ],
    )
    fc_np_mf = compute_f_cross_numpy(obs_mf)
    with torch.no_grad():
        fc_pt_mf = model.compute_f_cross(torch.from_numpy(encode_multifaction(obs_mf))).numpy()
    assert fc_np_mf.shape == (1, 1, 24, 28)
    assert float(fc_np_mf.max()) > 0.0
    assert float(fc_np_mf.max()) <= 2.0 + 1e-6
    np.testing.assert_allclose(fc_np_mf, fc_pt_mf, atol=1e-6)
    # 环面角格 (0, 0) 与 (23, 27) 跨界互为攻击邻域（dr=1, dc=1, d2=2 <= 5）
    assert fc_np_mf[0, 0, 0, 0] > 0.0


def test_fcross_and_net_m29_owner_permutation_and_d4_equivariance() -> None:
    torch.manual_seed(20261227)
    model = build_idea011_model(use_fcross=True, channels=40, blocks=3, k_steps=8, arbitrate_rounds=3).eval()
    rng = random.Random(101)

    obs_list = []
    for _ in range(12):
        foes = []
        used = {(12, 12), (12, 13)}
        for _f in range(14):
            r, c = rng.randrange(24), rng.randrange(28)
            if (r, c) in used:
                continue
            used.add((r, c))
            foes.append([r, c, rng.randint(1, 7)])
        obs_list.append(
            _make_obs(
                rows=24,
                cols=28,
                mine=[[12, 12], [12, 13]],
                foes=foes,
                food=[[3, 4], [20, 22]],
                hills=[[12, 10, 0], [5, 18, rng.randint(1, 7)]],
            )
        )

    m29 = verify_m29_owner_permutation_invariance(model, obs_list, seed=20261227)
    assert m29["cases_checked"] == 12
    assert m29["action_flips"] == 0
    assert m29["m29_flip_rate"] == 0.0
    assert m29["max_logit_diff"] < 1e-5

    # 验证 D4 8 重变换在环面上对 F_cross 保持严格等变
    obs_rect = obs_list[0]
    fc_orig = compute_f_cross_numpy(obs_rect)[0, 0]
    rows, cols = int(obs_rect["size"][0]), int(obs_rect["size"][1])
    for op_idx in range(8):
        nr, nc = (_d4_transform_coord(0, 0, rows, cols, op_idx)[2], _d4_transform_coord(0, 0, rows, cols, op_idx)[3])
        foes_t = []
        for fr, fc, fo in obs_rect["foes"]:
            tr, tc, _, _ = _d4_transform_coord(fr, fc, rows, cols, op_idx)
            foes_t.append([tr, tc, fo])
        mine_t = []
        for mr, mc in obs_rect["mine"]:
            tr, tc, _, _ = _d4_transform_coord(mr, mc, rows, cols, op_idx)
            mine_t.append([tr, tc])
        obs_t = _make_obs(rows=nr, cols=nc, mine=mine_t, foes=foes_t)
        fc_t = compute_f_cross_numpy(obs_t)[0, 0]
        expected_t = torch.from_numpy(fc_orig.copy()).unsqueeze(0).unsqueeze(0)
        if op_idx == 1:
            expected_t = torch.rot90(expected_t, 1, dims=(-2, -1))
        elif op_idx == 2:
            expected_t = torch.rot90(expected_t, 2, dims=(-2, -1))
        elif op_idx == 3:
            expected_t = torch.rot90(expected_t, 3, dims=(-2, -1))
        elif op_idx == 4:
            expected_t = torch.flip(expected_t, dims=(-1,))
        elif op_idx == 5:
            expected_t = torch.flip(expected_t, dims=(-2,))
        elif op_idx == 6:
            expected_t = expected_t.transpose(-2, -1)
        elif op_idx == 7:
            expected_t = torch.flip(expected_t, dims=(-2, -1)).transpose(-2, -1)
        np.testing.assert_allclose(fc_t, expected_t[0, 0].numpy(), atol=1e-6)


def test_owner_aware_teacher_2p_equivalence_d4_fog_and_counterexample() -> None:
    t_owner = OwnerAwareTacticalV2Teacher(hill_lead=8)
    t_blind = TacticalV2Teacher(hill_lead=8)

    # 1. 在纯 2p（仅单一敌方 owner=1）上与基线 TacticalV2Teacher 逐比特相等
    obs_2p = _make_obs(
        rows=24,
        cols=24,
        mine=[[12, 10], [12, 9], [10, 10]],
        foes=[[12, 13, 1], [11, 13, 1], [15, 15, 1]],
        food=[[8, 8], [13, 10]],
        hills=[[12, 6, 0], [12, 18, 1]],
    )
    w, seen = known(obs_2p)
    a_own = t_owner.orders(obs_2p, w, seen)
    a_bld = t_blind.orders(obs_2p, w, seen)
    np.testing.assert_array_equal(a_own, a_bld)

    # 2. 跨阵营反例：owner=2 两个敌军 (10,14)/(9,13) 在视野内锁死 owner=1 孤敌 (11,13)，
    #    我方蚂蚁在 (12,10) 仅一步即可安全摧毁敌方蚁穴 (12,11) 并存活
    obs_cf = _make_obs(
        rows=24,
        cols=24,
        mine=[[12, 10]],
        foes=[[11, 13, 1], [10, 14, 2], [9, 13, 2]],
        hills=[[12, 4, 0], [12, 11, 1]],
    )
    w_cf, seen_cf = known(obs_cf)
    act_cf_owner = t_owner.orders(obs_cf, w_cf, seen_cf)
    # 编号置换不变性（M29）：交换 owner 1<->5, 2<->7 后决策完全相同
    obs_cf_perm = apply_owner_transform_to_obs(obs_cf, mode="permute", owner_perm={1: 5, 2: 7, 3: 4, 4: 6, 5: 1, 6: 3, 7: 2})
    act_cf_perm = t_owner.orders(obs_cf_perm, w_cf, seen_cf)
    np.testing.assert_array_equal(act_cf_owner, act_cf_perm)
    assert int(act_cf_owner[0]) == MOVES.index("E")

    # 3. 零未来动作偷窥验证：构造两份仅迷雾外或未来不可见区域不同的观测，教师输出必须严格相同
    vis_mask = Board(24, 24).dilate(Board(24, 24).scatter([[12, 10]]), planes.VIEW_RADIUS2).astype(bool)
    obs_vis_a = _make_obs(
        rows=24,
        cols=24,
        mine=[[12, 10]],
        foes=[[11, 13, 1], [10, 14, 2], [0, 0, 3]],
        hills=[[12, 11, 1], [2, 2, 3]],
        vis=vis_mask,
    )
    obs_vis_b = _make_obs(
        rows=24,
        cols=24,
        mine=[[12, 10]],
        foes=[[11, 13, 1], [10, 14, 2], [1, 1, 4], [2, 3, 5]],
        hills=[[12, 11, 1], [2, 2, 4]],
        vis=vis_mask,
    )
    wa, sa = known(obs_vis_a)
    wb, sb = known(obs_vis_b)
    np.testing.assert_array_equal(t_owner.orders(obs_vis_a, wa, sa), t_owner.orders(obs_vis_b, wb, sb))

    # 4. 8 重 D4 对称等变性验证（多阵营场景）
    d4_move_maps = [
        [0, 1, 2, 3, 4],
        [3, 0, 1, 2, 4],
        [2, 3, 0, 1, 4],
        [1, 2, 3, 0, 4],
        [0, 3, 2, 1, 4],
        [2, 1, 0, 3, 4],
        [3, 2, 1, 0, 4],
        [1, 0, 3, 2, 4],
    ]
    rows, cols = 24, 24
    base_mv = int(act_cf_owner[0])
    for op_idx in range(8):
        mine_t = [list(_d4_transform_coord(r, c, rows, cols, op_idx)[:2]) for r, c in obs_cf["mine"]]
        foes_t = [list(_d4_transform_coord(r, c, rows, cols, op_idx)[:2]) + [fo] for r, c, fo in obs_cf["foes"]]
        hills_t = [list(_d4_transform_coord(r, c, rows, cols, op_idx)[:2]) + [ho] for r, c, ho in obs_cf["hills"]]
        obs_d4 = _make_obs(rows=rows, cols=cols, mine=mine_t, foes=foes_t, hills=hills_t)
        wd, sd = known(obs_d4)
        mv_d4 = int(t_owner.orders(obs_d4, wd, sd)[0])
        assert mv_d4 == d4_move_maps[op_idx][base_mv]


def test_exp113_onnx_export_adapter_conformance_and_m29_ort_parity(tmp_path: Path) -> None:
    torch.manual_seed(20261227)
    model = build_idea011_model(use_fcross=True, channels=40, blocks=3, k_steps=8, arbitrate_rounds=3)
    out_dir = tmp_path / "idea011_test_export"
    info = export_idea011_model(
        model,
        out_dir=out_dir,
        model_name="tb.idea011_test",
        method="EXP-113 pytest gate check",
        use_fcross=True,
        stay_detour_bias=6.0,
        stay_logit_bias=-0.75,
        repro="pytest test_idea011_multifaction",
    )
    verdict = info["verdict"]
    assert verdict["ok"] is True
    assert verdict["engine_digest"] == EXPECTED_ENGINE_DIGEST
    assert int(verdict["size_metric_bytes"]) <= 131_072
    assert int(verdict["ops_max"]) <= 1_000_000
    assert int(verdict["memory"]["cell_bytes"]) == 6
    assert int(verdict["memory"]["round_trip"]["failed"]) == 0
    assert verdict["surface"]["ok"] is True
    assert verdict["surface"]["op_not_allowed"] == []

    # 校验 tinybrains adapt 在参考观测上的逐元素相等与 M29 ONNX Runtime 推理零翻转
    cli = run_idea011.resolve_cli()
    adapt_dir = tmp_path / "adapt_check"
    subprocess.run(
        [cli, "adapt", str(out_dir / "model.onnx"), str(out_dir / "manifest.json"), "--out", str(adapt_dir)],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    idx = json.loads((adapt_dir / "index.json").read_text(encoding="utf-8"))
    assert len(idx["cases"]) >= 200
    max_diff = 0
    multifaction_obs: list[dict] = []
    for c in idx["cases"][:40]:
        obs = json.loads((adapt_dir / f"case-{c['case']}" / "observation.json").read_text(encoding="utf-8"))
        theirs = np.load(adapt_dir / f"case-{c['case']}" / "board.npy")
        ours = encode_multifaction(obs)
        assert ours.shape[1] == MULTIFACTION_BOARD_PLANES
        max_diff = max(max_diff, int(np.max(np.abs(theirs.astype(np.int32) - ours.astype(np.int32)))))
        if len({int(f[2]) for f in obs.get("foes", [])}) >= 2 and obs.get("mine"):
            multifaction_obs.append(obs)
    assert max_diff == 0

    sess = ort.InferenceSession(str(out_dir / "model.onnx"), providers=["CPUExecutionProvider"])
    rng = random.Random(20261227)
    ort_flips = 0
    ort_total = 0
    for obs in multifaction_obs[:15]:
        r, c = int(obs["size"][0]), int(obs["size"][1])
        m0 = np.zeros((1, WAVEFRONT_N_MEMORY, r, c), dtype=np.int8)
        p0, mem0 = sess.run(None, {"board": encode_multifaction(obs), "memory_in": m0})
        perm = list(range(1, 8))
        rng.shuffle(perm)
        pmap = {k: v for k, v in zip(range(1, 8), perm)}
        obs_p = apply_owner_transform_to_obs(obs, mode="permute", owner_perm=pmap)
        pp, memp = sess.run(None, {"board": encode_multifaction(obs_p), "memory_in": m0})
        np.testing.assert_array_equal(mem0, memp)
        for ar, ac in obs["mine"]:
            ort_total += 1
            if int(np.argmax(p0[0, :, ar, ac])) != int(np.argmax(pp[0, :, ar, ac])):
                ort_flips += 1
    assert ort_total > 0
    assert ort_flips == 0


def test_exp110_battle_parity_per_seat_id_and_t04_separation() -> None:
    # 验证同 ant_id 跨席位不碰撞（per-seat (owner, ant_id)）
    ants = [(5, 5, 0, 0), (5, 7, 1, 0), (4, 7, 2, 0), (15, 15, 3, 0)]
    dead_true, focus_true, _ = engine_battle_vectorized(ants, rows=20, cols=20, collapse_other_than=None)
    assert focus_true.tolist() == [2, 2, 2, 0]
    assert dead_true == {(0, 0), (1, 0), (2, 0)}

    # 反事实合并 1..P-1 阵营：seat 1 和 seat 2 焦点被错算成各对 1（来自 seat 0）而非 2，从而反转 seat 1/2 存活
    dead_cf, focus_cf, _ = engine_battle_vectorized(ants, rows=20, cols=20, collapse_other_than=0)
    assert focus_cf.tolist() == [2, 1, 1, 0]
    assert dead_cf == {(0, 0)}

    # 在真实 4p/6p 回放样本上检验 engine_battle_mismatches == 0 与 T04 区分
    arb_dir = run_idea011.MAIN_ROOT / "runs" / "exp101" / "live76_cal_vs_100arb_replays"
    sample_replays = sorted(arb_dir.glob("*4p*.json"))[:4]
    if not sample_replays:
        pytest.fail("未找到真实 4p 回放目录以验证 T05 一致性")
    audit = run_exp110_replay_audit(
        sample_replays,
        dist_dir=resolve_dist_dir(),
        run_t06_teacher=True,
        t06_max_turns_per_match=10,
        t06_max_matches=2,
        hill_lead=8,
    )
    assert audit["engine_battle_mismatches"] == 0
    assert audit["turns_checked"] > 100
    assert audit["m23_multi_owner_vis_rate"] > 0.0
    assert audit["t06_matches_evaluated"] == 2
    decoded = list(decode_replays_stream(sample_replays[:1], dist_dir=resolve_dist_dir()))
    assert len(decoded) == 1

    # 校验 StatefulONNXOpponent 兼容 6 通道 wavefront（exp100_cal）与 2 通道 where（exp085_fix）
    sample_obs = _make_obs(rows=24, cols=24, mine=[[12, 12]], foes=[[10, 10, 1], [14, 14, 2]], hills=[[12, 10, 0]])
    models_root = run_idea011.resolve_asset("models")
    for opp_name, expected_mem_ch in (("exp100_cal", 6), ("exp085_fix", 2)):
        opp_dir = models_root / opp_name
        drv = run_idea011.StatefulONNXOpponent(opp_dir, name=opp_name)
        assert drv.mem_channels == expected_mem_ch
        ord_str, next_mem = drv.act(sample_obs, None)
        assert len(ord_str) == 1
        ord_str2, _ = drv.act(sample_obs, next_mem)
        assert len(ord_str2) == 1


def test_stage2_cli_smoke_exp111_exp112(tmp_path: Path) -> None:
    # 核验 CLI 全部支持模式与 batch_size <= 64 护栏
    for mode_name in ("exp110", "exp113", "exp111", "exp112", "exp114", "stage1"):
        parsed = run_idea011.build_parser().parse_args(["--mode", mode_name])
        assert parsed.mode == mode_name
    with pytest.raises(ValueError, match="batch_size <= 64"):
        run_idea011._train_idea011_bc_model(
            data_path=tmp_path / "none.jsonl.gz",
            out_dir=tmp_path / "bad_out",
            use_fcross=True,
            epochs=1,
            batch_size=128,
            lr=1e-3,
            seed=1,
        )

    # 使用真实 data/exp100_agg_k4.jsonl.gz 前 800 行执行 EXP-111（--smoke, CPU 冒烟验证, C 与 D 组, batch<=64, bc_workers=0）与 EXP-112 负对照验证
    runs_root = tmp_path / "runs"
    models_root = tmp_path / "models"
    args_111 = run_idea011.build_parser().parse_args(
        [
            "--mode",
            "exp111",
            "--runs-root",
            str(runs_root),
            "--models-root",
            str(models_root),
            "--groups",
            "C",
            "D",
            "--seeds",
            "20261227",
            "--batch-size",
            "32",
            "--max-rows",
            "160",
            "--device",
            "cpu",
            "--smoke",
        ]
    )
    res111 = run_idea011.cmd_exp111(args_111)
    assert set(res111["models"].keys()) == {"C_s20261227", "D_s20261227"}
    hist_d = json.loads((runs_root / "exp111_smoke" / "D_s20261227" / "history.json").read_text(encoding="utf-8"))
    assert hist_d["bc_workers"] == 0
    assert hist_d["batch_size"] == 32
    assert res111["models"]["D_s20261227"]["size_metric_bytes"] <= 131_072

    args_112 = run_idea011.build_parser().parse_args(
        [
            "--mode",
            "exp112",
            "--runs-root",
            str(runs_root),
            "--models-root",
            str(models_root),
            "--seeds",
            "20261227",
            "--batch-size",
            "32",
            "--smoke",
        ]
    )
    res112 = run_idea011.cmd_exp112(args_112)
    assert "D" in res112["val_accuracy_by_mode"]
    assert res112["val_accuracy_by_mode"]["D"]["normal"] == res112["val_accuracy_by_mode"]["D"]["permute"]
    assert isinstance(res112["m29"], dict)
    assert res112["m29"]["m29_flip_rate"] == 0.0


def test_exp111_bc_workers_prefetch_order_and_training_parity(tmp_path: Path) -> None:
    import gzip
    from tb_baselines.train import bc as bc_mod

    assert run_idea011.build_parser().parse_args(["--mode", "exp111"]).bc_workers == 0
    assert run_idea011.build_parser().parse_args(["--mode", "exp111", "--bc-workers", "2"]).bc_workers == 2

    data_gz = tmp_path / "tiny_idea011.jsonl.gz"
    header = {"kind": "teacher-rollout", "engine_digest": EXPECTED_ENGINE_DIGEST}
    obs_base = _make_obs(
        rows=24,
        cols=24,
        mine=[[6, 6], [8, 9]],
        foes=[[14, 14, 1], [16, 15, 2]],
        food=[[6, 8]],
        hills=[[2, 2, 0], [18, 18, 1]],
    )
    with gzip.open(data_gz, "wt", encoding="utf-8") as f:
        f.write(json.dumps(header) + "\n")
        for ep in range(6):
            for t in range(3):
                act = "EN" if (ep + t) % 2 == 0 else "SW"
                f.write(json.dumps({"o": obs_base, "k": [ep, 0, t], "a": act}, separators=(",", ":")) + "\n")

    rows = bc_mod.Rows(data_gz)
    model_cpu = build_idea011_model(use_fcross=True, channels=40, blocks=3).eval()
    rows.wavefront_planes = int(getattr(model_cpu, "memory_planes", WAVEFRONT_N_MEMORY))
    rows.wavefront_mem_zlib = bc_mod.precompute_wavefront_memory(rows, model_cpu.step_memory_i8, rows.wavefront_planes)
    del model_cpu

    chunks = bc_mod.batches(rows, list(range(len(rows))), 4, random.Random(7), shuffle=True)
    seq_batches = [
        run_idea011._prepare_idea011_batch(rows, ch, use_fcross=True, board_balance="sqrt")
        for ch in chunks
    ]
    pre_batches = list(
        run_idea011._prefetched_idea011_batches(
            rows,
            chunks,
            use_fcross=True,
            board_balance="sqrt",
            workers=2,
            prefetch=3,
        )
    )
    assert len(seq_batches) == len(pre_batches)
    for sb, pb in zip(seq_batches, pre_batches):
        for t_seq, t_pre in zip(sb, pb):
            assert torch.equal(t_seq, t_pre)

    out0 = tmp_path / "run_w0"
    out2 = tmp_path / "run_w2"
    pt0 = run_idea011._train_idea011_bc_model(
        data_path=data_gz,
        out_dir=out0,
        use_fcross=True,
        epochs=2,
        batch_size=4,
        lr=1e-3,
        seed=20261227,
        device_pref="cpu",
        bc_workers=0,
    )
    pt2 = run_idea011._train_idea011_bc_model(
        data_path=data_gz,
        out_dir=out2,
        use_fcross=True,
        epochs=2,
        batch_size=4,
        lr=1e-3,
        seed=20261227,
        device_pref="cpu",
        bc_workers=2,
    )
    h0 = json.loads((out0 / "history.json").read_text(encoding="utf-8"))
    h2 = json.loads((out2 / "history.json").read_text(encoding="utf-8"))
    assert h0["bc_workers"] == 0
    assert h2["bc_workers"] == 2
    for ep0, ep2 in zip(h0["epochs"], h2["epochs"]):
        assert abs(ep0["train_loss"] - ep2["train_loss"]) < 1e-6
        assert abs(ep0["val_loss"] - ep2["val_loss"]) < 1e-6

    sd0 = torch.load(pt0, map_location="cpu", weights_only=True)["trunk"]
    sd2 = torch.load(pt2, map_location="cpu", weights_only=True)["trunk"]
    assert set(sd0.keys()) == set(sd2.keys())
    for k in sd0:
        assert torch.allclose(sd0[k], sd2[k], atol=1e-6)
