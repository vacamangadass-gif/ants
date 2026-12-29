# IDEA-011（多阵营关系感知与战术博弈）完整实验流水线与自包含 CLI：
# 支持 Stage 1（EXP-110 T05/T06 4p/6p 回放反事实审计 + 强对手复模拟、EXP-113 ONNX/适配器准入探针）
# 与 Stage 2（EXP-111 2x2 析因 × 3 种子训练、EXP-112 置换/打乱/合并负对照、EXP-114 留出盲测与 10,000-Bootstrap 裁决）。

from __future__ import annotations

import argparse
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import contextlib
import fcntl
import gzip
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from typing import Any
import zlib

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BASELINES_SRC = _REPO_ROOT / "baselines" / "src"
_LOCAL_TOOLS = _REPO_ROOT / "tools"
_MAIN_TOOLS = Path("/home/host/project/ants/tools")
for _p in (_BASELINES_SRC, _REPO_ROOT, _LOCAL_TOOLS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
if _MAIN_TOOLS.exists() and str(_MAIN_TOOLS) not in sys.path:
    sys.path.insert(0, str(_MAIN_TOOLS))

from tb_baselines import export, nets, planes
from tb_baselines.collect import update_explored_from_obs
from tb_baselines.env import Env, orders_from_indices
from tb_baselines.idea011_multifaction import (
    EXPECTED_ENGINE_DIGEST,
    MISSING,
    MULTIFACTION_BOARD_PLANES,
    OwnerAwareTacticalV2Teacher,
    apply_owner_transform_to_obs,
    build_idea011_model,
    compute_f_cross_numpy,
    encode_multifaction,
    encode_multifaction_batch,
    export_idea011_model,
    run_exp110_replay_audit,
    verify_m29_owner_permutation_invariance,
)
from tb_baselines.planes import WAVEFRONT_N_MEMORY, encode_memory, remember
from tb_baselines.tactical_v2_teacher import TacticalV2Teacher
from tb_baselines.teacher import DELTAS, known
from tb_baselines.train import bc

_DEFAULT_MAIN_CAND = Path("/home/host/project/ants")
MAIN_ROOT = Path(os.environ.get("ANTS_MAIN_ROOT", str(_DEFAULT_MAIN_CAND if _DEFAULT_MAIN_CAND.exists() else _REPO_ROOT)))
LOCAL_GPU_LOCK = MAIN_ROOT / "runs" / "cluster_locks" / "local_gpu.lock"
DEFAULT_RUNS_ROOT = MAIN_ROOT / "runs" / "idea011"
DEFAULT_MODELS_ROOT = MAIN_ROOT / "models"
DEFAULT_REGISTRY = str((MAIN_ROOT / "baselines" / "games.toml").resolve())

for _bin_dir in (_REPO_ROOT / "bin", Path("/home/linuxbrew/.linuxbrew/bin")):
    if _bin_dir.exists() and str(_bin_dir) not in os.environ.get("PATH", ""):
        os.environ["PATH"] = f"{_bin_dir}:{os.environ.get('PATH', '')}"


def resolve_cli() -> str:
    local_bin = _REPO_ROOT / "bin" / "tinybrains"
    found = os.environ.get("TINYBRAINS") or shutil.which("tinybrains")
    if found:
        return found
    if local_bin.exists():
        return str(local_bin)
    brew_cli = Path("/home/linuxbrew/.linuxbrew/bin/tinybrains")
    if brew_cli.exists():
        return str(brew_cli)
    raise FileNotFoundError("未找到 tinybrains 可执行文件")


def resolve_asset(rel: str, explicit: Path | None = None) -> Path:
    if explicit is not None:
        if not explicit.exists():
            raise FileNotFoundError(f"显式指定路径不存在: {explicit}")
        return explicit.resolve()
    for base in (_REPO_ROOT, MAIN_ROOT):
        cand = base / rel
        if cand.exists():
            return cand.resolve()
    raise FileNotFoundError(f"未找到只读资产 '{rel}'")


@contextlib.contextmanager
def gpu_execution_guard(use_local_flock: bool):
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if not use_local_flock:
        yield
        return
    LOCAL_GPU_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCAL_GPU_LOCK, "w", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)


def _select_repr_4p6p_maps(maps_dir: Path, per_seat: int = 6) -> list[Path]:
    by_sc: dict[int, list[Path]] = defaultdict(list)
    for p in sorted(maps_dir.glob("*.json")):
        if p.name.startswith("_"):
            continue
        obj = json.loads(p.read_text(encoding="utf-8"))
        sc = int(obj.get("players", 0))
        if sc in (4, 6):
            by_sc[sc].append(p)
    picked: list[Path] = []
    for sc in (4, 6):
        cands = by_sc[sc]
        if len(cands) <= per_seat:
            picked.extend(cands)
        else:
            step = len(cands) / float(per_seat)
            picked.extend(cands[int(i * step)] for i in range(per_seat))
    return picked


def _run_strong_4p6p_matches(
    out_replays_dir: Path,
    maps_dir: Path,
    models_root: Path,
    registry: str,
    max_turns: int = 400,
    seed: int = 20261227,
) -> list[Path]:
    if out_replays_dir.exists():
        shutil.rmtree(out_replays_dir)
    out_replays_dir.mkdir(parents=True, exist_ok=True)

    maps = _select_repr_4p6p_maps(maps_dir, per_seat=4)
    strong_pool = ["exp100_cal", "exp100_arb", "exp101_cal", "exp085_fix", "exp033"]
    available = [m for m in strong_pool if (models_root / m / "model.onnx").is_file()]
    if "exp100_cal" not in available or len(available) < 3:
        raise FileNotFoundError(f"缺少强对手模型集合: {available}")

    rows: list[dict[str, Any]] = []
    for idx_m, mpath in enumerate(maps):
        board_obj = json.loads(mpath.read_text(encoding="utf-8"))
        sc = int(board_obj["players"])
        others = [m for m in available if m != "exp100_cal"]
        for t in range(2):
            lineup = [others[(idx_m + t + j) % len(others)] for j in range(sc - 1)]
            focal_seat = (idx_m + t) % sc
            lineup.insert(focal_seat, "exp100_cal")
            mid = f"strong-{sc}p-{mpath.stem}-t{t}-exp100_cal"
            rows.append({
                "id": mid,
                "seed": seed + idx_m * 100 + t,
                "map": str(mpath.resolve()),
                "seat_count": sc,
                "seats": [
                    {
                        "seat": s_i,
                        "label": lbl,
                        "weights": str((models_root / lbl / "model.onnx").resolve()),
                        "manifest": str((models_root / lbl / "manifest.json").resolve()),
                    }
                    for s_i, lbl in enumerate(lineup)
                ],
            })

    cli = resolve_cli()
    env = os.environ.copy()
    env["TINYBRAINS_REGISTRY"] = registry
    # tinybrains 要求同一批波次内 seat_count 一致，因此按 4p / 6p 分桶串行执行
    by_sc: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_sc[int(row["seat_count"])].append(row)
    for sc_key, sc_rows in sorted(by_sc.items()):
        batch_file = out_replays_dir / f"_batch_strong_{sc_key}p.json"
        batch_file.write_text(json.dumps({"game": "ants", "vars": {"max_turns": max_turns}, "rows": sc_rows}), encoding="utf-8")
        res = subprocess.run([cli, str(batch_file), "--out", str(out_replays_dir)], cwd=str(_REPO_ROOT), capture_output=True, text=True, env=env)
        batch_file.unlink(missing_ok=True)
        if res.returncode != 0:
            raise RuntimeError(f"强对手 {sc_key}p 对局执行失败:\n{res.stderr or res.stdout}")
    return sorted(p for p in out_replays_dir.glob("*.json") if not p.name.startswith("_"))


class StatefulONNXOpponent:
    """兼容 0/2/6 通道记忆端口与 7/8 通道棋盘输入的 ONNX 对手推理器，按对局与席位严格隔离状态。"""

    def __init__(self, model_dir: Path, name: str | None = None) -> None:
        self.name = name or model_dir.name
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_dir / "model.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        in_map = {inp.name: inp for inp in self.session.get_inputs()}
        b_shape = in_map["board"].shape
        self.board_channels = int(b_shape[1]) if len(b_shape) >= 2 and isinstance(b_shape[1], int) else planes.N_PLANES
        self.uses_memory = "memory_in" in in_map
        self.mem_channels = 0
        if self.uses_memory:
            m_shape = in_map["memory_in"].shape
            self.mem_channels = int(m_shape[1]) if len(m_shape) >= 2 and isinstance(m_shape[1], int) else 2
        self.output_names = [o.name for o in self.session.get_outputs()]

    def act(
        self,
        obs: dict[str, Any],
        seat_mem_state: Any,
    ) -> tuple[str, Any]:
        mine = obs.get("mine", [])
        rows, cols = int(obs["size"][0]), int(obs["size"][1])
        board_np = encode_multifaction(obs) if self.board_channels == MULTIFACTION_BOARD_PLANES else planes.encode(obs)
        feed: dict[str, np.ndarray] = {"board": board_np}
        if self.uses_memory:
            if self.mem_channels == 2:
                feed["memory_in"] = encode_memory(seat_mem_state, (rows, cols))
            else:
                if not isinstance(seat_mem_state, np.ndarray) or seat_mem_state.shape != (1, self.mem_channels, rows, cols):
                    feed["memory_in"] = np.zeros((1, self.mem_channels, rows, cols), dtype=np.int8)
                else:
                    feed["memory_in"] = seat_mem_state

        outs = self.session.run(self.output_names, feed)
        logits = outs[0]
        next_mem = seat_mem_state
        if self.uses_memory:
            if self.mem_channels == 2:
                next_mem = remember(seat_mem_state, obs, mode="where")
            elif len(outs) >= 2:
                next_mem = np.asarray(outs[1], dtype=np.int8)

        if not mine:
            return "", next_mem
        rr = np.asarray([int(p[0]) for p in mine], dtype=np.int64)
        cc = np.asarray([int(p[1]) for p in mine], dtype=np.int64)
        moves = logits[0, :, rr, cc].argmax(axis=-1)
        return orders_from_indices(moves, [len(mine)])[0], next_mem


def _run_paired_4p6p_teacher_env_rollout(
    maps_dir: Path,
    models_root: Path,
    registry: str,
    max_turns: int = 150,
    seed: int = 20261227,
) -> dict[str, Any]:
    """在真实 tinybrains 引擎环境上对 OwnerAwareTacticalV2Teacher 与 TacticalV2Teacher
    执行严格同棋盘、同种子、同对手的多席位配对推演，直接测定主动摧毁敌方蚁穴差值。
    """
    os.environ["TINYBRAINS_REGISTRY"] = registry
    maps = _select_repr_4p6p_maps(maps_dir, per_seat=3)
    opps = ["exp100_arb", "exp085_fix", "exp033"]
    opp_drivers = [StatefulONNXOpponent(models_root / nm, name=nm) for nm in opps if (models_root / nm / "model.onnx").is_file()]

    results = {}
    for label, teacher_cls in (("owner_aware", OwnerAwareTacticalV2Teacher), ("owner_blind", TacticalV2Teacher)):
        raze_attempts = 0
        confirmed_active_razes = 0
        rank_pcts: list[float] = []
        scores: list[int] = []
        for idx_m, mp in enumerate(maps):
            with Env(waves=1, matches_per_wave=1, max_turns=max_turns, seed=seed + idx_m * 31, maps=str(mp)) as env:
                step = env.reset()
                focal_teacher = teacher_cls(hill_lead=8)
                mem_by_seat: dict[int, Any] = {}
                exp_by_seat: dict[int, np.ndarray | None] = {}
                focal_seat = 0
                pending_raze_targets: set[tuple[int, int]] = set()
                while step.seats:
                    actions: list[str] = []
                    focal_obs_now: dict[str, Any] | None = None
                    focal_mv_now: np.ndarray | None = None
                    for s in step.seats:
                        obs = s.obs
                        sid = int(s.seat)
                        if sid == focal_seat:
                            if pending_raze_targets:
                                alive_now = {(int(m[0]), int(m[1])) for m in obs.get("mine", [])}
                                confirmed_active_razes += len(pending_raze_targets & alive_now)
                                pending_raze_targets.clear()
                            w, seen = known(obs)
                            exp_by_seat[sid] = update_explored_from_obs(exp_by_seat.get(sid), obs)
                            mv = focal_teacher.orders(obs, w, seen, mem_by_seat.get(sid), explored=exp_by_seat[sid])
                            actions.append(orders_from_indices(mv, [len(obs["mine"])])[0])
                            mem_by_seat[sid] = remember(mem_by_seat.get(sid), obs, mode="where")
                            focal_obs_now = obs
                            focal_mv_now = mv
                        else:
                            drv = opp_drivers[(sid + idx_m) % len(opp_drivers)]
                            ord_s, nxt_m = drv.act(obs, mem_by_seat.get(sid))
                            actions.append(ord_s)
                            mem_by_seat[sid] = nxt_m
                    if focal_obs_now is not None and focal_mv_now is not None:
                        vis_eh = {(int(h[0]), int(h[1])) for h in focal_obs_now.get("hills", []) if int(h[2]) != 0}
                        if vis_eh:
                            r_f, c_f = int(focal_obs_now["size"][0]), int(focal_obs_now["size"][1])
                            food_f = {(int(fd[0]), int(fd[1])) for fd in focal_obs_now.get("food", [])}
                            w_f, _ = known(focal_obs_now)
                            for idx_a, (ar, ac) in enumerate(focal_obs_now.get("mine", [])):
                                act_idx = int(focal_mv_now[idx_a])
                                dr, dc = DELTAS[act_idx] if 0 <= act_idx < len(DELTAS) else (0, 0)
                                nr, nc = (int(ar) + dr) % r_f, (int(ac) + dc) % c_f
                                if w_f[nr, nc] or (nr, nc) in food_f:
                                    nr, nc = int(ar), int(ac)
                                if (nr, nc) in vis_eh:
                                    pending_raze_targets.add((nr, nc))
                            raze_attempts += len(pending_raze_targets)
                    step = env.step(actions)
                    if step.ended:
                        e = step.ended[0]
                        sc = e.seat_count
                        my_r = e.ranks[focal_seat]
                        better = sum(1 for r in e.ranks if r > my_r)
                        tied = max(0, sum(1 for r in e.ranks if r == my_r) - 1)
                        rank_pcts.append((better + 0.5 * tied) / max(1, sc - 1))
                        scores.append(int(e.scores[focal_seat]))
                        break
        results[label] = {
            "matches": len(rank_pcts),
            "mean_rank_pct": round(100.0 * sum(rank_pcts) / max(1, len(rank_pcts)), 2),
            "mean_score": round(sum(scores) / max(1, len(scores)), 3),
            "visible_enemy_hill_raze_attempts": raze_attempts,
            "confirmed_active_razes_midmatch": confirmed_active_razes,
        }
    return results


def cmd_exp110(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.runs_root) / "exp110"
    out_dir.mkdir(parents=True, exist_ok=True)
    registry = str(args.registry)
    os.environ["TINYBRAINS_REGISTRY"] = registry
    dist_dir = Path(args.dist_dir) if args.dist_dir else resolve_asset("dist")

    arb_dir = MAIN_ROOT / "runs" / "exp101" / "live76_cal_vs_100arb_replays"
    fix_dir = MAIN_ROOT / "runs" / "exp101" / "live76_cal_vs_085fix_replays"
    files_arb = sorted(list(arb_dir.glob("*4p*.json")) + list(arb_dir.glob("*6p*.json")))
    files_085 = sorted(list(fix_dir.glob("*4p*.json")) + list(fix_dir.glob("*6p*.json")))

    t0 = time.monotonic()
    rep_arb = run_exp110_replay_audit(
        files_arb,
        dist_dir=dist_dir,
        run_t06_teacher=True,
        t06_max_turns_per_match=args.t06_max_turns,
        t06_max_matches=args.t06_max_matches,
        hill_lead=args.hill_lead,
    )
    rep_085 = run_exp110_replay_audit(
        files_085,
        dist_dir=dist_dir,
        run_t06_teacher=True,
        t06_max_turns_per_match=args.t06_max_turns,
        t06_max_matches=args.t06_max_matches,
        hill_lead=args.hill_lead,
    )

    strong_sim_report: dict[str, Any] | str = MISSING
    if args.sim_strong_4p6p:
        maps_dir = resolve_asset("runs/eval_repro_audit/live_season_maps")
        models_root = resolve_asset("models")
        strong_dir = out_dir / "strong_4p6p_replays"
        strong_files = _run_strong_4p6p_matches(
            strong_dir,
            maps_dir=maps_dir,
            models_root=models_root,
            registry=registry,
            max_turns=args.strong_max_turns,
            seed=args.seed,
        )
        strong_audit = run_exp110_replay_audit(
            strong_files,
            dist_dir=dist_dir,
            run_t06_teacher=True,
            t06_max_turns_per_match=args.t06_max_turns,
            t06_max_matches=len(strong_files),
            hill_lead=args.hill_lead,
        )
        strong_env_h2h = _run_paired_4p6p_teacher_env_rollout(maps_dir, models_root, registry, max_turns=180, seed=args.seed)
        strong_sim_report = {
            "audit": strong_audit,
            "paired_teacher_env_rollout": strong_env_h2h,
        }

    report = {
        "exp_id": "EXP-110",
        "tasks": ["T05", "T06"],
        "engine_digest": EXPECTED_ENGINE_DIGEST,
        "cal_vs_100arb_4p6p": rep_arb,
        "cal_vs_085fix_4p6p": rep_085,
        "strong_4p6p_resim": strong_sim_report,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    out_file = out_dir / "exp110_audit_report.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"EXP-110 审计完成 -> {out_file} ({report['elapsed_sec']}s)")
    return report


def cmd_exp113(args: argparse.Namespace) -> dict[str, Any]:
    os.environ["TINYBRAINS_REGISTRY"] = str(args.registry)
    out_dir = Path(args.runs_root) / "exp113"
    out_dir.mkdir(parents=True, exist_ok=True)
    probe_model_dir = Path(args.models_root) / "idea011_probe"

    torch.manual_seed(args.seed)
    model_fc = build_idea011_model(use_fcross=True, channels=40, blocks=3, k_steps=8, arbitrate_rounds=3, stay_detour_bias=6.0)
    res_fc = export_idea011_model(
        model_fc,
        probe_model_dir,
        model_name="tb.idea011_probe",
        method="EXP-113 Deep Sets F_cross ONNX budget probe",
        use_fcross=True,
        stay_detour_bias=6.0,
        stay_logit_bias=-0.75,
        repro="tools/run_idea011.py --mode exp113",
    )

    # 运行 tinybrains adapt 验证 207 个官方参考观测与 NumPy encode_multifaction 逐元素相等
    cli = resolve_cli()
    adapt_dir = Path(args.runs_root) / "tmp" / "exp113_adapt"
    if adapt_dir.exists():
        shutil.rmtree(adapt_dir)
    adapt_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [cli, "adapt", str(probe_model_dir / "model.onnx"), str(probe_model_dir / "manifest.json"), "--out", str(adapt_dir)],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    index = json.loads((adapt_dir / "index.json").read_text(encoding="utf-8"))
    ref_obs_list: list[dict[str, Any]] = []
    adapt_max_diff = 0
    for c in index["cases"]:
        obs = json.loads((adapt_dir / f"case-{c['case']}" / "observation.json").read_text(encoding="utf-8"))
        ref_obs_list.append(obs)
        theirs = np.load(adapt_dir / f"case-{c['case']}" / "board.npy")
        ours = encode_multifaction(obs)
        adapt_max_diff = max(adapt_max_diff, int(np.max(np.abs(theirs.astype(np.int32) - ours.astype(np.int32)))))

    # M29 置换不变性测试（在全部 207 组官方参考观测上）
    m29_pt = verify_m29_owner_permutation_invariance(model_fc, ref_obs_list, seed=args.seed)

    # PyTorch vs ORT 三端数值校验与 2p 零 F_cross 检查
    sess = ort.InferenceSession(str(probe_model_dir / "model.onnx"), providers=["CPUExecutionProvider"])
    ort_max_pol_diff = 0.0
    ort_max_mem_diff = 0
    max_2p_fcross = 0.0
    for obs in ref_obs_list[:60]:
        rows, cols = int(obs["size"][0]), int(obs["size"][1])
        b_np = encode_multifaction(obs)
        m_np = np.zeros((1, WAVEFRONT_N_MEMORY, rows, cols), dtype=np.int8)
        with torch.no_grad():
            pt_pol, pt_mem = model_fc(torch.from_numpy(b_np), torch.from_numpy(m_np))
            obs_2p = apply_owner_transform_to_obs(obs, mode="merge")
            fc_2p = model_fc.compute_f_cross(torch.from_numpy(encode_multifaction(obs_2p)))
            max_2p_fcross = max(max_2p_fcross, float(fc_2p.abs().max().item()))
        ort_pol, ort_mem = sess.run(None, {"board": b_np, "memory_in": m_np})
        ort_max_pol_diff = max(ort_max_pol_diff, float(np.max(np.abs(pt_pol.numpy() - ort_pol))))
        ort_max_mem_diff = max(ort_max_mem_diff, int(np.max(np.abs(pt_mem.numpy().astype(np.int32) - ort_mem.astype(np.int32)))))

    v = res_fc["verdict"]
    assert v["ok"] is True
    assert v["engine_digest"] == EXPECTED_ENGINE_DIGEST
    assert int(v["size_metric_bytes"]) <= 131_072
    assert int(v["ops_max"]) <= 1_000_000
    assert int(v["memory"]["cell_bytes"]) == 6
    assert int(v["memory"]["round_trip"]["failed"]) == 0
    assert adapt_max_diff == 0
    assert m29_pt["m29_flip_rate"] == 0.0
    assert max_2p_fcross == 0.0

    report = {
        "exp_id": "EXP-113",
        "probe_model_dir": str(probe_model_dir),
        "verdict": v,
        "metrics": res_fc["metrics"],
        "adapt_cases": len(ref_obs_list),
        "adapt_max_diff": adapt_max_diff,
        "m29_permutation": m29_pt,
        "ort_max_pol_diff": ort_max_pol_diff,
        "ort_max_mem_diff": ort_max_mem_diff,
        "max_2p_fcross": max_2p_fcross,
    }
    out_file = out_dir / "exp113_probe_report.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"EXP-113 门禁探针通过 -> {out_file} (S'={v['size_metric_bytes']} B, ops={v['ops_max']}, M29={m29_pt['m29_flip_rate']:.4%})")
    return report


# ---- Stage 2 训练与评测辅助：EXP-111（2x2 × 3 seeds）、EXP-112（负对照）、EXP-114（盲测） ----


def _relabel_dataset_with_teacher(
    src_data: Path,
    out_data: Path,
    owner_aware: bool,
    hill_lead: int = 8,
    max_rows: int | None = None,
) -> dict[str, Any]:
    """在完全一致的状态轨迹上分别使用旧教师或阵营感知教师重新标注动作标签，用于受控 2x2 析因实验。"""
    if out_data.exists():
        stats_p = out_data.with_suffix("").with_suffix(".stats.json")
        if stats_p.exists():
            cached = json.loads(stats_p.read_text(encoding="utf-8"))
            if cached.get("max_rows") == max_rows and int(cached.get("hill_lead", -1)) == int(hill_lead):
                return cached

    teacher = OwnerAwareTacticalV2Teacher(hill_lead=hill_lead) if owner_aware else TacticalV2Teacher(hill_lead=hill_lead)
    out_data.parent.mkdir(parents=True, exist_ok=True)
    explored_by_seat: dict[tuple[int, int], np.ndarray] = {}
    last_turn_by_seat: dict[tuple[int, int], int] = {}
    prev_key: tuple[int, int] | None = None
    rows_written = 0
    changed_rows = 0
    total_ants = 0
    changed_ants = 0

    with gzip.open(src_data, "rt", encoding="utf-8") as fr, gzip.open(out_data, "wt", encoding="utf-8", compresslevel=1) as fw:
        header = json.loads(fr.readline())
        header["teacher_type"] = "owner_aware_tactical_v2" if owner_aware else "tactical_v2"
        header["relabeled_from"] = str(src_data)
        fw.write(json.dumps(header) + "\n")

        for line in fr:
            if not line.endswith("\n"):
                break
            row = json.loads(line)
            obs = row["o"]
            ep, seat, turn = int(row["k"][0]), int(row["k"][1]), int(row["k"][2])
            key = (ep, seat)
            if key not in last_turn_by_seat or turn <= last_turn_by_seat[key]:
                explored_by_seat[key] = None  # type: ignore[assignment]
                teacher.reset()
            elif prev_key != key:
                teacher.reset()
            prev_key = key
            last_turn_by_seat[key] = turn
            explored_by_seat[key] = update_explored_from_obs(explored_by_seat.get(key), obs)

            w, seen = known(obs)
            mem = row.get("m") or None
            mv = teacher.orders(obs, w, seen, memory=mem, explored=explored_by_seat[key])
            new_act = orders_from_indices(mv, [len(obs.get("mine", []))])[0]
            old_act = str(row["a"])
            total_ants += len(new_act)
            if new_act != old_act:
                changed_rows += 1
                changed_ants += sum(1 for a, b in zip(new_act, old_act) if a != b)
            row["a"] = new_act
            fw.write(json.dumps(row, separators=(",", ":")) + "\n")
            rows_written += 1
            if max_rows is not None and rows_written >= max_rows:
                break

    stats = {
        "rows": rows_written,
        "owner_aware": owner_aware,
        "hill_lead": int(hill_lead),
        "max_rows": max_rows,
        "changed_rows": changed_rows,
        "total_ants": total_ants,
        "changed_ants": changed_ants,
        "out": str(out_data),
    }
    out_data.with_suffix("").with_suffix(".stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def _prepare_idea011_batch(
    rows: bc.Rows,
    batch: list[int],
    use_fcross: bool,
    board_balance: str = "sqrt",
    owner_mode: str | None = None,
    rng: random.Random | None = None,
) -> tuple[torch.Tensor, ...]:
    parsed = [rows.parse(i) for i in batch]
    obs_list = []
    for r in parsed:
        obs = r["o"]
        if owner_mode is not None:
            obs = apply_owner_transform_to_obs(obs, mode=owner_mode, rng=rng)
        obs_list.append(obs)
    boards_np = encode_multifaction_batch(obs_list) if use_fcross else planes.encode_batch(obs_list)

    mem_list = []
    c_mem = int(rows.wavefront_planes)
    for idx, obs in zip(batch, obs_list):
        h, w = int(obs["size"][0]), int(obs["size"][1])
        raw = zlib.decompress(rows.wavefront_mem_zlib[idx])  # type: ignore[index]
        arr = np.frombuffer(raw, dtype=np.int8).reshape(1, c_mem, h, w).copy()
        mem_list.append(arr)
    mem_np = np.concatenate(mem_list, axis=0)

    b_idx, rr, cc, yy, ww = [], [], [], [], []
    for i, (obs, r_dict) in enumerate(zip(obs_list, parsed)):
        n_ants = len(obs["mine"])
        ant_w = (1.0 / math.sqrt(float(n_ants))) if (board_balance == "sqrt" and n_ants > 0) else 1.0
        for (row_c, col_c), ch in zip(obs["mine"], r_dict["a"]):
            b_idx.append(i)
            rr.append(row_c)
            cc.append(col_c)
            yy.append(bc.MOVE_INDEX.get(ch, bc.MOVE_INDEX["-"]))
            ww.append(ant_w)

    return (
        torch.from_numpy(boards_np),
        torch.from_numpy(mem_np),
        torch.from_numpy(np.asarray(b_idx, dtype=np.int64)),
        torch.from_numpy(np.asarray(rr, dtype=np.int64)),
        torch.from_numpy(np.asarray(cc, dtype=np.int64)),
        torch.from_numpy(np.asarray(yy, dtype=np.int64)),
        torch.from_numpy(np.asarray(ww, dtype=np.float32)),
    )


def _prefetched_idea011_batches(
    rows: bc.Rows,
    chunks: list[list[int]],
    use_fcross: bool,
    board_balance: str,
    workers: int,
    prefetch: int | None = None,
):
    """按 chunks 原顺序使用有界线程池队列预取 IDEA-011 批次张量。"""
    if not chunks:
        return
    cap = max(1, int(prefetch if prefetch is not None else max(4, workers * 2)))
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        q: deque = deque()
        it = iter(chunks)
        for _ in range(min(cap, len(chunks))):
            ch = next(it, None)
            if ch is not None:
                q.append(
                    pool.submit(
                        _prepare_idea011_batch,
                        rows,
                        ch,
                        use_fcross=use_fcross,
                        board_balance=board_balance,
                    )
                )
        while q:
            fut = q.popleft()
            nxt = next(it, None)
            if nxt is not None:
                q.append(
                    pool.submit(
                        _prepare_idea011_batch,
                        rows,
                        nxt,
                        use_fcross=use_fcross,
                        board_balance=board_balance,
                    )
                )
            yield fut.result()


def _train_idea011_bc_model(
    data_path: Path,
    out_dir: Path,
    use_fcross: bool,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    holdout: float = 0.05,
    augment_d4: bool = True,
    board_balance: str = "sqrt",
    ema_decay: float = 0.999,
    device_pref: str = "auto",
    bc_workers: int = 0,
) -> Path:
    if batch_size > 64:
        raise ValueError(f"单卡安全上限约束 batch_size <= 64，实际为 {batch_size}")
    if int(bc_workers) < 0:
        raise ValueError(f"bc_workers 必须 >= 0，实际为 {bc_workers}")
    out_dir.mkdir(parents=True, exist_ok=True)
    best_pt = out_dir / "best.pt"
    history_json = out_dir / "history.json"
    if best_pt.exists() and history_json.exists():
        return best_pt

    rows = bc.Rows(data_path)
    model_cpu = build_idea011_model(use_fcross=use_fcross, channels=40, blocks=3).eval()
    rows.wavefront_planes = int(getattr(model_cpu, "memory_planes", WAVEFRONT_N_MEMORY))
    rows.wavefront_mem_zlib = bc.precompute_wavefront_memory(rows, model_cpu.step_memory_i8, rows.wavefront_planes)
    del model_cpu

    torch.manual_seed(seed)
    rng = random.Random(seed)
    aug_rng = random.Random(seed + 1337)
    if device_pref == "cpu":
        dev = torch.device("cpu")
    elif device_pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("显式请求 --device cuda 但当前环境无可用 CUDA")
        dev = torch.device("cuda")
    else:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_idx, val_idx = bc.episode_split_indices(rows, holdout, rng)

    model = build_idea011_model(use_fcross=use_fcross, channels=40, blocks=3).to(dev)
    decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": 1e-4}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=lr,
    )
    steps_per_ep = max(1, len(bc.batches(rows, train_idx, batch_size, random.Random(seed), shuffle=False)))
    total_steps = max(1, steps_per_ep * max(epochs, 1))
    warmup_steps = max(1, int(round(0.05 * total_steps))) if total_steps >= 10 else 0

    def _lr_lambda(step_idx: int) -> float:
        if warmup_steps > 0 and step_idx < warmup_steps:
            return 0.05 + 0.95 * float(step_idx + 1) / float(warmup_steps)
        prog = min(1.0, float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    ema = bc.ModelEMA(model, decay=ema_decay) if ema_decay > 0.0 else None
    val_chunks = bc.batches(rows, val_idx, batch_size, rng, shuffle=False)

    best_metric = float("inf")
    history: list[dict[str, Any]] = []
    for ep in range(1, epochs + 1):
        t0 = time.monotonic()
        model.train(True)
        chunks = bc.batches(rows, train_idx, batch_size, rng, shuffle=True)
        tot_loss, tot_w, tot_corr, tot_n = 0.0, 0.0, 0, 0
        train_iter = (
            _prefetched_idea011_batches(
                rows,
                chunks,
                use_fcross=use_fcross,
                board_balance=board_balance,
                workers=int(bc_workers),
            )
            if int(bc_workers) > 0
            else (
                _prepare_idea011_batch(rows, ch, use_fcross=use_fcross, board_balance=board_balance)
                for ch in chunks
            )
        )
        for b_cpu, m_cpu, bi_cpu, r_cpu, c_cpu, y_cpu, w_cpu in train_iter:
            if y_cpu.numel() == 0:
                continue
            boards = b_cpu.to(dev)
            mem = m_cpu.to(dev)
            bi = bi_cpu.to(dev)
            rr = r_cpu.to(dev)
            cc = c_cpu.to(dev)
            yy = y_cpu.to(dev)
            ww = w_cpu.to(dev)
            if augment_d4:
                boards, mem, rr, cc, yy = bc.apply_d4_batch(boards, mem, rr, cc, yy, aug_rng.randrange(len(bc.D4_LABEL_MAPS)))

            policy = model.forward_raw(boards, mem)[0]
            logits = policy[bi, :, rr, cc].float()
            per_ant = F.cross_entropy(logits, yy, reduction="none")
            loss = (per_ant * ww).sum() / ww.sum().clamp(min=1e-12)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if ema is not None:
                ema.update(model)
            tot_loss += float((per_ant.detach().double() * ww.double()).sum().item())
            tot_w += float(ww.double().sum().item())
            tot_corr += int((logits.argmax(dim=1) == yy).sum().item())
            tot_n += int(yy.numel())

        tl = tot_loss / max(tot_w, 1e-12)
        ta = tot_corr / max(tot_n, 1)

        vl, va, vn = 0.0, 0.0, 0
        if val_chunks:
            model.eval()
            ctx_m = ema.average_scope(model) if ema is not None else contextlib.nullcontext()
            with ctx_m, torch.no_grad():
                v_loss, v_w, v_corr = 0.0, 0.0, 0
                val_iter = (
                    _prefetched_idea011_batches(
                        rows,
                        val_chunks,
                        use_fcross=use_fcross,
                        board_balance=board_balance,
                        workers=int(bc_workers),
                    )
                    if int(bc_workers) > 0
                    else (
                        _prepare_idea011_batch(rows, ch, use_fcross=use_fcross, board_balance=board_balance)
                        for ch in val_chunks
                    )
                )
                for b_cpu, m_cpu, bi_cpu, r_cpu, c_cpu, y_cpu, w_cpu in val_iter:
                    if y_cpu.numel() == 0:
                        continue
                    policy = model.forward_raw(b_cpu.to(dev), m_cpu.to(dev))[0]
                    logits = policy[bi_cpu.to(dev), :, r_cpu.to(dev), c_cpu.to(dev)].float()
                    yy = y_cpu.to(dev)
                    ww = w_cpu.to(dev)
                    per_ant = F.cross_entropy(logits, yy, reduction="none")
                    v_loss += float((per_ant.double() * ww.double()).sum().item())
                    v_w += float(ww.double().sum().item())
                    v_corr += int((logits.argmax(dim=1) == yy).sum().item())
                    vn += int(yy.numel())
                vl = v_loss / max(v_w, 1e-12)
                va = v_corr / max(vn, 1)

        dt = round(time.monotonic() - t0, 1)
        history.append({"epoch": ep, "train_loss": tl, "train_acc": ta, "val_loss": vl, "val_acc": va, "seconds": dt})
        sel = vl if vn > 0 else tl
        if sel < best_metric:
            best_metric = sel
            ctx_m = ema.average_scope(model) if ema is not None else contextlib.nullcontext()
            with ctx_m:
                state_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(
                {
                    "trunk": state_sd,
                    "use_fcross": bool(use_fcross),
                    "class": "micro",
                    "arch": "res_trunk",
                    "spec": {"name": "micro", "arch": "res_trunk", "channels": 40, "blocks": 3},
                    "memory": "wavefront",
                    "seed": seed,
                    "engine_digest": EXPECTED_ENGINE_DIGEST,
                },
                best_pt,
            )

    history_json.write_text(
        json.dumps(
            {
                "exp_id": "EXP-111",
                "use_fcross": bool(use_fcross),
                "data": str(data_path),
                "seed": seed,
                "epochs": history,
                "device": dev.type,
                "bc_workers": int(bc_workers),
                "batch_size": batch_size,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return best_pt


def cmd_exp111(args: argparse.Namespace) -> dict[str, Any]:
    os.environ["TINYBRAINS_REGISTRY"] = str(args.registry)
    out_dir = Path(args.runs_root) / ("exp111_smoke" if args.smoke else "exp111")
    out_dir.mkdir(parents=True, exist_ok=True)
    base_data = resolve_asset("data/exp100_agg_k4.jsonl.gz", explicit=args.base_data)

    max_rows = args.max_rows if args.max_rows is not None else (800 if args.smoke else None)
    epochs = 1 if args.smoke else args.epochs

    data_old = out_dir / "data_old_teacher.jsonl.gz"
    data_new = out_dir / "data_owner_teacher.jsonl.gz"
    stats_old = _relabel_dataset_with_teacher(base_data, data_old, owner_aware=False, hill_lead=args.hill_lead, max_rows=max_rows)
    stats_new = _relabel_dataset_with_teacher(base_data, data_new, owner_aware=True, hill_lead=args.hill_lead, max_rows=max_rows)

    group_specs = {
        "A": {"owner_aware": False, "use_fcross": False, "data": data_old},
        "B": {"owner_aware": False, "use_fcross": True, "data": data_old},
        "C": {"owner_aware": True, "use_fcross": False, "data": data_new},
        "D": {"owner_aware": True, "use_fcross": True, "data": data_new},
    }

    trained_models: dict[str, dict[str, Any]] = {}
    need_gpu_lock = (not args.no_local_flock) and (args.device != "cpu") and torch.cuda.is_available()
    with gpu_execution_guard(use_local_flock=need_gpu_lock):
        for g in args.groups:
            gs = group_specs[g]
            for s in args.seeds:
                tag = f"{g}_s{s}"
                model_name_dir = f"idea011_smoke_{tag}" if args.smoke else f"idea011_{tag}"
                run_sub = out_dir / tag
                best_pt = _train_idea011_bc_model(
                    data_path=gs["data"],
                    out_dir=run_sub,
                    use_fcross=gs["use_fcross"],
                    epochs=epochs,
                    batch_size=min(64, int(args.batch_size)),
                    lr=float(args.lr),
                    seed=int(s),
                    device_pref=args.device,
                    bc_workers=int(args.bc_workers),
                )
                model_dir = Path(args.models_root) / model_name_dir
                m_loaded = build_idea011_model(use_fcross=gs["use_fcross"], channels=40, blocks=3)
                ckpt = torch.load(best_pt, map_location="cpu", weights_only=True)
                m_loaded.load_state_dict(ckpt["trunk"])
                exp_info = export_idea011_model(
                    m_loaded,
                    model_dir,
                    model_name=f"tb.{model_name_dir}",
                    method=f"EXP-111 group={g} seed={s} owner_aware={gs['owner_aware']} fcross={gs['use_fcross']}",
                    use_fcross=gs["use_fcross"],
                    stay_detour_bias=6.0,
                    stay_logit_bias=-0.75,
                    repro=f"tools/run_idea011.py --mode exp111 --groups {g} --seeds {s}",
                )
                trained_models[tag] = {
                    "group": g,
                    "seed": s,
                    "run_dir": str(run_sub),
                    "model_dir": str(model_dir),
                    "size_metric_bytes": exp_info["verdict"]["size_metric_bytes"],
                }

    summary = {
        "exp_id": "EXP-111",
        "smoke": bool(args.smoke),
        "relabel_old": stats_old,
        "relabel_new": stats_new,
        "models": trained_models,
    }
    (out_dir / "exp111_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def cmd_exp112(args: argparse.Namespace) -> dict[str, Any]:
    """EXP-112（T12）：在验证集与真实观测上检验 permute（M29）、shuffle 与 merge 负对照（M30）。"""
    os.environ["TINYBRAINS_REGISTRY"] = str(args.registry)
    exp111_sub = "exp111_smoke" if args.smoke else "exp111"
    out_dir = Path(args.runs_root) / ("exp112_smoke" if args.smoke else "exp112")
    out_dir.mkdir(parents=True, exist_ok=True)
    data_new = Path(args.runs_root) / exp111_sub / "data_owner_teacher.jsonl.gz"
    if not data_new.exists():
        raise FileNotFoundError(f"请先运行 exp111 生成或指定数据集: {data_new}")

    rows = bc.Rows(data_new)
    _, val_idx = bc.episode_split_indices(rows, 0.05, random.Random(args.seed))
    if not val_idx:
        val_idx = list(range(len(rows)))
    val_chunks = bc.batches(rows, val_idx, min(64, int(args.batch_size)), random.Random(args.seed), shuffle=False)

    model_d_pt = Path(args.runs_root) / exp111_sub / f"D_s{args.seeds[0]}" / "best.pt"
    model_c_pt = Path(args.runs_root) / exp111_sub / f"C_s{args.seeds[0]}" / "best.pt"

    results: dict[str, Any] = {}
    for label, pt_path, use_fc in (("D", model_d_pt, True), ("C", model_c_pt, False)):
        if not pt_path.exists():
            continue
        model = build_idea011_model(use_fcross=use_fc, channels=40, blocks=3).eval()
        ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["trunk"])
        rows.wavefront_planes = int(getattr(model, "memory_planes", WAVEFRONT_N_MEMORY))
        rows.wavefront_mem_zlib = bc.precompute_wavefront_memory(rows, model.step_memory_i8, rows.wavefront_planes)

        mode_metrics: dict[str, Any] = {}
        for mode in (None, "permute", "shuffle", "merge"):
            corr, tot = 0, 0
            eval_rng = random.Random(args.seed + 77)
            with torch.no_grad():
                for ch in val_chunks:
                    if mode == "permute":
                        perm_vals = list(range(1, 8))
                        eval_rng.shuffle(perm_vals)
                        pmap = {k: v for k, v in zip(range(1, 8), perm_vals)}
                        parsed = [rows.parse(i) for i in ch]
                        obs_list = [apply_owner_transform_to_obs(r["o"], mode="permute", owner_perm=pmap) for r in parsed]
                        b_np = encode_multifaction_batch(obs_list) if use_fc else planes.encode_batch(obs_list)
                        mem_np = np.concatenate([
                            np.frombuffer(zlib.decompress(rows.wavefront_mem_zlib[i]), dtype=np.int8).reshape(1, rows.wavefront_planes, *obs["size"]).copy()
                            for i, obs in zip(ch, obs_list)
                        ], axis=0)
                        bi, rr, cc, yy = [], [], [], []
                        for bi_i, (obs, r_d) in enumerate(zip(obs_list, parsed)):
                            for (rc_r, rc_c), act_ch in zip(obs["mine"], r_d["a"]):
                                bi.append(bi_i)
                                rr.append(rc_r)
                                cc.append(rc_c)
                                yy.append(bc.MOVE_INDEX.get(act_ch, bc.MOVE_INDEX["-"]))
                        b_t, m_t = torch.from_numpy(b_np), torch.from_numpy(mem_np)
                        bi_t, rr_t, cc_t, y_t = torch.tensor(bi), torch.tensor(rr), torch.tensor(cc), torch.tensor(yy)
                    else:
                        b_t, m_t, bi_t, rr_t, cc_t, y_t, _ = _prepare_idea011_batch(
                            rows, ch, use_fcross=use_fc, board_balance="none", owner_mode=mode, rng=eval_rng
                        )
                    if y_t.numel() == 0:
                        continue
                    pol = model.forward_raw(b_t, m_t)[0]
                    pred = pol[bi_t, :, rr_t, cc_t].argmax(dim=-1)
                    corr += int((pred == y_t).sum().item())
                    tot += int(y_t.numel())
            mode_metrics[mode or "normal"] = round(corr / max(1, tot), 6)
        results[label] = mode_metrics

    # M29 严格测试在 D 模型上（若存在）
    m29_report: dict[str, Any] | str = MISSING
    if model_d_pt.exists():
        m_d = build_idea011_model(use_fcross=True, channels=40, blocks=3).eval()
        m_d.load_state_dict(torch.load(model_d_pt, map_location="cpu", weights_only=True)["trunk"])
        obs_sample = [rows.parse(i)["o"] for i in val_idx[:200]]
        m29_report = verify_m29_owner_permutation_invariance(m_d, obs_sample, seed=args.seed)

    report = {"exp_id": "EXP-112", "val_accuracy_by_mode": results, "m29": m29_report}
    (out_dir / "exp112_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def cmd_exp114(args: argparse.Namespace) -> dict[str, Any]:
    """EXP-114：在拓扑隔离棋盘与留出对手家族上执行 4p/6p 盲测与 2p 同种子非回退评测，计算 10,000-Bootstrap 裁决。"""
    os.environ["TINYBRAINS_REGISTRY"] = str(args.registry)
    out_dir = Path(args.runs_root) / ("exp114_smoke" if args.smoke else "exp114")
    out_dir.mkdir(parents=True, exist_ok=True)
    maps_src = resolve_asset("runs/eval_repro_audit/live_season_maps", explicit=args.blind_maps)
    models_root = Path(args.models_root)
    base_dir = resolve_asset("models/exp100_cal")

    prefix = "idea011_smoke_D_s" if args.smoke else "idea011_D_s"
    cand_dirs = [models_root / f"{prefix}{s}" for s in args.seeds if (models_root / f"{prefix}{s}" / "model.onnx").is_file()]
    if not cand_dirs:
        raise FileNotFoundError(f"未找到已导出的 {prefix}* 模型目录，请先运行 exp111")

    from tools import eval_live_suite as eval_live_mod
    import metrics_m81 as metrics_mod

    eval_live_mod.CLI = resolve_cli()
    board_cache = out_dir / "_board_cache"
    boards = eval_live_mod.load_board_catalog(maps_src, cache_dir=board_cache, max_maps_per_seat=2 if args.smoke else args.max_maps_per_seat)
    base_spec = eval_live_mod.load_model_spec(base_dir)
    cand_specs = [eval_live_mod.load_model_spec(p) for p in cand_dirs]
    starter_cand = Path("/home/host/project/ants-starter/models")
    models_asset = resolve_asset("models")
    opp_cands = [
        nm
        for nm in ("exp100_arb", "exp101_cal", "exp085_fix", "exp033", "micro-bc")
        if (models_asset / nm / "model.onnx").is_file()
        or (starter_cand.exists() and (starter_cand / nm / "model.onnx").is_file())
    ]
    opps = eval_live_mod.resolve_opponents(
        opponent_names=opp_cands,
        models_root=models_asset,
        starter_root=starter_cand if starter_cand.exists() else None,
        exclude_names={base_spec.name} | {c.name for c in cand_specs},
    )
    rows, trial_meta, h2h_meta = eval_live_mod.build_paired_live_schedule(
        boards=boards,
        evaluated_models=[base_spec, *cand_specs],
        opponents=opps,
        seed=args.seed,
        trials_2p_per_opp=1,
        trials_multiseat=1 if args.smoke else 2,
        include_h2h=True,
        baseline_name=base_spec.name,
    )
    replays_dir = out_dir / "replays"
    eval_live_mod.execute_match_rows(
        rows=rows,
        replays_dir=replays_dir,
        max_turns=200 if args.smoke else 1000,
        workers=2,
        registry=str(args.registry),
    )
    frame_metrics = eval_live_mod.extract_frame_metrics(replays_dir, dist_dir=resolve_asset("dist"))
    report = eval_live_mod.aggregate_live_evaluation(
        frame_metrics=frame_metrics,
        boards=boards,
        trial_meta=trial_meta,
        baseline_name=base_spec.name,
        candidate_names=[c.name for c in cand_specs],
        gate_cfg=eval_live_mod.GateConfig(turn_ms=500.0),
        h2h_meta=h2h_meta,
    )
    # 针对 4p/6p 主终点执行 10,000 次地图聚类 Bootstrap CI
    by_match = {r["match_id"]: r for r in frame_metrics}
    boot_by_cand = {}
    for cand in [c.name for c in cand_specs]:
        cand_4p6p: dict[str, list[float]] = defaultdict(list)
        base_4p6p: dict[str, list[float]] = defaultdict(list)
        for mt in trial_meta:
            if mt["players"] not in (4, 6):
                continue
            rec = by_match[mt["match_id"]]
            seat_rec = next(s for s in rec["seats"] if int(s["seat"]) == int(mt["focal_seat"]))
            if mt["focal_model"] == cand:
                cand_4p6p[mt["map_id"]].append(float(seat_rec["rank_pct"]) * 100.0)
            elif mt["focal_model"] == base_spec.name:
                base_4p6p[mt["map_id"]].append(float(seat_rec["rank_pct"]) * 100.0)
        boot_by_cand[cand] = metrics_mod.paired_map_clustered_bootstrap_ci(cand_4p6p, base_4p6p, n_boot=10_000, seed=args.seed)

    report["bootstrap_4p6p_10k"] = boot_by_cand
    (out_dir / "exp114_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="IDEA-011 Stage 1 审计与 Stage 2 训练评测自包含 CLI")
    ap.add_argument("--mode", required=True, choices=["exp110", "exp113", "exp111", "exp112", "exp114", "stage1"])
    ap.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    ap.add_argument("--models-root", type=Path, default=DEFAULT_MODELS_ROOT)
    ap.add_argument("--registry", default=os.environ.get("TINYBRAINS_REGISTRY") or DEFAULT_REGISTRY)
    ap.add_argument("--dist-dir", type=Path, default=None)
    ap.add_argument("--base-data", type=Path, default=None)
    ap.add_argument("--blind-maps", type=Path, default=None)
    ap.add_argument("--groups", nargs="+", default=["A", "B", "C", "D"], choices=["A", "B", "C", "D"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[20261227, 20261228, 20261229])
    ap.add_argument("--seed", type=int, default=20261227)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--bc-workers", type=int, default=0, help="数据批次预取线程数（默认 0）")
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--hill-lead", type=int, default=8)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--t06-max-turns", type=int, default=25)
    ap.add_argument("--t06-max-matches", type=int, default=92)
    ap.add_argument("--sim-strong-4p6p", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--strong-max-turns", type=int, default=350)
    ap.add_argument("--max-maps-per-seat", type=int, default=None)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--no-local-flock", action="store_true", help="在 4090 远端机器执行时跳过本机 GPU flock 锁")
    ap.add_argument("--smoke", action="store_true", help="快速冒烟验证模式")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.mode == "exp110":
        cmd_exp110(args)
    elif args.mode == "exp113":
        cmd_exp113(args)
    elif args.mode == "stage1":
        cmd_exp113(args)
        cmd_exp110(args)
    elif args.mode == "exp111":
        cmd_exp111(args)
    elif args.mode == "exp112":
        cmd_exp112(args)
    elif args.mode == "exp114":
        cmd_exp114(args)


if __name__ == "__main__":
    main()
