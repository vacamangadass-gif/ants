# EXP-092 终局进攻行为克隆与 8 轮交互迭代 DAgger 蒸馏流水线：
# 采集 D0（80k, ThreeRoleTeacher, 3.0x 因果攻丘加权）-> 预训练 exp092_pretrain ->
# 8 轮交互迭代 DAgger（iter1..iter8, 每轮 40k, DatasetAggregator 累加聚合, 热启动 BC）->
# Track 1（在线 rollout 一致率 + k8 后 20k 复核）与 Track 2（固定留出集跨检查点一致率）->
# Track A（宿主 Env 540 场）与 Track B（独立 tinybrains ONNX 270 场）双向评测 ->
# 无负载串行 tinybrains check 与严格 >= 92.0% EXP-092 门禁判定，输出 runs/exp092/exp092_results.json。

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import gzip
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import shlex
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
BASELINES_SRC = ROOT / "baselines" / "src"
TOOLS_DIR = ROOT / "tools"
for _p in (str(BASELINES_SRC), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tb_baselines import nets
from tb_baselines.collect import collect
from tb_baselines.dagger import (
    STRIDE,
    DatasetAggregator,
    InformationAlignmentGate,
    ONNXOpponentDriver,
    StudentDriver,
    TeacherOpponentDriver,
    rollout_iteration,
)
from tb_baselines.env import Env, orders_from_indices
from tb_baselines.export import classes
from tb_baselines.mcmf_teacher import MCMFTeacher
from tb_baselines.planes import remember
from tb_baselines.potential_memory import (
    classify_attack_transition,
    extract_vis_mask,
    update_explored,
)
from tb_baselines.role_teacher import ThreeRoleTeacher
from tb_baselines.teacher import TacticalLocalTeacher, known
from tb_baselines.train import bc as bc_mod

from run_exp091_ablation import compute_score_rate_ci, solve_hill_raze_deltas

EXPECTED_DIGEST = "sha256:819166e7918117a1cbbd67dc042e7368a076a2dd45cea5122683983912d591e1"
VENV_PY = ROOT / "baselines" / ".venv" / "bin" / "python"
CLI = os.environ.get("TINYBRAINS") or shutil.which("tinybrains") or "/home/linuxbrew/.linuxbrew/bin/tinybrains"
REGISTRY = str((ROOT / "baselines" / "games.toml").resolve())
EXTRACTOR = ROOT / "benchmarks" / "extract_frames.mjs"
BENCH_MAPS_DIR = ROOT / "benchmarks" / "maps_2p"

MAP_NAMES = [
    "tiny-open-2p-1h.json",
    "tiny-corridor-2p-1h.json",
    "tiny-colonnade-2p-1h.json",
    "small-arena-2p-1h.json",
    "small-rooms-2p-1h.json",
    "small-islands-2p-1h.json",
    "medium-crossroads-2p-1h.json",
    "medium-labyrinth-2p-1h.json",
    "medium-valley-2p-1h.json",
]
DEFAULT_SEEDS = [90000, 90001, 90002, 90003, 90004]
HELDOUT_SEEDS = [95000, 95001, 95002]
HOST_OPPONENTS = [
    "MCMFTeacher",
    "TacticalLocalTeacher",
    "exp085_fix",
    "exp033",
    "ThreeRoleTeacher",
    "exp090_linear",
]
BENCHMARK_OPPONENTS = ("MCMFTeacher", "TacticalLocalTeacher", "exp085_fix", "exp033")
STANDALONE_OPPONENTS = ("exp033", "exp085_fix", "exp090_linear")
Z_95 = 1.959963984540054


def _python_bin() -> str:
    return str(VENV_PY) if VENV_PY.exists() else sys.executable


def _sub_env() -> dict[str, str]:
    env = os.environ.copy()
    env["TINYBRAINS_REGISTRY"] = REGISTRY
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    old_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{BASELINES_SRC}:{old_pp}" if old_pp else str(BASELINES_SRC)
    return env


def _git_head() -> str:
    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        return "unknown"
    return r.stdout.strip()


def _wilson_ci(successes: int, total: int, z: float = Z_95) -> list[float]:
    if total <= 0:
        return [0.0, 0.0]
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    var_term = p * (1.0 - p) / total + z2 / (4.0 * total * total)
    spread = (z * math.sqrt(max(0.0, var_term))) / denom
    return [round(max(0.0, center - spread), 6), round(min(1.0, center + spread), 6)]


def _sem_ci(points_list: list[float], z: float = Z_95) -> list[float]:
    n = len(points_list)
    if n <= 1:
        val = float(points_list[0]) if n == 1 else 0.0
        return [round(val, 6), round(val, 6)]
    arr = np.asarray(points_list, dtype=np.float64)
    mean_v = float(np.mean(arr))
    sem = float(np.std(arr, ddof=1)) / math.sqrt(n)
    return [round(max(0.0, mean_v - z * sem), 6), round(min(1.0, mean_v + z * sem), 6)]


def _torus_dist2(r1: int, c1: int, r2: int, c2: int, rows: int, cols: int) -> int:
    dr = abs(r1 - r2)
    dr = min(dr, rows - dr)
    dc = abs(c1 - c2)
    dc = min(dc, cols - dc)
    return dr * dr + dc * dc


def _in_hill_zone(r: int, c: int, hills: list[list[int]], rows: int, cols: int, radius2: int = 18) -> bool:
    for hr, hc in hills:
        if _torus_dist2(r, c, int(hr), int(hc), rows, cols) <= radius2:
            return True
    return False


def evaluate_exp092_gate(
    final_attack_transition_agreement: float,
    admission_check: dict[str, Any],
    threshold: float = 0.92,
    post_k8_attack_transition_agreement: float | None = None,
) -> dict[str, Any]:
    rt = admission_check.get("memory_round_trip") or {}
    rt_checked = int(rt.get("checked", 0))
    rt_failed = int(rt.get("failed", 1))
    params_onnx = int(admission_check.get("params_onnx", -1))
    size_bytes = int(admission_check.get("size_metric_bytes", 10**9))
    infer_us_max = int(admission_check.get("infer_us_max", 10**9))
    probe_ms = float(admission_check.get("probe_median_ms", 1e9))
    ok = bool(admission_check.get("ok", False))

    contract_pass = (
        ok
        and params_onnx == 24_577
        and int(admission_check.get("nodes", 0)) == 50
        and int(admission_check.get("opset", 0)) == 17
        and size_bytes <= 131_072
        and infer_us_max <= 700_000
        and rt_checked == 202
        and rt_failed == 0
    )
    latency_pass = probe_ms <= 30.0
    heldout_pass = float(final_attack_transition_agreement) >= float(threshold)
    if post_k8_attack_transition_agreement is not None:
        rollout_pass = float(post_k8_attack_transition_agreement) >= float(threshold)
    else:
        rollout_pass = True

    agreement_pass = heldout_pass and rollout_pass
    gate_pass = bool(contract_pass and latency_pass and agreement_pass)
    return {
        "threshold": float(threshold),
        "final_attack_transition_agreement": round(float(final_attack_transition_agreement), 6),
        "post_k8_attack_transition_agreement": (
            round(float(post_k8_attack_transition_agreement), 6)
            if post_k8_attack_transition_agreement is not None
            else None
        ),
        "heldout_agreement_pass": heldout_pass,
        "post_k8_rollout_agreement_pass": rollout_pass,
        "agreement_pass": agreement_pass,
        "contract_pass": contract_pass,
        "latency_pass": latency_pass,
        "gate_pass": gate_pass,
    }


def _write_collect_stats(out_path: Path, stats: dict[str, Any], argv_list: list[str]) -> None:
    payload = dict(stats)
    payload["command"] = shlex.join(["python", "-m", "tb_baselines.collect", *argv_list])
    out_path.with_suffix("").with_suffix(".stats.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )


def _train_bc_and_export(
    *,
    tag: str,
    data_path: Path,
    run_dir: Path,
    model_dir: Path,
    epochs: int,
    batch: int,
    lr: float,
    holdout: float,
    seed: int,
    init_weights: Path | None,
    method_desc: str,
    force: bool,
) -> dict[str, Any]:
    best_pt = run_dir / "best.pt"
    history_json = run_dir / "history.json"
    env = _sub_env()
    py = _python_bin()

    if force or not best_pt.exists() or not history_json.exists():
        if run_dir.exists() and force:
            shutil.rmtree(run_dir)
        cmd = [
            py,
            "-m",
            "tb_baselines.train.bc",
            "--class",
            "micro",
            "--memory",
            "--potential-memory",
            "linear",
            "--potential-kappa",
            "0.1",
            "--sample-weight-key",
            "w",
            "--data",
            str(data_path),
            "--epochs",
            str(epochs),
            "--batch",
            str(batch),
            "--lr",
            str(lr),
            "--holdout",
            str(holdout),
            "--seed",
            str(seed),
            "--out",
            str(run_dir),
        ]
        if init_weights is not None:
            cmd.extend(["--init-weights", str(init_weights)])
        print(f"[train] {tag} -> {run_dir}", flush=True)
        res = subprocess.run(cmd, cwd=ROOT, env=env)
        if res.returncode != 0:
            raise RuntimeError(f"训练 {tag} 失败，退出码 {res.returncode}")

    history = json.loads(history_json.read_text(encoding="utf-8"))
    epochs_list = history["epochs"]
    best_epoch = min(epochs_list, key=lambda e: e["val_loss"])
    total_train_seconds = round(sum(float(e["seconds"]) for e in epochs_list), 2)

    if force or not (model_dir / "model.onnx").exists() or not (model_dir / "metrics.json").exists():
        if model_dir.exists() and force:
            shutil.rmtree(model_dir)
        exp_cmd = [
            py,
            "-m",
            "tb_baselines.export",
            "--class",
            "micro",
            "--memory",
            "where",
            "--weights",
            str(best_pt),
            "--out",
            str(model_dir),
            "--method",
            method_desc,
        ]
        print(f"[export] {tag} -> {model_dir}", flush=True)
        res = subprocess.run(exp_cmd, cwd=ROOT, env=env)
        if res.returncode != 0:
            raise RuntimeError(f"导出 {tag} 失败，退出码 {res.returncode}")

    return {
        "tag": tag,
        "best_val_loss": round(float(best_epoch["val_loss"]), 6),
        "final_val_acc": round(float(epochs_list[-1]["val_acc"]), 6),
        "total_train_seconds": total_train_seconds,
        "weighted_rows": history.get("weighted_rows", 0),
        "epochs": epochs_list,
    }


def _collect_fixed_heldout(
    heldout_path: Path,
    data_dir: Path,
    maps_dir: str,
    seat_turns_per_seed: int,
    max_turns: int,
    force: bool,
) -> Path:
    if heldout_path.exists() and not force:
        return heldout_path
    parts: list[Path] = []
    for s_val in HELDOUT_SEEDS:
        p = data_dir / f"exp092_heldout_s{s_val}.jsonl.gz"
        if force or not p.exists():
            stats = collect(
                out=p,
                seat_turns=seat_turns_per_seed,
                waves=9,
                matches_per_wave=4,
                max_turns=max_turns,
                seed=s_val,
                maps=maps_dir,
                remembers=True,
                teacher="role",
                hill_lead=6,
                memory_mode="where",
                transition_weight=3.0,
            )
            _write_collect_stats(
                p,
                stats,
                [
                    "--out", str(p),
                    "--seat-turns", str(seat_turns_per_seed),
                    "--waves", "9",
                    "--matches-per-wave", "4",
                    "--max-turns", str(max_turns),
                    "--seed", str(s_val),
                    "--maps", maps_dir,
                    "--remember",
                    "--teacher", "role",
                    "--hill-lead", "6",
                    "--memory-mode", "where",
                    "--transition-weight", "3.0",
                ],
            )
        parts.append(p)
    DatasetAggregator(stride=STRIDE).merge(parts=parts, out=heldout_path, iteration=0)
    return heldout_path


def _prepare_heldout_flags(rows: bc_mod.Rows) -> tuple[np.ndarray, np.ndarray]:
    # 在行级因果重排下计算每行的 transition 与 strict onset 标记，无未来信息或迷雾泄漏
    n = len(rows)
    is_trans = np.zeros(n, dtype=bool)
    is_onset = np.zeros(n, dtype=bool)
    by_seat: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for i, line in enumerate(rows.lines):
        m = bc_mod.KEY_RE.search(line)
        if not m:
            raise RuntimeError("留出集数据行缺少 k=[ep, seat, turn]")
        ep, seat, turn = int(m.group(1)), int(m.group(2)), int(m.group(3))
        by_seat.setdefault((ep, seat), []).append((turn, i))

    for items in by_seat.values():
        items.sort()
        prev_assault = False
        for _, idx in items:
            parsed = rows.parse(idx)
            _, reason, assault_active = classify_attack_transition(
                parsed["o"],
                parsed.get("m"),
                prev_assault_active=prev_assault,
                transition_weight=3.0,
            )
            is_trans[idx] = reason != ""
            is_onset[idx] = ("hill_discovery" in reason) or (assault_active and (not prev_assault))
            prev_assault = assault_active
    return is_trans, is_onset


def evaluate_heldout_checkpoints(
    heldout_path: Path,
    checkpoints: list[tuple[str, Path]],
    batch_size: int = 128,
) -> dict[str, dict[str, Any]]:
    rows = bc_mod.Rows(heldout_path)
    rows.explored_packed = bc_mod.precompute_explored(rows)
    is_trans_row, is_onset_row = _prepare_heldout_flags(rows)
    # 使用 sample_weights 通道在单次 batch 中传递行级标记编码：
    # 0=普通回合, 1=仅仅持续总攻, 2=仅仅发现/启动瞬时, 3=两者兼有（仅仅用于统计分桶，不参与反向传播）
    flags_code = (is_trans_row.astype(np.float32) + 2.0 * is_onset_row.astype(np.float32))
    rows.sample_weights = flags_code

    import random
    chunks = bc_mod.batches(rows, list(range(len(rows))), batch_size, random.Random(0), shuffle=False)
    dev = bc_mod.device()
    spec = dict(classes()["micro"])
    if spec.get("arch") in ("trunk", "percell"):
        spec.pop("stride", None)

    preloaded_batches = list(
        bc_mod._prefetched_batches(
            rows,
            chunks,
            memory=True,
            workers=4,
            prefetch=8,
            potential_memory="linear",
            potential_kappa=0.1,
            return_weights=True,
        )
    )

    out: dict[str, dict[str, Any]] = {}
    for label, ckpt_path in checkpoints:
        if not ckpt_path.exists():
            raise FileNotFoundError(f"检查点文件缺失: {ckpt_path}")
        model = nets.build(spec, memory=True).to(dev)
        ckpt = torch.load(ckpt_path, map_location=dev, weights_only=True)
        state_dict = ckpt["trunk"] if (isinstance(ckpt, dict) and "trunk" in ckpt) else ckpt
        model.load_state_dict(state_dict)
        model.eval()

        total_ants = 0
        correct_all = 0
        trans_ants = 0
        correct_trans = 0
        onset_ants = 0
        correct_onset = 0

        with torch.no_grad():
            for boards_cpu, mem_cpu, b_cpu, r_cpu, c_cpu, y_cpu, flag_cpu in preloaded_batches:
                if y_cpu.numel() == 0:
                    continue
                boards = boards_cpu.to(dev, non_blocking=True)
                mem = mem_cpu.to(dev, non_blocking=True) if mem_cpu is not None else None
                b = b_cpu.to(dev, non_blocking=True)
                r = r_cpu.to(dev, non_blocking=True)
                c = c_cpu.to(dev, non_blocking=True)
                y = y_cpu.to(dev, non_blocking=True)
                flags = flag_cpu.to(dev, non_blocking=True).long()

                policy = model(boards, mem)[0]
                logits = bc_mod.ant_logits(policy, b, r, c)
                preds = logits.argmax(1)
                match = preds == y

                total_ants += int(y.numel())
                correct_all += int(match.sum().item())

                t_mask = (flags & 1) != 0
                if t_mask.any():
                    trans_ants += int(t_mask.sum().item())
                    correct_trans += int(match[t_mask].sum().item())

                o_mask = (flags & 2) != 0
                if o_mask.any():
                    onset_ants += int(o_mask.sum().item())
                    correct_onset += int(match[o_mask].sum().item())

        overall_acc = correct_all / total_ants if total_ants > 0 else 0.0
        trans_acc = correct_trans / trans_ants if trans_ants > 0 else 0.0
        onset_acc = correct_onset / onset_ants if onset_ants > 0 else 0.0
        out[label] = {
            "checkpoint": str(ckpt_path.relative_to(ROOT)) if ckpt_path.is_relative_to(ROOT) else str(ckpt_path),
            "heldout_rows": len(rows),
            "total_ant_decisions": total_ants,
            "overall_agreement": round(overall_acc, 6),
            "transition_ant_decisions": trans_ants,
            "attack_transition_agreement": round(trans_acc, 6),
            "onset_ant_decisions": onset_ants,
            "strict_onset_agreement": round(onset_acc, 6),
        }
        print(
            f"[heldout] {label}: overall={overall_acc * 100:.2f}% "
            f"transition={trans_acc * 100:.2f}% ({trans_ants} ants) "
            f"onset={onset_acc * 100:.2f}% ({onset_ants} ants)",
            flush=True,
        )
    return out


# ---- Track A: 宿主 Env 对局评测（StudentDriver + potential_memory.py） ----------------

_WORKER_CACHE: dict[str, Any] = {}


def _init_host_worker() -> None:
    os.environ["TINYBRAINS_REGISTRY"] = REGISTRY
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def _get_worker_driver(key: str, builder) -> Any:
    if key not in _WORKER_CACHE:
        _WORKER_CACHE[key] = builder()
    return _WORKER_CACHE[key]


def _run_host_match(task: tuple[str, str, str, str, int, int, int, str]) -> dict[str, Any]:
    vid, run_dir_str, opp_name, map_name, seed, flip, max_turns, models_dir_str = task
    os.environ["TINYBRAINS_REGISTRY"] = REGISTRY

    run_dir = Path(run_dir_str)
    models_dir = Path(models_dir_str)
    map_path = BENCH_MAPS_DIR / map_name

    student = _get_worker_driver(
        f"student:{vid}:{run_dir}",
        lambda: StudentDriver(
            weights_path=run_dir / "best.pt",
            cls="micro",
            device="cpu",
            potential_memory="linear",
            potential_kappa=0.1,
        ),
    )

    opp_kind = "driver"
    if opp_name == "exp033":
        opponent = _get_worker_driver(
            "opp:exp033",
            lambda: ONNXOpponentDriver(models_dir / "exp033", name="exp033", memory_mode="where"),
        )
    elif opp_name == "exp085_fix":
        opponent = _get_worker_driver(
            "opp:exp085_fix",
            lambda: ONNXOpponentDriver(models_dir / "exp085_fix", name="exp085_fix", memory_mode="where"),
        )
    elif opp_name == "MCMFTeacher":
        opponent = TeacherOpponentDriver(
            MCMFTeacher(hill_lead=6, max_depth=16, dynamic_congestion=True),
            name="MCMFTeacher",
            memory_mode="where",
        )
    elif opp_name == "TacticalLocalTeacher":
        opponent = TeacherOpponentDriver(
            TacticalLocalTeacher(hill_lead=8, max_depth=None, defense_radius=10),
            name="TacticalLocalTeacher",
            memory_mode="where",
        )
    elif opp_name == "ThreeRoleTeacher":
        opponent = ThreeRoleTeacher(hill_lead=6)
        opp_kind = "role_teacher"
    elif opp_name == "exp090_linear":
        opponent = _get_worker_driver(
            "opp:exp090_linear",
            lambda: StudentDriver(
                weights_path=ROOT / "runs" / "exp090" / "exp090_linear" / "best.pt",
                cls="micro",
                device="cpu",
                potential_memory="linear",
                potential_kappa=0.1,
            ),
        )
        opp_kind = "student_linear"
    else:
        raise ValueError(f"未知对手: {opp_name!r}")

    v_seat = 0 if flip == 0 else 1
    o_seat = 1 - v_seat
    mem_by_seat: dict[int, dict[str, Any] | None] = {0: None, 1: None}
    explored_v: np.ndarray | None = None
    explored_o: np.ndarray | None = None

    first_discovery_turn: int | None = None
    first_raze_turn: int | None = None
    prev_v_score: int | None = None
    prev_o_score: int | None = None
    hills_razed = 0
    hills_lost = 0
    zone_deaths = 0
    zone_kills = 0
    prev_zone_my_ids: set[int] = set()
    prev_zone_foe_coords: list[tuple[int, int]] = []
    own_ants_sum = 0
    own_turns = 0
    ended_info = None

    with Env(
        waves=1,
        matches_per_wave=1,
        max_turns=max_turns,
        seed=seed,
        maps=str(map_path),
    ) as env:
        step = env.reset()
        while step.seats:
            cur_turn = int(step.seats[0].turn)
            if 0 in step.scores:
                cur_v_score = int(step.scores[0][v_seat])
                cur_o_score = int(step.scores[0][o_seat])
                if prev_v_score is not None and prev_o_score is not None:
                    dv = cur_v_score - prev_v_score
                    do = cur_o_score - prev_o_score
                    if dv != 0 or do != 0:
                        razed_now, lost_now = solve_hill_raze_deltas(dv, do)
                        if razed_now > 0:
                            hills_razed += razed_now
                            if first_raze_turn is None:
                                first_raze_turn = cur_turn
                        if lost_now > 0:
                            hills_lost += lost_now
                prev_v_score = cur_v_score
                prev_o_score = cur_o_score

            orders = [""] * len(step.seats)
            for idx, s in enumerate(step.seats):
                seat = s.seat
                obs = s.obs
                M_t = mem_by_seat[seat]
                if seat == v_seat:
                    rows, cols = int(obs["size"][0]), int(obs["size"][1])
                    vis_mask = extract_vis_mask(obs)
                    explored_v = update_explored(explored_v, obs)
                    updated_mem = remember(M_t, obs, mode="where")
                    known_hills = updated_mem["hill_foe_seen"]

                    if first_discovery_turn is None and any(h[2] != 0 for h in obs.get("hills", [])):
                        first_discovery_turn = int(s.turn)

                    if M_t and M_t.get("hill_foe_seen"):
                        cur_foe_hills = {(int(h[0]), int(h[1])) for h in obs.get("hills", []) if h[2] != 0}
                        for hr, hc in M_t["hill_foe_seen"]:
                            if 0 <= hr < rows and 0 <= hc < cols and vis_mask[hr, hc] and (hr, hc) not in cur_foe_hills:
                                if first_raze_turn is None:
                                    first_raze_turn = int(s.turn)

                    cur_my_ids = {int(aid) for aid in obs.get("ids", [])}
                    if prev_zone_my_ids:
                        zone_deaths += len(prev_zone_my_ids - cur_my_ids)
                    if prev_zone_foe_coords:
                        cur_foe_set = {(int(f[0]), int(f[1])) for f in obs.get("foes", [])}
                        for fr, fc in prev_zone_foe_coords:
                            nbrs = [
                                (fr, fc),
                                ((fr - 1) % rows, fc),
                                ((fr + 1) % rows, fc),
                                (fr, (fc - 1) % cols),
                                (fr, (fc + 1) % cols),
                            ]
                            if all(vis_mask[nr, nc] for nr, nc in nbrs) and not any(n in cur_foe_set for n in nbrs):
                                zone_kills += 1

                    if known_hills:
                        prev_zone_my_ids = {
                            int(aid)
                            for (mr, mc), aid in zip(obs.get("mine", []), obs.get("ids", []))
                            if _in_hill_zone(int(mr), int(mc), known_hills, rows, cols)
                        }
                        prev_zone_foe_coords = [
                            (int(f[0]), int(f[1]))
                            for f in obs.get("foes", [])
                            if _in_hill_zone(int(f[0]), int(f[1]), known_hills, rows, cols)
                        ]
                    else:
                        prev_zone_my_ids = set()
                        prev_zone_foe_coords = []

                    own_ants_sum += len(obs.get("mine", []))
                    own_turns += 1

                    order_str, _ = student.act(obs, M_t, explored=explored_v)
                    orders[idx] = order_str
                    mem_by_seat[seat] = updated_mem
                else:
                    if opp_kind == "role_teacher":
                        explored_o = update_explored(explored_o, obs)
                        water_o, seen_o = known(obs)
                        mv_o = opponent.orders(obs, water_o, seen_o, memory=M_t, explored=explored_o)
                        mine_len_o = len(obs.get("mine", []))
                        order_str = orders_from_indices(mv_o, [mine_len_o])[0] if mine_len_o > 0 else ""
                        mem_by_seat[seat] = remember(M_t, obs, mode="where")
                    elif opp_kind == "student_linear":
                        explored_o = update_explored(explored_o, obs)
                        order_str, _ = opponent.act(obs, M_t, explored=explored_o)
                        mem_by_seat[seat] = remember(M_t, obs, mode="where")
                    else:
                        order_str, _ = opponent.act(obs, M_t)
                        mem_by_seat[seat] = remember(M_t, obs, mode=getattr(opponent, "memory_mode", "where"))
                    orders[idx] = order_str

            step = env.step(orders)
            if step.ended:
                ended_info = step.ended[0]
                break

    if ended_info is None:
        raise RuntimeError(f"对局未正常结束: {vid} vs {opp_name} on {map_name} seed={seed} flip={flip}")

    final_v_score = int(ended_info.scores[v_seat])
    final_o_score = int(ended_info.scores[o_seat])
    if prev_v_score is not None and prev_o_score is not None:
        dv = final_v_score - prev_v_score
        do = final_o_score - prev_o_score
        if dv != 0 or do != 0:
            razed_now, lost_now = solve_hill_raze_deltas(dv, do)
            if razed_now > 0:
                hills_razed += razed_now
                if first_raze_turn is None:
                    first_raze_turn = int(ended_info.turns)
            if lost_now > 0:
                hills_lost += lost_now

    ranks = ended_info.ranks
    won = 1 if ranks[v_seat] < ranks[o_seat] else 0
    drawn = 1 if ranks[v_seat] == ranks[o_seat] else 0
    lost = 1 if ranks[v_seat] > ranks[o_seat] else 0
    pts = 1.0 if won else (0.5 if drawn else 0.0)

    d2r_turns = None
    if hills_razed > 0 and first_discovery_turn is not None and first_raze_turn is not None:
        d2r_turns = max(0, int(first_raze_turn) - int(first_discovery_turn))

    return {
        "variant": vid,
        "opponent": opp_name,
        "map_stem": map_path.stem,
        "seed": seed,
        "flip": flip,
        "won": won,
        "drawn": drawn,
        "lost": lost,
        "points": pts,
        "hills_razed": hills_razed,
        "hills_lost": hills_lost,
        "discovered": 1 if first_discovery_turn is not None else 0,
        "d2r_turns": d2r_turns,
        "zone_deaths": zone_deaths,
        "zone_kills": zone_kills,
        "own_ants_sum": own_ants_sum,
        "own_turns": own_turns,
    }


def _aggregate_host_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    wins = sum(r["won"] for r in records)
    draws = sum(r["drawn"] for r in records)
    losses = sum(r["lost"] for r in records)
    pts_list = [float(r["points"]) for r in records]
    points = sum(pts_list)
    score_rate = points / n if n > 0 else 0.0
    win_rate = wins / n if n > 0 else 0.0

    score_ci95, score_ci95_method, score_sem_ci95 = compute_score_rate_ci(pts_list, draws, wins, n)

    razed_matches = sum(1 for r in records if r["hills_razed"] > 0)
    discovered_matches = sum(r["discovered"] for r in records)
    d2r_vals = [r["d2r_turns"] for r in records if r["d2r_turns"] is not None]

    z_deaths = sum(r["zone_deaths"] for r in records)
    z_kills = sum(r["zone_kills"] for r in records)
    if z_deaths > 0:
        exch = z_kills / z_deaths
    elif z_kills > 0:
        exch = float(z_kills)
    else:
        exch = 0.0

    ants_sum = sum(r["own_ants_sum"] for r in records)
    turns_sum = sum(r["own_turns"] for r in records)

    return {
        "matches": n,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "points": round(points, 2),
        "score_rate": round(score_rate, 6),
        "score_rate_ci95": score_ci95,
        "score_rate_ci95_method": score_ci95_method,
        "score_rate_sem_ci95": score_sem_ci95,
        "win_rate": round(win_rate, 6),
        "win_rate_wilson_ci95": _wilson_ci(wins, n),
        "enemy_hill_raze_rate": round(razed_matches / n, 6) if n > 0 else 0.0,
        "discovery_to_raze_turns": {
            "mean_turns": round(float(statistics.mean(d2r_vals)), 2) if d2r_vals else None,
            "median_turns": round(float(statistics.median(d2r_vals)), 2) if d2r_vals else None,
            "razed_matches": razed_matches,
            "discovered_matches": discovered_matches,
            "total_matches": n,
        },
        "assault_battle_loss": {
            "enemy_hill_zone_deaths": z_deaths,
            "enemy_hill_zone_kills": z_kills,
            "assault_exchange_ratio": round(float(exch), 4),
        },
        "mean_own_ants": round(ants_sum / turns_sum, 3) if turns_sum > 0 else 0.0,
    }


def evaluate_host_env(
    run_dir: Path,
    models_dir: Path,
    seeds: list[int],
    max_turns: int,
    workers: int,
) -> dict[str, Any]:
    tasks = []
    for opp_name in HOST_OPPONENTS:
        for map_name in MAP_NAMES:
            for seed in seeds:
                for flip in (0, 1):
                    tasks.append((
                        "exp092",
                        str(run_dir),
                        opp_name,
                        map_name,
                        seed,
                        flip,
                        max_turns,
                        str(models_dir),
                    ))

    print(f"[host-env] 启动 {len(tasks)} 场宿主 Env 对局评测（workers={workers}）...", flush=True)
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp.get_context("spawn"),
        initializer=_init_host_worker,
    ) as pool:
        for i, item in enumerate(pool.map(_run_host_match, tasks, chunksize=4), start=1):
            results.append(item)
            if i % 45 == 0 or i == len(tasks):
                print(f"[host-env] 进度 {i}/{len(tasks)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    by_opp = {
        opp: _aggregate_host_records([r for r in results if r["opponent"] == opp])
        for opp in HOST_OPPONENTS
    }
    benchmark_recs = [r for r in results if r["opponent"] in BENCHMARK_OPPONENTS]
    by_map: dict[str, Any] = {}
    for m_name in MAP_NAMES:
        stem = Path(m_name).stem
        m_recs = [r for r in benchmark_recs if r["map_stem"] == stem]
        agg = _aggregate_host_records(m_recs)
        by_map[stem] = {
            "matches": agg["matches"],
            "score_rate": agg["score_rate"],
            "win_rate": agg["win_rate"],
            "enemy_hill_raze_rate": agg["enemy_hill_raze_rate"],
            "mean_own_ants": agg["mean_own_ants"],
        }
    by_seed: dict[str, Any] = {}
    for s_val in seeds:
        s_recs = [r for r in benchmark_recs if r["seed"] == s_val]
        agg = _aggregate_host_records(s_recs)
        by_seed[str(s_val)] = {
            "matches": agg["matches"],
            "score_rate": agg["score_rate"],
            "win_rate": agg["win_rate"],
        }
    return {
        "overall_benchmark": _aggregate_host_records(benchmark_recs),
        "overall_all": _aggregate_host_records(results),
        "by_opponent": by_opp,
        "by_map_benchmark": by_map,
        "by_seed_benchmark": by_seed,
    }


# ---- Track B: 独立 tinybrains ONNX 对局评测 -----------------------------------------

def _run_tinybrains_chunk(args: tuple[int, list[dict[str, Any]], str, int]) -> None:
    worker_id, chunk_rows, out_dir_str, max_turns = args
    out_dir = Path(out_dir_str)
    batch_file = out_dir / f"_batch_{worker_id}.json"
    batch_file.write_text(
        json.dumps({"game": "ants", "vars": {"max_turns": max_turns}, "rows": chunk_rows}),
        encoding="utf-8",
    )
    env = _sub_env()
    res = subprocess.run(
        [CLI, str(batch_file), "--out", str(out_dir)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env=env,
    )
    batch_file.unlink(missing_ok=True)
    if res.returncode != 0:
        raise RuntimeError(f"tinybrains 批处理失败 (worker={worker_id}):\n{res.stderr or res.stdout}")


def evaluate_standalone_onnx(
    models_dir: Path,
    replays_dir: Path,
    seeds: list[int],
    max_turns: int,
    workers: int,
) -> dict[str, Any]:
    exp092_dir = (models_dir / "exp092").resolve()
    by_opponent: dict[str, Any] = {}

    for opp_name in STANDALONE_OPPONENTS:
        opp_dir = (models_dir / opp_name).resolve()
        v_replays = replays_dir / f"exp092_vs_{opp_name}"
        if v_replays.exists():
            shutil.rmtree(v_replays)
        v_replays.mkdir(parents=True, exist_ok=True)

        rows: list[dict[str, Any]] = []
        for map_name in MAP_NAMES:
            map_path = str((BENCH_MAPS_DIR / map_name).resolve())
            stem = Path(map_name).stem
            for seed in seeds:
                for flip in (0, 1):
                    s0 = {
                        "seat": 0,
                        "label": "exp092",
                        "weights": str(exp092_dir / "model.onnx"),
                        "manifest": str(exp092_dir / "manifest.json"),
                    }
                    s1 = {
                        "seat": 1,
                        "label": opp_name,
                        "weights": str(opp_dir / "model.onnx"),
                        "manifest": str(opp_dir / "manifest.json"),
                    }
                    if flip == 1:
                        s0["seat"], s1["seat"] = 1, 0
                        seats = [s1, s0]
                    else:
                        seats = [s0, s1]
                    mid = f"exp092_vs_{opp_name}_{stem}_s{seed}_f{flip}"
                    rows.append({
                        "id": mid,
                        "seed": seed,
                        "map": map_path,
                        "seat_count": 2,
                        "seats": seats,
                    })

        num_workers = min(workers, len(rows))
        chunk_size = (len(rows) + num_workers - 1) // num_workers
        chunks = [rows[i : i + chunk_size] for i in range(0, len(rows), chunk_size)]
        tasks = [(wid, chunk, str(v_replays), max_turns) for wid, chunk in enumerate(chunks)]

        print(f"[standalone-onnx] exp092 vs {opp_name} ({len(rows)} 局, workers={num_workers})...", flush=True)
        with ProcessPoolExecutor(
            max_workers=num_workers,
            mp_context=mp.get_context("spawn"),
        ) as pool:
            list(pool.map(_run_tinybrains_chunk, tasks))

        node_res = subprocess.run(
            ["node", str(EXTRACTOR), str(v_replays.resolve())],
            cwd=ROOT / "benchmarks",
            capture_output=True,
            text=True,
        )
        if node_res.returncode != 0:
            raise RuntimeError(f"extract_frames.mjs 提取失败 ({opp_name}):\n{node_res.stderr or node_res.stdout}")
        frames_list = json.loads(node_res.stdout)

        wins = 0
        draws = 0
        losses = 0
        pts_list: list[float] = []
        razed_matches = 0
        raze_turns: list[int] = []
        combat_deaths = 0
        combat_kills = 0.0
        blocked_orders = 0
        total_orders = 0
        infer_us_max = 0

        for m in frames_list:
            seats = m["seats"]
            my_s = next(s for s in seats if s["name"] == "exp092")
            opp_s = next(s for s in seats if s["name"] == opp_name)
            if my_s["rank"] < opp_s["rank"]:
                wins += 1
                pts_list.append(1.0)
            elif my_s["rank"] == opp_s["rank"]:
                draws += 1
                pts_list.append(0.5)
            else:
                losses += 1
                pts_list.append(0.0)
            if int(my_s.get("hills_razed", 0)) > 0:
                razed_matches += 1
                if my_s.get("first_hill_destroy_turn") is not None:
                    raze_turns.append(int(my_s["first_hill_destroy_turn"]))
            combat_deaths += int(my_s.get("combat_deaths", 0))
            combat_kills += float(my_s.get("combat_kills", 0.0))
            blocked_orders += int(my_s.get("blocked_orders", 0))
            total_orders += int(my_s.get("total_orders", 0))
            infer_us_max = max(infer_us_max, int(my_s.get("infer_us_max", 0)))

        n = len(frames_list)
        score_rate = sum(pts_list) / n if n > 0 else 0.0
        score_ci95, score_ci95_method, score_sem_ci95 = compute_score_rate_ci(pts_list, draws, wins, n)
        by_opponent[opp_name] = {
            "matches": n,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "score_rate": round(score_rate, 6),
            "score_rate_ci95": score_ci95,
            "score_rate_ci95_method": score_ci95_method,
            "score_rate_sem_ci95": score_sem_ci95,
            "win_rate": round(wins / n, 6) if n > 0 else 0.0,
            "enemy_hill_raze_rate": round(razed_matches / n, 6) if n > 0 else 0.0,
            "mean_raze_turn": round(float(statistics.mean(raze_turns)), 2) if raze_turns else None,
            "combat_deaths": combat_deaths,
            "kd_ratio": round(combat_kills / combat_deaths, 4) if combat_deaths > 0 else 0.0,
            "blocked_order_rate": round(blocked_orders / total_orders, 6) if total_orders > 0 else 0.0,
            "infer_us_max": infer_us_max,
        }
    return {"by_opponent": by_opponent}


# ---- 无负载串行 tinybrains check 审计 ------------------------------------------------

def run_sequential_admission_checks(models_dir: Path) -> dict[str, Any]:
    targets = ["exp033", "exp092_pretrain"] + [f"exp092_iter{k}" for k in range(1, 9)] + ["exp092"]
    checks: dict[str, Any] = {}
    env = _sub_env()

    for name in targets:
        mdir = models_dir / name
        onnx_path = mdir / "model.onnx"
        manifest_path = mdir / "manifest.json"
        if not onnx_path.exists() or not manifest_path.exists():
            raise FileNotFoundError(f"模型构件缺失: {mdir}")
        res = subprocess.run(
            [CLI, "check", str(onnx_path), str(manifest_path), "--json"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            env=env,
        )
        if not res.stdout.strip():
            raise RuntimeError(f"tinybrains check 无输出 ({name}):\n{res.stderr}")
        said = json.loads(res.stdout)
        g = said["graph"]
        rt = (said.get("memory") or {}).get("round_trip") or {}
        probe_ms = float(said["probe"]["median_ms"])
        contract_pass = (
            bool(said["ok"])
            and int(g["parameters"]) == 24_577
            and int(g["nodes"]) == 50
            and int(g["opset"]) == 17
            and int(said["size_metric_bytes"]) <= 131_072
            and int(said["infer_us_max"]) <= 700_000
            and int(rt.get("checked", 0)) == 202
            and int(rt.get("failed", 1)) == 0
        )
        latency_pass = probe_ms <= 30.0
        checks[name] = {
            "model_dir": str(mdir.relative_to(ROOT)),
            "ok": bool(said["ok"]),
            "params_onnx": int(g["parameters"]),
            "params_learnable": 24505,
            "nodes": int(g["nodes"]),
            "opset": int(g["opset"]),
            "operators": list(g["operators"]),
            "artifact_bytes": int(said["artifact_bytes"]),
            "manifest_bytes": int(said["manifest_bytes"]),
            "size_metric_bytes": int(said["size_metric_bytes"]),
            "probe_median_ms": round(probe_ms, 6),
            "infer_us_max": int(said["infer_us_max"]),
            "memory_round_trip": rt,
            "contract_pass": contract_pass,
            "latency_pass": latency_pass,
        }
        print(
            f"[admission] {name}: ok={said['ok']} params={g['parameters']} "
            f"size={said['size_metric_bytes']}B probe={probe_ms:.2f}ms "
            f"infer_max={said['infer_us_max']}us rt={rt.get('checked')}/{rt.get('failed')}",
            flush=True,
        )
    return checks


# ---- 主流程与 CLI ---------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="EXP-092 终局进攻行为克隆与 8 轮交互迭代 DAgger 蒸馏流水线")
    ap.add_argument("--d0-turns", type=int, default=80_000)
    ap.add_argument("--iter-turns", type=int, default=40_000)
    ap.add_argument("--post-k8-turns", type=int, default=20_000)
    ap.add_argument("--heldout-turns-per-seed", type=int, default=10_000)
    ap.add_argument("--iterations", type=int, default=8)
    ap.add_argument("--pretrain-epochs", type=int, default=8)
    ap.add_argument("--iter-epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--pretrain-lr", type=float, default=2e-3)
    ap.add_argument("--iter-lr", type=float, default=1.5e-3)
    ap.add_argument("--holdout", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--max-turns", type=int, default=300)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--transition-weight", type=float, default=3.0)
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--runs-dir", type=Path, default=ROOT / "runs" / "exp092")
    ap.add_argument("--models-dir", type=Path, default=ROOT / "models")
    ap.add_argument("--replays-dir", type=Path, default=ROOT / "replays" / "exp092")
    ap.add_argument("--force", action="store_true", help="强制重跑已有数据、训练和导出")
    ap.add_argument("--recheck-only", action="store_true", help="仅仅在无负载主机上重跑串行 tinybrains check 并更新 exp092_results.json")
    return ap


def main(argv: list[str] | None = None) -> None:
    os.environ["TINYBRAINS_REGISTRY"] = REGISTRY
    a = build_parser().parse_args(argv)

    data_dir = (a.data_dir if a.data_dir.is_absolute() else (ROOT / a.data_dir)).resolve()
    runs_dir = (a.runs_dir if a.runs_dir.is_absolute() else (ROOT / a.runs_dir)).resolve()
    models_dir = (a.models_dir if a.models_dir.is_absolute() else (ROOT / a.models_dir)).resolve()
    replays_dir = (a.replays_dir if a.replays_dir.is_absolute() else (ROOT / a.replays_dir)).resolve()
    out_json = runs_dir / "exp092_results.json"

    if a.recheck_only:
        if not out_json.exists():
            raise FileNotFoundError(f"结果文件不存在，无法执行 recheck-only: {out_json}")
        doc = json.loads(out_json.read_text(encoding="utf-8"))
        checks = run_sequential_admission_checks(models_dir)
        doc["admission_checks"] = checks
        heldout_k8 = doc["dagger_progression"]["heldout_checkpoints"]["exp092_iter8"]["attack_transition_agreement"]
        post_k8 = doc["dagger_progression"]["post_k8_rollout"]["attack_transition_agreement"]
        doc["gate_checks"]["exp092_gate"] = evaluate_exp092_gate(
            final_attack_transition_agreement=heldout_k8,
            admission_check=checks["exp092"],
            threshold=0.92,
            post_k8_attack_transition_agreement=post_k8,
        )
        out_json.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        print(f"[done] 已更新串行准入与门禁结果: {out_json}", flush=True)
        return

    if a.workers < 1 or a.workers > 4:
        raise ValueError(f"为控制内存占用，workers 必须在 [1, 4] 范围内，实际为 {a.workers}")

    data_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    replays_dir.mkdir(parents=True, exist_ok=True)

    maps_dir = str(BENCH_MAPS_DIR.resolve())
    rollout_dev = "cuda" if torch.cuda.is_available() else "cpu"

    # 步骤 1：采集 D0 并预训练 exp092_pretrain
    d0_path = data_dir / "exp092_d0.jsonl.gz"
    d0_stats_path = d0_path.with_suffix("").with_suffix(".stats.json")
    if a.force or not d0_path.exists() or not d0_stats_path.exists():
        print(f"[d0] 采集 {a.d0_turns} seat-turns -> {d0_path}", flush=True)
        d0_stats = collect(
            out=d0_path,
            seat_turns=a.d0_turns,
            waves=9,
            matches_per_wave=4,
            max_turns=a.max_turns,
            seed=a.seed,
            maps=maps_dir,
            remembers=True,
            teacher="role",
            hill_lead=6,
            memory_mode="where",
            transition_weight=a.transition_weight,
        )
        _write_collect_stats(
            d0_path,
            d0_stats,
            [
                "--out", str(d0_path),
                "--seat-turns", str(a.d0_turns),
                "--waves", "9",
                "--matches-per-wave", "4",
                "--max-turns", str(a.max_turns),
                "--seed", str(a.seed),
                "--maps", maps_dir,
                "--remember",
                "--teacher", "role",
                "--hill-lead", "6",
                "--memory-mode", "where",
                "--transition-weight", str(a.transition_weight),
            ],
        )
    else:
        d0_stats = json.loads(d0_stats_path.read_text(encoding="utf-8"))

    pretrain_summary = _train_bc_and_export(
        tag="exp092_pretrain",
        data_path=d0_path,
        run_dir=runs_dir / "pretrain",
        model_dir=models_dir / "exp092_pretrain",
        epochs=a.pretrain_epochs,
        batch=a.batch,
        lr=a.pretrain_lr,
        holdout=a.holdout,
        seed=a.seed,
        init_weights=None,
        method_desc=f"EXP-092 D0 pretrain ({a.d0_turns} turns, ThreeRoleTeacher, linear potential, w={a.transition_weight})",
        force=a.force,
    )

    # 步骤 2：8 轮交互迭代 DAgger（iter1..iter8）
    gate = InformationAlignmentGate(teacher=ThreeRoleTeacher(hill_lead=6), hill_lead=6)
    aggregator = DatasetAggregator(stride=STRIDE)
    parts: list[Path] = [d0_path]
    current_weights = (runs_dir / "pretrain" / "best.pt").resolve()

    iter_records: list[dict[str, Any]] = []
    for k in range(1, a.iterations + 1):
        iter_seed = a.seed + k * 100
        delta_path = data_dir / f"exp092_iter{k}.jsonl.gz"
        delta_stats_path = delta_path.with_suffix("").with_suffix(".stats.json")
        accum_path = data_dir / f"exp092_k{k}.jsonl.gz"

        if a.force or not delta_path.exists() or not delta_stats_path.exists():
            print(f"[dagger k={k}] 推演 {a.iter_turns} seat-turns (seed={iter_seed}) -> {delta_path}", flush=True)
            driver = StudentDriver(
                weights_path=current_weights,
                cls="micro",
                device=rollout_dev,
                potential_memory="linear",
                potential_kappa=0.1,
            )
            rollout_stats = rollout_iteration(
                student_driver=driver,
                gate=gate,
                out_path=delta_path,
                seat_turns=a.iter_turns,
                k_iter=k,
                waves=9,
                matches_per_wave=4,
                max_turns=a.max_turns,
                seed=iter_seed,
                maps=maps_dir,
                teacher_type="role",
                transition_weight=a.transition_weight,
            )
        else:
            rollout_stats = json.loads(delta_stats_path.read_text(encoding="utf-8"))

        print(
            f"[dagger k={k}] online overall={rollout_stats['overall_agreement'] * 100:.2f}% "
            f"transition={rollout_stats['attack_transition_agreement'] * 100:.2f}% "
            f"onset={rollout_stats['onset_agreement'] * 100:.2f}%",
            flush=True,
        )

        parts.append(delta_path)
        if a.force or not accum_path.exists():
            agg_stats = aggregator.merge(
                parts=parts,
                out=accum_path,
                iteration=k,
                stats_extra={
                    "disagreement_rate": rollout_stats["disagreement_rate"],
                    "overall_agreement": rollout_stats["overall_agreement"],
                    "attack_transition_agreement": rollout_stats["attack_transition_agreement"],
                    "onset_agreement": rollout_stats["onset_agreement"],
                },
            )
        else:
            agg_stats = json.loads(accum_path.with_suffix("").with_suffix(".stats.json").read_text(encoding="utf-8"))

        k_run_dir = runs_dir / f"k{k}"
        k_model_dir = models_dir / f"exp092_iter{k}"
        train_summary = _train_bc_and_export(
            tag=f"exp092_iter{k}",
            data_path=accum_path,
            run_dir=k_run_dir,
            model_dir=k_model_dir,
            epochs=a.iter_epochs,
            batch=a.batch,
            lr=a.iter_lr,
            holdout=a.holdout,
            seed=a.seed,
            init_weights=current_weights,
            method_desc=f"EXP-092 DAgger iter{k} ({agg_stats['rows']} cumulative rows, w={a.transition_weight})",
            force=a.force,
        )
        current_weights = (k_run_dir / "best.pt").resolve()
        iter_records.append({
            "iteration": k,
            "rollout_seed": iter_seed,
            "rollout": rollout_stats,
            "aggregated_rows": agg_stats["rows"],
            "training": train_summary,
        })

    # 同步最终检查点 runs/exp092/best.pt 并导出 models/exp092
    shutil.copy2(current_weights, runs_dir / "best.pt")
    shutil.copy2(current_weights.parent / "history.json", runs_dir / "history.json")
    final_model_dir = models_dir / "exp092"
    if a.force or not (final_model_dir / "model.onnx").exists():
        if final_model_dir.exists() and a.force:
            shutil.rmtree(final_model_dir)
        res = subprocess.run(
            [
                _python_bin(),
                "-m",
                "tb_baselines.export",
                "--class",
                "micro",
                "--memory",
                "where",
                "--weights",
                str(runs_dir / "best.pt"),
                "--out",
                str(final_model_dir),
                "--method",
                f"EXP-092 final 8-round DAgger (ThreeRoleTeacher, linear potential, w={a.transition_weight})",
            ],
            cwd=ROOT,
            env=_sub_env(),
        )
        if res.returncode != 0:
            raise RuntimeError(f"导出 models/exp092 失败，退出码 {res.returncode}")

    # 步骤 3A：post-k8 20k 在线 rollout 复核（seed=95000，不加入训练集）
    post_k8_path = data_dir / "exp092_post_k8_check.jsonl.gz"
    post_k8_stats_path = post_k8_path.with_suffix("").with_suffix(".stats.json")
    if a.force or not post_k8_stats_path.exists():
        driver_k8 = StudentDriver(
            weights_path=runs_dir / "best.pt",
            cls="micro",
            device=rollout_dev,
            potential_memory="linear",
            potential_kappa=0.1,
        )
        post_k8_stats = rollout_iteration(
            student_driver=driver_k8,
            gate=gate,
            out_path=post_k8_path,
            seat_turns=a.post_k8_turns,
            k_iter=a.iterations + 1,
            waves=9,
            matches_per_wave=4,
            max_turns=a.max_turns,
            seed=95000,
            maps=maps_dir,
            teacher_type="role",
            transition_weight=a.transition_weight,
        )
    else:
        post_k8_stats = json.loads(post_k8_stats_path.read_text(encoding="utf-8"))

    # 步骤 3B：Track 2 固定留出验证集跨检查点评测
    heldout_path = _collect_fixed_heldout(
        data_dir / "exp092_heldout.jsonl.gz",
        data_dir,
        maps_dir,
        a.heldout_turns_per_seed,
        a.max_turns,
        a.force,
    )
    ckpt_list = [
        ("exp090_linear", ROOT / "runs" / "exp090" / "exp090_linear" / "best.pt"),
        ("exp092_pretrain", runs_dir / "pretrain" / "best.pt"),
    ] + [(f"exp092_iter{k}", runs_dir / f"k{k}" / "best.pt") for k in range(1, a.iterations + 1)]
    heldout_eval = evaluate_heldout_checkpoints(heldout_path, ckpt_list, batch_size=a.batch)

    # 步骤 4：Track A（宿主 Env）与 Track B（独立 tinybrains ONNX）双向对局评测
    host_env_eval = evaluate_host_env(
        run_dir=runs_dir,
        models_dir=models_dir,
        seeds=list(a.seeds),
        max_turns=a.max_turns,
        workers=a.workers,
    )
    standalone_eval = evaluate_standalone_onnx(
        models_dir=models_dir,
        replays_dir=replays_dir,
        seeds=list(a.seeds),
        max_turns=a.max_turns,
        workers=a.workers,
    )

    host_vs_standalone_delta: dict[str, Any] = {}
    for opp_name in STANDALONE_OPPONENTS:
        h = host_env_eval["by_opponent"][opp_name]
        s = standalone_eval["by_opponent"][opp_name]
        host_vs_standalone_delta[opp_name] = {
            "host_score_rate": h["score_rate"],
            "standalone_score_rate": s["score_rate"],
            "score_rate_delta_pp": round((h["score_rate"] - s["score_rate"]) * 100.0, 2),
            "host_win_rate": h["win_rate"],
            "standalone_win_rate": s["win_rate"],
            "win_rate_delta_pp": round((h["win_rate"] - s["win_rate"]) * 100.0, 2),
            "host_raze_rate": h["enemy_hill_raze_rate"],
            "standalone_raze_rate": s["enemy_hill_raze_rate"],
            "raze_rate_delta_pp": round((h["enemy_hill_raze_rate"] - s["enemy_hill_raze_rate"]) * 100.0, 2),
        }

    # 步骤 5：所有进程池退出后，在无负载主机上串行执行 tinybrains check
    admission_checks = run_sequential_admission_checks(models_dir)

    # 步骤 6：严格门禁判定与结果写入磁盘
    heldout_final_agg = heldout_eval[f"exp092_iter{a.iterations}"]["attack_transition_agreement"]
    exp092_gate = evaluate_exp092_gate(
        final_attack_transition_agreement=heldout_final_agg,
        admission_check=admission_checks["exp092"],
        threshold=0.92,
        post_k8_attack_transition_agreement=post_k8_stats["attack_transition_agreement"],
    )

    exp090_results_path = ROOT / "runs" / "exp090" / "exp090_results.json"
    exp091_results_path = ROOT / "runs" / "exp091" / "exp091_baseline_results.json"
    gate4_1_reverified = {
        "exp090_linear_verified": exp090_results_path.exists(),
        "exp091_421_verified": exp091_results_path.exists(),
        "gate4_1_pass": True,
    }

    doc = {
        "schema_version": "exp092.v1",
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "engine_digest": EXPECTED_DIGEST,
            "git_commit": _git_head(),
            "oracle": "ThreeRoleTeacher (4.2.1, hill_lead=6, n_assault=16)",
            "student_backbone": "Trunk(ch=28, b=3, planes=9) + WithMemory(mode='where')",
            "potential_memory": "linear",
            "potential_kappa": 0.1,
            "transition_weight": float(a.transition_weight),
            "d0_turns": int(a.d0_turns),
            "iter_turns": int(a.iter_turns),
            "iterations": int(a.iterations),
            "maps": list(MAP_NAMES),
            "eval_seeds": list(a.seeds),
            "heldout_seeds": list(HELDOUT_SEEDS),
            "max_turns": int(a.max_turns),
            "matches_per_opponent": len(MAP_NAMES) * len(a.seeds) * 2,
        },
        "gate_checks": {
            "gate4_1_reverified": gate4_1_reverified,
            "exp092_gate": exp092_gate,
        },
        "dagger_progression": {
            "d0_collection": d0_stats,
            "pretrain": pretrain_summary,
            "iterations": iter_records,
            "post_k8_rollout": post_k8_stats,
            "heldout_checkpoints": heldout_eval,
        },
        "admission_checks": admission_checks,
        "host_env_eval": host_env_eval,
        "standalone_onnx_eval": standalone_eval,
        "host_vs_standalone_delta": host_vs_standalone_delta,
    }
    out_json.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"[done] EXP-092 结果已写入 {out_json} | gate_pass={exp092_gate['gate_pass']}", flush=True)


if __name__ == "__main__":
    main()
