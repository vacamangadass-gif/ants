# IDEA-013 Stage 1 (EXP-130/131/132 + ONNX 预算探针) 与 Stage 2 (EXP-133) 独立运行管线。

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import torch

_THIS_WS = Path(__file__).resolve().parents[1]
_HOST_ANTS = Path("/home/host/project/ants")
_MAIN_ROOT = _HOST_ANTS if _HOST_ANTS.exists() else _THIS_WS
for _p in (_THIS_WS / "baselines" / "src", _THIS_WS, _THIS_WS / "tools", _MAIN_ROOT / "tools"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from tb_baselines import export as tb_export
from tb_baselines import planes as tb_planes
from tb_baselines.idea013_traffic import (
    DENSITY_BIN_LABELS,
    MISSING_VALUE,
    aggregate_three_stage_by_label,
    analyze_replay_three_stage,
    bootstrap_paired_ci,
    build_default_predictors,
    build_stage2_student_model,
    build_t14_corridor_map,
    decode_replays_with_wasm,
    plot_exp130_fundamental_diagram,
    run_env_matches_three_stage,
)
from tb_baselines.train import bc as tb_bc
import eval_antisat
from tools.gen_procedural_maps import generate_map_pool

EXPECTED_HEX_DIGEST = "819166e7918117a1cbbd67dc042e7368a076a2dd45cea5122683983912d591e1"
EXPECTED_DIGEST = f"sha256:{EXPECTED_HEX_DIGEST}"
RUNS_IDEA013 = _MAIN_ROOT / "runs" / "idea013"
MODELS_ROOT = _MAIN_ROOT / "models"
LOCAL_GPU_LOCK = _MAIN_ROOT / "runs" / "cluster_locks" / "local_gpu.lock"


def _configure_cjk_matplotlib() -> None:
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = [
        "Noto Sans CJK SC",
        "WenQuanYi Zen Hei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def resolve_asset_path(rel_path: str) -> Path:
    for base in (_THIS_WS, _MAIN_ROOT):
        cand = base / rel_path
        if cand.exists():
            return cand.resolve()
    raise FileNotFoundError(f"未找到只读资产 '{rel_path}'（已检查 {_THIS_WS} 与 {_MAIN_ROOT}）")


def ensure_runtime_env() -> dict[str, Path]:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    dist_dir = resolve_asset_path("dist")
    reg = os.environ.get("TINYBRAINS_REGISTRY")
    if reg and Path(reg).exists():
        reg_path = Path(reg).resolve()
    else:
        reg_path = (dist_dir.parent / "baselines" / "games.toml").resolve()
        os.environ["TINYBRAINS_REGISTRY"] = str(reg_path)

    wasm_path = dist_dir / "tb-ants.wasm"
    actual_hex = hashlib.sha256(wasm_path.read_bytes()).hexdigest()
    if actual_hex != EXPECTED_HEX_DIGEST:
        raise RuntimeError(f"引擎摘要不匹配：期望 {EXPECTED_HEX_DIGEST}，实际为 {actual_hex}")

    for sub in ("tmp", "logs", "replays", "maps", "exp133_data"):
        (RUNS_IDEA013 / sub).mkdir(parents=True, exist_ok=True)
    bin_dir = dist_dir.parent / "bin"
    if bin_dir.exists():
        cur_path = os.environ.get("PATH", "")
        if str(bin_dir) not in cur_path.split(os.pathsep):
            os.environ["PATH"] = f"{bin_dir}{os.pathsep}{cur_path}" if cur_path else str(bin_dir)
    os.environ["TMPDIR"] = str((RUNS_IDEA013 / "tmp").resolve())
    torch.set_num_threads(1)
    return {"registry": reg_path, "dist_dir": dist_dir, "wasm": wasm_path}


def resolve_tinybrains_cli() -> str:
    found = os.environ.get("TINYBRAINS") or shutil.which("tinybrains")
    if found:
        return found
    brew_cli = Path("/home/linuxbrew/.linuxbrew/bin/tinybrains")
    if brew_cli.exists():
        return str(brew_cli)
    raise FileNotFoundError("未找到 tinybrains 命令")


def validate_maps_with_cli(map_paths: list[Path], registry: Path) -> None:
    cli = resolve_tinybrains_cli()
    env = os.environ.copy()
    env["TINYBRAINS_REGISTRY"] = str(registry)
    cmd = [cli, "maps", "check"] + [str(p.resolve()) for p in map_paths]
    res = subprocess.run(cmd, cwd=str(_MAIN_ROOT), env=env, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"tinybrains maps check 失败:\n{res.stderr or res.stdout}")


def _median_or_missing(vals: list[float | int | str]) -> float | str:
    nums = [float(v) for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if not nums:
        return MISSING_VALUE
    return round(float(statistics.median(nums)), 6)


def _mean_or_missing(vals: list[float | int | str]) -> float | str:
    nums = [float(v) for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if not nums:
        return MISSING_VALUE
    return round(float(sum(nums)) / float(len(nums)), 6)


# ==============================================================================
# EXP-130: 三阶交通遥测与密度-通量基本图（现有回放 + 高密度走廊）
# ==============================================================================


def _select_existing_replays(replays_dir: Path, max_multiseat_pairs: int) -> list[Path]:
    all_files = sorted(p for p in replays_dir.glob("*.json") if not p.name.startswith("_"))
    h2h_files = [
        p for p in all_files
        if p.name.startswith("h2h-2p-") and "exp100_cal-vs-exp085_fix" in p.name
    ]
    # 从 4p / 6p 实况回放中按地图选取 t0 配对（exp100_cal 与 exp085_fix），保障跨地图家族覆盖且避免重复样本冗余
    ms_by_map_model: dict[tuple[str, str], Path] = {}
    for p in all_files:
        if p.name.startswith("live-4p-") or p.name.startswith("live-6p-"):
            stem = p.stem
            if stem.endswith("-exp100_cal"):
                mdl = "exp100_cal"
                map_part = stem[: -len("-exp100_cal")]
            elif stem.endswith("-exp085_fix"):
                mdl = "exp085_fix"
                map_part = stem[: -len("-exp085_fix")]
            else:
                continue
            # 去掉末尾 -t0 / -t1
            if "-t0" in map_part:
                map_key = map_part.rsplit("-t", 1)[0]
                ms_by_map_model.setdefault((map_key, mdl), p)
    ms_keys = sorted({mk for mk, _ in ms_by_map_model.keys()})[:max_multiseat_pairs]
    picked_ms: list[Path] = []
    for mk in ms_keys:
        if (mk, "exp100_cal") in ms_by_map_model and (mk, "exp085_fix") in ms_by_map_model:
            picked_ms.append(ms_by_map_model[(mk, "exp100_cal")])
            picked_ms.append(ms_by_map_model[(mk, "exp085_fix")])
    return h2h_files + picked_ms


def run_exp130(max_multiseat_pairs: int = 24, corridor_max_turns: int = 200) -> dict[str, Any]:
    env_ctx = ensure_runtime_env()
    t0 = time.monotonic()

    replays_dir = resolve_asset_path("runs/exp101/live76_cal_vs_085fix_replays")
    selected_paths = _select_existing_replays(replays_dir, max_multiseat_pairs=max_multiseat_pairs)
    decoded_existing = decode_replays_with_wasm(
        selected_paths,
        dist_dir=env_ctx["dist_dir"],
        work_tmp_dir=RUNS_IDEA013 / "tmp" / "exp130",
        batch_size=16,
    )
    predictors = build_default_predictors(_MAIN_ROOT)

    existing_records: list[dict[str, Any]] = []
    for p in selected_paths:
        replay_obj = json.loads(p.read_text(encoding="utf-8"))
        frames = decoded_existing[str(p.resolve())]
        rec = analyze_replay_three_stage(replay_obj, frames, predictors_by_label=predictors)
        existing_records.append(rec)

    # 补充高密度走廊实测（tiny-corridor, medium-labyrinth, 与受控单口瓶颈 medium-t14w1sm-2p-1h）
    t14_w1_board, t14_w1_meta = build_t14_corridor_map(width=1, detour_mode="single_mouth")
    t14_w1_path = RUNS_IDEA013 / "maps" / "exp130_t14_w1_single_mouth.json"
    t14_w1_path.write_text(json.dumps(t14_w1_board, separators=(",", ":")), encoding="utf-8")
    validate_maps_with_cli([t14_w1_path], env_ctx["registry"])

    corridor_maps = [
        ("tiny-corridor-2p-1h", resolve_asset_path("benchmarks/maps_2p/tiny-corridor-2p-1h.json"), None),
        ("medium-labyrinth-2p-1h", resolve_asset_path("benchmarks/maps_2p/medium-labyrinth-2p-1h.json"), None),
        (t14_w1_meta["map_id"], t14_w1_path, t14_w1_meta),
    ]
    corridor_specs: list[dict[str, Any]] = []
    base_seed = 20261300
    for idx_m, (mid, mpath, bmeta) in enumerate(corridor_maps):
        for r_idx in range(2):
            seed = base_seed + idx_m * 100 + r_idx
            for flip in (0, 1):
                seat0 = {
                    "label": "exp100_cal",
                    "kind": "onnx",
                    "model_dir": str(MODELS_ROOT / "exp100_cal"),
                    "ckpt_path": str(_MAIN_ROOT / "runs" / "exp100" / "k4" / "best.pt"),
                    "stay_detour_bias": 6.0,
                    "stay_logit_bias": -0.75,
                }
                seat1 = {
                    "label": "exp085_fix",
                    "kind": "onnx",
                    "model_dir": str(MODELS_ROOT / "exp085_fix"),
                }
                seats = [seat0, seat1] if flip == 0 else [seat1, seat0]
                corridor_specs.append({
                    "match_id": f"exp130-corr-{mid}-r{r_idx}-f{flip}",
                    "map_id": mid,
                    "map_path": str(mpath),
                    "seed": seed,
                    "max_turns": corridor_max_turns,
                    "seats": seats,
                    "bypass_metadata": bmeta,
                })

    corridor_records = run_env_matches_three_stage(
        corridor_specs,
        replays_dir=RUNS_IDEA013 / "replays" / "exp130_corridors",
        dist_dir=env_ctx["dist_dir"],
        work_tmp_dir=RUNS_IDEA013 / "tmp" / "exp130",
    )

    all_records = existing_records + corridor_records
    summary_existing = aggregate_three_stage_by_label(existing_records)
    summary_corridors = aggregate_three_stage_by_label(corridor_records)
    summary_all = aggregate_three_stage_by_label(all_records)

    # 写出基本图 CSV（M44-M47 分密度分宽度明细）
    csv_path = RUNS_IDEA013 / "exp130_density_flux.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as cf:
        writer = csv.writer(cf)
        writer.writerow([
            "cohort", "model", "width_bucket", "density_bin", "ant_steps", "cell_turns",
            "moved_ok", "move_success_rate", "flux_per_occupied_cell",
            "exec_hold_rate", "engine_blocked_rate", "arb_forced_hold_rate",
            "arb_divert_rate", "collision_death_rate",
        ])
        for cohort_name, cohort_sum in (
            ("existing_replays", summary_existing),
            ("high_density_corridors", summary_corridors),
            ("combined", summary_all),
        ):
            for mdl in ("exp100_cal", "exp085_fix"):
                if mdl not in cohort_sum:
                    continue
                fd = cohort_sum[mdl]["fundamental_diagram"]
                for wb in ("width_1", "width_2", "width_3plus", "all"):
                    for d_lbl in DENSITY_BIN_LABELS:
                        cell = fd[wb][d_lbl]
                        if not isinstance(cell, dict):
                            continue
                        writer.writerow([
                            cohort_name, mdl, wb, d_lbl,
                            cell["ant_steps"], cell["cell_turns"], cell["moved_ok"],
                            cell["move_success_rate"], cell["flux_per_occupied_cell"],
                            cell["exec_hold_rate"], cell["engine_blocked_rate"],
                            cell["arb_forced_hold_rate"], cell["arb_divert_rate"],
                            cell["collision_death_rate"],
                        ])

    png_path = RUNS_IDEA013 / "exp130_fundamental_diagram.png"
    plot_exp130_fundamental_diagram(summary_all, png_path)

    # 计算三阶遥测所影响的地图数与对局数（存在任意仲裁阻塞/改道或引擎阻挡）
    affected_maps_100: set[str] = set()
    affected_matches_100 = 0
    for rec in all_records:
        for st in rec["seats"]:
            if st["label"] == "exp100_cal":
                rc = st["raw_counts"]
                arb_h = rc["arb_forced_hold"] if isinstance(rc["arb_forced_hold"], int) else 0
                arb_d = rc["arb_diverted"] if isinstance(rc["arb_diverted"], int) else 0
                if arb_h + arb_d > 0:
                    affected_maps_100.add(rec["map_id"])
                    affected_matches_100 += 1

    report = {
        "exp_id": "EXP-130",
        "engine_digest": EXPECTED_DIGEST,
        "existing_replays_analyzed": len(existing_records),
        "existing_maps_covered": len({r["map_id"] for r in existing_records}),
        "corridor_matches_analyzed": len(corridor_records),
        "total_matches_analyzed": len(all_records),
        "exp100_cal_affected_maps_hidden_congestion": len(affected_maps_100),
        "exp100_cal_affected_matches_hidden_congestion": affected_matches_100,
        "summary_existing_replays": summary_existing,
        "summary_high_density_corridors": summary_corridors,
        "summary_combined": summary_all,
        "artifacts": {
            "csv": str(csv_path),
            "plot": str(png_path),
        },
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    out_json = RUNS_IDEA013 / "exp130_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


# ==============================================================================
# EXP-131 (T14): 受控走廊宽度 (1/2/3) x 绕行长度 (bypass +2/+4/+8, single_mouth) 扫描
# ==============================================================================


def _plot_exp131_scan(matrix_rows: list[dict[str, Any]], out_png: Path) -> Path:
    _configure_cjk_matplotlib()
    controllers = ["no_control", "static_repulsion", "flux_diversion", "temporal_stagger", "adaptive_steam"]
    detour_modes = ["bypass_+2", "bypass_+4", "bypass_+8", "single_mouth"]
    widths = [1, 2, 3]
    colors = {
        "no_control": "#7f7f7f",
        "static_repulsion": "#d62728",
        "flux_diversion": "#1f77b4",
        "temporal_stagger": "#ff7f0e",
        "adaptive_steam": "#2ca02c",
    }

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), dpi=220)
    for idx_w, w in enumerate(widths):
        ax = axes[idx_w]
        x = np.arange(len(detour_modes))
        for ctrl in controllers:
            ys = []
            for dm in detour_modes:
                matched = [r for r in matrix_rows if r["width"] == w and r["detour_mode"] == dm and r["controller"] == ctrl]
                val = matched[0]["M44_corridor_mean_flux"] if matched else 0.0
                ys.append(float(val) if isinstance(val, (int, float)) else 0.0)
            ax.plot(x, ys, marker="o", linewidth=2.0, color=colors[ctrl], label=ctrl)
        ax.set_xticks(x)
        ax.set_xticklabels(detour_modes, rotation=20)
        ax.set_title(f"主走廊宽度 W={w} (M44 净通量)", fontsize=11, fontweight="bold")
        ax.set_ylabel("窄通道每回合平均前进人次 (M44)")
        ax.grid(True, linestyle="--", alpha=0.4)
        if idx_w == 0:
            ax.legend(fontsize=8.0)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def run_exp131(max_turns: int = 160) -> dict[str, Any]:
    env_ctx = ensure_runtime_env()
    t0 = time.monotonic()

    widths = (1, 2, 3)
    detour_modes = ("bypass_+2", "bypass_+4", "bypass_+8", "single_mouth")
    controllers = ("no_control", "static_repulsion", "flux_diversion", "temporal_stagger", "adaptive_steam")

    maps_dir = RUNS_IDEA013 / "maps" / "t14"
    maps_dir.mkdir(parents=True, exist_ok=True)
    map_entries: list[tuple[int, str, Path, dict[str, Any]]] = []
    map_paths_check: list[Path] = []

    for w in widths:
        for dm in detour_modes:
            board_dict, meta = build_t14_corridor_map(width=w, detour_mode=dm)
            mp = maps_dir / f"{meta['map_id']}.json"
            mp.write_text(json.dumps(board_dict, separators=(",", ":")), encoding="utf-8")
            map_paths_check.append(mp)
            map_entries.append((w, dm, mp, meta))

    validate_maps_with_cli(map_paths_check, env_ctx["registry"])

    # 将 5 种策略各自与固定的 no_control 基线同种子换座配对对战
    specs: list[dict[str, Any]] = []
    spec_meta: dict[str, tuple[int, str, str, int]] = {}
    base_seed = 20261310
    for idx_m, (w, dm, mp, bmeta) in enumerate(map_entries):
        seed = base_seed + idx_m * 10
        for ctrl in controllers:
            for flip in (0, 1):
                cand_cfg = {
                    "label": ctrl,
                    "kind": "teacher",
                    "kwargs": {"traffic_mode": ctrl},
                }
                opp_cfg = {
                    "label": "baseline_opp",
                    "kind": "teacher",
                    "kwargs": {"traffic_mode": "no_control"},
                }
                seats = [cand_cfg, opp_cfg] if flip == 0 else [opp_cfg, cand_cfg]
                mid = f"t14-{bmeta['map_id']}-{ctrl}-f{flip}"
                specs.append({
                    "match_id": mid,
                    "map_id": bmeta["map_id"],
                    "map_path": str(mp),
                    "seed": seed,
                    "max_turns": max_turns,
                    "seats": seats,
                    "bypass_metadata": bmeta,
                })
                spec_meta[mid] = (w, dm, ctrl, flip)

    records = run_env_matches_three_stage(
        specs,
        replays_dir=RUNS_IDEA013 / "replays" / "exp131_t14",
        dist_dir=env_ctx["dist_dir"],
        work_tmp_dir=RUNS_IDEA013 / "tmp" / "exp131",
    )

    # 按 (width, detour_mode, controller) 聚合配对双向结果
    cell_groups: dict[tuple[int, str, str], list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    ctrl_groups: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for rec in records:
        w, dm, ctrl, flip = spec_meta[rec["match_id"]]
        focal_seat_idx = 0 if flip == 0 else 1
        focal_seat = rec["seats"][focal_seat_idx]
        cell_groups[(w, dm, ctrl)].append((rec, focal_seat))
        ctrl_groups[ctrl].append((rec, focal_seat))

    def _summarize_focal(items: list[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
        return {
            "matches": len(items),
            "rank_pct_mean": _mean_or_missing([s["rank_pct"] for _, s in items]),
            "M11_active_hill_razes": sum(int(s["M11_active_hill_razes"]) for _, s in items),
            "M35_friendly_collision_ants": sum(int(s["M35_friendly_collision_ants"]) for _, s in items),
            "M36_calibrated_blocked_rate": _mean_or_missing([s["M36_calibrated_blocked_rate"] for _, s in items]),
            "M36_arb_forced_hold_rate": _mean_or_missing([s["M36_arb_forced_hold_rate"] for _, s in items]),
            "M36_exec_hold_rate": _mean_or_missing([s["M36_exec_hold_rate"] for _, s in items]),
            "M40_on_own_hill_hold_rate": _mean_or_missing([s["M40_on_own_hill_hold_rate"] for _, s in items]),
            "M44_corridor_mean_flux": _mean_or_missing([s["M44_corridor_mean_flux"] for _, s in items]),
            "M44_narrow_advances_mean": _mean_or_missing([s["raw_counts"]["corridor_narrow_advances"] for _, s in items]),
            "M45_critical_jam_density_mode": next(
                (s["M45_critical_jam_density_bin"] for _, s in items if s["M45_critical_jam_density_bin"] != MISSING_VALUE),
                MISSING_VALUE,
            ),
            "M46_chokepoint_throughput_100": _mean_or_missing([s["M46_chokepoint_throughput_100"] for _, s in items]),
            "M47_bypass_diversion_ratio": _mean_or_missing([s["M47_bypass_diversion_ratio"] for _, s in items]),
            "M56_food_per_100_turns": _mean_or_missing([s["M56_food_per_100_turns"] for _, s in items]),
            "M58_frontline_massing_rate": _mean_or_missing([s["M58_frontline_massing_rate"] for _, s in items]),
        }

    matrix_rows: list[dict[str, Any]] = []
    for w in widths:
        for dm in detour_modes:
            for ctrl in controllers:
                row = {"width": w, "detour_mode": dm, "controller": ctrl}
                row.update(_summarize_focal(cell_groups[(w, dm, ctrl)]))
                matrix_rows.append(row)

    by_controller: dict[str, Any] = {}
    for ctrl in controllers:
        all_items = ctrl_groups[ctrl]
        bypass_items = [(r, s) for r, s in all_items if spec_meta[r["match_id"]][1] != "single_mouth"]
        single_items = [(r, s) for r, s in all_items if spec_meta[r["match_id"]][1] == "single_mouth"]
        by_controller[ctrl] = {
            "overall": _summarize_focal(all_items),
            "bypassable_only": _summarize_focal(bypass_items),
            "single_mouth_only": _summarize_focal(single_items),
        }

    png_path = RUNS_IDEA013 / "exp131_t14_scan.png"
    _plot_exp131_scan(matrix_rows, png_path)

    report = {
        "exp_id": "EXP-131",
        "task_id": "T14",
        "engine_digest": EXPECTED_DIGEST,
        "maps_count": len(map_entries),
        "matches_total": len(records),
        "controllers": list(controllers),
        "by_controller": by_controller,
        "matrix": matrix_rows,
        "plot": str(png_path),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    out_json = RUNS_IDEA013 / "exp131_t14_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


# ==============================================================================
# EXP-132: 多迷宫与开阔图食物负反馈（>= 8 张多样地形 + 逐图拆分与中位数）
# ==============================================================================


def _exp132_map_catalog() -> list[tuple[str, str, Path]]:
    return [
        # 6 张多样化迷宫/走廊/房间地形
        ("medium-labyrinth-2p-1h", "maze", resolve_asset_path("benchmarks/maps_2p/medium-labyrinth-2p-1h.json")),
        ("tiny-corridor-2p-1h", "maze", resolve_asset_path("benchmarks/maps_2p/tiny-corridor-2p-1h.json")),
        ("small-rooms-2p-1h", "maze", resolve_asset_path("benchmarks/maps_2p/small-rooms-2p-1h.json")),
        ("medium-valley-2p-1h", "maze", resolve_asset_path("benchmarks/maps_2p/medium-valley-2p-1h.json")),
        ("tinyaa-maze-2p-1h", "maze", resolve_asset_path("data/proc_maps_60/tinyaa-maze-2p-1h.json")),
        ("smallah-maze-2p-1h", "maze", resolve_asset_path("data/proc_maps_60/smallah-maze-2p-1h.json")),
        # 6 张多样化开阔/群岛/竞技场/十字路口地形
        ("tiny-open-2p-1h", "open", resolve_asset_path("benchmarks/maps_2p/tiny-open-2p-1h.json")),
        ("small-arena-2p-1h", "open", resolve_asset_path("benchmarks/maps_2p/small-arena-2p-1h.json")),
        ("small-islands-2p-1h", "open", resolve_asset_path("benchmarks/maps_2p/small-islands-2p-1h.json")),
        ("medium-crossroads-2p-1h", "open", resolve_asset_path("benchmarks/maps_2p/medium-crossroads-2p-1h.json")),
        ("tiny-colonnade-2p-1h", "open", resolve_asset_path("benchmarks/maps_2p/tiny-colonnade-2p-1h.json")),
        ("tinyad-open-2p-1h", "open", resolve_asset_path("data/proc_maps_60/tinyad-open-2p-1h.json")),
    ]


def _plot_exp132_per_map(per_map_rows: list[dict[str, Any]], out_png: Path) -> Path:
    _configure_cjk_matplotlib()
    map_ids = [r["map_id"] for r in per_map_rows]
    x = np.arange(len(map_ids))
    w = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(17, 5.8), dpi=220)
    # 子图 1: M55 重复采食浪费率逐图对比（教师基线 vs 负反馈）
    ax = axes[0]
    y_base = [float(r["teacher_no_control"]["M55_food_pileup_rate"]) * 100.0 if isinstance(r["teacher_no_control"]["M55_food_pileup_rate"], float) else 0.0 for r in per_map_rows]
    y_dup = [float(r["teacher_dup_feedback"]["M55_food_pileup_rate"]) * 100.0 if isinstance(r["teacher_dup_feedback"]["M55_food_pileup_rate"], float) else 0.0 for r in per_map_rows]
    ax.bar(x - w / 2, y_base, w, label="no_control 基线", color="#7f7f7f")
    ax.bar(x + w / 2, y_dup, w, label="duplicate_food_feedback", color="#2ca02c")
    ax.set_xticks(x)
    ax.set_xticklabels(map_ids, rotation=38, ha="right", fontsize=8)
    ax.set_title("逐棋盘 M55 食物扎堆浪费率对比 (12 张地图)", fontsize=11, fontweight="bold")
    ax.set_ylabel("食物扎堆率 (%)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend()

    # 子图 2: M56 百回合采食率逐图对比
    ax = axes[1]
    f_base = [float(r["teacher_no_control"]["M56_food_per_100_turns"]) for r in per_map_rows]
    f_dup = [float(r["teacher_dup_feedback"]["M56_food_per_100_turns"]) for r in per_map_rows]
    ax.bar(x - w / 2, f_base, w, label="no_control 基线", color="#7f7f7f")
    ax.bar(x + w / 2, f_dup, w, label="duplicate_food_feedback", color="#1f77b4")
    ax.set_xticks(x)
    ax.set_xticklabels(map_ids, rotation=38, ha="right", fontsize=8)
    ax.set_title("逐棋盘 M56 百回合采食转化率对比 (12 张地图)", fontsize=11, fontweight="bold")
    ax.set_ylabel("food / 100 turns")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend()

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def run_exp132(max_turns: int = 200) -> dict[str, Any]:
    env_ctx = ensure_runtime_env()
    t0 = time.monotonic()

    catalog = _exp132_map_catalog()
    ckpt_100 = resolve_asset_path("runs/exp100/k4/best.pt")

    # 构建 4 组焦距策略（两组教师 + 两组零重训学生推理调制）统一配对固定强敌 exp085_fix
    variants = (
        ("teacher_no_control", "teacher", {"traffic_mode": "no_control"}),
        ("teacher_dup_feedback", "teacher", {"traffic_mode": "duplicate_food_feedback"}),
        ("student_exp100_base", "wavefront_model", {"traffic_logit_bias": 0.0}),
        ("student_exp100_traffic_mod", "wavefront_model", {"traffic_logit_bias": 1.5}),
    )

    specs: list[dict[str, Any]] = []
    spec_info: dict[str, tuple[str, str, str, int]] = {}
    base_seed = 20261320
    for idx_m, (mid, fam, mpath) in enumerate(catalog):
        seed = base_seed + idx_m * 10
        for v_name, v_kind, v_cfg in variants:
            for flip in (0, 1):
                if v_kind == "teacher":
                    focal_cfg = {"label": v_name, "kind": "teacher", "kwargs": v_cfg}
                else:
                    mdl = build_stage2_student_model(
                        channels=40,
                        blocks=3,
                        stay_detour_bias=6.0,
                        traffic_logit_bias=float(v_cfg["traffic_logit_bias"]),
                        stay_logit_bias=-0.75,
                        weights_path=ckpt_100,
                    )
                    focal_cfg = {"label": v_name, "kind": "wavefront_model", "model": mdl}
                opp_cfg = {
                    "label": "exp085_fix",
                    "kind": "onnx",
                    "model_dir": str(MODELS_ROOT / "exp085_fix"),
                }
                seats = [focal_cfg, opp_cfg] if flip == 0 else [opp_cfg, focal_cfg]
                match_id = f"exp132-{mid}-{v_name}-f{flip}"
                specs.append({
                    "match_id": match_id,
                    "map_id": mid,
                    "map_path": str(mpath),
                    "seed": seed,
                    "max_turns": max_turns,
                    "seats": seats,
                })
                spec_info[match_id] = (mid, fam, v_name, flip)

    records = run_env_matches_three_stage(
        specs,
        replays_dir=RUNS_IDEA013 / "replays" / "exp132",
        dist_dir=env_ctx["dist_dir"],
        work_tmp_dir=RUNS_IDEA013 / "tmp" / "exp132",
    )

    by_map_var: dict[tuple[str, str], list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for rec in records:
        mid, _fam, v_name, flip = spec_info[rec["match_id"]]
        focal_seat = rec["seats"][0 if flip == 0 else 1]
        by_map_var[(mid, v_name)].append((rec, focal_seat))

    def _agg_map_items(items: list[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
        return {
            "rank_pct": _mean_or_missing([s["rank_pct"] for _, s in items]),
            "M11_active_hill_razes": sum(int(s["M11_active_hill_razes"]) for _, s in items),
            "M35_friendly_collision_ants": sum(int(s["M35_friendly_collision_ants"]) for _, s in items),
            "M36_calibrated_blocked_rate": _mean_or_missing([s["M36_calibrated_blocked_rate"] for _, s in items]),
            "M36_exec_hold_rate": _mean_or_missing([s["M36_exec_hold_rate"] for _, s in items]),
            "M40_on_own_hill_hold_rate": _mean_or_missing([s["M40_on_own_hill_hold_rate"] for _, s in items]),
            "M44_corridor_mean_flux": _mean_or_missing([s["M44_corridor_mean_flux"] for _, s in items]),
            "M55_food_pileup_rate": _mean_or_missing([s["M55_food_pileup_rate"] for _, s in items]),
            "M55_redundant_chase_events": sum(int(s["M55_redundant_chase_events"]) for _, s in items),
            "M56_food_per_100_turns": _mean_or_missing([s["M56_food_per_100_turns"] for _, s in items]),
            "M56_early_100t_food": _mean_or_missing([s["M56_early_100t_food"] for _, s in items]),
            "M58_mean_nn_dist": _mean_or_missing([s["M58_mean_nn_dist"] for _, s in items]),
            "M58_frontline_massing_rate": _mean_or_missing([s["M58_frontline_massing_rate"] for _, s in items]),
            "stall_events": sum(
                int(s["raw_counts"]["engine_blocked_orders"])
                + (int(s["raw_counts"]["arb_forced_hold"]) if isinstance(s["raw_counts"]["arb_forced_hold"], int) else 0)
                for _, s in items
            ),
        }

    per_map_breakdown: list[dict[str, Any]] = []
    for mid, fam, _mp in catalog:
        entry: dict[str, Any] = {"map_id": mid, "terrain_family": fam}
        for v_name, _, _ in variants:
            entry[v_name] = _agg_map_items(by_map_var[(mid, v_name)])
        per_map_breakdown.append(entry)

    # 汇总全集 / 迷宫族 / 开阔族中位数与均值，及单迷宫（medium-labyrinth-2p-1h）阻塞占比检查
    summary_by_variant: dict[str, Any] = {}
    for v_name, _, _ in variants:
        all_rows = [r[v_name] for r in per_map_breakdown]
        maze_rows = [r[v_name] for r in per_map_breakdown if r["terrain_family"] == "maze"]
        open_rows = [r[v_name] for r in per_map_breakdown if r["terrain_family"] == "open"]
        tot_stalls = sum(int(x["stall_events"]) for x in all_rows)
        lab_stalls = next((int(r[v_name]["stall_events"]) for r in per_map_breakdown if r["map_id"] == "medium-labyrinth-2p-1h"), 0)

        def _stats_block(rows_subset: list[dict[str, Any]]) -> dict[str, Any]:
            keys = ("rank_pct", "M55_food_pileup_rate", "M56_food_per_100_turns", "M44_corridor_mean_flux", "M36_calibrated_blocked_rate", "M58_frontline_massing_rate")
            return {
                k: {
                    "median": _median_or_missing([r[k] for r in rows_subset]),
                    "mean": _mean_or_missing([r[k] for r in rows_subset]),
                }
                for k in keys
            }

        summary_by_variant[v_name] = {
            "overall": _stats_block(all_rows),
            "maze_family": _stats_block(maze_rows),
            "open_family": _stats_block(open_rows),
            "M11_active_hill_razes_total": sum(int(x["M11_active_hill_razes"]) for x in all_rows),
            "M35_friendly_collision_ants_total": sum(int(x["M35_friendly_collision_ants"]) for x in all_rows),
            "total_stall_events": tot_stalls,
            "medium_labyrinth_stall_share": round(float(lab_stalls) / float(max(1, tot_stalls)), 4),
        }

    # 留一地图交叉核验（Leave-One-Map-Out 对 M55 与 M56 中位数稳健性）
    lomo_m55_diffs: list[float] = []
    lomo_m56_diffs: list[float] = []
    for drop_idx in range(len(per_map_breakdown)):
        sub = [r for j, r in enumerate(per_map_breakdown) if j != drop_idx]
        m55_b = _median_or_missing([r["teacher_no_control"]["M55_food_pileup_rate"] for r in sub])
        m55_d = _median_or_missing([r["teacher_dup_feedback"]["M55_food_pileup_rate"] for r in sub])
        m56_b = _median_or_missing([r["teacher_no_control"]["M56_food_per_100_turns"] for r in sub])
        m56_d = _median_or_missing([r["teacher_dup_feedback"]["M56_food_per_100_turns"] for r in sub])
        if isinstance(m55_b, float) and isinstance(m55_d, float):
            lomo_m55_diffs.append(round(m55_d - m55_b, 6))
        if isinstance(m56_b, float) and isinstance(m56_d, float):
            lomo_m56_diffs.append(round(m56_d - m56_b, 6))

    png_path = RUNS_IDEA013 / "exp132_per_map.png"
    _plot_exp132_per_map(per_map_breakdown, png_path)

    report = {
        "exp_id": "EXP-132",
        "engine_digest": EXPECTED_DIGEST,
        "maps_count": len(catalog),
        "matches_total": len(records),
        "summary_by_variant": summary_by_variant,
        "leave_one_map_out": {
            "teacher_m55_median_delta_range": [min(lomo_m55_diffs), max(lomo_m55_diffs)] if lomo_m55_diffs else MISSING_VALUE,
            "teacher_m56_median_delta_range": [min(lomo_m56_diffs), max(lomo_m56_diffs)] if lomo_m56_diffs else MISSING_VALUE,
        },
        "per_map_breakdown": per_map_breakdown,
        "plot": str(png_path),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    out_json = RUNS_IDEA013 / "exp132_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


# ==============================================================================
# ONNX 预算探针与 Stage 2 (EXP-133) 训练/盲测管线
# ==============================================================================


def run_onnx_probe() -> dict[str, Any]:
    env_ctx = ensure_runtime_env()
    ckpt_100 = resolve_asset_path("runs/exp100/k4/best.pt")
    probe_results: dict[str, Any] = {}

    for tag, t_bias in (("b0", 0.0), ("b15", 1.5)):
        out_dir = MODELS_ROOT / f"idea013_probe_{tag}"
        model = build_stage2_student_model(
            channels=40,
            blocks=3,
            stay_detour_bias=6.0,
            traffic_logit_bias=t_bias,
            stay_logit_bias=-0.75,
            weights_path=ckpt_100,
        ).eval()
        metrics = tb_export.export(
            trunk=model,
            name="micro",
            out=out_dir,
            method=f"idea013_probe_{tag}: PerBlockResTrunk(40,3) + wavefront + traffic_bias={t_bias}",
            repro="python tools/run_idea013.py probe-onnx",
            memory_flat_bytes=102400,
            memory_cell_bytes=1,
        )
        said = tb_export.verdict(
            out_dir / "model.onnx",
            out_dir / "manifest.json",
            memory_flat_bytes=102400,
            memory_cell_bytes=1,
        )
        # 验证 PyTorch（保持与 fp16 导出精度一致）vs ORT 逐元素动作与记忆一致性
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(out_dir / "model.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
        board_np = np.zeros((1, 7, 32, 32), dtype=np.int8)
        board_np[0, 6] = 1
        board_np[0, 0, 5:12, 5:10] = 1
        board_np[0, 2, 6, 12] = 1
        board_np[0, 3, 2, 4:20] = 1
        board_np[0, 4, 5, 5] = 1
        board_np[0, 5, 25, 25] = 1
        mem_np = np.zeros((1, 6, 32, 32), dtype=np.int8)
        model_fp16 = build_stage2_student_model(
            channels=40,
            blocks=3,
            stay_detour_bias=6.0,
            traffic_logit_bias=t_bias,
            stay_logit_bias=-0.75,
            weights_path=ckpt_100,
        ).eval()
        with torch.no_grad():
            for p in model_fp16.parameters():
                p.copy_(p.half().float())
            pt_pol, pt_mem = model_fp16(torch.from_numpy(board_np), torch.from_numpy(mem_np))
        ort_pol, ort_mem = sess.run(None, {"board": board_np, "memory_in": mem_np})
        act_flips = int((pt_pol.numpy().argmax(axis=1) != ort_pol.argmax(axis=1)).sum())
        mem_diff = int(np.abs(pt_mem.numpy().astype(np.int32) - ort_mem.astype(np.int32)).max())

        probe_results[tag] = {
            "model_dir": str(out_dir),
            "traffic_logit_bias": t_bias,
            "ok": bool(said["ok"]),
            "size_metric_bytes": int(said["size_metric_bytes"]),
            "headroom_bytes": 131_072 - int(said["size_metric_bytes"]),
            "nodes": int(metrics["nodes"]),
            "params": int(metrics["params"]),
            "operators": list(metrics["operators"]),
            "adapter_ops_max": int(metrics["adapter_ops_max"]),
            "bytes_at_max": int((metrics.get("memory") or {}).get("bytes_at_max", 0)),
            "round_trip_failed": int(((metrics.get("memory") or {}).get("round_trip") or {}).get("failed", -1)),
            "infer_us_max": int(metrics["infer_us_max"]),
            "pt_ort_action_flips": act_flips,
            "pt_ort_mem_max_diff": mem_diff,
            "engine_digest": said["engine_digest"],
        }

    out_json = RUNS_IDEA013 / "exp133_onnx_probe.json"
    out_json.write_text(json.dumps(probe_results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return probe_results


def _collect_traffic_dataset(
    out_path: Path,
    seat_turns: int,
    maps_list: list[str],
    seed: int,
    max_turns: int,
) -> dict[str, Any]:
    """使用 TrafficControlledTeacher(adaptive_steam) 采集本地可控交通流监督样本。"""
    from tb_baselines.collect import update_explored_from_obs
    from tb_baselines.env import Env, orders_from_indices
    from tb_baselines.idea013_traffic import TrafficControlledTeacher
    from tb_baselines.planes import MEMORY, remember
    from tb_baselines.teacher import known
    import gzip

    out_path.parent.mkdir(parents=True, exist_ok=True)
    maps_str = ",".join(maps_list)
    written = 0
    teachers_by_key: dict[tuple[int, int], TrafficControlledTeacher] = {}
    remembered: dict[tuple[int, int], dict[str, Any]] = {}
    explored_by_seat: dict[tuple[int, int], np.ndarray] = {}

    with Env(waves=2, matches_per_wave=4, max_turns=max_turns, seed=seed, maps=maps_str) as env, gzip.open(out_path, "wt", compresslevel=1) as f:
        f.write(json.dumps({
            "kind": "teacher-rollout",
            "engine_digest": env.engine_digest,
            "evaluator": env.evaluator,
            "maps": [m["id"] for m in env.hello["maps"]],
            "max_turns": max_turns,
            "env_seed": seed,
            "teacher": "TrafficControlledTeacher(adaptive_steam)",
            "teacher_type": "idea013_adaptive_steam",
            "teacher_remembers": True,
            "hill_lead": 8,
            "memory_mode": "where",
            "memory": [m.name for m in MEMORY],
        }) + "\n")
        step = env.reset()
        while written < seat_turns and step.seats:
            actions = []
            for s in step.seats:
                water, seen = known(s.obs)
                key = (s.ep, s.seat)
                teacher = teachers_by_key.get(key)
                if teacher is None:
                    teacher = TrafficControlledTeacher(traffic_mode="adaptive_steam", hill_lead=8)
                    teachers_by_key[key] = teacher
                explored_by_seat[key] = update_explored_from_obs(explored_by_seat.get(key), s.obs)
                state = remembered.get(key)
                moves = teacher.orders(s.obs, water, seen, state, explored=explored_by_seat[key])
                order = orders_from_indices(moves, [len(s.obs["mine"])])[0]
                actions.append(order)
                if written < seat_turns and s.obs["mine"]:
                    row = {"o": s.obs, "k": [s.ep, s.seat, s.turn], "m": state or {}, "a": order}
                    f.write(json.dumps(row, separators=(",", ":")) + "\n")
                    written += 1
                remembered[key] = remember(state, s.obs, mode="where")
            step = env.step(actions)
            for e in step.ended:
                for seat in range(e.seat_count):
                    teachers_by_key.pop((e.ep, seat), None)
                    remembered.pop((e.ep, seat), None)
                    explored_by_seat.pop((e.ep, seat), None)
    return {"rows": written, "path": str(out_path)}


def _train_single_seed_exp133(
    seed: int,
    data_path: Path,
    run_dir: Path,
    model_dir: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    traffic_logit_bias: float,
    init_weights: Path | None,
    use_local_flock: bool,
) -> dict[str, Any]:
    if batch_size > 64:
        raise ValueError(f"单卡安全规范要求 batch_size <= 64，当前为 {batch_size}")
    argv = [
        "--class", "micro",
        "--arch", "res_trunk",
        "--channels", "40",
        "--blocks", "3",
        "--memory", "wavefront",
        "--data", str(data_path.resolve()),
        "--epochs", str(epochs),
        "--batch", str(batch_size),
        "--lr", str(lr),
        "--ema-decay", "0.999",
        "--warmup-frac", "0.05",
        "--board-balance", "sqrt",
        "--workers", "0",
        "--seed", str(seed),
        "--out", str(run_dir.resolve()),
        "--augment-d4",
    ]
    if init_weights is not None:
        argv.extend(["--init-weights", str(init_weights.resolve())])

    if use_local_flock:
        LOCAL_GPU_LOCK.parent.mkdir(parents=True, exist_ok=True)
        with LOCAL_GPU_LOCK.open("w", encoding="utf-8") as lock_f:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
            try:
                tb_bc.main(argv)
            finally:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
    else:
        tb_bc.main(argv)

    best_pt = run_dir / "best.pt"
    model = build_stage2_student_model(
        channels=40,
        blocks=3,
        stay_detour_bias=6.0,
        traffic_logit_bias=traffic_logit_bias,
        stay_logit_bias=-0.75,
        weights_path=best_pt,
    ).eval()
    metrics = tb_export.export(
        trunk=model,
        name="micro",
        out=model_dir,
        method=f"exp133_s{seed}: TrafficControlledTeacher + wavefront + traffic_bias={traffic_logit_bias}",
        repro="python tools/run_idea013.py exp133",
        memory_flat_bytes=102400,
        memory_cell_bytes=1,
    )
    return {"seed": seed, "weights": str(best_pt), "model_dir": str(model_dir), "export_metrics": metrics}


def run_exp133(
    seeds: list[int],
    smoke: bool = False,
    use_local_flock: bool = True,
    batch_size: int = 64,
    traffic_logit_bias: float = 0.0,
    eval_max_turns: int = 250,
) -> dict[str, Any]:
    """EXP-133 完整 Stage 2 三独立种子训练、导出与留出盲测管线。"""
    env_ctx = ensure_runtime_env()
    t0 = time.monotonic()

    exclude_boards = resolve_asset_path("runs/eval_repro_audit/live_season_maps")
    train_maps_dir = RUNS_IDEA013 / "exp133_data" / ("proc_maps_smoke" if smoke else "proc_maps_train")
    if not (train_maps_dir / "manifest.json").exists():
        generate_map_pool(
            out_dir=train_maps_dir,
            base_seed=20261330,
            exclude_boards=exclude_boards,
            validate_cli=True,
            registry_path=env_ctx["registry"],
        )
    train_manifest = json.loads((train_maps_dir / "manifest.json").read_text(encoding="utf-8"))
    train_map_paths = [str(Path(m["path"]).resolve()) for m in train_manifest["maps"]]

    # 采集交通流增强训练集（隔离在 runs/idea013/exp133_data/，不污染历史 data/）
    data_path = RUNS_IDEA013 / "exp133_data" / ("traffic_smoke.jsonl.gz" if smoke else "traffic_train_120k.jsonl.gz")
    if not data_path.exists():
        _collect_traffic_dataset(
            out_path=data_path,
            seat_turns=400 if smoke else 120_000,
            maps_list=train_map_paths[:8] if smoke else train_map_paths,
            seed=20261331,
            max_turns=80 if smoke else 350,
        )

    init_ckpt = resolve_asset_path("runs/exp100/k4/best.pt")
    epochs = 1 if smoke else 10
    lr = 4e-4
    seed_results: list[dict[str, Any]] = []
    for s in seeds:
        run_dir = RUNS_IDEA013 / "exp133_runs" / f"s{s}"
        model_dir = MODELS_ROOT / f"idea013_s{s}"
        res = _train_single_seed_exp133(
            seed=s,
            data_path=data_path,
            run_dir=run_dir,
            model_dir=model_dir,
            epochs=epochs,
            batch_size=min(64, batch_size),
            lr=lr,
            traffic_logit_bias=traffic_logit_bias,
            init_weights=init_ckpt,
            use_local_flock=use_local_flock,
        )
        seed_results.append(res)

    # 留出盲测棋盘（ood_maps 中的 2p 棋盘）+ 跨家族盲测强敌（严格与 exp100_cal/exp101_cal 家族隔离）
    ood_dir = resolve_asset_path("runs/eval_repro_audit/ood_maps")
    ood_2p_maps = sorted(p for p in ood_dir.glob("*-2p-*.json"))
    if smoke:
        ood_2p_maps = ood_2p_maps[:3]

    train_boards = [json.loads(Path(p).read_text(encoding="utf-8")) for p in train_map_paths]
    ood_boards = [json.loads(p.read_text(encoding="utf-8")) for p in ood_2p_maps]
    holdout_disjoint_report = eval_antisat.verify_board_holdout_disjointness(
        {"train": train_boards, "ood_blind": ood_boards}
    )

    candidate_blind_opps: list[tuple[str, Path]] = []
    for opp_name in ("exp085_fix", "exp100_arb"):
        opp_dir = MODELS_ROOT / opp_name
        if (opp_dir / "model.onnx").exists():
            candidate_blind_opps.append((opp_name, opp_dir))
    if not candidate_blind_opps:
        raise FileNotFoundError(f"未在 {MODELS_ROOT} 找到与 exp100_cal 家族隔离的盲测对手 (exp085_fix/exp100_arb)")
    blind_opp_names = [name for name, _ in candidate_blind_opps]
    opponent_isolation_report = eval_antisat.verify_opponent_family_isolation(
        train_opponents=["exp100_cal"],
        prescreen_opponents=["exp101_cal"],
        blind_opponents=blind_opp_names,
    )

    blind_eval_by_seed: list[dict[str, Any]] = []
    for s_res in seed_results:
        s = int(s_res["seed"])
        cand_dir = Path(s_res["model_dir"])
        specs: list[dict[str, Any]] = []
        spec_meta: dict[str, tuple[str, str, str, int]] = {}
        for idx_m, mp in enumerate(ood_2p_maps):
            m_seed = 20269000 + idx_m * 10
            for opp_name, opp_dir in candidate_blind_opps:
                for mdl_tag, m_dir in (("candidate", cand_dir), ("exp100_cal", MODELS_ROOT / "exp100_cal")):
                    for flip in (0, 1):
                        c_cfg = {"label": mdl_tag, "kind": "onnx", "model_dir": str(m_dir)}
                        o_cfg = {"label": opp_name, "kind": "onnx", "model_dir": str(opp_dir)}
                        seats = [c_cfg, o_cfg] if flip == 0 else [o_cfg, c_cfg]
                        mid = f"exp133-s{s}-{mp.stem}-vs-{opp_name}-{mdl_tag}-f{flip}"
                        specs.append({
                            "match_id": mid,
                            "map_id": mp.stem,
                            "map_path": str(mp),
                            "seed": m_seed,
                            "max_turns": 100 if smoke else eval_max_turns,
                            "seats": seats,
                        })
                        spec_meta[mid] = (mp.stem, opp_name, mdl_tag, flip)

        recs = run_env_matches_three_stage(
            specs,
            replays_dir=RUNS_IDEA013 / "replays" / f"exp133_s{s}",
            dist_dir=env_ctx["dist_dir"],
            work_tmp_dir=RUNS_IDEA013 / "tmp" / f"exp133_s{s}",
        )
        per_pair_cand: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        per_pair_base: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for rec in recs:
            mid_map, opp_name, mdl_tag, flip = spec_meta[rec["match_id"]]
            focal = rec["seats"][0 if flip == 0 else 1]
            if mdl_tag == "candidate":
                per_pair_cand[(mid_map, opp_name)].append(focal)
            else:
                per_pair_base[(mid_map, opp_name)].append(focal)

        rank_diffs: list[float] = []
        massing_diffs: list[float] = []
        flux_diffs: list[float] = []
        for pair_key in sorted(per_pair_cand.keys()):
            c_list = per_pair_cand[pair_key]
            b_list = per_pair_base[pair_key]
            c_rk = float(np.mean([float(x["rank_pct"]) for x in c_list]))
            b_rk = float(np.mean([float(x["rank_pct"]) for x in b_list]))
            rank_diffs.append((c_rk - b_rk) * 100.0)
            c_ms = [float(x["M58_frontline_massing_rate"]) for x in c_list if isinstance(x["M58_frontline_massing_rate"], float)]
            b_ms = [float(x["M58_frontline_massing_rate"]) for x in b_list if isinstance(x["M58_frontline_massing_rate"], float)]
            if c_ms and b_ms:
                massing_diffs.append((float(np.mean(c_ms)) - float(np.mean(b_ms))) * 100.0)
            c_fx = [float(x["M44_corridor_mean_flux"]) for x in c_list if isinstance(x["M44_corridor_mean_flux"], float)]
            b_fx = [float(x["M44_corridor_mean_flux"]) for x in b_list if isinstance(x["M44_corridor_mean_flux"], float)]
            if c_fx and b_fx:
                flux_diffs.append(float(np.mean(c_fx)) - float(np.mean(b_fx)))

        blind_eval_by_seed.append({
            "seed": s,
            "model_dir": str(cand_dir),
            "blind_opponents": blind_opp_names,
            "rank_pct_diff_pp_bootstrap": bootstrap_paired_ci(rank_diffs),
            "M58_massing_diff_pp_bootstrap": bootstrap_paired_ci(massing_diffs),
            "M44_flux_diff_bootstrap": bootstrap_paired_ci(flux_diffs),
            "M36_exec_hold_rate_mean": _mean_or_missing([x["M36_exec_hold_rate"] for items in per_pair_cand.values() for x in items]),
            "M40_own_hill_hold_rate_mean": _mean_or_missing([x["M40_on_own_hill_hold_rate"] for items in per_pair_cand.values() for x in items]),
            "M35_friendly_collision_ants_total": sum(int(x["M35_friendly_collision_ants"]) for items in per_pair_cand.values() for x in items),
        })

    out_report = {
        "exp_id": "EXP-133",
        "smoke": smoke,
        "engine_digest": EXPECTED_DIGEST,
        "holdout_disjoint_report": holdout_disjoint_report,
        "opponent_isolation_report": opponent_isolation_report,
        "seeds": seeds,
        "seed_exports": seed_results,
        "blind_eval_by_seed": blind_eval_by_seed,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    out_file = RUNS_IDEA013 / ("exp133_smoke_report.json" if smoke else "exp133_report.json")
    out_file.write_text(json.dumps(out_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_report


def run_stage1_all(max_multiseat_pairs: int = 24, compile_only: bool = False) -> dict[str, Any]:
    if compile_only:
        r130 = json.loads((RUNS_IDEA013 / "exp130_report.json").read_text(encoding="utf-8"))
        r131 = json.loads((RUNS_IDEA013 / "exp131_t14_report.json").read_text(encoding="utf-8"))
        r132 = json.loads((RUNS_IDEA013 / "exp132_report.json").read_text(encoding="utf-8"))
        r_probe = json.loads((RUNS_IDEA013 / "exp133_onnx_probe.json").read_text(encoding="utf-8"))
    else:
        r130 = run_exp130(max_multiseat_pairs=max_multiseat_pairs)
        r131 = run_exp131()
        r132 = run_exp132()
        r_probe = run_onnx_probe()

    # 汇总阶段一核心归因数字（供 @verifier-a 与 @fusion-gate 排期决策）
    raze_delta_132 = (
        r132["summary_by_variant"]["teacher_dup_feedback"]["M11_active_hill_razes_total"]
        - r132["summary_by_variant"]["teacher_no_control"]["M11_active_hill_razes_total"]
    )
    summary = {
        "idea_id": "IDEA-013",
        "engine_digest": EXPECTED_DIGEST,
        "exp130_affected_maps": r130["exp100_cal_affected_maps_hidden_congestion"],
        "exp130_affected_matches": r130["exp100_cal_affected_matches_hidden_congestion"],
        "exp131_t14_maps": r131["maps_count"],
        "exp131_t14_matches": r131["matches_total"],
        "exp132_maps": r132["maps_count"],
        "exp132_matches": r132["matches_total"],
        "active_hill_raze_delta_exp132": raze_delta_132,
        "exp133_onnx_probe": r_probe,
        "reports": {
            "exp130": str(RUNS_IDEA013 / "exp130_report.json"),
            "exp131": str(RUNS_IDEA013 / "exp131_t14_report.json"),
            "exp132": str(RUNS_IDEA013 / "exp132_report.json"),
            "onnx_probe": str(RUNS_IDEA013 / "exp133_onnx_probe.json"),
        },
    }
    out_path = RUNS_IDEA013 / "stage1_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="IDEA-013 Stage 1 实验与 Stage 2 (EXP-133) CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    p130 = sub.add_parser("exp130", help="运行 EXP-130 三阶交通遥测与密度-通量基本图分析")
    p130.add_argument("--max-multiseat-pairs", type=int, default=24)
    p130.add_argument("--corridor-max-turns", type=int, default=200)

    p131 = sub.add_parser("exp131", help="运行 EXP-131 (T14) 走廊宽度 x 绕行长度四策略扫描")
    p131.add_argument("--max-turns", type=int, default=160)

    p132 = sub.add_parser("exp132", help="运行 EXP-132 多迷宫与开阔图食物负反馈对比")
    p132.add_argument("--max-turns", type=int, default=200)

    sub.add_parser("probe-onnx", help="运行 EXP-133 模型 ONNX 预算与算子白名单探针")

    ps1 = sub.add_parser("stage1-all", help="一键顺序执行 Stage 1 全套实验与探针")
    ps1.add_argument("--max-multiseat-pairs", type=int, default=24)
    ps1.add_argument("--compile-only", action="store_true", help="直接汇总已完成的 Stage 1 JSON 报告生成 stage1_summary.json")

    p133 = sub.add_parser("exp133", help="运行 EXP-133 3 种子学生训练与盲测评估（支持本地 flock 或 4090）")
    p133.add_argument("--seeds", default="20261301,20261302,20261303")
    p133.add_argument("--smoke", action="store_true")
    p133.add_argument("--no-flock", action="store_true", help="在 4090 专用节点运行时跳过本地单卡 flock")
    p133.add_argument("--batch-size", type=int, default=64)
    p133.add_argument("--traffic-logit-bias", type=float, default=0.0)
    p133.add_argument("--eval-max-turns", type=int, default=250)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.cmd == "exp130":
        res = run_exp130(max_multiseat_pairs=args.max_multiseat_pairs, corridor_max_turns=args.corridor_max_turns)
    elif args.cmd == "exp131":
        res = run_exp131(max_turns=args.max_turns)
    elif args.cmd == "exp132":
        res = run_exp132(max_turns=args.max_turns)
    elif args.cmd == "probe-onnx":
        res = run_onnx_probe()
    elif args.cmd == "stage1-all":
        res = run_stage1_all(max_multiseat_pairs=args.max_multiseat_pairs, compile_only=bool(args.compile_only))
    elif args.cmd == "exp133":
        seeds = [int(x.strip()) for x in str(args.seeds).split(",") if x.strip()]
        res = run_exp133(
            seeds=seeds,
            smoke=bool(args.smoke),
            use_local_flock=not bool(args.no_flock),
            batch_size=int(args.batch_size),
            traffic_logit_bias=float(args.traffic_logit_bias),
            eval_max_turns=int(args.eval_max_turns),
        )
    else:
        raise ValueError(f"未知子命令: {args.cmd}")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
