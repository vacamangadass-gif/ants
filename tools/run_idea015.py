# IDEA-015 参数共享循环卷积与神经规划实验流水线（含 EXP-150 零重训探针与 Stage 2 训练评测 CLI）

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import fcntl
import hashlib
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

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_BASELINES_SRC = _REPO_ROOT / "baselines" / "src"
if str(_BASELINES_SRC) not in sys.path:
    sys.path.insert(0, str(_BASELINES_SRC))

from tb_baselines import adapters, export, nets, planes
from tb_baselines.idea015_recurrent import (
    apply_stay_logit_bias,
    build_idea015_model,
    inspect_onnx_sharing,
)
from tb_baselines.train import bc as bc_mod

def resolve_project_root(explicit_root: Path | None = None) -> Path:
    """解析运行根目录：显式参数优先，其次工作树回退主仓库，否则直接锚定当前仓库根目录。"""
    if explicit_root is not None:
        return explicit_root.resolve()
    env_root = os.environ.get("ANTS_WORK_ROOT")
    if env_root:
        return Path(env_root).resolve()
    if _REPO_ROOT.parent.parent.name == "worktrees":
        host_main = Path("/home/host/project/ants")
        if host_main.exists():
            return host_main
    return _REPO_ROOT


def resolve_runtime_paths(
    work_root: Path | None = None,
    runs_dir: Path | None = None,
    models_root: Path | None = None,
) -> tuple[Path, Path, Path, Path]:
    """统一解析根目录、实验输出目录、模型输出目录与本地 GPU 锁路径。"""
    root = resolve_project_root(work_root)
    resolved_runs = runs_dir.resolve() if runs_dir is not None else (root / "runs" / "idea015")
    resolved_models = models_root.resolve() if models_root is not None else (root / "models")
    lock_path = root / "runs" / "cluster_locks" / "local_gpu.lock"
    return root, resolved_runs, resolved_models, lock_path


def resolve_default_data_path(work_root: Path | None = None) -> Path:
    """优先解析已同步的 exp100_agg_k4 数据集，缺失时回退 exp100_d0。"""
    root = resolve_project_root(work_root)
    for name in ("exp100_agg_k4.jsonl.gz", "exp100_d0.jsonl.gz"):
        for base in (root, _REPO_ROOT):
            cand = base / "data" / name
            if cand.exists():
                return cand.resolve()
    return (root / "data" / "exp100_agg_k4.jsonl.gz").resolve()


EXPECTED_HEX_DIGEST = "819166e7918117a1cbbd67dc042e7368a076a2dd45cea5122683983912d591e1"
EXPECTED_DIGEST = f"sha256:{EXPECTED_HEX_DIGEST}"
MAIN_PROJECT_ROOT = resolve_project_root()
RUNS_DIR = MAIN_PROJECT_ROOT / "runs" / "idea015"
MODELS_ROOT = MAIN_PROJECT_ROOT / "models"
LOCAL_GPU_LOCK = MAIN_PROJECT_ROOT / "runs" / "cluster_locks" / "local_gpu.lock"

MICRO_MAX_BYTES = 131_072
TARGET_LATENCY_MS = 150.0
HARD_LATENCY_MS = 500.0
MAX_ADAPTER_OPS = 1_000_000
WAVEFRONT_FLAT_BYTES = 102_400
WAVEFRONT_CELL_BYTES = 1


def resolve_existing_path(rel_path: str, work_root: Path | None = None) -> Path:
    """优先从当前仓库解析路径，缺失时回退到解析后的工作根目录。"""
    root = resolve_project_root(work_root)
    candidates = [_REPO_ROOT] if root == _REPO_ROOT else [_REPO_ROOT, root]
    for base in candidates:
        cand = base / rel_path
        if cand.exists():
            return cand.resolve()
    raise FileNotFoundError(f"未找到资产路径 '{rel_path}'（已检查 {[str(c) for c in candidates]}）")


def ensure_runtime_env(work_root: Path | None = None, runs_dir: Path | None = None) -> Path:
    """配置并校验 TINYBRAINS、TINYBRAINS_REGISTRY 与引擎 SHA-256 摘要，保证 TMPDIR 指向实验运行目录。"""
    root, resolved_runs, _, _ = resolve_runtime_paths(work_root=work_root, runs_dir=runs_dir)
    tmp_dir = resolved_runs / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(tmp_dir)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    tb_env = os.environ.get("TINYBRAINS")
    if not (tb_env and Path(tb_env).exists()) and shutil.which("tinybrains") is None:
        local_bin = root / "bin" / "tinybrains"
        if local_bin.exists():
            os.environ["TINYBRAINS"] = str(local_bin.resolve())

    reg_env = os.environ.get("TINYBRAINS_REGISTRY")
    if reg_env and Path(reg_env).exists():
        reg_path = Path(reg_env).resolve()
    else:
        reg_path = resolve_existing_path("baselines/games.toml", work_root=root)
        os.environ["TINYBRAINS_REGISTRY"] = str(reg_path)

    wasm_path = (reg_path.parent.parent / "dist" / "tb-ants.wasm").resolve()
    if not wasm_path.exists():
        wasm_path = resolve_existing_path("dist/tb-ants.wasm", work_root=root)
    actual = hashlib.sha256(wasm_path.read_bytes()).hexdigest()
    if actual != EXPECTED_HEX_DIGEST:
        raise RuntimeError(f"引擎摘要不匹配：期望 {EXPECTED_HEX_DIGEST}，实际 {actual}")
    return reg_path


def _exp150_probe_specs() -> list[dict[str, Any]]:
    """定义 EXP-150 零重训探针矩阵，覆盖 K={1,2,4,6,8} 与多架构家族。"""
    specs: list[dict[str, Any]] = [
        {
            "probe_id": "baseline_res_trunk_ch40_b3_wf",
            "family": "baseline_res_trunk",
            "memory": "wavefront",
            "steps": 4,
            "cfg": {"arch": "res_trunk", "channels": 40, "blocks": 3, "dilate": True},
        },
        {
            "probe_id": "baseline_res_trunk_ch40_b3_zero",
            "family": "baseline_res_trunk_zero",
            "memory": None,
            "steps": 4,
            "cfg": {"arch": "res_trunk", "channels": 40, "blocks": 3, "dilate": True},
        },
    ]

    for k in (1, 2, 4, 6, 8):
        specs.append({
            "probe_id": f"additive_dual_ch44_k{k}_wf",
            "family": "additive_dual_wf",
            "memory": "wavefront",
            "steps": k,
            "cfg": {
                "arch": "recurrent",
                "cell_type": "additive",
                "channels": 44,
                "inj_channels": 22,
                "short_channels": 16,
                "short_layers": 2,
                "steps": k,
                "dilation_mode": "alt12",
                "branch_mode": "dual",
            },
        })
        specs.append({
            "probe_id": f"gppn_dual_ch36_k{k}_wf",
            "family": "gppn_dual_wf",
            "memory": "wavefront",
            "steps": k,
            "cfg": {
                "arch": "recurrent",
                "cell_type": "gppn",
                "channels": 36,
                "inj_channels": 18,
                "short_channels": 16,
                "short_layers": 2,
                "steps": k,
                "dilation_mode": "alt12",
                "branch_mode": "dual",
            },
        })
        specs.append({
            "probe_id": f"gppn_long_ch40_k{k}_wf",
            "family": "gppn_long_wf",
            "memory": "wavefront",
            "steps": k,
            "cfg": {
                "arch": "recurrent",
                "cell_type": "gppn",
                "channels": 40,
                "inj_channels": 20,
                "steps": k,
                "dilation_mode": "alt12",
                "branch_mode": "long_only",
            },
        })
        specs.append({
            "probe_id": f"vin_long_ch16_k{k}_wf",
            "family": "vin_long_wf",
            "memory": "wavefront",
            "steps": k,
            "cfg": {
                "arch": "recurrent",
                "cell_type": "vin",
                "channels": 16,
                "inj_channels": 24,
                "vin_actions": 4,
                "steps": k,
                "dilation_mode": "alt12",
                "branch_mode": "long_only",
            },
        })
        specs.append({
            "probe_id": f"gppn_dual_ch28_k{k}_zero",
            "family": "gppn_dual_zero",
            "memory": None,
            "steps": k,
            "cfg": {
                "arch": "recurrent",
                "cell_type": "gppn",
                "channels": 28,
                "inj_channels": 14,
                "short_channels": 12,
                "short_layers": 2,
                "steps": k,
                "dilation_mode": "alt12",
                "branch_mode": "dual",
            },
        })

    # D4 等变绑定与同字节/同时延精细探针
    for tag, cfg, mem in (
        (
            "gppn_dual_ch36_k4_d4_wf",
            {
                "arch": "recurrent",
                "cell_type": "gppn",
                "channels": 36,
                "inj_channels": 18,
                "short_channels": 16,
                "short_layers": 2,
                "steps": 4,
                "dilation_mode": "alt12",
                "branch_mode": "dual",
                "d4_tie": True,
                "d4_head": True,
            },
            "wavefront",
        ),
        (
            "additive_dual_ch50_k4_matched_byte_wf",
            {
                "arch": "recurrent",
                "cell_type": "additive",
                "channels": 50,
                "inj_channels": 24,
                "short_channels": 18,
                "short_layers": 2,
                "steps": 4,
                "dilation_mode": "alt12",
                "branch_mode": "dual",
            },
            "wavefront",
        ),
        (
            "gppn_dual_ch38_k2_matched_byte_wf",
            {
                "arch": "recurrent",
                "cell_type": "gppn",
                "channels": 38,
                "inj_channels": 18,
                "short_channels": 14,
                "short_layers": 2,
                "steps": 2,
                "dilation_mode": "alt12",
                "branch_mode": "dual",
            },
            "wavefront",
        ),
        (
            "gppn_dual_ch38_k4_matched_byte_wf",
            {
                "arch": "recurrent",
                "cell_type": "gppn",
                "channels": 38,
                "inj_channels": 18,
                "short_channels": 14,
                "short_layers": 2,
                "steps": 4,
                "dilation_mode": "alt12",
                "branch_mode": "dual",
            },
            "wavefront",
        ),
        (
            "gppn_dual_ch22_k4_matched_lat_wf",
            {
                "arch": "recurrent",
                "cell_type": "gppn",
                "channels": 22,
                "inj_channels": 12,
                "short_channels": 12,
                "short_layers": 2,
                "steps": 4,
                "dilation_mode": "alt12",
                "branch_mode": "dual",
            },
            "wavefront",
        ),
        (
            "gppn_dual_ch28_k2_matched_lat_wf",
            {
                "arch": "recurrent",
                "cell_type": "gppn",
                "channels": 28,
                "inj_channels": 14,
                "short_channels": 12,
                "short_layers": 2,
                "steps": 2,
                "dilation_mode": "alt12",
                "branch_mode": "dual",
            },
            "wavefront",
        ),
        (
            "res_trunk_ch28_b2_matched_lat_wf",
            {"arch": "res_trunk", "channels": 28, "blocks": 2, "dilate": True},
            "wavefront",
        ),
        (
            "gppn_short_only_ch16_wf",
            {
                "arch": "recurrent",
                "cell_type": "gppn",
                "channels": 36,
                "short_channels": 16,
                "short_layers": 2,
                "steps": 4,
                "branch_mode": "short_only",
            },
            "wavefront",
        ),
        (
            "gppn_long_only_ch36_k4_wf",
            {
                "arch": "recurrent",
                "cell_type": "gppn",
                "channels": 36,
                "inj_channels": 18,
                "steps": 4,
                "dilation_mode": "alt12",
                "branch_mode": "long_only",
            },
            "wavefront",
        ),
        (
            "gppn_dual_ch36_k6_where",
            {
                "arch": "recurrent",
                "cell_type": "gppn",
                "channels": 36,
                "inj_channels": 18,
                "short_channels": 16,
                "short_layers": 2,
                "steps": 6,
                "dilation_mode": "alt12",
                "branch_mode": "dual",
            },
            "where",
        ),
    ):
        specs.append({
            "probe_id": tag,
            "family": "calibrated_candidate",
            "memory": mem,
            "steps": cfg.get("steps", 4),
            "cfg": cfg,
        })
    return specs


def export_and_probe_model(
    model: torch.nn.Module,
    out_dir: Path,
    model_name: str,
    seed: int = 0,
) -> dict[str, Any]:
    """执行标准 to_onnx + halve + shorten 导出并运行 tinybrains check --json，返回完整审计指标。"""
    torch.manual_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "model.onnx"
    manifest_path = out_dir / "manifest.json"
    mem_kind = getattr(model, "memory_kind", None) or getattr(model, "memory_ports", False)
    manifest_path.write_text(adapters.dumps(model_name, memory=mem_kind))

    model.eval()
    export.to_onnx(model, model_path)
    export.halve(model_path)
    export.shorten(model_path)

    if mem_kind == "wavefront":
        flat_b, cell_b = WAVEFRONT_FLAT_BYTES, WAVEFRONT_CELL_BYTES
    elif mem_kind == "where":
        flat_b, cell_b = WAVEFRONT_FLAT_BYTES, WAVEFRONT_CELL_BYTES
    else:
        flat_b, cell_b = 0, 0

    said = export.verdict(model_path, manifest_path, memory_flat_bytes=flat_b, memory_cell_bytes=cell_b)
    sharing = inspect_onnx_sharing(model_path)

    mem_info = said.get("memory")
    rt_info = (mem_info or {}).get("round_trip") if mem_info else None
    rt_failed = rt_info.get("failed") if rt_info is not None else "缺失"
    rt_checked = rt_info.get("checked") if rt_info is not None else "缺失"
    probe_info = said.get("probe") or {}
    probe_median_ms = probe_info.get("median_ms")
    infer_ms_max = float(said["infer_us_max"]) / 1000.0 if said.get("infer_us_max") is not None else None
    surface = said.get("surface") or {}

    s_prime = int(said["size_metric_bytes"])
    adapter_ops = int(said["ops_max"])
    within_bytes = s_prime <= MICRO_MAX_BYTES
    within_target_lat = probe_median_ms is not None and float(probe_median_ms) <= TARGET_LATENCY_MS
    within_infer_max_150 = infer_ms_max is not None and infer_ms_max <= TARGET_LATENCY_MS
    within_hard_lat = infer_ms_max is not None and infer_ms_max <= HARD_LATENCY_MS
    rt_ok = True if mem_info is None else (rt_failed == 0)
    whitelist_ok = bool(surface.get("ok")) and (surface.get("op_not_allowed") == [])

    result = {
        "model_name": model_name,
        "onnx_path": str(model_path),
        "manifest_path": str(manifest_path),
        "pytorch_policy_params": int(nets.policy_params(model)),
        "onnx_graph_params": int(said["graph"]["parameters"]),
        "opset": int(said["graph"]["opset"]),
        "nodes": int(said["graph"]["nodes"]),
        "artifact_bytes": int(said["artifact_bytes"]),
        "manifest_bytes": int(said["manifest_bytes"]),
        "size_metric_bytes": s_prime,
        "micro_max_bytes": MICRO_MAX_BYTES,
        "bytes_margin": MICRO_MAX_BYTES - s_prime,
        "fill_of_cap": round(s_prime / MICRO_MAX_BYTES, 4),
        "adapter_ops_max": adapter_ops,
        "adapter_ops_budget": int(said["budget_ops"]),
        "probe_median_ms": round(float(probe_median_ms), 3) if probe_median_ms is not None else "缺失",
        "infer_ms_max": round(infer_ms_max, 3) if infer_ms_max is not None else "缺失",
        "operators": said["graph"]["operators"],
        "op_not_allowed": surface.get("op_not_allowed", []),
        "surface_ok": bool(surface.get("ok")),
        "check_ok": bool(said.get("ok")),
        "check_reason": said.get("reason"),
        "engine_digest": said.get("engine_digest"),
        "memory_cell_bytes": mem_info.get("cell_bytes") if mem_info else 0,
        "memory_bytes_at_max": mem_info.get("bytes_at_max") if mem_info else 0,
        "memory_round_trip_checked": rt_checked,
        "memory_round_trip_failed": rt_failed,
        "sharing": sharing,
        "shape_meta": export.shape_of(model),
        "pass_micro_bytes": within_bytes,
        "pass_target_150ms": within_target_lat,
        "pass_infer_max_150ms": within_infer_max_150,
        "pass_hard_500ms": within_hard_lat,
        "pass_whitelist": whitelist_ok,
        "pass_round_trip": rt_ok,
        "pass_all_gates": bool(
            said.get("ok")
            and within_bytes
            and within_target_lat
            and within_hard_lat
            and whitelist_ok
            and rt_ok
            and sharing["single_copy_cast_verified"]
            and adapter_ops <= MAX_ADAPTER_OPS
            and said.get("engine_digest") == EXPECTED_DIGEST
        ),
    }
    (out_dir / "check_verdict.json").write_text(json.dumps(said, indent=2) + "\n", encoding="utf-8")
    (out_dir / "probe_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def run_exp150(
    out_dir: Path | None = None,
    seed: int = 20261227,
    work_root: Path | None = None,
    runs_dir: Path | None = None,
) -> dict[str, Any]:
    """执行 EXP-150 零重训 ONNX 探针扫描，实测初始化器共享、节点膨胀、字节余量与 128x128 时延，标定 K_max。"""
    _, resolved_runs, _, _ = resolve_runtime_paths(work_root=work_root, runs_dir=runs_dir)
    ensure_runtime_env(work_root=work_root, runs_dir=resolved_runs)
    exp_dir = out_dir or (resolved_runs / "exp150")
    probes_dir = exp_dir / "probes"
    if probes_dir.exists():
        shutil.rmtree(probes_dir)
    probes_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for item in _exp150_probe_specs():
        torch.manual_seed(seed)
        model = build_idea015_model(item["cfg"], memory=item["memory"]).eval()
        probe_dir = probes_dir / item["probe_id"]
        res = export_and_probe_model(model, probe_dir, model_name=f"tb.{item['probe_id']}", seed=seed)
        res["probe_id"] = item["probe_id"]
        res["family"] = item["family"]
        res["steps"] = int(item["steps"])
        res["memory_mode"] = item["memory"] or "none"
        res["cfg"] = item["cfg"]
        rows.append(res)
        print(
            f"[EXP-150] {item['probe_id']:36s} | S'={res['size_metric_bytes']:6d}B "
            f"| nodes={res['nodes']:4d} | init={res['sharing']['initializer_count']:2d} "
            f"({res['sharing']['initializer_nbytes']:6d}B) | med={res['probe_median_ms']:>6}ms "
            f"| max={res['infer_ms_max']:>6}ms | rt_fail={res['memory_round_trip_failed']} "
            f"| pass={res['pass_all_gates']}"
        )

    # 按架构家族统计 K_max（分别统计 150ms 安全目标线与 500ms 硬上限）
    k_max_summary: dict[str, dict[str, Any]] = {}
    families = sorted({r["family"] for r in rows if r["family"] not in ("baseline_res_trunk", "baseline_res_trunk_zero", "calibrated_candidate")})
    for fam in families:
        fam_rows = sorted([r for r in rows if r["family"] == fam], key=lambda x: x["steps"])
        init_counts = {r["sharing"]["initializer_count"] for r in fam_rows}
        init_bytes = {r["sharing"]["initializer_nbytes"] for r in fam_rows}
        pass_150 = [r["steps"] for r in fam_rows if r["pass_all_gates"]]
        pass_500 = [
            r["steps"] for r in fam_rows
            if r["check_ok"] and r["pass_micro_bytes"] and r["pass_hard_500ms"] and r["pass_whitelist"] and r["pass_round_trip"]
        ]
        k_max_summary[fam] = {
            "steps_tested": [r["steps"] for r in fam_rows],
            "initializer_count_invariant": (len(init_counts) == 1),
            "initializer_nbytes_invariant": (len(init_bytes) == 1),
            "initializer_counts": sorted(init_counts),
            "initializer_nbytes": sorted(init_bytes),
            "k_max_target_150ms": max(pass_150) if pass_150 else 0,
            "k_max_hard_500ms": max(pass_500) if pass_500 else 0,
            "nodes_by_k": {str(r["steps"]): r["nodes"] for r in fam_rows},
            "bytes_by_k": {str(r["steps"]): r["size_metric_bytes"] for r in fam_rows},
            "median_ms_by_k": {str(r["steps"]): r["probe_median_ms"] for r in fam_rows},
        }

    report = {
        "exp_id": "EXP-150",
        "engine_digest": EXPECTED_DIGEST,
        "micro_max_bytes": MICRO_MAX_BYTES,
        "target_latency_ms": TARGET_LATENCY_MS,
        "hard_latency_ms": HARD_LATENCY_MS,
        "k_max_by_family": k_max_summary,
        "probes": rows,
    }
    report_path = exp_dir / "exp150_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[EXP-150] 完整探针报告已保存 -> {report_path}")
    return report


# ==============================================================================
# Stage 2 训练配置、数据加载、梯度尖峰审计与对比试验（EXP-151 .. EXP-155）
# ==============================================================================

@dataclass(frozen=True)
class TrainVariant:
    variant_id: str
    cfg: dict[str, Any]
    memory: str | None
    role: str


def get_experiment_variants(exp_id: str) -> list[TrainVariant]:
    """返回各 Stage 2 实验的受控模型配置列表（由 EXP-150 实测预算标定）。"""
    if exp_id == "EXP-151":
        return [
            TrainVariant(
                variant_id="ctrl_res_trunk_matched_byte",
                cfg={"arch": "res_trunk", "channels": 40, "blocks": 3, "dilate": True},
                memory="wavefront",
                role="matched_byte_feedforward_control",
            ),
            TrainVariant(
                variant_id="ctrl_res_trunk_matched_lat",
                cfg={"arch": "res_trunk", "channels": 28, "blocks": 2, "dilate": True},
                memory="wavefront",
                role="matched_latency_feedforward_control",
            ),
            TrainVariant(
                variant_id="gppn_k2_matched_byte",
                cfg={
                    "arch": "recurrent", "cell_type": "gppn", "channels": 38, "inj_channels": 18,
                    "short_channels": 14, "short_layers": 2, "steps": 2, "dilation_mode": "alt12", "branch_mode": "dual",
                },
                memory="wavefront",
                role="k2_matched_byte",
            ),
            TrainVariant(
                variant_id="gppn_k4_matched_byte",
                cfg={
                    "arch": "recurrent", "cell_type": "gppn", "channels": 38, "inj_channels": 18,
                    "short_channels": 14, "short_layers": 2, "steps": 4, "dilation_mode": "alt12", "branch_mode": "dual",
                },
                memory="wavefront",
                role="k4_matched_byte",
            ),
            TrainVariant(
                variant_id="gppn_k2_matched_lat",
                cfg={
                    "arch": "recurrent", "cell_type": "gppn", "channels": 28, "inj_channels": 14,
                    "short_channels": 12, "short_layers": 2, "steps": 2, "dilation_mode": "alt12", "branch_mode": "dual",
                },
                memory="wavefront",
                role="k2_matched_latency",
            ),
            TrainVariant(
                variant_id="gppn_k4_matched_lat",
                cfg={
                    "arch": "recurrent", "cell_type": "gppn", "channels": 22, "inj_channels": 12,
                    "short_channels": 12, "short_layers": 2, "steps": 4, "dilation_mode": "alt12", "branch_mode": "dual",
                },
                memory="wavefront",
                role="k4_matched_latency",
            ),
        ]
    if exp_id == "EXP-152":
        return [
            TrainVariant(
                variant_id="gppn_long_k4",
                cfg={
                    "arch": "recurrent", "cell_type": "gppn", "channels": 36, "inj_channels": 18,
                    "steps": 4, "dilation_mode": "alt12", "branch_mode": "long_only",
                },
                memory="wavefront",
                role="gated_gppn",
            ),
            TrainVariant(
                variant_id="additive_long_k4",
                cfg={
                    "arch": "recurrent", "cell_type": "additive", "channels": 44, "inj_channels": 22,
                    "steps": 4, "dilation_mode": "alt12", "branch_mode": "long_only",
                },
                memory="wavefront",
                role="ungated_additive",
            ),
            TrainVariant(
                variant_id="vin_long_k4",
                cfg={
                    "arch": "recurrent", "cell_type": "vin", "channels": 12, "inj_channels": 18,
                    "vin_actions": 4, "steps": 4, "dilation_mode": "alt12", "branch_mode": "long_only",
                },
                memory="wavefront",
                role="ungated_vin_reducemax",
            ),
            TrainVariant(
                variant_id="gppn_long_k4_d4",
                cfg={
                    "arch": "recurrent", "cell_type": "gppn", "channels": 36, "inj_channels": 18,
                    "steps": 4, "dilation_mode": "alt12", "branch_mode": "long_only", "d4_tie": True, "d4_head": True,
                },
                memory="wavefront",
                role="d4_equivariant_gppn",
            ),
        ]
    if exp_id == "EXP-153":
        return [
            TrainVariant(
                variant_id="dual_branch_k4",
                cfg={
                    "arch": "recurrent", "cell_type": "gppn", "channels": 36, "inj_channels": 18,
                    "short_channels": 16, "short_layers": 2, "steps": 4, "dilation_mode": "alt12", "branch_mode": "dual",
                },
                memory="wavefront",
                role="full_dual_branch",
            ),
            TrainVariant(
                variant_id="short_only_d1",
                cfg={
                    "arch": "recurrent", "cell_type": "gppn", "channels": 36,
                    "short_channels": 16, "short_layers": 2, "steps": 4, "branch_mode": "short_only",
                },
                memory="wavefront",
                role="short_branch_only",
            ),
            TrainVariant(
                variant_id="long_only_k4",
                cfg={
                    "arch": "recurrent", "cell_type": "gppn", "channels": 36, "inj_channels": 18,
                    "steps": 4, "dilation_mode": "alt12", "branch_mode": "long_only",
                },
                memory="wavefront",
                role="long_branch_only",
            ),
            TrainVariant(
                variant_id="single_matched_long_k4",
                cfg={
                    "arch": "recurrent", "cell_type": "gppn", "channels": 40, "inj_channels": 20,
                    "steps": 4, "dilation_mode": "alt12", "branch_mode": "long_only",
                },
                memory="wavefront",
                role="capacity_matched_single_branch",
            ),
        ]
    if exp_id == "EXP-154":
        return [
            TrainVariant(
                variant_id="hybrid_wf_res_trunk_repro",
                cfg={"arch": "res_trunk", "channels": 40, "blocks": 3, "dilate": True},
                memory="wavefront",
                role="feedforward_wavefront_repro",
            ),
            TrainVariant(
                variant_id="hybrid_wf_gppn_dual_k4",
                cfg={
                    "arch": "recurrent", "cell_type": "gppn", "channels": 36, "inj_channels": 18,
                    "short_channels": 16, "short_layers": 2, "steps": 4, "dilation_mode": "alt12", "branch_mode": "dual",
                },
                memory="wavefront",
                role="hybrid_wavefront_recurrent",
            ),
        ]
    if exp_id == "EXP-155":
        return [
            TrainVariant(
                variant_id="zero_mem_feedforward_res_trunk",
                cfg={"arch": "res_trunk", "channels": 40, "blocks": 3, "dilate": True},
                memory=None,
                role="zero_memory_feedforward_baseline",
            ),
            TrainVariant(
                variant_id="zero_mem_gppn_k4",
                cfg={
                    "arch": "recurrent", "cell_type": "gppn", "channels": 28, "inj_channels": 14,
                    "short_channels": 12, "short_layers": 2, "steps": 4, "dilation_mode": "alt12", "branch_mode": "dual",
                },
                memory=None,
                role="zero_memory_same_turn_k4",
            ),
            TrainVariant(
                variant_id="zero_mem_gppn_k6",
                cfg={
                    "arch": "recurrent", "cell_type": "gppn", "channels": 28, "inj_channels": 14,
                    "short_channels": 12, "short_layers": 2, "steps": 6, "dilation_mode": "alt12", "branch_mode": "dual",
                },
                memory=None,
                role="zero_memory_same_turn_k6",
            ),
            TrainVariant(
                variant_id="where_2b_gppn_k4_ref",
                cfg={
                    "arch": "recurrent", "cell_type": "gppn", "channels": 28, "inj_channels": 14,
                    "short_channels": 12, "short_layers": 2, "steps": 4, "dilation_mode": "alt12", "branch_mode": "dual",
                },
                memory="where",
                role="where_2b_reference",
            ),
            TrainVariant(
                variant_id="wf_6b_gppn_k4_ref",
                cfg={
                    "arch": "recurrent", "cell_type": "gppn", "channels": 28, "inj_channels": 14,
                    "short_channels": 12, "short_layers": 2, "steps": 4, "dilation_mode": "alt12", "branch_mode": "dual",
                },
                memory="wavefront",
                role="wavefront_6b_reference",
            ),
        ]
    raise ValueError(f"未知实验编号 '{exp_id}'（支持：EXP-151 .. EXP-155）")


def _forward_train_logits(
    model: torch.nn.Module,
    boards: torch.Tensor,
    mem: torch.Tensor | None,
    memory_mode: str | None,
) -> torch.Tensor:
    if memory_mode in ("wavefront", "where"):
        return model.forward_raw(boards, mem)[0]
    if hasattr(model, "raw_logits"):
        return model.raw_logits(boards)
    raise TypeError(f"memory={memory_mode!r} 模型缺少 raw_logits 接口，禁止在训练或验证阶段隐式执行碰撞仲裁")


def _acquire_gpu_lock(use_lock: bool, lock_path: Path):
    if not use_lock:
        return nullcontext()
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    class _FlockCtx:
        def __init__(self, p: Path):
            self.p = p
            self.f = None

        def __enter__(self):
            self.f = open(self.p, "w")
            fcntl.flock(self.f.fileno(), fcntl.LOCK_EX)
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            if self.f is not None:
                fcntl.flock(self.f.fileno(), fcntl.LOCK_UN)
                self.f.close()

    return _FlockCtx(lock_path)


def train_single_variant(
    variant: TrainVariant,
    rows: bc_mod.Rows,
    train_idx: list[int],
    val_idx: list[int],
    out_run_dir: Path,
    model_out_dir: Path,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    bc_workers: int,
    grad_spike_threshold: float,
    stay_detour_bias: float,
    stay_logit_bias: float,
    arbitrate_rounds: int,
    resume: bool,
    target_device: str | torch.device | None = None,
    amp: str = "none",
) -> dict[str, Any]:
    """训练单个 IDEA-015 变体种子，记录梯度范数尖峰统计并执行 ONNX 导出与三端一致性校验。"""
    if amp not in ("none", "bf16"):
        raise ValueError(f"不支持的 amp 模式: {amp!r}，可选 none/bf16")
    out_run_dir.mkdir(parents=True, exist_ok=True)
    best_pt = out_run_dir / "best.pt"
    hist_json = out_run_dir / "history.json"
    if resume and best_pt.exists() and hist_json.exists() and (model_out_dir / "probe_summary.json").exists():
        print(f"[断点复用] {variant.variant_id} seed={seed} -> {model_out_dir}")
        return {
            "variant_id": variant.variant_id,
            "seed": seed,
            "history": json.loads(hist_json.read_text(encoding="utf-8")),
            "export": json.loads((model_out_dir / "probe_summary.json").read_text(encoding="utf-8")),
        }

    torch.manual_seed(seed)
    rng = random.Random(seed)
    aug_rng = random.Random(seed + 1337)
    dev = torch.device(target_device) if target_device is not None else bc_mod.device()
    if amp == "bf16" and dev.type not in ("cuda", "cpu"):
        raise ValueError(f"amp='bf16' 仅支持 cuda 或 cpu 设备，当前为 {dev.type}")
    amp_ctx = (
        (lambda: torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16))
        if amp == "bf16"
        else nullcontext
    )
    # 部分 x86 CPU 上 oneDNN 不支持 bfloat16 反向传播，关闭 mkldnn 以使用 ATen 原生 bfloat16 算子
    cpu_bf16_backend = (
        (lambda: torch.backends.mkldnn.flags(enabled=False))
        if (amp == "bf16" and dev.type == "cpu")
        else nullcontext
    )

    model = build_idea015_model(
        variant.cfg,
        memory=variant.memory,
        arbitrate_rounds=arbitrate_rounds,
        stay_detour_bias=stay_detour_bias,
    ).to(dev)

    decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 1e-4},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=lr,
    )

    steps_per_epoch = max(1, len(bc_mod.batches(rows, train_idx, batch_size, random.Random(seed), shuffle=False)))
    total_steps = max(1, steps_per_epoch * max(epochs, 1))
    warmup_steps = max(1, int(round(0.05 * total_steps))) if total_steps >= 10 else 0

    def _lr_lambda(step_idx: int) -> float:
        if warmup_steps > 0 and step_idx < warmup_steps:
            return 0.05 + 0.95 * float(step_idx + 1) / float(warmup_steps)
        progress = min(1.0, float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    ema = bc_mod.ModelEMA(model, decay=0.999)
    val_chunks = bc_mod.batches(rows, val_idx, batch_size, random.Random(seed + 99), shuffle=False)
    mem_arg = variant.memory if variant.memory else False

    best_val = float("inf")
    epoch_records: list[dict[str, Any]] = []
    total_grad_spikes = 0
    total_opt_steps = 0
    max_grad_norm_all = 0.0

    for epoch in range(1, epochs + 1):
        t0 = time.monotonic()
        train_chunks = bc_mod.batches(rows, train_idx, batch_size, rng, shuffle=True)
        model.train(True)

        tr_loss_sum = 0.0
        tr_weight_sum = 0.0
        tr_correct = 0
        tr_seen = 0
        grad_norms: list[float] = []
        ep_spikes = 0

        batch_iter = (
            bc_mod._prefetched_batches(rows, train_chunks, mem_arg, workers=bc_workers, board_balance="sqrt", return_weights=True)
            if bc_workers > 0
            else (
                bc_mod._prepare_cpu_batch(rows, c, mem_arg, board_balance="sqrt", return_weights=True)
                for c in train_chunks
            )
        )
        for batch_tuple in batch_iter:
            boards_cpu, mem_cpu, b_cpu, r_cpu, c_cpu, y_cpu, w_cpu = batch_tuple
            if y_cpu.numel() == 0:
                continue
            boards = boards_cpu.to(dev, non_blocking=True)
            mem = mem_cpu.to(dev, non_blocking=True) if mem_cpu is not None else None
            b = b_cpu.to(dev, non_blocking=True)
            r = r_cpu.to(dev, non_blocking=True)
            c = c_cpu.to(dev, non_blocking=True)
            y = y_cpu.to(dev, non_blocking=True)
            w = w_cpu.to(dev, non_blocking=True)

            op_idx = aug_rng.randrange(len(bc_mod.D4_LABEL_MAPS))
            boards, mem, r, c, y = bc_mod.apply_d4_batch(boards, mem, r, c, y, op_idx)

            with cpu_bf16_backend():
                with amp_ctx():
                    policy = _forward_train_logits(model, boards, mem, variant.memory)
                logits = bc_mod.ant_logits(policy, b, r, c).float()
                per_ant = F.cross_entropy(logits, y, reduction="none")
                w_f = w.float()
                loss = (per_ant * w_f).sum() / w_f.sum().clamp(min=1e-12)

                opt.zero_grad(set_to_none=True)
                loss.backward()
            pre_clip_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            grad_norms.append(pre_clip_norm)
            total_opt_steps += 1
            if pre_clip_norm > grad_spike_threshold:
                ep_spikes += 1
                total_grad_spikes += 1
            if pre_clip_norm > max_grad_norm_all:
                max_grad_norm_all = pre_clip_norm

            opt.step()
            sched.step()
            ema.update(model)

            tr_loss_sum += float((per_ant.detach().double() * w_f.double()).sum().item())
            tr_weight_sum += float(w_f.double().sum().item())
            tr_correct += int((logits.argmax(1) == y).sum().item())
            tr_seen += int(y.numel())

        tr_loss = tr_loss_sum / max(tr_weight_sum, 1e-12)
        tr_acc = tr_correct / max(tr_seen, 1)

        with ema.average_scope(model):
            model.train(False)
            val_loss_sum = 0.0
            val_weight_sum = 0.0
            val_correct = 0
            val_seen = 0
            with torch.no_grad():
                for c_chunk in val_chunks:
                    boards_cpu, mem_cpu, b_cpu, r_cpu, c_cpu, y_cpu, w_cpu = bc_mod._prepare_cpu_batch(
                        rows, c_chunk, mem_arg, board_balance="sqrt", return_weights=True
                    )
                    if y_cpu.numel() == 0:
                        continue
                    boards = boards_cpu.to(dev)
                    mem = mem_cpu.to(dev) if mem_cpu is not None else None
                    b = b_cpu.to(dev)
                    r = r_cpu.to(dev)
                    c = c_cpu.to(dev)
                    y = y_cpu.to(dev)
                    w = w_cpu.to(dev)
                    with cpu_bf16_backend():
                        with amp_ctx():
                            policy = _forward_train_logits(model, boards, mem, variant.memory)
                    logits = bc_mod.ant_logits(policy, b, r, c).float()
                    per_ant = F.cross_entropy(logits, y, reduction="none")
                    w_f = w.float()
                    val_loss_sum += float((per_ant.double() * w_f.double()).sum().item())
                    val_weight_sum += float(w_f.double().sum().item())
                    val_correct += int((logits.argmax(1) == y).sum().item())
                    val_seen += int(y.numel())

        val_loss = val_loss_sum / max(val_weight_sum, 1e-12) if val_seen > 0 else "缺失"
        val_acc = val_correct / max(val_seen, 1) if val_seen > 0 else "缺失"
        gn_arr = np.asarray(grad_norms, dtype=np.float64) if grad_norms else np.zeros(1)

        ep_rec = {
            "epoch": epoch,
            "train_loss": round(tr_loss, 6),
            "train_acc": round(tr_acc, 6),
            "val_loss": round(float(val_loss), 6) if isinstance(val_loss, float) else val_loss,
            "val_acc": round(float(val_acc), 6) if isinstance(val_acc, float) else val_acc,
            "grad_norm_mean": round(float(np.mean(gn_arr)), 4),
            "grad_norm_p95": round(float(np.percentile(gn_arr, 95)), 4),
            "grad_norm_max": round(float(np.max(gn_arr)), 4),
            "grad_spike_count": ep_spikes,
            "seconds": round(time.monotonic() - t0, 2),
        }
        epoch_records.append(ep_rec)
        print(
            f"  [{variant.variant_id} s={seed}] ep {epoch}/{epochs} "
            f"tr={tr_loss:.4f}/{tr_acc:.1%} val={ep_rec['val_loss']} "
            f"gn_max={ep_rec['grad_norm_max']:.2f} spikes={ep_spikes}"
        )

        select_val = float(val_loss) if isinstance(val_loss, float) else tr_loss
        if select_val < best_val:
            best_val = select_val
            with ema.average_scope(model):
                ckpt_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(
                {
                    "trunk": ckpt_state,
                    "variant_id": variant.variant_id,
                    "cfg": variant.cfg,
                    "memory": variant.memory,
                    "seed": seed,
                    "engine_digest": rows.header.get("engine_digest", EXPECTED_DIGEST),
                },
                best_pt,
            )

    history_doc = {
        "variant_id": variant.variant_id,
        "role": variant.role,
        "seed": seed,
        "cfg": variant.cfg,
        "memory": variant.memory,
        "amp": amp,
        "best_val_loss": round(best_val, 6),
        "total_opt_steps": total_opt_steps,
        "grad_spike_threshold": grad_spike_threshold,
        "total_grad_spikes": total_grad_spikes,
        "grad_spike_rate": round(total_grad_spikes / max(total_opt_steps, 1), 6),
        "max_grad_norm": round(max_grad_norm_all, 4),
        "epochs": epoch_records,
    }
    hist_json.write_text(json.dumps(history_doc, indent=2) + "\n", encoding="utf-8")

    # 加载最佳 EMA 权重并在 CPU 上导出、执行 tinybrains check 与三端一致性校验
    best_ckpt = torch.load(best_pt, map_location="cpu", weights_only=True)
    export_model = build_idea015_model(
        variant.cfg,
        memory=variant.memory,
        arbitrate_rounds=arbitrate_rounds,
        stay_detour_bias=stay_detour_bias,
    ).cpu().eval()
    export_model.load_state_dict(best_ckpt["trunk"], strict=True)
    apply_stay_logit_bias(export_model, stay_logit_bias)
    export_res = export_and_probe_model(
        export_model,
        model_out_dir,
        model_name=f"tb.{model_out_dir.name}",
        seed=seed,
    )
    parity = verify_pytorch_ort_parity(export_model, model_out_dir / "model.onnx", variant.memory)
    export_res["pytorch_ort_parity"] = parity
    (model_out_dir / "probe_summary.json").write_text(json.dumps(export_res, indent=2) + "\n", encoding="utf-8")

    return {"variant_id": variant.variant_id, "seed": seed, "history": history_doc, "export": export_res}


def verify_pytorch_ort_parity(
    model: torch.nn.Module,
    onnx_path: Path,
    memory_mode: str | None,
) -> dict[str, Any]:
    """验证 PyTorch 与导出 fp16 ONNX Runtime 在 24x24 与 48x64 棋盘上的动作与记忆零偏差。"""
    model.eval()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    max_action_flips = 0
    max_mem_diff = 0
    max_logit_diff = 0.0
    rng = np.random.default_rng(15)

    for h, w in ((24, 24), (48, 64)):
        b_np = np.zeros((1, planes.N_PLANES, h, w), dtype=np.int8)
        b_np[0, 6, :, :] = 1
        b_np[0, 3] = (rng.random((h, w)) < 0.15).astype(np.int8)
        b_np[0, 0] = ((rng.random((h, w)) < 0.08) & (b_np[0, 3] == 0)).astype(np.int8)
        b_np[0, 2] = ((rng.random((h, w)) < 0.05) & (b_np[0, 3] == 0) & (b_np[0, 0] == 0)).astype(np.int8)
        b_t = torch.from_numpy(b_np)

        if memory_mode in ("wavefront", "where"):
            mem_c = 6 if memory_mode == "wavefront" else 2
            m_np = np.zeros((1, mem_c, h, w), dtype=np.int8)
            with torch.no_grad():
                pt_pol, pt_mem = model(b_t, torch.from_numpy(m_np))
            ort_pol, ort_mem = sess.run(None, {"board": b_np, "memory_in": m_np})
            max_mem_diff = max(max_mem_diff, int(np.max(np.abs(pt_mem.numpy().astype(np.int32) - ort_mem.astype(np.int32)))))
        else:
            with torch.no_grad():
                pt_pol = model(b_t)
            ort_pol = sess.run(None, {"board": b_np})[0]

        pt_act = pt_pol.numpy().argmax(axis=1)
        ort_act = ort_pol.argmax(axis=1)
        max_action_flips += int(np.sum(pt_act != ort_act))
        max_logit_diff = max(max_logit_diff, float(np.max(np.abs(pt_pol.numpy() - ort_pol))))

    return {
        "max_action_flips": max_action_flips,
        "max_mem_i8_diff": max_mem_diff,
        "max_logit_diff": round(max_logit_diff, 6),
    }


def bootstrap_paired_ci(diffs: list[float], n_boot: int = 10_000, seed: int = 2026) -> dict[str, Any]:
    """按棋盘聚合观测执行 10,000 次自助法重采样，计算均值与 95% 置信区间。"""
    if not diffs:
        return {"n": 0, "mean": "缺失", "ci_low": "缺失", "ci_high": "缺失"}
    arr = np.asarray(diffs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return {
        "n": int(len(arr)),
        "mean": round(float(arr.mean()), 6),
        "ci_low": round(float(np.percentile(means, 2.5)), 6),
        "ci_high": round(float(np.percentile(means, 97.5)), 6),
    }


def eval_same_seed_h2h(
    candidate_dir: Path,
    baseline_dir: Path,
    maps: list[Path],
    out_dir: Path,
    max_turns: int = 500,
    base_seed: int = 400000,
    n_seeds_per_map: int = 1,
) -> dict[str, Any]:
    """严格同种子双向换座（flip=0/1 使用完全相同 seed）运行 tinybrains 2p 对局并计算 10,000-Bootstrap CI。"""
    cli = export.cli()
    out_dir.mkdir(parents=True, exist_ok=True)
    replays_dir = out_dir / "replays"
    replays_dir.mkdir(parents=True, exist_ok=True)

    cand_onnx = str((candidate_dir / "model.onnx").resolve())
    cand_man = str((candidate_dir / "manifest.json").resolve())
    base_onnx = str((baseline_dir / "model.onnx").resolve())
    base_man = str((baseline_dir / "manifest.json").resolve())

    rows: list[dict[str, Any]] = []
    meta_by_id: dict[str, tuple[str, int, int]] = {}
    for m_idx, mp in enumerate(maps):
        map_id = mp.stem
        for s_idx in range(n_seeds_per_map):
            # flip=0 与 flip=1 严格共享同一对局 seed，消除换座变更种子偏差
            pair_seed = base_seed + m_idx * 100 + s_idx * 10
            for flip in (0, 1):
                mid = f"h2h_{map_id}_s{s_idx}_f{flip}"
                seats = (
                    [
                        {"seat": 0, "label": candidate_dir.name, "weights": cand_onnx, "manifest": cand_man},
                        {"seat": 1, "label": baseline_dir.name, "weights": base_onnx, "manifest": base_man},
                    ]
                    if flip == 0
                    else [
                        {"seat": 0, "label": baseline_dir.name, "weights": base_onnx, "manifest": base_man},
                        {"seat": 1, "label": candidate_dir.name, "weights": cand_onnx, "manifest": cand_man},
                    ]
                )
                rows.append({"id": mid, "seed": pair_seed, "map": str(mp.resolve()), "seat_count": 2, "seats": seats})
                meta_by_id[mid] = (map_id, s_idx, flip)

    batch_path = out_dir / "h2h_batch.json"
    batch_path.write_text(json.dumps({"game": "ants", "vars": {"max_turns": max_turns}, "rows": rows}))
    subprocess.run([cli, str(batch_path), "--out", str(replays_dir)], cwd=str(_REPO_ROOT), check=True)

    per_map_scores: dict[str, list[float]] = {}
    wins, draws, losses = 0, 0, 0
    for r in rows:
        rep = json.loads((replays_dir / f"{r['id']}.json").read_text())
        map_id, _, flip = meta_by_id[r["id"]]
        cand_seat = 0 if flip == 0 else 1
        opp_seat = 1 - cand_seat
        ranks = rep["engine_ranks"]
        if ranks[cand_seat] < ranks[opp_seat]:
            pts = 1.0
            wins += 1
        elif ranks[cand_seat] > ranks[opp_seat]:
            pts = 0.0
            losses += 1
        else:
            pts = 0.5
            draws += 1
        per_map_scores.setdefault(map_id, []).append(pts - 0.5)

    board_diffs = [float(np.mean(vals)) for vals in per_map_scores.values()]
    total_matches = wins + draws + losses
    return {
        "candidate": candidate_dir.name,
        "baseline": baseline_dir.name,
        "matches": total_matches,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score_rate": round((wins + 0.5 * draws) / max(total_matches, 1), 4),
        "bootstrap_diff_vs_0_5": bootstrap_paired_ci(board_diffs, n_boot=10_000, seed=base_seed),
    }


def run_stage2_experiment(
    exp_id: str,
    data_path: Path | None,
    seeds: list[int],
    epochs: int,
    batch_size: int,
    lr: float,
    bc_workers: int,
    use_gpu_lock: bool,
    smoke: bool,
    resume: bool,
    eval_h2h: bool,
    max_turns_eval: int,
    work_root: Path | None = None,
    runs_dir: Path | None = None,
    models_root: Path | None = None,
    target_device: str | torch.device | None = None,
    variants_filter: list[str] | None = None,
    amp: str = "none",
) -> dict[str, Any]:
    """执行指定 Stage 2 实验（EXP-151..EXP-155）的 3 种子训练、导出校验与统计汇总。"""
    if amp not in ("none", "bf16"):
        raise ValueError(f"不支持的 amp 模式: {amp!r}，可选 none/bf16")
    root, resolved_runs, resolved_models, lock_path = resolve_runtime_paths(
        work_root=work_root,
        runs_dir=runs_dir,
        models_root=models_root,
    )
    ensure_runtime_env(work_root=root, runs_dir=resolved_runs)
    resolved_data = data_path.resolve() if data_path is not None else resolve_default_data_path(root)
    if not resolved_data.exists():
        raise FileNotFoundError(f"训练数据集不存在: {resolved_data}")
    if batch_size > 64 and use_gpu_lock:
        raise ValueError(f"本地 GPU 受控模式要求 batch_size <= 64，当前为 {batch_size}")

    exp_key = exp_id.lower().replace("-", "")
    exp_run_dir = resolved_runs / exp_key
    exp_run_dir.mkdir(parents=True, exist_ok=True)
    variants = get_experiment_variants(exp_id)
    if variants_filter is not None:
        requested = [str(v).strip() for v in variants_filter if str(v).strip()]
        if not requested:
            raise ValueError("variants_filter 不能为空")
        known_ids = {v.variant_id for v in variants}
        unknown_ids = [vid for vid in requested if vid not in known_ids]
        if unknown_ids:
            raise ValueError(f"[{exp_id}] 未知变体 ID: {unknown_ids}，可选: {sorted(known_ids)}")
        req_set = set(requested)
        variants = [v for v in variants if v.variant_id in req_set]

    rows = bc_mod.Rows(resolved_data)
    need_wf = any(v.memory == "wavefront" for v in variants)
    wf_mem_zlib: list[bytes] | None = None
    if need_wf:
        wf_probe = build_idea015_model(variants[0].cfg if variants[0].memory == "wavefront" else {"arch": "res_trunk", "channels": 16, "blocks": 1}, memory="wavefront").eval()
        wf_mem_zlib = bc_mod.precompute_wavefront_memory(rows, wf_probe.step_memory_i8, 6)
        del wf_probe

    train_idx, val_idx = bc_mod.episode_split_indices(rows, holdout=0.05, rng=random.Random(20261227))
    if smoke:
        train_idx = train_idx[: min(len(train_idx), 128)]
        val_idx = val_idx[: min(len(val_idx), 32)]

    results_by_variant: dict[str, list[dict[str, Any]]] = {}
    with _acquire_gpu_lock(use_gpu_lock, lock_path):
        for var in variants:
            # 仅对 wavefront 变体挂载 6 通道预计算缓存，防止 where(2ch) 误读 wavefront 缓存
            if var.memory == "wavefront":
                rows.wavefront_planes = 6
                rows.wavefront_mem_zlib = wf_mem_zlib
            else:
                rows.wavefront_planes = 0
                rows.wavefront_mem_zlib = None
            var_runs = []
            for s in seeds:
                run_sub = exp_run_dir / var.variant_id / f"seed_{s}"
                model_sub = resolved_models / f"idea015_{exp_key}_{var.variant_id}_s{s}"
                res = train_single_variant(
                    variant=var,
                    rows=rows,
                    train_idx=train_idx,
                    val_idx=val_idx,
                    out_run_dir=run_sub,
                    model_out_dir=model_sub,
                    seed=s,
                    epochs=epochs,
                    batch_size=batch_size,
                    lr=lr,
                    bc_workers=bc_workers,
                    grad_spike_threshold=5.0,
                    stay_detour_bias=6.0,
                    stay_logit_bias=-0.75,
                    arbitrate_rounds=3,
                    resume=resume,
                    target_device=target_device,
                    amp=amp,
                )
                var_runs.append(res)
            results_by_variant[var.variant_id] = var_runs

    # 汇总 3 种子验证损失均值/方差、梯度尖峰率与可选 H2H 评测
    summary_variants: dict[str, Any] = {}
    baseline_model_dir = resolved_models / "exp100_cal"
    eval_maps_dir = resolve_existing_path("benchmarks/maps_2p", work_root=root)
    eval_maps = sorted(eval_maps_dir.glob("*.json"))[: (2 if smoke else 10)]

    for vid, runs in results_by_variant.items():
        val_losses = [r["history"]["best_val_loss"] for r in runs if isinstance(r["history"]["best_val_loss"], (int, float))]
        spike_rates = [r["history"]["grad_spike_rate"] for r in runs]
        h2h_runs = []
        if eval_h2h and baseline_model_dir.exists():
            for r in runs:
                # 跨主机同步后 probe_summary.json 内 onnx_path 仍保留训练主机路径，统一按本地 resolved_models 解析
                mdir = resolved_models / f"idea015_{exp_key}_{vid}_s{r['seed']}"
                if r["export"]["pass_all_gates"]:
                    h2h_res = eval_same_seed_h2h(
                        candidate_dir=mdir,
                        baseline_dir=baseline_model_dir,
                        maps=eval_maps,
                        out_dir=exp_run_dir / "eval" / f"{vid}_s{r['seed']}",
                        max_turns=max_turns_eval,
                        base_seed=400000 + r["seed"] * 1000,
                    )
                    h2h_runs.append(h2h_res)

        summary_variants[vid] = {
            "role": runs[0]["history"]["role"],
            "seeds": [r["seed"] for r in runs],
            "val_loss_mean": round(float(np.mean(val_losses)), 6) if val_losses else "缺失",
            "val_loss_std": round(float(np.std(val_losses)), 6) if len(val_losses) > 1 else ("0.0" if len(val_losses) == 1 else "缺失"),
            "grad_spike_rate_mean": round(float(np.mean(spike_rates)), 6),
            "size_metric_bytes": runs[0]["export"]["size_metric_bytes"],
            "probe_median_ms": runs[0]["export"]["probe_median_ms"],
            "pass_all_gates": all(r["export"]["pass_all_gates"] for r in runs),
            "h2h_vs_exp100_cal": h2h_runs if h2h_runs else "缺失",
        }

    report = {
        "exp_id": exp_id,
        "smoke": smoke,
        "work_root": str(root),
        "data_path": str(resolved_data),
        "seeds": seeds,
        "variants": summary_variants,
    }
    if variants_filter is not None:
        raw_tag = f"{'_'.join(v.variant_id for v in variants)}_s{'_'.join(str(s) for s in seeds)}"
        if len(raw_tag) > 120:
            tag = f"{raw_tag[:100]}_{hashlib.sha256(raw_tag.encode('utf-8')).hexdigest()[:8]}"
        else:
            tag = raw_tag
        summary_path = exp_run_dir / f"{exp_key}_partial_summary_{tag}.json"
    else:
        summary_path = exp_run_dir / f"{exp_key}_summary.json"
    summary_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[{exp_id}] 实验汇总已保存 -> {summary_path}")
    return report


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="IDEA-015 探针与阶段二训练评测工具")
    ap.add_argument(
        "--exp",
        required=True,
        choices=["EXP-150", "EXP-151", "EXP-152", "EXP-153", "EXP-154", "EXP-155"],
        help="待执行实验编号",
    )
    ap.add_argument("--profile", choices=["local", "4090"], default="local", help="运行环境配置：local 启用 flock 与显存保护")
    ap.add_argument("--work-root", "--out-root", dest="work_root", type=Path, default=None, help="覆盖工作根目录（4090 或自定义同步目录）")
    ap.add_argument("--runs-dir", type=Path, default=None, help="覆盖实验日志与中间结果目录")
    ap.add_argument("--models-root", type=Path, default=None, help="覆盖模型导出输出目录")
    ap.add_argument("--data", type=Path, default=None, help="训练数据集路径（缺省自动匹配 exp100_agg_k4 或 exp100_d0）")
    ap.add_argument("--variants", default=None, help="逗号分隔的变体 ID 列表（缺省执行全部变体）")
    ap.add_argument("--seeds", default="0,1,2", help="逗号分隔的独立训练种子列表")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--bc-workers", type=int, default=0)
    ap.add_argument("--device", default=None, help="显式指定训练设备（如 cpu/cuda）")
    ap.add_argument("--amp", choices=["none", "bf16"], default="none", help="混合精度模式（默认 none；bf16 仅对前向卷积启用 autocast）")
    ap.add_argument("--no-gpu-lock", action="store_true", help="显式关闭本地 flock（仅 4090 或外层已持有锁时使用）")
    ap.add_argument("--smoke", action="store_true", help="轻量冒烟模式（仅截断样本数验证流水线连通性）")
    ap.add_argument("--resume", action="store_true", help="复用已完成检查点")
    ap.add_argument("--eval-h2h", action="store_true", help="训练后运行同种子双向 H2H 评测")
    ap.add_argument("--max-turns-eval", type=int, default=500)
    ap.add_argument("--out-dir", type=Path, default=None, help="覆盖 EXP-150 探针输出目录")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.exp == "EXP-150":
        run_exp150(out_dir=args.out_dir, work_root=args.work_root, runs_dir=args.runs_dir)
        return

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    variant_ids: list[str] | None = None
    if args.variants is not None:
        variant_ids = [v.strip() for v in args.variants.split(",") if v.strip()]
        if not variant_ids:
            raise ValueError("--variants 不能为空")
    use_lock = (args.profile == "local") and (not args.no_gpu_lock)
    batch_size = min(args.batch_size, 64) if args.profile == "local" else args.batch_size
    bc_workers = 0 if args.profile == "local" else args.bc_workers
    epochs = 1 if args.smoke else args.epochs
    max_turns_eval = 60 if args.smoke else args.max_turns_eval

    run_stage2_experiment(
        exp_id=args.exp,
        data_path=args.data,
        seeds=seeds,
        epochs=epochs,
        batch_size=batch_size,
        lr=args.lr,
        bc_workers=bc_workers,
        use_gpu_lock=use_lock,
        smoke=args.smoke,
        resume=args.resume,
        eval_h2h=args.eval_h2h,
        max_turns_eval=max_turns_eval,
        work_root=args.work_root,
        runs_dir=args.runs_dir,
        models_root=args.models_root,
        target_device=args.device,
        variants_filter=variant_ids,
        amp=args.amp,
    )


if __name__ == "__main__":
    main()
