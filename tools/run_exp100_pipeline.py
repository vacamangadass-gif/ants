from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import gzip
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_BASELINES_SRC = _REPO_ROOT / "baselines" / "src"
if str(_BASELINES_SRC) not in sys.path:
    sys.path.insert(0, str(_BASELINES_SRC))

from tools.gen_procedural_maps import generate_map_pool

EXPECTED_HEX_DIGEST = "819166e7918117a1cbbd67dc042e7368a076a2dd45cea5122683983912d591e1"
EXPECTED_DIGEST = f"sha256:{EXPECTED_HEX_DIGEST}"

# 6 层分层棋盘采样桶配额权重：保障 >=50% 多蚁丘与 >=45% 多席位覆盖
BUCKET_SHARES: tuple[tuple[str, float], ...] = (
    ("2p-1h", 0.22),
    ("2p-multi", 0.26),
    ("4p-1h", 0.13),
    ("4p-multi", 0.21),
    ("6p-all", 0.13),
    ("basic-3p-8p", 0.05),
)

DEFAULT_OPPONENT_NAMES: tuple[str, ...] = (
    "tactical_v2",
    "exp085_fix",
    "exp033",
    "nano-bc-max-r",
    "micro-bc",
    "self_student",
)


@dataclass(frozen=True)
class Exp100Config:
    exp_name: str = "exp100"
    ppo_exp_name: str = "exp101"
    weight_class: str = "micro"
    arch: str = "res_trunk"
    channels: int = 40
    blocks: int = 3
    memory: str = "wavefront"
    start_iter: int = 1
    end_iter: int = 4
    d0_samples: int = 250_000
    samples_per_iter: int = 100_000
    pretrain_epochs: int = 10
    dagger_epochs: int = 8
    final_epochs: int = 12
    batch_size: int = 64
    lr: float = 1.5e-3
    dagger_lr: float = 8e-4
    final_lr: float = 6e-4
    augment_d4: bool = True
    board_balance: str = "sqrt"
    ema_decay: float = 0.999
    warmup_frac: float = 0.05
    bc_workers: int = 0
    rollout_workers: int = 6
    hill_lead: int = 8
    waves: int = 4
    matches_per_wave: int = 16
    max_turns: int = 500
    seed: int = 20261224
    memory_flat_bytes: int = 102400
    memory_cell_bytes: int = 1
    run_ppo: bool = False
    resume: bool = False
    ppo_iters: int = 30
    ppo_critic_warmup: int = 3
    ppo_rollout: int = 64
    ppo_waves: int = 2
    ppo_matches_per_wave: int = 4
    ppo_lr: float = 3e-5
    ppo_critic_lr: float = 3e-4
    ppo_kl_coef: float = 0.05
    ppo_target_kl: float = 0.25
    smoke: bool = False
    project_root: Path = _REPO_ROOT
    work_root: Path = _REPO_ROOT
    exclude_boards: Path | None = None
    models_root: Path | None = None


def resolve_cli() -> str:
    found = os.environ.get("TINYBRAINS") or shutil.which("tinybrains")
    if found:
        return found
    brew_cli = Path("/home/linuxbrew/.linuxbrew/bin/tinybrains")
    if brew_cli.exists():
        return str(brew_cli)
    raise FileNotFoundError("未找到 tinybrains 可执行文件，无法执行模型导出演算检查")


def _main_repo_fallback() -> Path:
    return Path("/home/host/project/ants")


def resolve_existing_asset(rel_path: str, project_root: Path, explicit: Path | None = None) -> Path:
    if explicit is not None:
        if not explicit.exists():
            raise FileNotFoundError(f"显式指定的资产路径不存在: {explicit}")
        return explicit.resolve()
    candidates = [project_root / rel_path]
    if project_root.parent.parent.name == "worktrees":
        candidates.append(_main_repo_fallback() / rel_path)
    for cand in candidates:
        if cand.exists():
            return cand.resolve()
    raise FileNotFoundError(f"未找到必要资产 '{rel_path}'，已检查路径: {[str(c) for c in candidates]}")


def resolve_registry_path(project_root: Path) -> Path:
    env_reg = os.environ.get("TINYBRAINS_REGISTRY")
    if env_reg and Path(env_reg).exists():
        return Path(env_reg).resolve()
    if (project_root / "dist" / "tb-ants.wasm").exists():
        return (project_root / "baselines" / "games.toml").resolve()
    if project_root.parent.parent.name == "worktrees":
        fallback = _main_repo_fallback()
        if (fallback / "dist" / "tb-ants.wasm").exists():
            return (fallback / "baselines" / "games.toml").resolve()
    raise FileNotFoundError("未找到包含 dist/tb-ants.wasm 的 games.toml 注册表，请先构建 ./build.sh")


def verify_engine_digest(wasm_path: Path) -> None:
    if not wasm_path.exists():
        raise FileNotFoundError(f"未找到底座引擎构件: {wasm_path}")
    actual = hashlib.sha256(wasm_path.read_bytes()).hexdigest()
    if actual != EXPECTED_HEX_DIGEST:
        raise RuntimeError(f"Wasm 引擎散列摘要不匹配！期望 {EXPECTED_HEX_DIGEST}，实际为 {actual}")


def resolve_runtime_context(cfg: Exp100Config) -> dict[str, Path]:
    registry_path = resolve_registry_path(cfg.project_root)
    os.environ["TINYBRAINS_REGISTRY"] = str(registry_path)
    wasm_path = (registry_path.parent.parent / "dist" / "tb-ants.wasm").resolve()
    verify_engine_digest(wasm_path)
    resolve_cli()
    exclude_path = resolve_existing_asset(
        "runs/eval_repro_audit/live_season_maps",
        cfg.project_root,
        explicit=cfg.exclude_boards,
    )
    models_root = resolve_existing_asset(
        "models",
        cfg.project_root,
        explicit=cfg.models_root,
    )
    return {
        "registry_path": registry_path,
        "wasm_path": wasm_path,
        "exclude_boards": exclude_path,
        "models_root": models_root,
    }


def _subprocess_env(registry_path: Path, disable_cuda: bool = False) -> dict[str, str]:
    env = os.environ.copy()
    env["TINYBRAINS_REGISTRY"] = str(registry_path)
    src_str = str((_REPO_ROOT / "baselines" / "src").resolve())
    root_str = str(_REPO_ROOT.resolve())
    cur_pp = env.get("PYTHONPATH", "")
    parts = [src_str, root_str] + ([cur_pp] if cur_pp else [])
    env["PYTHONPATH"] = os.pathsep.join(parts)
    if disable_cuda:
        env["CUDA_VISIBLE_DEVICES"] = ""
    else:
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    return env


def build_stratified_map_buckets(
    cfg: Exp100Config,
    exclude_boards: Path,
    registry_path: Path,
) -> tuple[dict[str, list[str]], Path]:
    proc_dir = cfg.work_root / "data" / ("proc_maps_60_smoke" if cfg.smoke else "proc_maps_60")
    manifest_file = proc_dir / "manifest.json"
    if not manifest_file.exists():
        generate_map_pool(
            out_dir=proc_dir,
            base_seed=cfg.seed,
            exclude_boards=exclude_boards,
            validate_cli=True,
            registry_path=registry_path,
        )
    summary = json.loads(manifest_file.read_text(encoding="utf-8"))
    buckets: dict[str, list[str]] = {name: [] for name, _ in BUCKET_SHARES}
    for entry in summary["maps"]:
        b_name = entry["bucket"]
        if b_name in buckets:
            buckets[b_name].append(str(Path(entry["path"]).resolve()))

    base_dir = cfg.project_root / "maps"
    buckets["2p-1h"].append(str((base_dir / "basic-tiny-2p.json").resolve()))
    buckets["4p-multi"].append(str((base_dir / "basic-medium-4p.json").resolve()))
    buckets["6p-all"].append(str((base_dir / "basic-large-6p.json").resolve()))
    buckets["basic-3p-8p"].extend(
        [
            str((base_dir / "basic-small-3p.json").resolve()),
            str((base_dir / "basic-xlarge-8p.json").resolve()),
        ]
    )
    for b_name, paths in buckets.items():
        if not paths:
            raise RuntimeError(f"分层棋盘桶 {b_name} 为空")
    return buckets, proc_dir


def compute_bucket_quotas(total_rows: int) -> list[tuple[str, int]]:
    quotas: list[tuple[str, int]] = []
    allocated = 0
    for idx, (b_name, share) in enumerate(BUCKET_SHARES):
        if idx + 1 == len(BUCKET_SHARES):
            q = max(1, total_rows - allocated)
        else:
            q = max(1, int(round(total_rows * share)))
            allocated += q
        quotas.append((b_name, q))
    return quotas


def _merge_bucket_shards(
    shard_paths: list[Path],
    out_path: Path,
    extra_header: dict[str, Any] | None = None,
) -> dict[str, Any]:
    headers: list[dict[str, Any]] = []
    for p in shard_paths:
        with gzip.open(p, "rt", encoding="utf-8") as f:
            headers.append(json.loads(f.readline()))

    merged_header = dict(headers[0])
    merged_header.pop("env_seed", None)
    merged_header.pop("episode_offset", None)
    if extra_header:
        merged_header.update(extra_header)
    merged_header["bucket_parts"] = [p.name for p in shard_paths]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    total_rows = 0
    next_ep_base = 0
    with gzip.open(out_path, "wt", encoding="utf-8", compresslevel=1) as w:
        w.write(json.dumps(merged_header) + "\n")
        for p, h in zip(shard_paths, headers):
            pre_offset = int(h.get("episode_offset", 0))
            max_raw_ep = -1
            with gzip.open(p, "rt", encoding="utf-8") as f:
                f.readline()
                for line in f:
                    if not line.endswith("\n"):
                        break
                    row = json.loads(line)
                    raw_ep = int(row["k"][0]) - pre_offset
                    if raw_ep > max_raw_ep:
                        max_raw_ep = raw_ep
                    row["k"][0] = raw_ep + next_ep_base
                    w.write(json.dumps(row, separators=(",", ":")) + "\n")
                    total_rows += 1
            if max_raw_ep >= 0:
                next_ep_base += max_raw_ep + 1
    return {"rows": total_rows, "episodes_packed": next_ep_base, "bytes": out_path.stat().st_size}


def _d0_bucket_worker(task: dict[str, Any]) -> dict[str, Any]:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TINYBRAINS_REGISTRY"] = str(task["registry_path"])
    if str(task["baselines_src"]) not in sys.path:
        sys.path.insert(0, str(task["baselines_src"]))
    from tb_baselines.collect import collect

    stats = collect(
        out=Path(task["shard_path"]),
        seat_turns=int(task["quota"]),
        waves=int(task["waves"]),
        matches_per_wave=int(task["mpw"]),
        max_turns=int(task["max_turns"]),
        seed=int(task["seed"]),
        maps=str(task["maps_str"]),
        remembers=True,
        teacher="tactical_v2",
        hill_lead=int(task["hill_lead"]),
        memory_mode="where",
    )
    stats["bucket"] = task["bucket"]
    stats["b_idx"] = int(task["b_idx"])
    stats["shard_path"] = str(task["shard_path"])
    return stats


def collect_stratified_d0(
    cfg: Exp100Config,
    buckets: dict[str, list[str]],
    registry_path: Path,
    out_path: Path,
) -> Path:
    if out_path.exists():
        print(f"复用已有 D_0 数据集: {out_path}")
        return out_path

    quotas = compute_bucket_quotas(cfg.d0_samples)
    shard_dir = out_path.parent / f"{cfg.exp_name}_d0_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    tasks = []
    for b_idx, (b_name, b_quota) in enumerate(quotas):
        tasks.append(
            {
                "b_idx": b_idx,
                "bucket": b_name,
                "quota": b_quota,
                "maps_str": ",".join(buckets[b_name]),
                "waves": min(cfg.waves, max(1, b_quota // 12)),
                "mpw": 4 if cfg.smoke else (8 if b_name == "6p-all" else cfg.matches_per_wave),
                "max_turns": cfg.max_turns,
                "seed": cfg.seed + b_idx * 101,
                "hill_lead": cfg.hill_lead,
                "shard_path": str(shard_dir / f"d0_{b_idx}_{b_name}.jsonl.gz"),
                "registry_path": str(registry_path),
                "baselines_src": str((_REPO_ROOT / "baselines" / "src").resolve()),
            }
        )

    t0 = time.monotonic()
    print(f"=== 并行采集 {len(tasks)} 桶 D_0 ({cfg.d0_samples:,} seat-turns, teacher=tactical_v2) ===")
    results: list[dict[str, Any]] = []
    n_workers = max(1, min(cfg.rollout_workers, len(tasks)))
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as pool:
        futs = [pool.submit(_d0_bucket_worker, t) for t in tasks]
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            print(f"  [D0 桶 {res['bucket']}] {res['rows']:,} 行 ({res['seconds']}s)")

    results.sort(key=lambda r: r["b_idx"])
    ordered_shards = [Path(r["shard_path"]) for r in results]
    merge_info = _merge_bucket_shards(ordered_shards, out_path)
    summary = {
        "rows": merge_info["rows"],
        "episodes_packed": merge_info["episodes_packed"],
        "seconds": round(time.monotonic() - t0, 1),
        "buckets": {r["bucket"]: r["rows"] for r in results},
    }
    out_path.with_suffix("").with_suffix(".stats.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"D_0 合并完成 -> {out_path} ({summary['rows']:,} 行, {summary['seconds']}s)")
    return out_path


def _dagger_bucket_worker(task: dict[str, Any]) -> dict[str, Any]:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TINYBRAINS_REGISTRY"] = str(task["registry_path"])
    if str(task["baselines_src"]) not in sys.path:
        sys.path.insert(0, str(task["baselines_src"]))
    import torch

    torch.set_num_threads(1)
    from tb_baselines.dagger import (
        InformationAlignmentGate,
        ONNXOpponentDriver,
        StudentDriver,
        TeacherOpponentDriver,
        build_teacher_by_name,
        rollout_iteration,
    )

    teacher = build_teacher_by_name("tactical_v2", hill_lead=int(task["hill_lead"]))
    gate = InformationAlignmentGate(teacher)
    student = StudentDriver(
        weights_path=Path(task["weights_path"]),
        cls=str(task["cls"]),
        arch=str(task["arch"]),
        channels=int(task["channels"]),
        blocks=int(task["blocks"]),
        memory=str(task["memory"]),
        device="cpu",
    )

    models_root = Path(task["models_root"])
    mixed_opponents = []
    for opp_name in task["opponent_names"]:
        if opp_name == "tactical_v2":
            mixed_opponents.append(TeacherOpponentDriver(teacher, name="tactical_v2"))
        elif opp_name == "self_student":
            mixed_opponents.append(student)
        else:
            mixed_opponents.append(ONNXOpponentDriver(models_root / opp_name, name=opp_name))

    shard_path = Path(task["shard_path"])
    stats = rollout_iteration(
        student_driver=student,
        gate=gate,
        out_path=shard_path,
        seat_turns=int(task["quota"]),
        k_iter=int(task["k_iter"]),
        offset_stride=0,
        waves=int(task["waves"]),
        matches_per_wave=int(task["mpw"]),
        max_turns=int(task["max_turns"]),
        maps=str(task["maps_str"]),
        seed=int(task["seed"]),
        opponent_drivers=mixed_opponents,
    )
    stats["bucket"] = task["bucket"]
    stats["b_idx"] = int(task["b_idx"])
    stats["shard_path"] = str(shard_path)
    return stats


def rollout_parallel_dagger(
    cfg: Exp100Config,
    buckets: dict[str, list[str]],
    weights_path: Path,
    k_iter: int,
    registry_path: Path,
    models_root: Path,
    out_path: Path,
    opponent_names: tuple[str, ...] = DEFAULT_OPPONENT_NAMES,
) -> tuple[Path, dict[str, Any]]:
    quotas = compute_bucket_quotas(cfg.samples_per_iter)
    shard_dir = out_path.parent / f"{cfg.exp_name}_iter{k_iter}_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    # 若存在 exp100_arb，加入 DAgger 对手池以覆盖仲裁走位分布
    effective_opponents = list(opponent_names)
    if (models_root / "exp100_arb").exists() and "exp100_arb" not in effective_opponents:
        effective_opponents.append("exp100_arb")
    tasks = []
    for b_idx, (b_name, b_quota) in enumerate(quotas):
        tasks.append(
            {
                "b_idx": b_idx,
                "bucket": b_name,
                "quota": b_quota,
                "k_iter": k_iter,
                "weights_path": str(weights_path.resolve()),
                "cls": cfg.weight_class,
                "arch": cfg.arch,
                "channels": cfg.channels,
                "blocks": cfg.blocks,
                "memory": cfg.memory,
                "maps_str": ",".join(buckets[b_name]),
                "waves": min(cfg.waves, max(1, b_quota // 12)),
                "mpw": 4 if cfg.smoke else (8 if b_name == "6p-all" else cfg.matches_per_wave),
                "max_turns": cfg.max_turns,
                "seed": cfg.seed + k_iter * 1009 + b_idx * 131,
                "hill_lead": cfg.hill_lead,
                "opponent_names": effective_opponents,
                "models_root": str(models_root),
                "shard_path": str(shard_dir / f"delta_{k_iter}_{b_idx}_{b_name}.jsonl.gz"),
                "registry_path": str(registry_path),
                "baselines_src": str((_REPO_ROOT / "baselines" / "src").resolve()),
            }
        )

    t0 = time.monotonic()
    print(f"=== 并行 DAgger 第 {k_iter} 轮 ({cfg.samples_per_iter:,} seat-turns, 6 桶混合对手) ===")
    results: list[dict[str, Any]] = []
    n_workers = max(1, min(cfg.rollout_workers, len(tasks)))
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as pool:
        futs = [pool.submit(_dagger_bucket_worker, t) for t in tasks]
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            print(
                f"  [DAgger k={k_iter} 桶 {res['bucket']}] {res['rows']:,} 行 "
                f"歧异率={res.get('disagreement_rate', 0.0):.4f}"
            )

    results.sort(key=lambda r: r["b_idx"])
    ordered_shards = [Path(r["shard_path"]) for r in results]
    merge_info = _merge_bucket_shards(
        ordered_shards,
        out_path,
        extra_header={"kind": "dagger-rollout", "dagger_iteration": k_iter},
    )
    tot_ants = sum(int(r.get("ant_decisions", 0)) for r in results)
    tot_dis = sum(int(r.get("disagreed_ants", 0)) for r in results)
    summary = {
        "iteration": k_iter,
        "rows": merge_info["rows"],
        "episodes_packed": merge_info["episodes_packed"],
        "ant_decisions": tot_ants,
        "disagreed_ants": tot_dis,
        "disagreement_rate": round(tot_dis / max(tot_ants, 1), 4),
        "seconds": round(time.monotonic() - t0, 1),
        "buckets": {r["bucket"]: r["rows"] for r in results},
    }
    out_path.with_suffix("").with_suffix(".stats.json").write_text(json.dumps(summary, indent=2) + "\n")
    return out_path, summary


def run_bc_subprocess(
    cfg: Exp100Config,
    data_path: Path,
    out_dir: Path,
    epochs: int,
    lr: float,
    registry_path: Path,
    init_weights: Path | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "tb_baselines.train.bc",
        "--class",
        cfg.weight_class,
        "--arch",
        cfg.arch,
        "--channels",
        str(cfg.channels),
        "--blocks",
        str(cfg.blocks),
        "--memory",
        cfg.memory,
        "--data",
        str(data_path.resolve()),
        "--epochs",
        str(epochs),
        "--batch",
        str(cfg.batch_size),
        "--lr",
        str(lr),
        "--ema-decay",
        str(cfg.ema_decay),
        "--warmup-frac",
        str(cfg.warmup_frac),
        "--board-balance",
        cfg.board_balance,
        "--workers",
        str(cfg.bc_workers),
        "--seed",
        str(cfg.seed),
        "--out",
        str(out_dir.resolve()),
    ]
    if cfg.augment_d4:
        cmd.append("--augment-d4")
    if init_weights is not None:
        cmd.extend(["--init-weights", str(init_weights.resolve())])

    print(f"启动 BC 子进程 -> {out_dir}")
    subprocess.run(cmd, cwd=str(_REPO_ROOT), env=_subprocess_env(registry_path), check=True)
    best_pt = out_dir / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"BC 子进程未产出检查点: {best_pt}")
    return best_pt


def export_and_check_model(
    cfg: Exp100Config,
    weights_path: Path,
    out_dir: Path,
    method: str,
    registry_path: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    export_cmd = [
        sys.executable,
        "-m",
        "tb_baselines.export",
        "--class",
        cfg.weight_class,
        "--arch",
        cfg.arch,
        "--channels",
        str(cfg.channels),
        "--blocks",
        str(cfg.blocks),
        "--memory",
        cfg.memory,
        "--weights",
        str(weights_path.resolve()),
        "--out",
        str(out_dir.resolve()),
        "--method",
        method,
    ]
    subprocess.run(export_cmd, cwd=str(_REPO_ROOT), env=_subprocess_env(registry_path), check=True)

    model_onnx = out_dir / "model.onnx"
    manifest_json = out_dir / "manifest.json"
    if not model_onnx.exists() or not manifest_json.exists():
        raise FileNotFoundError(f"导出 ONNX/manifest 缺失: {out_dir}")

    cli = resolve_cli()
    chk = subprocess.run(
        [
            cli,
            "check",
            str(model_onnx.resolve()),
            str(manifest_json.resolve()),
            "--json",
            "--memory-flat-bytes",
            str(cfg.memory_flat_bytes),
            "--memory-cell-bytes",
            str(cfg.memory_cell_bytes),
        ],
        cwd=str(_REPO_ROOT),
        env=_subprocess_env(registry_path),
        capture_output=True,
        text=True,
        check=True,
    )
    said = json.loads(chk.stdout)
    (out_dir / "check_memory_verdict.json").write_text(json.dumps(said, indent=2) + "\n", encoding="utf-8")

    if not said.get("ok"):
        raise AssertionError(f"tinybrains check 拒绝了模型 {out_dir}: {said.get('reason')}")
    if said.get("engine_digest") != EXPECTED_DIGEST:
        raise AssertionError(f"引擎摘要不匹配: 期望 {EXPECTED_DIGEST}，实际 {said.get('engine_digest')}")
    size_bytes = int(said.get("size_metric_bytes", 0))
    if size_bytes > 131_072:
        raise AssertionError(f"S'={size_bytes} 字节超出 Micro 128 KiB 上限")
    mem_info = said.get("memory") or {}
    if mem_info.get("verdict"):
        raise AssertionError(f"记忆准入裁决未通过: {mem_info.get('verdict')} -- {mem_info.get('reason')}")
    rt_failed = int((mem_info.get("round_trip") or {}).get("failed", 0))
    if rt_failed != 0:
        raise AssertionError(f"记忆链式往返测试存在 {rt_failed} 次失败")
    print(
        f"导出校验通过 -> {out_dir}: S'={size_bytes:,}B, "
        f"round_trip.failed={rt_failed}, infer_us_max={said.get('infer_us_max')}"
    )
    return said


def run_ppo_stage(
    cfg: Exp100Config,
    init_weights: Path,
    proc_dir: Path,
    models_root: Path,
    registry_path: Path,
) -> Path:
    ppo_run = cfg.work_root / "runs" / cfg.ppo_exp_name
    ppo_model_dir = cfg.work_root / "models" / cfg.ppo_exp_name
    ppo_cmd = [
        sys.executable,
        "-m",
        "tb_baselines.train.mappo",
        "--class",
        cfg.weight_class,
        "--arch",
        cfg.arch,
        "--channels",
        str(cfg.channels),
        "--blocks",
        str(cfg.blocks),
        "--memory",
        cfg.memory,
        "--init",
        str(init_weights.resolve()),
        "--anchor-weights",
        str(init_weights.resolve()),
        "--separate-critic",
        "--critic-warmup-iters",
        str(cfg.ppo_critic_warmup),
        "--kl-coef",
        str(cfg.ppo_kl_coef),
        "--target-kl",
        str(cfg.ppo_target_kl),
        "--board-balance",
        cfg.board_balance,
        "--maps",
        str(proc_dir.resolve()),
        "--opponents",
        # 若存在 exp100_arb，加入 MAPPO 联赛对手池
        "anchor,exp100_arb,exp085_fix,exp033,tactical_v2" if (models_root / "exp100_arb").exists() else "anchor,exp085_fix,exp033,tactical_v2",
        "--models-dir",
        str(models_root.resolve()),
        "--iters",
        str(cfg.ppo_iters),
        "--rollout",
        str(cfg.ppo_rollout),
        "--waves",
        str(cfg.ppo_waves),
        "--matches-per-wave",
        str(cfg.ppo_matches_per_wave),
        "--max-turns",
        str(cfg.max_turns),
        "--lr",
        str(cfg.ppo_lr),
        "--critic-lr",
        str(cfg.ppo_critic_lr),
        "--seed",
        str(cfg.seed),
        "--out",
        str(ppo_run.resolve()),
    ]
    print(f"\n=== 启动 EXP-101 防遗忘 MAPPO 微调阶段 ({cfg.ppo_critic_warmup} warmup + {cfg.ppo_iters} PPO iters) ===")
    subprocess.run(ppo_cmd, cwd=str(_REPO_ROOT), env=_subprocess_env(registry_path), check=True)
    ppo_best = ppo_run / "best.pt"
    export_and_check_model(
        cfg,
        ppo_best,
        ppo_model_dir,
        method=f"{cfg.ppo_exp_name}: separate-critic KL-anchored MAPPO from {cfg.exp_name}",
        registry_path=registry_path,
    )
    return ppo_model_dir


def run_pipeline(cfg: Exp100Config) -> dict[str, Any]:
    from tb_baselines.dagger import DatasetAggregator

    ctx = resolve_runtime_context(cfg)
    registry_path = ctx["registry_path"]
    exclude_boards = ctx["exclude_boards"]
    models_root = ctx["models_root"]

    buckets, proc_dir = build_stratified_map_buckets(cfg, exclude_boards, registry_path)
    data_dir = cfg.work_root / "data"
    runs_dir = cfg.work_root / "runs" / cfg.exp_name
    models_out = cfg.work_root / "models" / cfg.exp_name
    data_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    d0_path = data_dir / f"{cfg.exp_name}_d0.jsonl.gz"
    collect_stratified_d0(cfg, buckets, registry_path, d0_path)

    pretrain_run = runs_dir / "pretrain"
    if cfg.resume and (pretrain_run / "history.json").exists() and (pretrain_run / "best.pt").exists():
        print(f"断点复用已完成 pretrain 检查点: {pretrain_run / 'best.pt'}")
        current_weights = pretrain_run / "best.pt"
    else:
        current_weights = run_bc_subprocess(
            cfg,
            data_path=d0_path,
            out_dir=pretrain_run,
            epochs=cfg.pretrain_epochs,
            lr=cfg.lr,
            registry_path=registry_path,
        )

    deltas: list[Path] = []
    agg_path = d0_path
    iter_summaries: list[dict[str, Any]] = []
    aggregator = DatasetAggregator()

    for k in range(cfg.start_iter, cfg.end_iter + 1):
        delta_path = data_dir / f"{cfg.exp_name}_iter{k}.jsonl.gz"
        delta_stats_path = delta_path.with_suffix("").with_suffix(".stats.json")
        if cfg.resume and delta_path.exists() and delta_stats_path.exists():
            print(f"断点复用已完成 DAgger 第 {k} 轮采集数据: {delta_path}")
            k_stats = json.loads(delta_stats_path.read_text(encoding="utf-8"))
        else:
            _, k_stats = rollout_parallel_dagger(
                cfg,
                buckets=buckets,
                weights_path=current_weights,
                k_iter=k,
                registry_path=registry_path,
                models_root=models_root,
                out_path=delta_path,
            )
        deltas.append(delta_path)
        agg_path = data_dir / f"{cfg.exp_name}_agg_k{k}.jsonl.gz"
        agg_stats_path = agg_path.with_suffix("").with_suffix(".stats.json")
        if cfg.resume and agg_path.exists() and agg_stats_path.exists():
            print(f"断点复用已完成 DAgger 第 {k} 轮聚合数据集: {agg_path}")
        else:
            aggregator.merge([d0_path, *deltas], out=agg_path, iteration=k, stats_extra=k_stats)

        is_final = k == cfg.end_iter
        k_epochs = cfg.final_epochs if is_final else cfg.dagger_epochs
        k_lr = cfg.final_lr if is_final else cfg.dagger_lr
        k_out = runs_dir / f"k{k}"
        if cfg.resume and (k_out / "history.json").exists() and (k_out / "best.pt").exists():
            print(f"断点复用已完成 DAgger 第 {k} 轮 BC 检查点: {k_out / 'best.pt'}")
            current_weights = k_out / "best.pt"
        else:
            current_weights = run_bc_subprocess(
                cfg,
                data_path=agg_path,
                out_dir=k_out,
                epochs=k_epochs,
                lr=k_lr,
                registry_path=registry_path,
                init_weights=current_weights,
            )
        iter_summaries.append({"k": k, "rollout": k_stats, "weights": str(current_weights)})

    exp100_verdict = export_and_check_model(
        cfg,
        current_weights,
        models_out,
        method=f"{cfg.exp_name}: {cfg.arch}({cfg.channels},{cfg.blocks}) + {cfg.memory} D4-DAgger",
        registry_path=registry_path,
    )

    ppo_model_dir: Path | None = None
    if cfg.run_ppo:
        ppo_model_dir = run_ppo_stage(cfg, current_weights, proc_dir, models_root, registry_path)

    report_doc = {
        "exp_name": cfg.exp_name,
        "smoke": cfg.smoke,
        "exp100_model_dir": str(models_out),
        "exp100_verdict": exp100_verdict,
        "ppo_model_dir": str(ppo_model_dir) if ppo_model_dir is not None else None,
        "iterations": iter_summaries,
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
    }
    (runs_dir / "pipeline_summary.json").write_text(json.dumps(report_doc, indent=2) + "\n", encoding="utf-8")
    return report_doc


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="EXP-100 / EXP-101 端到端并行训练与准入校验管线")
    p.add_argument("--smoke", action="store_true", help="快速 CPU 端到端冒烟验证模式")
    p.add_argument("--run-ppo", action="store_true", help="完成后衔接执行 EXP-101 防遗忘 MAPPO 微调")
    p.add_argument("--resume", action="store_true", help="断点续跑：复用已完成的 pretrain/DAgger/BC 阶段产物")
    p.add_argument("--work-root", "--out-root", dest="work_root", type=Path, default=None, help="工作产出根目录（含 data/runs/models）")
    p.add_argument("--exclude-boards", type=Path, default=None)
    p.add_argument("--models-root", type=Path, default=None)
    p.add_argument("--d0-samples", type=int, default=None)
    p.add_argument("--samples-per-iter", type=int, default=None)
    p.add_argument("--end-iter", type=int, default=None)
    p.add_argument("--ppo-iters", type=int, default=None)
    p.add_argument("--bc-workers", type=int, default=None)
    p.add_argument("--rollout-workers", type=int, default=None)
    p.add_argument("--seed", type=int, default=20261224)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.smoke:
        default_root = _REPO_ROOT / "runs" / "exp100_smoke"
        cfg = Exp100Config(
            exp_name="exp100_smoke",
            ppo_exp_name="exp101_smoke",
            end_iter=args.end_iter or 1,
            d0_samples=args.d0_samples or 120,
            samples_per_iter=args.samples_per_iter or 80,
            pretrain_epochs=1,
            dagger_epochs=1,
            final_epochs=1,
            batch_size=32,
            bc_workers=args.bc_workers if args.bc_workers is not None else 0,
            rollout_workers=args.rollout_workers if args.rollout_workers is not None else 2,
            waves=1,
            matches_per_wave=2,
            max_turns=60,
            ppo_iters=args.ppo_iters or 2,
            ppo_critic_warmup=1,
            ppo_rollout=8,
            ppo_waves=1,
            ppo_matches_per_wave=2,
            run_ppo=bool(args.run_ppo),
            resume=bool(args.resume),
            smoke=True,
            seed=args.seed,
            work_root=args.work_root or default_root,
            exclude_boards=args.exclude_boards,
            models_root=args.models_root,
        )
    else:
        cfg = Exp100Config(
            end_iter=args.end_iter or 4,
            d0_samples=args.d0_samples or 250_000,
            samples_per_iter=args.samples_per_iter or 100_000,
            bc_workers=args.bc_workers if args.bc_workers is not None else 0,
            rollout_workers=args.rollout_workers if args.rollout_workers is not None else 6,
            ppo_iters=args.ppo_iters or 30,
            run_ppo=bool(args.run_ppo),
            resume=bool(args.resume),
            seed=args.seed,
            work_root=args.work_root or _REPO_ROOT,
            exclude_boards=args.exclude_boards,
            models_root=args.models_root,
        )
    summary = run_pipeline(cfg)
    print(json.dumps({"exp_name": summary["exp_name"], "smoke": summary["smoke"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
