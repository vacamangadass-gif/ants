# 4090 远端 GPU 调度、DepthBridge 安全暂停/恢复与本地 flock 串行队列工具

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import time
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
CLUSTER_LOCKS_DIR = ROOT / "runs" / "cluster_locks"
CLUSTER_TMP_DIR = CLUSTER_LOCKS_DIR / "tmp"
FUSION_TMP_DIR = ROOT / "runs" / "fusion_gate" / "tmp"
PAUSE_STATE_FILE = CLUSTER_LOCKS_DIR / "depthbridge_pause_state.json"
LOCAL_GPU_LOCK_FILE = CLUSTER_LOCKS_DIR / "local_gpu.lock"

REMOTE_ANTS_ROOT = "/home/nanfeng/hong_project/ants"
REMOTE_TINYBRAINS_BIN = f"{REMOTE_ANTS_ROOT}/bin/tinybrains"
REMOTE_VENV_DIR = f"{REMOTE_ANTS_ROOT}/baselines/.venv"
REMOTE_UV_BIN = "/home/nanfeng/.local/bin/uv"
LOCAL_TINYBRAINS_BIN = Path("/home/linuxbrew/.linuxbrew/Cellar/tinybrains/0.5.0/bin/tinybrains")

DEPTHBRIDGE_RUN_DIR = "/home/nanfeng/hong_project/DepthBridge/runs/cpt-5b-seed42"
DEPTHBRIDGE_PYTHON = "/home/nanfeng/hong_project/DepthBridge/.venv/bin/python3"
DEPTHBRIDGE_LAUNCHER_DIR = f"{DEPTHBRIDGE_RUN_DIR}/launcher"
DEPTHBRIDGE_PROGRESS_SCRIPT = f"{DEPTHBRIDGE_LAUNCHER_DIR}/progress.py"
DEPTHBRIDGE_RUN_SCRIPT = f"{DEPTHBRIDGE_LAUNCHER_DIR}/run.sh"
DEPTHBRIDGE_DRIVER_PID_FILE = f"{DEPTHBRIDGE_RUN_DIR}/driver.pid"
DEPTHBRIDGE_DRIVER_LOG_FILE = f"{DEPTHBRIDGE_RUN_DIR}/driver.log"

PROTECTED_PROCESS_KEYWORDS: tuple[str, ...] = ("weather", "VLLM", "Xorg", "gnome-shell")
ALLOWED_PAUSE_STAGES: tuple[str, ...] = ("baseline",)

REMOTE_VRAM_LIMIT_MB = 40_000
REMOTE_RAM_LIMIT_MB = 78_000
REMOTE_CONCURRENT_MIN = 4
REMOTE_CONCURRENT_MAX = 6

LOCAL_MAX_BATCH_SIZE = 64
LOCAL_REQUIRED_BC_WORKERS = 0
LOCAL_ALLOC_CONF = "expandable_segments:True"

HISTORICAL_PROTECTED_MODELS: tuple[str, ...] = (
    "exp100",
    "exp100_arb",
    "exp100_cal",
    "exp101",
    "exp101_b6",
    "exp101_cal",
    "exp085",
    "exp085_fix",
)
HISTORICAL_PROTECTED_RUNS: tuple[str, ...] = ("exp100", "exp101")

SYNC_UP_PATHS: tuple[str, ...] = (
    "baselines/",
    "tools/",
    "benchmarks/",
    "build.sh",
    "AGENTS.md",
    ".agents/",
    "dist/",
    "maps/",
    "models/",
    "data/proc_maps_60/",
    "data/exp100_agg_k4.jsonl.gz",
    "runs/eval_repro_audit/live_season_maps/",
)

MISSING = "缺失"
TAILSCALE_AUTH_RE = re.compile(r"https://login\.tailscale\.com/\S+")


@dataclass(frozen=True)
class SshEndpoint:
    name: str
    target: str
    bind_ip: str | None = None
    identity_file: str | None = None
    identities_only: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "target": self.target,
            "bind_ip": self.bind_ip,
            "identity_file": self.identity_file,
            "identities_only": self.identities_only,
        }


DEFAULT_ENDPOINTS: tuple[SshEndpoint, ...] = (
    SshEndpoint(
        name="lan",
        target="nanfeng@10.157.195.174",
        bind_ip=None,
        identity_file="/home/host/.ssh/id_ed25519",
        identities_only=True,
    ),
    SshEndpoint(name="tailscale", target="nanfeng@100.95.201.64", bind_ip=None),
)


@dataclass(frozen=True)
class SshProbeResult:
    name: str
    target: str
    bind_ip: str | None
    reachable: bool
    auth_locked: bool
    reason: str
    auth_url: str
    returncode: int | str
    command: list[str]
    raw_output: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SshLockedError(RuntimeError):
    """当 4090 SSH 端口处于未解锁或认证锁定状态时立即中止远端操作。"""


@dataclass(frozen=True)
class GpuJobSpec:
    job_id: str
    command: list[str]
    est_vram_mb: int
    est_ram_mb: int
    log_path: Path
    env: dict[str, str] = field(default_factory=dict)
    cwd: Path | None = None
    batch_size: int | None = None
    bc_workers: int | None = None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, payload: dict[str, Any], tmp_dir: Path | None = None) -> None:
    """原子写入 JSON 文件，临时文件严格位于工作区锁定临时目录内。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = tmp_dir or CLUSTER_TMP_DIR
    scratch.mkdir(parents=True, exist_ok=True)
    tmp_file = scratch / f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp"
    tmp_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_file, path)


def build_ssh_base_cmd(endpoint: SshEndpoint, connect_timeout: int = 5) -> list[str]:
    """构造非交互 SSH 基础命令，严格禁止跳过或绕过认证机制。"""
    cmd = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={int(connect_timeout)}",
        "-o",
        "NumberOfPasswordPrompts=0",
        "-o",
        "StrictHostKeyChecking=accept-new",
    ]
    if endpoint.identity_file:
        cmd.extend(["-i", endpoint.identity_file])
    if endpoint.identities_only:
        cmd.extend(["-o", "IdentitiesOnly=yes"])
    if endpoint.bind_ip:
        cmd.extend(["-b", endpoint.bind_ip])
    cmd.append(endpoint.target)
    return cmd


def probe_ssh_endpoint(endpoint: SshEndpoint, connect_timeout: int = 5) -> SshProbeResult:
    """在不绕过任何认证的前提下检测 4090 SSH 端点连通性与锁定状态。"""
    base_cmd = build_ssh_base_cmd(endpoint, connect_timeout=connect_timeout)
    full_cmd = [*base_cmd, "echo", "__SSH_OK__"]
    timeout_s = max(2, int(connect_timeout)) + 3
    try:
        proc = subprocess.run(
            full_cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            stdin=subprocess.DEVNULL,
        )
        combined = f"{proc.stdout or ''}\n{proc.stderr or ''}".strip()
        if proc.returncode == 0 and "__SSH_OK__" in (proc.stdout or ""):
            return SshProbeResult(
                name=endpoint.name,
                target=endpoint.target,
                bind_ip=endpoint.bind_ip,
                reachable=True,
                auth_locked=False,
                reason="reachable",
                auth_url=MISSING,
                returncode=0,
                command=full_cmd,
                raw_output=combined,
            )
        m_url = TAILSCALE_AUTH_RE.search(combined)
        auth_url = m_url.group(0) if m_url else MISSING
        if m_url or "Tailscale SSH requires an additional check" in combined:
            reason = "tailscale_auth_required"
            locked = True
        elif "Permission denied" in combined or proc.returncode == 255:
            reason = "permission_denied"
            locked = True
        else:
            reason = f"ssh_failed_rc_{proc.returncode}"
            locked = True
        return SshProbeResult(
            name=endpoint.name,
            target=endpoint.target,
            bind_ip=endpoint.bind_ip,
            reachable=False,
            auth_locked=locked,
            reason=reason,
            auth_url=auth_url,
            returncode=proc.returncode,
            command=full_cmd,
            raw_output=combined,
        )
    except subprocess.TimeoutExpired as exc:
        out_b = exc.stdout if isinstance(exc.stdout, (bytes, bytearray)) else (exc.stdout or "").encode("utf-8")
        err_b = exc.stderr if isinstance(exc.stderr, (bytes, bytearray)) else (exc.stderr or "").encode("utf-8")
        combined = f"{out_b.decode('utf-8', errors='replace')}\n{err_b.decode('utf-8', errors='replace')}".strip()
        m_url = TAILSCALE_AUTH_RE.search(combined)
        auth_url = m_url.group(0) if m_url else MISSING
        reason = "tailscale_auth_required" if m_url else "ssh_timeout"
        return SshProbeResult(
            name=endpoint.name,
            target=endpoint.target,
            bind_ip=endpoint.bind_ip,
            reachable=False,
            auth_locked=True,
            reason=reason,
            auth_url=auth_url,
            returncode=MISSING,
            command=full_cmd,
            raw_output=combined,
        )


def probe_all_endpoints(
    endpoints: tuple[SshEndpoint, ...] | list[SshEndpoint] = DEFAULT_ENDPOINTS,
    connect_timeout: int = 5,
) -> list[SshProbeResult]:
    return [probe_ssh_endpoint(ep, connect_timeout=connect_timeout) for ep in endpoints]


def select_active_endpoint(
    endpoints: tuple[SshEndpoint, ...] | list[SshEndpoint] = DEFAULT_ENDPOINTS,
    connect_timeout: int = 5,
) -> tuple[SshEndpoint, list[SshProbeResult]]:
    probes = probe_all_endpoints(endpoints=endpoints, connect_timeout=connect_timeout)
    for ep, res in zip(endpoints, probes):
        if res.reachable:
            return ep, probes
    details = "; ".join(f"{r.name}({r.target}): {r.reason}" for r in probes)
    raise SshLockedError(f"4090 SSH 当前全部未解锁或不可达，严禁跳过认证: {details}")


def _run_ssh_command(
    endpoint: SshEndpoint,
    remote_cmd: str,
    timeout_s: int = 30,
    connect_timeout: int = 5,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    cmd = [*build_ssh_base_cmd(endpoint, connect_timeout=connect_timeout), remote_cmd]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        stdin=subprocess.DEVNULL,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"远端 SSH 命令失败 ({endpoint.target}, rc={proc.returncode}): {remote_cmd}\n"
            f"stdout={proc.stdout}\nstderr={proc.stderr}"
        )
    return proc


def _to_int_or_missing(raw: str) -> int | str:
    txt = raw.strip()
    if not txt or txt.upper() in ("N/A", "[N/A]", "NONE", "NULL"):
        return MISSING
    return int(float(txt))


def parse_nvidia_smi_gpus(raw: str) -> list[dict[str, Any]]:
    """解析 `nvidia-smi --query-gpu=... --format=csv,noheader,nounits` 输出。"""
    gpus: list[dict[str, Any]] = []
    for line in raw.splitlines():
        s = line.strip()
        if not s:
            continue
        parts = [p.strip() for p in s.split(",")]
        if len(parts) < 6:
            continue
        gpus.append(
            {
                "index": _to_int_or_missing(parts[0]),
                "name": parts[1] or MISSING,
                "memory_total_mb": _to_int_or_missing(parts[2]),
                "memory_used_mb": _to_int_or_missing(parts[3]),
                "memory_free_mb": _to_int_or_missing(parts[4]),
                "utilization_gpu_pct": _to_int_or_missing(parts[5]),
            }
        )
    return gpus


def parse_nvidia_smi_apps(raw: str) -> list[dict[str, Any]]:
    """解析 `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits`。"""
    apps: list[dict[str, Any]] = []
    for line in raw.splitlines():
        s = line.strip()
        if not s:
            continue
        parts = [p.strip() for p in s.split(",")]
        if len(parts) < 3:
            continue
        apps.append(
            {
                "pid": _to_int_or_missing(parts[0]),
                "process_name": parts[1] or MISSING,
                "used_memory_mb": _to_int_or_missing(parts[2]),
            }
        )
    return apps


def parse_free_output(raw_human: str, raw_mb: str | None = None) -> dict[str, Any]:
    """解析 `free -h` 与可选 `free -m` 内存输出，缺失项统一记录为 `"缺失"`。"""
    out: dict[str, Any] = {
        "mem_total_h": MISSING,
        "mem_used_h": MISSING,
        "mem_free_h": MISSING,
        "mem_available_h": MISSING,
        "mem_total_mb": MISSING,
        "mem_used_mb": MISSING,
        "mem_available_mb": MISSING,
    }
    for line in raw_human.splitlines():
        parts = line.split()
        if len(parts) >= 7 and (parts[0].startswith("Mem:") or parts[0].startswith("内存")):
            out["mem_total_h"] = parts[1]
            out["mem_used_h"] = parts[2]
            out["mem_free_h"] = parts[3]
            out["mem_available_h"] = parts[6]
            break
    if raw_mb:
        for line in raw_mb.splitlines():
            parts = line.split()
            if len(parts) >= 7 and (parts[0].startswith("Mem:") or parts[0].startswith("内存")):
                out["mem_total_mb"] = _to_int_or_missing(parts[1])
                out["mem_used_mb"] = _to_int_or_missing(parts[2])
                out["mem_available_mb"] = _to_int_or_missing(parts[6])
                break
    return out


def parse_df_output(raw: str) -> list[dict[str, Any]]:
    """解析 `df -h` 磁盘空间输出。"""
    rows: list[dict[str, Any]] = []
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if len(lines) <= 1:
        return rows
    for ln in lines[1:]:
        parts = ln.split()
        if len(parts) < 6:
            continue
        rows.append(
            {
                "filesystem": parts[0],
                "size": parts[1],
                "used": parts[2],
                "avail": parts[3],
                "use_pct": parts[4],
                "mounted_on": parts[5],
            }
        )
    return rows


def parse_depthbridge_progress(raw: str) -> dict[str, Any]:
    """解析 DepthBridge `progress.py --once` 的状态输出。"""
    text = raw.strip()
    if not text:
        return {
            "parsed": False,
            "stage": MISSING,
            "step": MISSING,
            "status": MISSING,
            "latest_checkpoint_path": MISSING,
            "raw_text": "",
        }
    if text.startswith("{"):
        doc = json.loads(text)
        ckpt = (
            doc.get("latest_checkpoint_path")
            or doc.get("latest_checkpoint")
            or doc.get("checkpoint")
            or doc.get("ckpt_path")
            or MISSING
        )
        return {
            "parsed": True,
            "stage": doc.get("stage", MISSING),
            "step": doc.get("step", doc.get("global_step", MISSING)),
            "status": doc.get("status", doc.get("state", MISSING)),
            "latest_checkpoint_path": ckpt,
            "raw_text": text,
        }

    stage = MISSING
    step: int | str = MISSING
    status = MISSING
    ckpt_path = MISSING
    progress_pct: float | str = MISSING
    tokens_done: int | str = MISSING
    tokens_total: int | str = MISSING
    reported_driver_pid: int | str = MISSING
    reported_child_pid: int | str = MISSING

    # 先识别 DepthBridge 中文进度输出格式（如 `阶段  训练 Baseline`）
    m_cn_stage = re.search(r"^\s*阶段\s+(.+?)\s*$", text, re.MULTILINE)
    if m_cn_stage:
        raw_stage = m_cn_stage.group(1).strip()
        low_stage = raw_stage.lower()
        if "dca" in low_stage:
            stage = "dca"
        elif "baseline" in low_stage:
            stage = "baseline"
        else:
            stage = raw_stage

    m_drv = re.search(r"主进程\s+PID\s+(\d+)", text)
    if m_drv:
        reported_driver_pid = int(m_drv.group(1))
    m_chd = re.search(r"子进程\s+PID\s+(\d+)", text)
    if m_chd:
        reported_child_pid = int(m_chd.group(1))
        status = "running"

    if stage != MISSING:
        stage_pat = re.escape(stage)
        m_tok = re.search(
            rf"{stage_pat}.*?(\d+(?:\.\d+)?)%\s+([\d,]+)\s*/\s*([\d,]+)\s*token",
            text,
            re.IGNORECASE,
        )
        if m_tok:
            progress_pct = float(m_tok.group(1))
            tokens_done = int(m_tok.group(2).replace(",", ""))
            tokens_total = int(m_tok.group(3).replace(",", ""))

    for line in text.splitlines():
        m_kv = re.match(r"^\s*([A-Za-z0-9_.\- ]+?)\s*[:=]\s*(.+?)\s*$", line)
        if m_kv:
            k = m_kv.group(1).strip().lower().replace(" ", "_")
            v = m_kv.group(2).strip()
            if k in ("stage", "phase", "run_stage") and stage == MISSING:
                stage = v
            elif k in ("step", "global_step", "iter", "iteration") and step == MISSING:
                step = _to_int_or_missing(v.split("/")[0])
            elif k in ("status", "state") and status == MISSING:
                status = v
            elif k in ("latest_checkpoint", "latest_checkpoint_path", "checkpoint", "ckpt", "ckpt_path") and ckpt_path == MISSING:
                ckpt_path = v
        if ckpt_path == MISSING:
            m_ckpt = re.search(r"(/home/\S+?(?:checkpoint|ckpt|step|iter)\S*)", line)
            if m_ckpt:
                ckpt_path = m_ckpt.group(1).rstrip(",;)")
    parsed = any(x != MISSING for x in (stage, step, status, ckpt_path, progress_pct))
    return {
        "parsed": parsed,
        "stage": stage,
        "step": step,
        "status": status,
        "progress_pct": progress_pct,
        "tokens_done": tokens_done,
        "tokens_total": tokens_total,
        "reported_driver_pid": reported_driver_pid,
        "reported_child_pid": reported_child_pid,
        "latest_checkpoint_path": ckpt_path,
        "raw_text": text,
    }


def _parse_pgrep_pids(raw: str) -> list[dict[str, Any]]:
    procs: list[dict[str, Any]] = []
    for line in raw.splitlines():
        s = line.strip()
        if not s:
            continue
        parts = s.split(maxsplit=1)
        if not parts[0].isdigit():
            continue
        cmd = parts[1] if len(parts) > 1 else MISSING
        if "pgrep" in cmd:
            continue
        procs.append({"pid": int(parts[0]), "cmd": cmd})
    return procs


def _parse_tmux_sessions(raw: str) -> list[str]:
    sessions: list[str] = []
    for line in raw.splitlines():
        s = line.strip()
        if not s or "no server running" in s or "error connecting" in s:
            continue
        sessions.append(s.split(":", 1)[0].strip())
    return sessions


def inspect_4090_state(endpoint: SshEndpoint, connect_timeout: int = 5) -> dict[str, Any]:
    """巡检 4090 GPU 显存、系统内存、磁盘与 DepthBridge 运行及检查点状态。"""
    probe = probe_ssh_endpoint(endpoint, connect_timeout=connect_timeout)
    if not probe.reachable:
        raise SshLockedError(
            f"4090 节点 {endpoint.target} 未解锁或不可达 ({probe.reason}, auth_url={probe.auth_url})"
        )

    gpu_csv = _run_ssh_command(
        endpoint,
        "nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits",
        connect_timeout=connect_timeout,
    ).stdout
    apps_csv = _run_ssh_command(
        endpoint,
        "nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits",
        connect_timeout=connect_timeout,
    ).stdout
    free_h = _run_ssh_command(endpoint, "free -h", connect_timeout=connect_timeout).stdout
    free_m = _run_ssh_command(endpoint, "free -m", connect_timeout=connect_timeout).stdout
    df_h = _run_ssh_command(endpoint, "df -h /home/nanfeng/hong_project", connect_timeout=connect_timeout).stdout
    prog_proc = _run_ssh_command(
        endpoint,
        f"{shlex.quote(DEPTHBRIDGE_PYTHON)} {shlex.quote(DEPTHBRIDGE_PROGRESS_SCRIPT)} --once",
        connect_timeout=connect_timeout,
        check=False,
    )
    tmux_proc = _run_ssh_command(endpoint, "tmux ls 2>&1 || true", connect_timeout=connect_timeout, check=False)
    driver_pid_proc = _run_ssh_command(
        endpoint,
        f"cat {shlex.quote(DEPTHBRIDGE_DRIVER_PID_FILE)} 2>/dev/null || true",
        connect_timeout=connect_timeout,
        check=False,
    )
    driver_pid_str = driver_pid_proc.stdout.strip()
    driver_pid: int | str = int(driver_pid_str) if driver_pid_str.isdigit() else MISSING
    if isinstance(driver_pid, int):
        pgrep_proc = _run_ssh_command(
            endpoint,
            f"ps -o pid=,args= -p {driver_pid} --ppid {driver_pid} 2>/dev/null || true",
            connect_timeout=connect_timeout,
            check=False,
        )
    else:
        pgrep_proc = _run_ssh_command(
            endpoint,
            "pgrep -af 'DepthBridge/runs/cpt-5b-seed42' || true",
            connect_timeout=connect_timeout,
            check=False,
        )

    progress_info = parse_depthbridge_progress(prog_proc.stdout)
    progress_info["returncode"] = prog_proc.returncode
    progress_info["stderr"] = prog_proc.stderr.strip() or MISSING
    stage_val = str(progress_info.get("stage", MISSING))
    ls_ckpt_cmd = (
        f"ls -dt {shlex.quote(DEPTHBRIDGE_RUN_DIR)}/{shlex.quote(stage_val)}/checkpoint-[0-9]* 2>/dev/null | head -n 5 || true"
        if stage_val != MISSING
        else f"ls -dt {shlex.quote(DEPTHBRIDGE_RUN_DIR)}/*/checkpoint-[0-9]* 2>/dev/null | head -n 5 || true"
    )
    ls_ckpt_proc = _run_ssh_command(endpoint, ls_ckpt_cmd, connect_timeout=connect_timeout, check=False)
    ckpt_candidates = [ln.strip() for ln in ls_ckpt_proc.stdout.splitlines() if ln.strip()]
    if progress_info.get("latest_checkpoint_path") == MISSING and ckpt_candidates:
        progress_info["latest_checkpoint_path"] = ckpt_candidates[0]
    if progress_info.get("step") == MISSING and progress_info.get("latest_checkpoint_path") != MISSING:
        m_step = re.search(r"checkpoint-(\d+)$", str(progress_info["latest_checkpoint_path"]))
        if m_step:
            progress_info["step"] = int(m_step.group(1))

    return {
        "inspected_at": _utc_now_iso(),
        "endpoint": endpoint.to_dict(),
        "gpus": parse_nvidia_smi_gpus(gpu_csv),
        "gpu_apps": parse_nvidia_smi_apps(apps_csv),
        "memory": parse_free_output(free_h, raw_mb=free_m),
        "disk": parse_df_output(df_h),
        "depthbridge": {
            "driver_pid": driver_pid,
            "progress": progress_info,
            "checkpoint_candidates": ckpt_candidates,
            "tmux_sessions": _parse_tmux_sessions(tmux_proc.stdout),
            "processes": _parse_pgrep_pids(pgrep_proc.stdout),
        },
    }


def verify_local_checkpoint_dir_intact(
    ckpt_dir: Path,
    required_patterns: tuple[str, ...] = (),
) -> tuple[bool, dict[str, Any]]:
    """校验本地检查点目录结构完整性：目录非空、无零字节文件或临时残片标记。"""
    if not ckpt_dir.exists() or not ckpt_dir.is_dir():
        return False, {"exists": False, "file_count": 0, "total_bytes": 0, "issues": ["checkpoint_dir_missing"]}

    files = [p for p in ckpt_dir.rglob("*") if p.is_file()]
    if not files:
        return False, {"exists": True, "file_count": 0, "total_bytes": 0, "issues": ["checkpoint_dir_empty"]}

    issues: list[str] = []
    total_bytes = 0
    zero_files: list[str] = []
    temp_markers: list[str] = []
    rel_names: list[str] = []
    for f in sorted(files):
        rel = str(f.relative_to(ckpt_dir))
        rel_names.append(rel)
        sz = f.stat().st_size
        total_bytes += sz
        if sz == 0:
            zero_files.append(rel)
        if f.name.endswith((".tmp", ".partial", ".incomplete")) or ".tmp." in f.name:
            temp_markers.append(rel)

    if zero_files:
        issues.append(f"zero_byte_files:{','.join(zero_files[:5])}")
    if temp_markers:
        issues.append(f"incomplete_markers:{','.join(temp_markers[:5])}")
    for pat in required_patterns:
        if not any(pat in rn for rn in rel_names):
            issues.append(f"missing_required:{pat}")

    return len(issues) == 0, {
        "exists": True,
        "file_count": len(files),
        "total_bytes": total_bytes,
        "zero_byte_files": zero_files,
        "temp_markers": temp_markers,
        "issues": issues,
    }


def _inspect_remote_checkpoint_dir(endpoint: SshEndpoint, ckpt_path: str, connect_timeout: int = 5) -> dict[str, Any]:
    if not ckpt_path or ckpt_path == MISSING:
        return {"exists": False, "file_count": 0, "total_bytes": 0, "issues": ["checkpoint_path_missing"]}
    py_snippet = (
        "import json, pathlib, sys; "
        "p = pathlib.Path(sys.argv[1]); "
        "ok = p.exists() and p.is_dir(); "
        "files = [f for f in p.rglob('*') if f.is_file()] if ok else []; "
        "zero = [str(f.relative_to(p)) for f in files if f.stat().st_size == 0]; "
        "tmp = [str(f.relative_to(p)) for f in files if f.name.endswith(('.tmp','.partial','.incomplete'))]; "
        "tot = sum(f.stat().st_size for f in files); "
        "print(json.dumps({'exists': ok, 'file_count': len(files), 'total_bytes': tot, 'zero_byte_files': zero, 'temp_markers': tmp}))"
    )
    proc = _run_ssh_command(
        endpoint,
        f"python3 -c {shlex.quote(py_snippet)} {shlex.quote(ckpt_path)}",
        connect_timeout=connect_timeout,
        check=True,
    )
    info = json.loads(proc.stdout.strip())
    issues: list[str] = []
    if not info.get("exists"):
        issues.append("checkpoint_dir_missing")
    elif int(info.get("file_count", 0)) == 0 or int(info.get("total_bytes", 0)) == 0:
        issues.append("checkpoint_dir_empty")
    if info.get("zero_byte_files"):
        issues.append("zero_byte_files")
    if info.get("temp_markers"):
        issues.append("incomplete_markers")
    info["issues"] = issues
    return info


def verify_depthbridge_resumable(
    inspect_result: dict[str, Any],
    ckpt_check: dict[str, Any],
    allowed_stages: tuple[str, ...] = ALLOWED_PAUSE_STAGES,
) -> tuple[bool, list[str]]:
    """在发送暂停信号前核验 DepthBridge 是否处于确定可安全恢复的状态，严格隔离非目标进程。"""
    issues: list[str] = []
    db = inspect_result.get("depthbridge") or {}
    prog = db.get("progress") or {}

    if int(prog.get("returncode", -1)) != 0:
        issues.append(f"progress_nonzero_exit:{prog.get('returncode')}")
    if not prog.get("parsed"):
        issues.append("progress_unparsed")
    stage = str(prog.get("stage", MISSING))
    if stage == MISSING or stage not in allowed_stages:
        issues.append(f"unsafe_or_unexpected_stage:{stage}")
    ckpt_path = str(prog.get("latest_checkpoint_path", MISSING))
    if ckpt_path == MISSING:
        issues.append("latest_checkpoint_path_missing")
    if ckpt_check.get("issues"):
        issues.extend([f"ckpt:{x}" for x in ckpt_check["issues"]])
    procs = db.get("processes") or []
    if not procs:
        issues.append("no_active_depthbridge_process")
    for p in procs:
        cmd_str = str(p.get("cmd", ""))
        if any(kw in cmd_str for kw in PROTECTED_PROCESS_KEYWORDS):
            issues.append(f"protected_process_matched:{p.get('pid')}:{cmd_str}")

    return len(issues) == 0, issues


def pause_depthbridge(
    endpoint: SshEndpoint,
    state_path: Path = PAUSE_STATE_FILE,
    confirm_pause: bool = False,
    wait_timeout_s: int = 120,
    connect_timeout: int = 5,
) -> dict[str, Any]:
    """安全暂停 4090 DepthBridge 任务并完整记录检查点与进程状态，异常时立即中止并向 coordinator 汇报。"""
    snap = inspect_4090_state(endpoint, connect_timeout=connect_timeout)
    db = snap["depthbridge"]
    prog = db["progress"]
    ckpt_path = str(prog.get("latest_checkpoint_path", MISSING))
    ckpt_before = _inspect_remote_checkpoint_dir(endpoint, ckpt_path, connect_timeout=connect_timeout)
    resumable, issues = verify_depthbridge_resumable(snap, ckpt_before)

    pids = [int(p["pid"]) for p in db.get("processes", [])]
    app_by_pid = {a["pid"]: a["used_memory_mb"] for a in snap.get("gpu_apps", []) if isinstance(a.get("pid"), int)}
    vram_before_mb = sum(int(app_by_pid[pid]) for pid in pids if pid in app_by_pid and isinstance(app_by_pid[pid], int))
    tmux_sessions = db.get("tmux_sessions") or []
    tmux_label = tmux_sessions[0] if tmux_sessions else MISSING

    state_doc: dict[str, Any] = {
        "updated_at": _utc_now_iso(),
        "endpoint": endpoint.to_dict(),
        "status": "verified_resumable" if resumable else "blocked_unresumable",
        "tmux_session": tmux_label,
        "tmux_sessions_all": tmux_sessions,
        "pids": pids,
        "stage": prog.get("stage", MISSING),
        "step": prog.get("step", MISSING),
        "latest_checkpoint_path": ckpt_path,
        "checkpoint_before": ckpt_before,
        "checkpoint_after": MISSING,
        "vram_before_mb": vram_before_mb,
        "vram_after_mb": MISSING,
        "resumable": resumable,
        "safety_issues": issues,
        "resume_command": f"bash {DEPTHBRIDGE_RUN_SCRIPT}",
    }

    if not resumable:
        _atomic_write_json(state_path, state_doc)
        raise RuntimeError(f"DepthBridge 处于不可安全恢复或非预期状态，已立即停止操作并记录至 {state_path}: {issues}")

    if not confirm_pause:
        _atomic_write_json(state_path, state_doc)
        return state_doc

    state_doc["status"] = "pausing"
    state_doc["paused_at"] = _utc_now_iso()
    _atomic_write_json(state_path, state_doc)

    # 严格只发送优雅 SIGTERM 给经核验的 DepthBridge 进程（子进程优先，随后 driver），绝不强杀或触及无关进程
    for p in db.get("processes", []):
        cmd_str = str(p.get("cmd", ""))
        if any(kw in cmd_str for kw in PROTECTED_PROCESS_KEYWORDS):
            raise RuntimeError(f"安全护栏触发：检测到受保护进程 {p}，中止发送信号")
    driver_pid_val = db.get("driver_pid")
    ordered_pids = [pid for pid in pids if pid != driver_pid_val]
    if isinstance(driver_pid_val, int) and driver_pid_val in pids:
        ordered_pids.append(driver_pid_val)
    pid_args = " ".join(str(pid) for pid in ordered_pids)
    _run_ssh_command(endpoint, f"kill -TERM {pid_args}", connect_timeout=connect_timeout, check=True)

    deadline = time.monotonic() + max(5, int(wait_timeout_s))
    exited = False
    vram_released = False
    vram_after_mb: int | str = MISSING
    while time.monotonic() < deadline:
        ps_out = _run_ssh_command(
            endpoint,
            f"ps -p {','.join(str(p) for p in pids)} -o pid= || true",
            connect_timeout=connect_timeout,
            check=False,
        ).stdout.strip()
        apps_csv = _run_ssh_command(
            endpoint,
            "nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits",
            connect_timeout=connect_timeout,
            check=True,
        ).stdout
        apps = parse_nvidia_smi_apps(apps_csv)
        alive_pids = [int(x.strip()) for x in ps_out.splitlines() if x.strip().isdigit()]
        used_by_db = sum(
            int(a["used_memory_mb"])
            for a in apps
            if a.get("pid") in pids and isinstance(a.get("used_memory_mb"), int)
        )
        exited = len(alive_pids) == 0
        vram_released = used_by_db == 0
        vram_after_mb = used_by_db
        if exited and vram_released:
            break
        time.sleep(2.0)

    if not (exited and vram_released):
        state_doc["status"] = "pause_timeout"
        state_doc["vram_after_mb"] = vram_after_mb
        _atomic_write_json(state_path, state_doc)
        raise TimeoutError(f"等待 DepthBridge SIGTERM 退出并释放显存超时 ({wait_timeout_s}s)")

    ckpt_after = _inspect_remote_checkpoint_dir(endpoint, ckpt_path, connect_timeout=connect_timeout)
    if ckpt_after.get("issues"):
        state_doc["status"] = "checkpoint_damaged_after_pause"
        state_doc["checkpoint_after"] = ckpt_after
        state_doc["vram_after_mb"] = vram_after_mb
        _atomic_write_json(state_path, state_doc)
        raise RuntimeError(f"DepthBridge 暂停后检查点校验异常: {ckpt_after['issues']}")

    state_doc["status"] = "paused"
    state_doc["vram_after_mb"] = vram_after_mb
    state_doc["checkpoint_after"] = ckpt_after
    state_doc["updated_at"] = _utc_now_iso()
    _atomic_write_json(state_path, state_doc)
    return state_doc


def revive_depthbridge(
    endpoint: SshEndpoint,
    state_path: Path = PAUSE_STATE_FILE,
    verify_wait_s: int = 30,
    wait_timeout_s: int = 120,
    connect_timeout: int = 5,
) -> dict[str, Any]:
    """在 4090 上无条件重启 DepthBridge 训练并通过 progress.py 与 nvidia-smi 校验 --resume 生效。"""
    probe = probe_ssh_endpoint(endpoint, connect_timeout=connect_timeout)
    if not probe.reachable:
        raise SshLockedError(f"4090 节点 {endpoint.target} 未解锁，无法重启 DepthBridge: {probe.reason}")

    # 重启前确认无任何 ants 残留 GPU 进程仍在占用显存
    apps_before = parse_nvidia_smi_apps(
        _run_ssh_command(
            endpoint,
            "nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits",
            connect_timeout=connect_timeout,
            check=True,
        ).stdout
    )
    ants_ps = _run_ssh_command(
        endpoint,
        f"pgrep -af {shlex.quote(REMOTE_ANTS_ROOT)} || true",
        connect_timeout=connect_timeout,
        check=False,
    ).stdout.strip()
    if ants_ps:
        raise RuntimeError(f"4090 上仍存在未退出的 ants 进程，请先清理后再重启 DepthBridge:\n{ants_ps}")

    launch_cmd = (
        f"nohup setsid bash {shlex.quote(DEPTHBRIDGE_RUN_SCRIPT)} "
        f"</dev/null >>{shlex.quote(DEPTHBRIDGE_DRIVER_LOG_FILE)} 2>&1 & "
        f"echo $! > {shlex.quote(DEPTHBRIDGE_DRIVER_PID_FILE)}"
    )
    _run_ssh_command(endpoint, launch_cmd, connect_timeout=connect_timeout, check=True)
    if verify_wait_s > 0:
        time.sleep(verify_wait_s)

    deadline = time.monotonic() + max(10, int(wait_timeout_s))
    verified = False
    latest_snap: dict[str, Any] = {}
    while time.monotonic() < deadline:
        latest_snap = inspect_4090_state(endpoint, connect_timeout=connect_timeout)
        db = latest_snap["depthbridge"]
        prog = db["progress"]
        pids = {p["pid"] for p in db.get("processes", [])}
        apps = latest_snap.get("gpu_apps", [])
        db_vram = sum(
            int(a["used_memory_mb"])
            for a in apps
            if a.get("pid") in pids and isinstance(a.get("used_memory_mb"), int)
        )
        if pids and db_vram > 0 and int(prog.get("returncode", -1)) == 0:
            verified = True
            break
        time.sleep(3.0)

    if not verified:
        raise RuntimeError(f"DepthBridge 重启后未能确认 --resume 与 GPU 显存分配生效: {latest_snap}")

    prev: dict[str, Any] = {}
    if state_path.exists():
        prev = json.loads(state_path.read_text(encoding="utf-8"))
    prev.update(
        {
            "status": "revived",
            "revived_at": _utc_now_iso(),
            "revive_launch_mode": "nohup_setsid",
            "apps_before_revive": apps_before,
            "revive_log_file": DEPTHBRIDGE_DRIVER_LOG_FILE,
            "revive_verified": True,
            "revive_snapshot": latest_snap,
            "updated_at": _utc_now_iso(),
        }
    )
    _atomic_write_json(state_path, prev)
    return prev


def build_rsync_ssh_transport(endpoint: SshEndpoint, connect_timeout: int = 5) -> str:
    parts = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={int(connect_timeout)}",
        "-o",
        "NumberOfPasswordPrompts=0",
        "-o",
        "StrictHostKeyChecking=accept-new",
    ]
    if endpoint.identity_file:
        parts.extend(["-i", endpoint.identity_file])
    if endpoint.identities_only:
        parts.extend(["-o", "IdentitiesOnly=yes"])
    if endpoint.bind_ip:
        parts.extend(["-b", endpoint.bind_ip])
    return shlex.join(parts)


def build_rsync_up_plan(
    local_root: Path,
    endpoint: SshEndpoint,
    remote_root: str = REMOTE_ANTS_ROOT,
    connect_timeout: int = 5,
) -> list[list[str]]:
    """生成将 ants 代码与指定数据集同步到 4090 的 rsync 命令序列，严禁覆盖远端隔离虚拟环境。"""
    transport = build_rsync_ssh_transport(endpoint, connect_timeout=connect_timeout)
    cmds: list[list[str]] = []
    for rel in SYNC_UP_PATHS:
        src = local_root / rel.rstrip("/")
        if not src.exists():
            raise FileNotFoundError(f"同步至 4090 所需本地路径缺失: {src}")
        is_dir = rel.endswith("/")
        src_arg = f"{src}/" if is_dir else str(src)
        dst_arg = f"{endpoint.target}:{remote_root.rstrip('/')}/{rel}"
        cmd = [
            "rsync",
            "-az",
            "--partial",
            "-e",
            transport,
            "--exclude=.venv/",
            "--exclude=__pycache__/",
            "--exclude=*.pyc",
            "--exclude=.pytest_cache/",
            src_arg,
            dst_arg,
        ]
        cmds.append(cmd)
    return cmds


def build_rsync_down_plan(
    local_root: Path,
    endpoint: SshEndpoint,
    remote_root: str = REMOTE_ANTS_ROOT,
    subdirs: tuple[str, ...] = ("runs", "models"),
    connect_timeout: int = 5,
) -> list[list[str]]:
    """生成将 4090 产物同步回本地的 rsync 命令序列，严格保护历史只读目录不被覆盖。"""
    transport = build_rsync_ssh_transport(endpoint, connect_timeout=connect_timeout)
    cmds: list[list[str]] = []
    for sub in subdirs:
        src_arg = f"{endpoint.target}:{remote_root.rstrip('/')}/{sub}/"
        dst_arg = f"{(local_root / sub)}/"
        cmd = [
            "rsync",
            "-az",
            "--partial",
            "-e",
            transport,
            "--exclude=tmp/",
            "--exclude=cluster_locks/",
        ]
        if sub == "models":
            for prot in HISTORICAL_PROTECTED_MODELS:
                cmd.append(f"--exclude={prot}/")
        elif sub == "runs":
            for prot in HISTORICAL_PROTECTED_RUNS:
                cmd.append(f"--exclude={prot}/")
        cmd.extend([src_arg, dst_arg])
        cmds.append(cmd)
    return cmds


def provision_4090_phase_a(
    endpoint: SshEndpoint,
    local_root: Path = ROOT,
    remote_root: str = REMOTE_ANTS_ROOT,
    connect_timeout: int = 5,
) -> dict[str, Any]:
    """零 GPU 干扰执行 Phase A：同步代码与数据集、拷贝校验 tinybrains、独立创建 ants .venv。"""
    sync_results = sync_to_4090(
        endpoint,
        local_root=local_root,
        remote_root=remote_root,
        connect_timeout=connect_timeout,
    )

    transport = build_rsync_ssh_transport(endpoint, connect_timeout=connect_timeout)
    _run_ssh_command(endpoint, f"mkdir -p {shlex.quote(remote_root)}/bin", connect_timeout=connect_timeout, check=True)
    if not LOCAL_TINYBRAINS_BIN.exists():
        raise FileNotFoundError(f"本地 tinybrains 二进制文件不存在: {LOCAL_TINYBRAINS_BIN}")
    copy_tb_cmd = [
        "rsync",
        "-az",
        "-e",
        transport,
        str(LOCAL_TINYBRAINS_BIN),
        f"{endpoint.target}:{remote_root.rstrip('/')}/bin/tinybrains",
    ]
    tb_copy = subprocess.run(copy_tb_cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if tb_copy.returncode != 0:
        raise RuntimeError(f"拷贝 tinybrains 至 4090 失败: {tb_copy.stderr}")

    remote_tb = f"{remote_root.rstrip('/')}/bin/tinybrains"
    remote_reg = f"{remote_root.rstrip('/')}/baselines/games.toml"
    tb_ver_proc = _run_ssh_command(
        endpoint,
        f"chmod +x {shlex.quote(remote_tb)} && {shlex.quote(remote_tb)} --version",
        connect_timeout=connect_timeout,
        check=False,
    )
    tb_chk_proc = _run_ssh_command(
        endpoint,
        f"TINYBRAINS_REGISTRY={shlex.quote(remote_reg)} {shlex.quote(remote_tb)} check "
        f"{shlex.quote(remote_root + '/models/exp100_cal/model.onnx')} "
        f"{shlex.quote(remote_root + '/models/exp100_cal/manifest.json')} "
        "--memory-flat-bytes 102400 --memory-cell-bytes 1 --json",
        connect_timeout=connect_timeout,
        timeout_s=120,
        check=False,
    )
    tinybrains_check_json: dict[str, Any] | str = MISSING
    if tb_chk_proc.returncode == 0 and tb_chk_proc.stdout.strip():
        tinybrains_check_json = json.loads(tb_chk_proc.stdout)

    # 严格使用 uv 创建并维护独立的 ants baselines/.venv，绝不改动 DepthBridge/.venv
    venv_path = f"{remote_root.rstrip('/')}/baselines/.venv"
    uv_setup_cmd = (
        f"if [ ! -x {shlex.quote(venv_path + '/bin/python')} ]; then "
        f"{shlex.quote(REMOTE_UV_BIN)} venv --python 3.12 {shlex.quote(venv_path)} || "
        f"{shlex.quote(REMOTE_UV_BIN)} venv {shlex.quote(venv_path)}; fi && "
        f"{shlex.quote(REMOTE_UV_BIN)} pip install --python {shlex.quote(venv_path + '/bin/python')} "
        f"-e {shlex.quote(remote_root + '/baselines')} torch onnx onnxruntime scipy numpy pytest"
    )
    uv_proc = _run_ssh_command(
        endpoint,
        uv_setup_cmd,
        connect_timeout=connect_timeout,
        timeout_s=1800,
        check=False,
    )
    cuda_proc = _run_ssh_command(
        endpoint,
        f"{shlex.quote(venv_path + '/bin/python')} -c "
        "\"import json, torch, onnx, onnxruntime, scipy; "
        "print(json.dumps({'torch': torch.__version__, 'cuda': torch.cuda.is_available(), "
        "'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none', "
        "'onnx': onnx.__version__, 'ort': onnxruntime.__version__, 'scipy': scipy.__version__}))\"",
        connect_timeout=connect_timeout,
        timeout_s=60,
        check=False,
    )
    cuda_probe: dict[str, Any] | str = MISSING
    if cuda_proc.returncode == 0 and cuda_proc.stdout.strip():
        cuda_probe = json.loads(cuda_proc.stdout.strip())

    return {
        "provisioned_at": _utc_now_iso(),
        "endpoint": endpoint.to_dict(),
        "rsync_items": len(sync_results),
        "tinybrains_version": {
            "returncode": tb_ver_proc.returncode,
            "stdout": tb_ver_proc.stdout.strip() or MISSING,
            "stderr": tb_ver_proc.stderr.strip() or MISSING,
        },
        "tinybrains_check_exp100_cal": {
            "returncode": tb_chk_proc.returncode,
            "ok": bool(tinybrains_check_json.get("ok")) if isinstance(tinybrains_check_json, dict) else False,
            "size_metric_bytes": tinybrains_check_json.get("size_metric_bytes", MISSING) if isinstance(tinybrains_check_json, dict) else MISSING,
            "stderr": tb_chk_proc.stderr.strip() or MISSING,
        },
        "venv_install": {
            "returncode": uv_proc.returncode,
            "stdout_tail": "\n".join(uv_proc.stdout.splitlines()[-15:]) if uv_proc.stdout else MISSING,
            "stderr_tail": "\n".join(uv_proc.stderr.splitlines()[-15:]) if uv_proc.stderr else MISSING,
        },
        "cuda_probe": cuda_probe,
        "cuda_stderr": cuda_proc.stderr.strip() or MISSING,
    }


def sync_to_4090(
    endpoint: SshEndpoint,
    local_root: Path = ROOT,
    remote_root: str = REMOTE_ANTS_ROOT,
    connect_timeout: int = 5,
) -> list[dict[str, Any]]:
    probe = probe_ssh_endpoint(endpoint, connect_timeout=connect_timeout)
    if not probe.reachable:
        raise SshLockedError(f"4090 SSH 未解锁 ({probe.reason})，中止同步上传")

    _run_ssh_command(
        endpoint,
        f"mkdir -p {shlex.quote(remote_root)}/data {shlex.quote(remote_root)}/runs/eval_repro_audit/live_season_maps",
        connect_timeout=connect_timeout,
        check=True,
    )
    results: list[dict[str, Any]] = []
    for cmd in build_rsync_up_plan(local_root, endpoint, remote_root=remote_root, connect_timeout=connect_timeout):
        t0 = time.monotonic()
        proc = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        if proc.returncode != 0:
            raise RuntimeError(f"rsync 上传失败: {shlex.join(cmd)}\n{proc.stderr}")
        results.append({"command": cmd, "returncode": 0, "elapsed_s": round(time.monotonic() - t0, 2)})
    return results


def sync_from_4090(
    endpoint: SshEndpoint,
    local_root: Path = ROOT,
    remote_root: str = REMOTE_ANTS_ROOT,
    connect_timeout: int = 5,
) -> list[dict[str, Any]]:
    probe = probe_ssh_endpoint(endpoint, connect_timeout=connect_timeout)
    if not probe.reachable:
        raise SshLockedError(f"4090 SSH 未解锁 ({probe.reason})，中止同步回传")

    results: list[dict[str, Any]] = []
    for cmd in build_rsync_down_plan(local_root, endpoint, remote_root=remote_root, connect_timeout=connect_timeout):
        Path(cmd[-1]).mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        proc = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        if proc.returncode != 0:
            raise RuntimeError(f"rsync 回传失败: {shlex.join(cmd)}\n{proc.stderr}")
        results.append({"command": cmd, "returncode": 0, "elapsed_s": round(time.monotonic() - t0, 2)})
    return results


def recommended_4090_concurrency(
    jobs: list[GpuJobSpec],
    vram_limit_mb: int = REMOTE_VRAM_LIMIT_MB,
    ram_limit_mb: int = REMOTE_RAM_LIMIT_MB,
    min_workers: int = REMOTE_CONCURRENT_MIN,
    max_workers: int = REMOTE_CONCURRENT_MAX,
) -> int:
    """在 48 GB VRAM 与 96 GB RAM 约束下计算处于 [4, 6] 区间的推荐并发数。"""
    if not jobs:
        return min_workers
    for job in jobs:
        if job.est_vram_mb <= 0 or job.est_ram_mb <= 0:
            raise ValueError(f"任务 {job.job_id} 的 VRAM/RAM 预算必须为正整数")
        if job.est_vram_mb > vram_limit_mb or job.est_ram_mb > ram_limit_mb:
            raise ValueError(f"单任务 {job.job_id} 资源需求超出 4090 上限")

    max_vram = max(j.est_vram_mb for j in jobs)
    max_ram = max(j.est_ram_mb for j in jobs)
    cap_by_mem = min(vram_limit_mb // max_vram, ram_limit_mb // max_ram)
    return max(1, min(max_workers, max(min_workers, cap_by_mem))) if cap_by_mem >= min_workers else max(1, cap_by_mem)


def validate_remote_schedule(
    jobs: list[GpuJobSpec],
    max_concurrent: int = 4,
    vram_limit_mb: int = REMOTE_VRAM_LIMIT_MB,
    ram_limit_mb: int = REMOTE_RAM_LIMIT_MB,
    enforce_4090_window: bool = True,
) -> list[list[GpuJobSpec]]:
    """校验证件与资源打包调度计划，确保并发不超 48 GB VRAM / 96 GB RAM 及 4–6 并发窗口。"""
    if enforce_4090_window and not (REMOTE_CONCURRENT_MIN <= max_concurrent <= REMOTE_CONCURRENT_MAX):
        raise ValueError(
            f"4090 并发数必须位于 [{REMOTE_CONCURRENT_MIN}, {REMOTE_CONCURRENT_MAX}] 之间，实际收到 {max_concurrent}"
        )
    if max_concurrent < 1:
        raise ValueError("max_concurrent 必须 >= 1")
    for job in jobs:
        if job.est_vram_mb <= 0 or job.est_ram_mb <= 0:
            raise ValueError(f"任务 {job.job_id} 资源估算无效: vram={job.est_vram_mb}, ram={job.est_ram_mb}")
        if job.est_vram_mb > vram_limit_mb:
            raise ValueError(f"任务 {job.job_id} 显存 {job.est_vram_mb} MB 超过上限 {vram_limit_mb} MB")
        if job.est_ram_mb > ram_limit_mb:
            raise ValueError(f"任务 {job.job_id} 内存 {job.est_ram_mb} MB 超过上限 {ram_limit_mb} MB")

    waves: list[list[GpuJobSpec]] = []
    cur_wave: list[GpuJobSpec] = []
    cur_vram = 0
    cur_ram = 0
    for job in jobs:
        fits = (
            len(cur_wave) < max_concurrent
            and (cur_vram + job.est_vram_mb) <= vram_limit_mb
            and (cur_ram + job.est_ram_mb) <= ram_limit_mb
        )
        if not fits and cur_wave:
            waves.append(cur_wave)
            cur_wave = []
            cur_vram = 0
            cur_ram = 0
        cur_wave.append(job)
        cur_vram += job.est_vram_mb
        cur_ram += job.est_ram_mb
    if cur_wave:
        waves.append(cur_wave)
    return waves


def run_parallel_jobs(
    jobs: list[GpuJobSpec],
    max_concurrent: int = 4,
    vram_limit_mb: int = REMOTE_VRAM_LIMIT_MB,
    ram_limit_mb: int = REMOTE_RAM_LIMIT_MB,
    manifest_path: Path | None = None,
    enforce_4090_window: bool = True,
    command_wrapper: Callable[[GpuJobSpec], list[str]] | None = None,
    default_cwd: Path = ROOT,
    poll_interval_s: float = 0.25,
) -> dict[str, Any]:
    """在 VRAM/RAM/并发数硬边界下动态派发并发训练进程，实时追踪 pid、exit_code 与日志文件。"""
    validate_remote_schedule(
        jobs,
        max_concurrent=max_concurrent,
        vram_limit_mb=vram_limit_mb,
        ram_limit_mb=ram_limit_mb,
        enforce_4090_window=enforce_4090_window,
    )
    pending: deque[GpuJobSpec] = deque(jobs)
    running: list[dict[str, Any]] = []
    records: dict[str, dict[str, Any]] = {}
    for j in jobs:
        records[j.job_id] = {
            "job_id": j.job_id,
            "command": j.command,
            "est_vram_mb": j.est_vram_mb,
            "est_ram_mb": j.est_ram_mb,
            "log_path": str(j.log_path),
            "status": "queued",
            "pid": MISSING,
            "returncode": MISSING,
            "started_at": MISSING,
            "finished_at": MISSING,
            "elapsed_s": MISSING,
        }

    def _flush_manifest(overall_status: str) -> None:
        if manifest_path is None:
            return
        _atomic_write_json(
            manifest_path,
            {
                "updated_at": _utc_now_iso(),
                "status": overall_status,
                "max_concurrent": max_concurrent,
                "vram_limit_mb": vram_limit_mb,
                "ram_limit_mb": ram_limit_mb,
                "jobs": [records[j.job_id] for j in jobs],
            },
        )

    _flush_manifest("running")
    while pending or running:
        used_vram = sum(item["job"].est_vram_mb for item in running)
        used_ram = sum(item["job"].est_ram_mb for item in running)

        # 按队列顺序寻找首个满足剩余 VRAM 与 RAM 配额的待跑任务
        launched_any = True
        while launched_any and len(running) < max_concurrent and pending:
            launched_any = False
            for idx, cand in enumerate(pending):
                if (used_vram + cand.est_vram_mb) <= vram_limit_mb and (used_ram + cand.est_ram_mb) <= ram_limit_mb:
                    del pending[idx]
                    cand.log_path.parent.mkdir(parents=True, exist_ok=True)
                    log_fp = cand.log_path.open("w", encoding="utf-8")
                    env = os.environ.copy()
                    env.setdefault("TMPDIR", str(FUSION_TMP_DIR))
                    Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
                    env.update(cand.env)
                    exec_cmd = command_wrapper(cand) if command_wrapper is not None else cand.command
                    proc = subprocess.Popen(
                        exec_cmd,
                        cwd=str(cand.cwd or default_cwd),
                        env=env,
                        stdout=log_fp,
                        stderr=subprocess.STDOUT,
                        stdin=subprocess.DEVNULL,
                    )
                    t_start = time.monotonic()
                    records[cand.job_id].update(
                        {
                            "status": "running",
                            "pid": proc.pid,
                            "exec_command": exec_cmd,
                            "started_at": _utc_now_iso(),
                        }
                    )
                    running.append({"job": cand, "proc": proc, "log_fp": log_fp, "t_start": t_start})
                    used_vram += cand.est_vram_mb
                    used_ram += cand.est_ram_mb
                    launched_any = True
                    _flush_manifest("running")
                    break

        still_running: list[dict[str, Any]] = []
        changed = False
        for item in running:
            rc = item["proc"].poll()
            if rc is None:
                still_running.append(item)
                continue
            item["log_fp"].close()
            jid = item["job"].job_id
            records[jid].update(
                {
                    "status": "succeeded" if rc == 0 else "failed",
                    "returncode": int(rc),
                    "finished_at": _utc_now_iso(),
                    "elapsed_s": round(time.monotonic() - item["t_start"], 3),
                }
            )
            changed = True
        running = still_running
        if changed:
            _flush_manifest("running")
        if pending or running:
            time.sleep(poll_interval_s)

    n_failed = sum(1 for r in records.values() if r["returncode"] != 0)
    summary = {
        "updated_at": _utc_now_iso(),
        "status": "completed" if n_failed == 0 else "completed_with_failures",
        "total_jobs": len(jobs),
        "failed_jobs": n_failed,
        "max_concurrent": max_concurrent,
        "vram_limit_mb": vram_limit_mb,
        "ram_limit_mb": ram_limit_mb,
        "jobs": [records[j.job_id] for j in jobs],
    }
    if manifest_path is not None:
        _atomic_write_json(manifest_path, summary)
    return summary


def build_remote_ssh_job_wrapper(
    endpoint: SshEndpoint,
    remote_root: str = REMOTE_ANTS_ROOT,
    connect_timeout: int = 10,
) -> Callable[[GpuJobSpec], list[str]]:
    """构造将 GpuJobSpec 派发到 4090 远端隔离虚拟环境执行的 SSH 包装器。"""
    remote_py = f"{remote_root.rstrip('/')}/baselines/.venv/bin/python"
    remote_reg = f"{remote_root.rstrip('/')}/baselines/games.toml"
    remote_bin = f"{remote_root.rstrip('/')}/bin"
    remote_tmp = f"{remote_root.rstrip('/')}/runs/fusion_gate/tmp"
    remote_pp = f"{remote_root.rstrip('/')}/baselines/src:{remote_root.rstrip('/')}:{remote_root.rstrip('/')}/tools"

    def _wrap(job: GpuJobSpec) -> list[str]:
        env_exports = [
            f"export TMPDIR={shlex.quote(remote_tmp)}",
            f"export TINYBRAINS_REGISTRY={shlex.quote(remote_reg)}",
            f"export PYTHONPATH={shlex.quote(remote_pp)}",
            f"export PYTORCH_CUDA_ALLOC_CONF={shlex.quote(LOCAL_ALLOC_CONF)}",
            "export OMP_NUM_THREADS=1",
            "export MKL_NUM_THREADS=1",
            "export OPENBLAS_NUM_THREADS=1",
            "export PYTHONUNBUFFERED=1",
            f"export PATH={shlex.quote(remote_bin)}:$PATH",
        ]
        for k, v in sorted(job.env.items()):
            env_exports.append(f"export {k}={shlex.quote(str(v))}")
        # 若作业命令首项为 python/python3 或本地 venv python，则映射到 4090 隔离 venv python
        cmd_parts = list(job.command)
        if cmd_parts and (cmd_parts[0] in ("python", "python3") or cmd_parts[0].endswith("/bin/python") or cmd_parts[0].endswith("/bin/python3")):
            cmd_parts[0] = remote_py
        remote_body = (
            f"mkdir -p {shlex.quote(remote_tmp)} && "
            f"cd {shlex.quote(remote_root)} && "
            f"{'; '.join(env_exports)} && "
            f"{shlex.join(cmd_parts)}"
        )
        ssh_cmd = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={int(connect_timeout)}",
            "-o",
            "NumberOfPasswordPrompts=0",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ServerAliveCountMax=10",
            "-o",
            "StrictHostKeyChecking=accept-new",
        ]
        if endpoint.identity_file:
            ssh_cmd.extend(["-i", endpoint.identity_file])
        if endpoint.identities_only:
            ssh_cmd.extend(["-o", "IdentitiesOnly=yes"])
        if endpoint.bind_ip:
            ssh_cmd.extend(["-b", endpoint.bind_ip])
        ssh_cmd.extend([endpoint.target, f"bash -lc {shlex.quote(remote_body)}"])
        return ssh_cmd

    return _wrap


def dispatch_4090_jobs(
    endpoint: SshEndpoint,
    jobs: list[GpuJobSpec],
    max_concurrent: int | None = None,
    vram_limit_mb: int = REMOTE_VRAM_LIMIT_MB,
    ram_limit_mb: int = REMOTE_RAM_LIMIT_MB,
    manifest_path: Path = CLUSTER_LOCKS_DIR / "remote_4090_jobs_manifest.json",
    remote_root: str = REMOTE_ANTS_ROOT,
) -> dict[str, Any]:
    """校验 4090 处于空闲可调度状态后，在 4–6 并发与 40 GiB / 78 GiB 安全预算内调度全部 GPU 训练作业。"""
    probe = probe_ssh_endpoint(endpoint)
    if not probe.reachable:
        raise SshLockedError(f"4090 SSH 未解锁 ({probe.reason})，无法调度远端训练")
    workers = max_concurrent or recommended_4090_concurrency(
        jobs, vram_limit_mb=vram_limit_mb, ram_limit_mb=ram_limit_mb
    )
    wrapper = build_remote_ssh_job_wrapper(endpoint, remote_root=remote_root)
    return run_parallel_jobs(
        jobs=jobs,
        max_concurrent=workers,
        vram_limit_mb=vram_limit_mb,
        ram_limit_mb=ram_limit_mb,
        manifest_path=manifest_path,
        enforce_4090_window=True,
        command_wrapper=wrapper,
    )


def validate_local_gpu_job(job: GpuJobSpec) -> None:
    """校验本机 RTX 5060 轻量 GPU 作业的硬约束（batch_size<=64, bc_workers==0）。"""
    if job.batch_size is not None and int(job.batch_size) > LOCAL_MAX_BATCH_SIZE:
        raise ValueError(
            f"本地 GPU 作业 {job.job_id} batch_size={job.batch_size} 超出安全上限 {LOCAL_MAX_BATCH_SIZE}"
        )
    if job.bc_workers is not None and int(job.bc_workers) != LOCAL_REQUIRED_BC_WORKERS:
        raise ValueError(
            f"本地 GPU 作业 {job.job_id} bc_workers={job.bc_workers} 必须为 {LOCAL_REQUIRED_BC_WORKERS}"
        )


def build_local_flock_cmd(command: list[str], lock_path: Path = LOCAL_GPU_LOCK_FILE) -> list[str]:
    """构造外部 flock 包装命令，供队列脚本直接调用。"""
    return ["flock", str(lock_path), *command]


def run_local_gpu_job_with_flock(
    job: GpuJobSpec,
    lock_path: Path = LOCAL_GPU_LOCK_FILE,
    cwd: Path = ROOT,
    tmp_dir: Path = FUSION_TMP_DIR,
) -> dict[str, Any]:
    """持有 local_gpu.lock 排他锁执行单条本机轻量 GPU 任务，强制注入防 OOM 环境变量。"""
    validate_local_gpu_job(job)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    job.log_path.parent.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["TMPDIR"] = str(tmp_dir)
    env["TINYBRAINS_REGISTRY"] = str((ROOT / "baselines" / "games.toml").resolve())
    env["PYTORCH_CUDA_ALLOC_CONF"] = LOCAL_ALLOC_CONF
    env.update(job.env)

    with lock_path.open("a+", encoding="utf-8") as lock_fd:
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX)
        try:
            t0 = time.monotonic()
            started_at = _utc_now_iso()
            with job.log_path.open("w", encoding="utf-8") as log_fp:
                proc = subprocess.Popen(
                    job.command,
                    cwd=str(job.cwd or cwd),
                    env=env,
                    stdout=log_fp,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                )
                rc = proc.wait()
            elapsed = round(time.monotonic() - t0, 3)
            return {
                "job_id": job.job_id,
                "pid": proc.pid,
                "returncode": int(rc),
                "started_at": started_at,
                "finished_at": _utc_now_iso(),
                "elapsed_s": elapsed,
                "log_path": str(job.log_path),
                "lock_path": str(lock_path),
                "alloc_conf": env["PYTORCH_CUDA_ALLOC_CONF"],
            }
        finally:
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="4090 远端调度、DepthBridge 安全暂停/恢复与本地 GPU flock 工具")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_probe = sub.add_parser("probe-ssh", help="检测 4090 SSH 连通性（严禁绕过认证）")
    p_probe.add_argument("--timeout", type=int, default=5)
    p_probe.add_argument("--json", action="store_true")

    p_insp = sub.add_parser("inspect", help="巡检 4090 资源与 DepthBridge 状态")
    p_insp.add_argument("--timeout", type=int, default=5)
    p_insp.add_argument("--out", type=Path, default=None)

    p_pause = sub.add_parser("pause-depthbridge", help="校验并安全暂停 DepthBridge")
    p_pause.add_argument("--confirm-pause", action="store_true", help="显式确认发送 SIGTERM 暂停")
    p_pause.add_argument("--wait-timeout", type=int, default=120)
    p_pause.add_argument("--state-file", type=Path, default=PAUSE_STATE_FILE)

    p_up = sub.add_parser("sync-up", help="使用 rsync 将代码、dist、maps、models 与数据集同步至 4090")
    p_up.add_argument("--remote-root", default=REMOTE_ANTS_ROOT)

    p_down = sub.add_parser("sync-down", help="从 4090 回传 runs/ 与 models/（自动保护历史基线）")
    p_down.add_argument("--remote-root", default=REMOTE_ANTS_ROOT)

    p_revive = sub.add_parser("revive-depthbridge", help="无条件重启 4090 DepthBridge 并校验 --resume")
    p_revive.add_argument("--verify-wait", type=int, default=30)
    p_revive.add_argument("--wait-timeout", type=int, default=120)
    p_revive.add_argument("--state-file", type=Path, default=PAUSE_STATE_FILE)

    p_phase_a = sub.add_parser("provision-phase-a", help="零 GPU 干扰在 4090 准备 ants 仓库、tinybrains 与独立 venv")
    p_phase_a.add_argument("--out", type=Path, default=CLUSTER_LOCKS_DIR / "phase_a_provision.json")

    p_rjobs = sub.add_parser("run-4090-jobs", help="在 4090 上并发执行 JSON 队列中的 4–6 个训练作业")
    p_rjobs.add_argument("--jobs-json", type=Path, required=True)
    p_rjobs.add_argument("--max-concurrent", type=int, default=4)
    p_rjobs.add_argument("--vram-limit-mb", type=int, default=REMOTE_VRAM_LIMIT_MB)
    p_rjobs.add_argument("--ram-limit-mb", type=int, default=REMOTE_RAM_LIMIT_MB)
    p_rjobs.add_argument("--manifest", type=Path, default=CLUSTER_LOCKS_DIR / "remote_4090_jobs_manifest.json")
    p_rjobs.add_argument("--remote-root", default=REMOTE_ANTS_ROOT)

    p_local = sub.add_parser("run-local-gpu", help="通过 local_gpu.lock 串行执行本机轻量 GPU 任务")
    p_local.add_argument("--job-id", required=True)
    p_local.add_argument("--batch-size", type=int, default=64)
    p_local.add_argument("--bc-workers", type=int, default=0)
    p_local.add_argument("--log", type=Path, required=True)
    p_local.add_argument("exec_cmd", nargs=argparse.REMAINDER)

    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "probe-ssh":
        results = [r.to_dict() for r in probe_all_endpoints(connect_timeout=args.timeout)]
        print(json.dumps({"probed_at": _utc_now_iso(), "endpoints": results}, indent=2, ensure_ascii=False))
        return 0 if any(r["reachable"] for r in results) else 2

    if args.cmd == "inspect":
        ep, _ = select_active_endpoint(connect_timeout=args.timeout)
        snap = inspect_4090_state(ep, connect_timeout=args.timeout)
        text = json.dumps(snap, indent=2, ensure_ascii=False)
        if args.out is not None:
            _atomic_write_json(args.out, snap)
        print(text)
        return 0

    if args.cmd == "pause-depthbridge":
        ep, _ = select_active_endpoint()
        res = pause_depthbridge(
            ep,
            state_path=args.state_file,
            confirm_pause=bool(args.confirm_pause),
            wait_timeout_s=args.wait_timeout,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "sync-up":
        ep, _ = select_active_endpoint()
        res = sync_to_4090(ep, local_root=ROOT, remote_root=args.remote_root)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "sync-down":
        ep, _ = select_active_endpoint()
        res = sync_from_4090(ep, local_root=ROOT, remote_root=args.remote_root)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "revive-depthbridge":
        ep, _ = select_active_endpoint()
        res = revive_depthbridge(
            ep,
            state_path=args.state_file,
            verify_wait_s=args.verify_wait,
            wait_timeout_s=args.wait_timeout,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "provision-phase-a":
        ep, _ = select_active_endpoint()
        res = provision_4090_phase_a(ep, local_root=ROOT, remote_root=REMOTE_ANTS_ROOT)
        _atomic_write_json(args.out, res)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        tb_ok = res["tinybrains_check_exp100_cal"]["ok"]
        venv_ok = res["venv_install"]["returncode"] == 0 and isinstance(res["cuda_probe"], dict) and res["cuda_probe"].get("cuda") is True
        return 0 if (tb_ok and venv_ok) else 1

    if args.cmd == "run-4090-jobs":
        ep, _ = select_active_endpoint()
        raw_jobs = json.loads(args.jobs_json.read_text(encoding="utf-8"))
        jobs = [
            GpuJobSpec(
                job_id=str(item["job_id"]),
                command=[str(x) for x in item["command"]],
                est_vram_mb=int(item["est_vram_mb"]),
                est_ram_mb=int(item["est_ram_mb"]),
                log_path=Path(item["log_path"]),
                env={str(k): str(v) for k, v in (item.get("env") or {}).items()},
            )
            for item in raw_jobs
        ]
        res = dispatch_4090_jobs(
            endpoint=ep,
            jobs=jobs,
            max_concurrent=args.max_concurrent,
            vram_limit_mb=args.vram_limit_mb,
            ram_limit_mb=args.ram_limit_mb,
            manifest_path=args.manifest,
            remote_root=args.remote_root,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["failed_jobs"] == 0 else 1

    if args.cmd == "run-local-gpu":
        cmd = [x for x in args.exec_cmd if x != "--"] if args.exec_cmd[:1] == ["--"] else list(args.exec_cmd)
        if not cmd:
            raise ValueError("run-local-gpu 必须在 `--` 后提供待执行命令")
        job = GpuJobSpec(
            job_id=args.job_id,
            command=cmd,
            est_vram_mb=4096,
            est_ram_mb=8192,
            log_path=args.log,
            batch_size=args.batch_size,
            bc_workers=args.bc_workers,
        )
        res = run_local_gpu_job_with_flock(job)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["returncode"] == 0 else 1

    raise ValueError(f"未知子命令: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
