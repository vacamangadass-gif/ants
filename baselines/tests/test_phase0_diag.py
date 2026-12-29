# 验证 tools/phase0_diag.py：T01 底座清单核查、T03 白盒观测与动作追踪、T04 目录审计与静态代码合规检查。

from __future__ import annotations

import ast
import json
import shutil
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import metrics_m81
import phase0_diag


def test_t01_manifest_generation_real() -> None:
    tmp_out = REPO_ROOT / "runs" / "phase0_diag" / "tmp" / "test_t01_manifest.json"
    if tmp_out.exists():
        tmp_out.unlink()
    manifest = phase0_diag.run_t01_baseline_manifest(out_path=tmp_out)
    assert tmp_out.is_file()
    assert manifest["deny_sh"]["ok"] is True
    assert manifest["engine"]["match"] is True
    assert set(manifest["models"].keys()) == {"exp100_cal", "exp101_cal", "exp100_arb", "exp085_fix"}
    for m in manifest["models"].values():
        assert m["ok"] is True
        assert m["round_trip_failed"] == 0
        assert m["size_metric_bytes"] <= 131072
    assert manifest["live_season_maps"]["count"] == 76
    assert manifest["live_season_maps"]["tinybrains_maps_check_ok"] is True
    tmp_out.unlink(missing_ok=True)


def test_t03_whitebox_trace_on_real_loss_and_counterpart() -> None:
    replays_dir = REPO_ROOT / "runs" / "exp101" / "live76_cal_vs_100arb_replays"
    loss_file = replays_dir / "h2h-2p-tiny-cavec-2p-1h-exp100_cal-vs-exp100_arb-f1.json"
    cp_file = phase0_diag._find_winning_counterpart(loss_file, replays_dir)
    assert cp_file.name == "h2h-2p-tiny-cavec-2p-1h-exp100_cal-vs-exp100_arb-f0.json"

    rep_loss, fr_loss = metrics_m81.decode_single_replay_wasm(loss_file)
    cal_seat = next(int(s["seat"]) for s in rep_loss["seats"] if s["label"] == "exp100_cal")
    model_cal, model_uncal, model_no_detour = phase0_diag._load_exp100_cal_variants()
    wb = phase0_diag._run_whitebox_replay_trace(rep_loss, fr_loss, cal_seat, model_cal, model_uncal, model_no_detour)
    assert wb["total_decisions"] > 0

    an = metrics_m81.analyze_replay_three_stage(rep_loss, fr_loss, raw_traces=wb["raw_traces"])
    sl = an["per_seat"][cal_seat]
    assert sl["raw_orders_total"] == wb["total_decisions"]
    assert sl["hills_lost_m12"] == 1
    assert sl["active_hills_razed_m11"] + sl["lone_survivor_hills_credited_m14"] == sl["total_hills_razed"]


def test_phase0_files_static_hygiene_and_no_tmp() -> None:
    owned_py = [
        REPO_ROOT / "tools" / "eval_live_suite.py",
        REPO_ROOT / "tools" / "metrics_m81.py",
        REPO_ROOT / "tools" / "phase0_diag.py",
        REPO_ROOT / "tools" / "eval_antisat.py",
        REPO_ROOT / "benchmarks" / "micro_scenarios_32.py",
        REPO_ROOT / "baselines" / "tests" / "test_phase0_eval_live_suite.py",
        REPO_ROOT / "baselines" / "tests" / "test_phase0_metrics_m81.py",
        REPO_ROOT / "baselines" / "tests" / "test_phase0_micro_scenarios_32.py",
        REPO_ROOT / "baselines" / "tests" / "test_phase0_eval_antisat.py",
        REPO_ROOT / "baselines" / "tests" / "test_phase0_diag.py",
    ]
    forbidden_tmp = "/" + "tmp"
    for p in owned_py:
        src = p.read_text(encoding="utf-8")
        assert forbidden_tmp not in src, f"{p} 包含禁止的路径引用"
        assert not src.startswith("#!"), f"{p} 禁止顶部 shebang"
        tree = ast.parse(src)
        if p.name != "eval_live_suite.py":
            assert ast.get_docstring(tree) is None, f"{p} 禁止顶部模块 docstring"
        for node in ast.walk(tree):
            if isinstance(node, ast.Try):
                for stmt in node.body:
                    assert not isinstance(stmt, (ast.Import, ast.ImportFrom)), f"{p} 禁止在 try-except 中 import"
