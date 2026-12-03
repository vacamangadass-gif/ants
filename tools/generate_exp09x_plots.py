import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = [
    "Noto Sans CJK SC",
    "Noto Sans CJK JP",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
IMA_DIR = ROOT / "tinybrain" / "ima"
IMA_DIR.mkdir(parents=True, exist_ok=True)


def _load_json(rel_path: str) -> dict:
    return json.loads((ROOT / rel_path).read_text(encoding="utf-8"))


def generate_exp090_plots() -> None:
    data = _load_json("runs/exp090/exp090_results.json")
    variants = [
        "exp090_none",
        "exp090_linear",
        "exp090_log",
        "exp090_inv_k010",
        "exp090_inv_k005",
        "exp090_inv_k020",
    ]
    short_labels = ["none", "linear", "log", "inv\n(k=0.10)", "inv\n(k=0.05)", "inv\n(k=0.20)"]
    flat_labels = ["none", "linear", "log", "inv(0.10)", "inv(0.05)", "inv(0.20)"]

    # 图 1：EXP-090 势能族综合对比（2x2）
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), dpi=300)

    # (a) Host Env 总体得分率、胜率、敌丘摧毁率与 95% CI
    ax = axes[0, 0]
    x = np.arange(len(variants))
    w = 0.25
    scores = [data["host_env_eval"][v]["overall"]["score_rate"] * 100.0 for v in variants]
    wins = [data["host_env_eval"][v]["overall"]["win_rate"] * 100.0 for v in variants]
    razes = [data["host_env_eval"][v]["overall"]["enemy_hill_raze_rate"] * 100.0 for v in variants]
    ci_low = [
        (data["host_env_eval"][v]["overall"]["score_rate"] - data["host_env_eval"][v]["overall"]["score_rate_wilson_ci95"][0]) * 100.0
        for v in variants
    ]
    ci_high = [
        (data["host_env_eval"][v]["overall"]["score_rate_wilson_ci95"][1] - data["host_env_eval"][v]["overall"]["score_rate"]) * 100.0
        for v in variants
    ]

    b1 = ax.bar(
        x - w,
        scores,
        w,
        yerr=[ci_low, ci_high],
        capsize=4,
        label="得分率 (%) [95% SEM CI (Wilson CI when draws == 0)]",
        color="#2b7bba",
        edgecolor="black",
        alpha=0.9,
    )
    ax.bar(x, wins, w, label="纯胜率 (%)", color="#27ae60", edgecolor="black", alpha=0.85)
    ax.bar(x + w, razes, w, label="敌丘摧毁率 (%)", color="#e67e22", edgecolor="black", alpha=0.85)
    ax.axhline(scores[0], color="#34495e", linestyle="--", linewidth=1.1, alpha=0.75, label=f"none 基线 ({scores[0]:.2f}%)")
    for bar, val in zip(b1, scores):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 6.3, f"{val:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=9.5)
    ax.set_ylim(40, 82)
    ax.set_ylabel("百分比 (%)", fontsize=11, fontweight="bold")
    ax.set_title("(a) 宿主 Env 270 场总体得分率、纯胜率与敌丘摧毁率", fontsize=12, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.2, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.45)

    # (b) 分对手得分率分组柱状图
    ax = axes[0, 1]
    opponents = ["exp033", "MCMFTeacher", "exp085_fix"]
    opp_colors = ["#1f77b4", "#d62728", "#2ca02c"]
    for idx, (opp, col) in enumerate(zip(opponents, opp_colors)):
        vals = [data["host_env_eval"][v]["by_opponent"][opp]["score_rate"] * 100.0 for v in variants]
        bars = ax.bar(x + (idx - 1) * w, vals, w, label=f"对手: {opp}", color=col, edgecolor="black", alpha=0.88)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=9.5)
    ax.set_ylim(20, 96)
    ax.set_ylabel("得分率 (%)", fontsize=11, fontweight="bold")
    ax.set_title("(b) 宿主 Env 分对手得分率对比（每个对手 90 场）", fontsize=12, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.45)

    # (c) Gate 4-1 串行 Tract 推理延迟与峰值耗时
    ax = axes[1, 0]
    gate_models = ["exp033"] + variants
    gate_labels = ["exp033\n(参考)"] + short_labels
    gx = np.arange(len(gate_models))
    probe_ms = [data["gate4_1_checks"][m]["probe_median_ms"] for m in gate_models]
    infer_max_ms = [data["gate4_1_checks"][m]["infer_us_max"] / 1000.0 for m in gate_models]
    gw = 0.34
    gb1 = ax.bar(gx - gw / 2, probe_ms, gw, label="probe_median_ms (128x128 探针中位数)", color="#3498db", edgecolor="black", alpha=0.9)
    gb2 = ax.bar(gx + gw / 2, infer_max_ms, gw, label="infer_us_max / 1000 (单步峰值耗时)", color="#9b59b6", edgecolor="black", alpha=0.85)
    ax.axhline(30.0, color="#e74c3c", linestyle="--", linewidth=1.6, label="Gate 4-1 探针上限 (30.0 ms)")
    for bar, val in zip(gb1, probe_ms):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.5, f"{val:.2f}", ha="center", va="bottom", fontsize=8)
    for bar, val in zip(gb2, infer_max_ms):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.5, f"{val:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(gx)
    ax.set_xticklabels(gate_labels, fontsize=9)
    ax.set_ylim(0, 38)
    ax.set_ylabel("毫秒 (ms)", fontsize=11, fontweight="bold")
    ax.set_title("(c) Gate 4-1 串行准入延迟核验（24,577 参数 / 53.4 KB）", fontsize=12, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.45)

    # (d) BC 验证损失与验证准确率收敛曲线
    ax = axes[1, 1]
    ax2 = ax.twinx()
    line_colors = ["#7f8c8d", "#2b7bba", "#e67e22", "#27ae60", "#9b59b6", "#c0392b"]
    epochs = [1, 2, 3, 4, 5]
    for v, lbl, col in zip(variants, flat_labels, line_colors):
        ep_rows = data["training_summaries"][v]["epochs"]
        vloss = [r["val_loss"] for r in ep_rows]
        vacc = [r["val_acc"] * 100.0 for r in ep_rows]
        ax.plot(epochs, vloss, marker="o", linewidth=1.8, color=col, label=f"{lbl} val_loss")
        ax2.plot(epochs, vacc, marker="s", linestyle="--", linewidth=1.3, color=col, alpha=0.7)
    ax.set_xticks(epochs)
    ax.set_xlabel("训练轮次 (Epoch)", fontsize=11, fontweight="bold")
    ax.set_ylabel("验证集交叉熵损失 (val_loss，实线)", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("验证集动作准确率 (%，虚线)", fontsize=10.5, fontweight="bold")
    ax.set_title("(d) BC 训练收敛曲线（data/exp083_k8.jsonl.gz 450k 行）", fontsize=12, fontweight="bold")
    ax.legend(loc="center right", fontsize=8.2, frameon=True)
    ax.grid(True, linestyle="--", alpha=0.4)

    fig.suptitle("EXP-090：9 通道连续测地进攻势能函数族综合性能与门禁核验", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out1 = IMA_DIR / "exp090_potential_comparison.png"
    plt.savefig(out1, dpi=300)
    plt.close(fig)

    # 图 2：EXP-090 分地图热力图与宿主/独立运行时差异（1x2）
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), dpi=300)
    map_names = list(data["host_env_eval"]["exp090_none"]["by_map"].keys())
    short_maps = [m.replace("-2p-1h", "") for m in map_names]
    mat = np.array([[data["host_env_eval"][v]["by_map"][m]["score_rate"] * 100.0 for v in variants] for m in map_names])

    ax = axes[0]
    im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=30.0, vmax=86.0)
    ax.set_xticks(np.arange(len(variants)))
    ax.set_xticklabels(flat_labels, fontsize=9.5, rotation=15)
    ax.set_yticks(np.arange(len(short_maps)))
    ax.set_yticklabels(short_maps, fontsize=9.5)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_col = "white" if val >= 68.0 else "black"
            ax.text(j, i, f"{val:.1f}%", ha="center", va="center", color=txt_col, fontsize=8.8, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("得分率 (%)", fontsize=10)
    ax.set_title("(a) 9 张基准地图 × 6 势能变体宿主 Env 得分率矩阵", fontsize=12, fontweight="bold")

    ax = axes[1]
    host_scores = [data["host_vs_standalone_delta_vs_exp033"][v]["host_score_rate"] * 100.0 for v in variants]
    sa_scores = [data["host_vs_standalone_delta_vs_exp033"][v]["standalone_score_rate"] * 100.0 for v in variants]
    deltas = [data["host_vs_standalone_delta_vs_exp033"][v]["score_rate_delta_pp"] for v in variants]
    bw = 0.34
    hb = ax.bar(x - bw / 2, host_scores, bw, label="宿主 Env（连续通道 8）", color="#2b7bba", edgecolor="black", alpha=0.9)
    sb = ax.bar(x + bw / 2, sa_scores, bw, label="独立 tinybrains ONNX（离散 {0,1}）", color="#e67e22", edgecolor="black", alpha=0.88)
    for idx in range(len(variants)):
        top_y = max(host_scores[idx], sa_scores[idx]) + 1.8
        dval = deltas[idx]
        dcol = "#1e8449" if dval >= 0 else "#c0392b"
        ax.text(x[idx], top_y, f"Δ={dval:+.2f} pp", ha="center", va="bottom", fontsize=9, fontweight="bold", color=dcol)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=9.5)
    ax.set_ylim(50, 90)
    ax.set_ylabel("对阵 exp033 得分率 (%)", fontsize=11, fontweight="bold")
    ax.set_title("(b) 训练/部署边界差值：宿主 Env 对比独立 ONNX（对阵 exp033, 90 场）", fontsize=12, fontweight="bold")
    ax.legend(loc="lower left", fontsize=9.5, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.45)

    fig.suptitle("EXP-090：分地图稳定性与宿主/独立运行时边界影响分析", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out2 = IMA_DIR / "exp090_map_and_train_serve_gap.png"
    plt.savefig(out2, dpi=300)
    plt.close(fig)


def generate_exp091_plots() -> None:
    base_data = _load_json("runs/exp091/exp091_baseline_results.json")
    abl_data = _load_json("runs/exp091/exp091_ablations_results.json")

    variants_map = {
        "baseline_421": base_data["variants"]["baseline_421"],
        "EXP-091A": abl_data["variants"]["EXP-091A"],
        "EXP-091A_mcmf_matched": abl_data["variants"]["EXP-091A_mcmf_matched"],
        "EXP-091B": abl_data["variants"]["EXP-091B"],
        "EXP-091C": abl_data["variants"]["EXP-091C"],
    }
    order = ["baseline_421", "EXP-091A", "EXP-091A_mcmf_matched", "EXP-091B", "EXP-091C"]
    labels = ["4.2.1 原生对照", "EXP-091A\n(稳定匹配)", "EXP-091A\n(匹配边界 MCMF)", "EXP-091B\n(空间区块)", "EXP-091C\n(磁力斥力)"]
    gate_summary = abl_data["metadata"]["single_mechanism_gate_summary"]

    # 图 3：EXP-091 总体表现与分对手对比（1x2）
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), dpi=300)
    x = np.arange(len(order))
    w = 0.25

    ax = axes[0]
    scores = [variants_map[v]["overall_benchmark"]["score_rate"] * 100.0 for v in order]
    wins = [variants_map[v]["overall_benchmark"]["win_rate"] * 100.0 for v in order]
    razes = [variants_map[v]["overall_benchmark"]["enemy_hill_raze_rate"] * 100.0 for v in order]
    ci_lo = [(variants_map[v]["overall_benchmark"]["score_rate"] - variants_map[v]["overall_benchmark"]["score_rate_ci95"][0]) * 100.0 for v in order]
    ci_hi = [(variants_map[v]["overall_benchmark"]["score_rate_ci95"][1] - variants_map[v]["overall_benchmark"]["score_rate"]) * 100.0 for v in order]

    b1 = ax.bar(
        x - w,
        scores,
        w,
        yerr=[ci_lo, ci_hi],
        capsize=4,
        label="得分率 (%) [95% SEM CI]",
        color="#2b7bba",
        edgecolor="black",
        alpha=0.9,
    )
    ax.bar(x, wins, w, label="纯胜率 (%)", color="#27ae60", edgecolor="black", alpha=0.85)
    ax.bar(x + w, razes, w, label="敌丘摧毁率 (%)", color="#e67e22", edgecolor="black", alpha=0.85)
    ax.axhline(scores[0], color="#34495e", linestyle="--", linewidth=1.2, alpha=0.8)

    for idx, (bar, val, v) in enumerate(zip(b1, scores, order)):
        ax.text(bar.get_x() + bar.get_width() / 2, val + ci_hi[idx] + 0.6, f"{val:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        if v == "baseline_421":
            badge, bcol = "CONTROL", "#34495e"
        else:
            passed = gate_summary[v]["gate_pass"]
            badge = "GATE PASS" if passed else "GATE FAIL"
            bcol = "#1e8449" if passed else "#c0392b"
        ax.text(x[idx], 71.8, badge, ha="center", va="center", fontsize=8.5, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.25", facecolor=bcol, edgecolor="none"))

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(70, 102)
    ax.set_ylabel("百分比 (%)", fontsize=11, fontweight="bold")
    ax.set_title("(a) 360 场基准对比：得分率、纯胜率与敌丘摧毁率", fontsize=12, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.8, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.45)

    ax = axes[1]
    opps = ["MCMFTeacher", "TacticalLocalTeacher", "exp085_fix", "exp033", "baseline_421"]
    opp_labels = ["MCMFTeacher", "TacticalLocal", "exp085_fix", "exp033", "直接对阵 4.2.1"]
    opp_colors = ["#2b7bba", "#9b59b6", "#27ae60", "#e67e22", "#e74c3c"]
    bw = 0.15
    for idx, (opp, olbl, col) in enumerate(zip(opps, opp_labels, opp_colors)):
        vals = []
        xpos = []
        for j, v in enumerate(order):
            if opp in variants_map[v]["by_opponent"]:
                vals.append(variants_map[v]["by_opponent"][opp]["score_rate"] * 100.0)
                xpos.append(j + (idx - 2) * bw)
        bars = ax.bar(xpos, vals, bw, label=olbl, color=col, edgecolor="black", alpha=0.88)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}", ha="center", va="bottom", fontsize=7)
    ax.axhline(50.0, color="#7f8c8d", linestyle=":", linewidth=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(18, 108)
    ax.set_ylabel("得分率 (%)", fontsize=11, fontweight="bold")
    ax.set_title("(b) 分对手得分率与直接配对 4.2.1 对抗结果（每个对手 90 场）", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5, frameon=True, ncol=2)
    ax.grid(axis="y", linestyle="--", alpha=0.45)

    fig.suptitle("EXP-091：三角色协同底座（4.2.1）与单项机制深化消融总体评测（1,800 场）", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out3 = IMA_DIR / "exp091_ablation_overview.png"
    plt.savefig(out3, dpi=300)
    plt.close(fig)

    # 图 4：EXP-091 机制遥测专用指标（1x3）
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=300)

    # (a) 机制 1：采食稳定匹配
    ax = axes[0]
    m1_vars = ["baseline_421", "EXP-091A", "EXP-091A_mcmf_matched"]
    m1_lbls = ["4.2.1 原生", "EXP-091A\n(稳定匹配)", "EXP-091A\n(匹配 MCMF)"]
    mx = np.arange(len(m1_vars))
    mw = 0.25
    food_100 = [variants_map[v]["overall_benchmark"]["mechanism_telemetry"]["food_per_100_turns"] for v in m1_vars]
    reassign_pct = [variants_map[v]["overall_benchmark"]["mechanism_telemetry"]["cross_turn_reassignment_rate"] * 100.0 for v in m1_vars]
    unmatched_pct = [variants_map[v]["overall_benchmark"]["mechanism_telemetry"]["unmatched_gatherer_ratio"] * 100.0 for v in m1_vars]
    b_food = ax.bar(mx - mw, food_100, mw, label="百回合采食量", color="#27ae60", edgecolor="black", alpha=0.9)
    b_reas = ax.bar(mx, reassign_pct, mw, label="跨回合重分配率 (%)", color="#e67e22", edgecolor="black", alpha=0.9)
    b_unm = ax.bar(mx + mw, unmatched_pct, mw, label="未匹配后勤比例 (%)", color="#7f8c8d", edgecolor="black", alpha=0.85)
    for bars in (b_food, b_reas, b_unm):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
    ax.annotate("重分配 -2.94% 相对\n(门禁要求 <= -10.0%)", xy=(1, reassign_pct[1]), xytext=(0.45, 52),
                arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.2), fontsize=8.2, color="#c0392b", fontweight="bold")
    ax.annotate("MCMF 对照 -11.52%\n(通过匹配门禁)", xy=(2, reassign_pct[2]), xytext=(1.55, 52),
                arrowprops=dict(arrowstyle="->", color="#1e8449", lw=1.2), fontsize=8.2, color="#1e8449", fontweight="bold")
    ax.set_xticks(mx)
    ax.set_xticklabels(m1_lbls, fontsize=9)
    ax.set_ylim(0, 78)
    ax.set_ylabel("数值 / 百分比 (%)", fontsize=10.5, fontweight="bold")
    ax.set_title("(a) 机制 1：采食稳定匹配核心遥测", fontsize=11.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.45)

    # (b) 机制 2：空间区块分割
    ax = axes[1]
    m2_vars = ["baseline_421", "EXP-091B"]
    m2_lbls = ["4.2.1 原生对照", "EXP-091B (空间区块分割)"]
    m2x = np.arange(len(m2_vars))
    m2w = 0.24
    dup_exp = [variants_map[v]["overall_benchmark"]["mechanism_telemetry"]["duplicate_exploration_ratio"] * 100.0 for v in m2_vars]
    cov_pct = [variants_map[v]["overall_benchmark"]["mechanism_telemetry"]["effective_exploration_coverage"] * 100.0 for v in m2_vars]
    rally_pct = [variants_map[v]["overall_benchmark"]["mechanism_telemetry"]["striker_rally_entry_rate"] * 100.0 for v in m2_vars]
    b_dup = ax.bar(m2x - m2w, dup_exp, m2w, label="重复探索比例 (%)", color="#e74c3c", edgecolor="black", alpha=0.88)
    b_cov = ax.bar(m2x, cov_pct, m2w, label="有效探索覆盖率 (%)", color="#2b7bba", edgecolor="black", alpha=0.9)
    b_ral = ax.bar(m2x + m2w, rally_pct, m2w, label="突击组进入集结区 (%)", color="#f39c12", edgecolor="black", alpha=0.9)
    for bars in (b_dup, b_cov, b_ral):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.2f}%", ha="center", va="bottom", fontsize=8)
    ax.text(0.5, 58, "覆盖已经达到 99.19% 天花板\n集结仅为 +1.68 pp (< +5.0 pp)\n采食 -4.05%, 得分 -5.00 pp",
            ha="center", va="center", fontsize=8.5, fontweight="bold", color="#c0392b",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#fdecea", edgecolor="#c0392b"))
    ax.set_xticks(m2x)
    ax.set_xticklabels(m2_lbls, fontsize=9.5)
    ax.set_ylim(0, 114)
    ax.set_ylabel("百分比 (%)", fontsize=10.5, fontweight="bold")
    ax.set_title("(b) 机制 2：空间区块分割核心遥测", fontsize=11.5, fontweight="bold")
    ax.legend(loc="center left", fontsize=8, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.45)

    # (c) 机制 3：局部磁力斥力
    ax = axes[2]
    ax_r = ax.twinx()
    m3_vars = ["baseline_421", "EXP-091C"]
    m3_lbls = ["4.2.1 原生对照", "EXP-091C (局部磁力斥力)"]
    m3x = np.arange(len(m3_vars))
    m3w = 0.24
    cont_pct = [variants_map[v]["overall_benchmark"]["mechanism_telemetry"]["pre_arbitration_friendly_contention_rate"] * 100.0 for v in m3_vars]
    mass_pct = [variants_map[v]["overall_benchmark"]["mechanism_telemetry"]["striker_massing_rate"] * 100.0 for v in m3_vars]
    bneck_turns = [variants_map[v]["overall_benchmark"]["mechanism_telemetry"]["bottleneck_blocked_turns"] for v in m3_vars]

    b_con = ax.bar(m3x - m3w, cont_pct, m3w, label="仲裁前友军争用率 (%)", color="#27ae60", edgecolor="black", alpha=0.9)
    b_mas = ax.bar(m3x, mass_pct, m3w, label="突击组集结率 (%)", color="#2b7bba", edgecolor="black", alpha=0.9)
    b_bne = ax_r.bar(m3x + m3w, bneck_turns, m3w, label="窄口阻塞回合数 (右轴)", color="#e74c3c", edgecolor="black", alpha=0.85)
    for bar in b_con:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, f"{bar.get_height():.2f}%", ha="center", va="bottom", fontsize=8)
    for bar in b_mas:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, f"{bar.get_height():.2f}%", ha="center", va="bottom", fontsize=8)
    for bar in b_bne:
        ax_r.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 45, f"{int(bar.get_height())}", ha="center", va="bottom", fontsize=8)

    ax.annotate("争用率 -18.88%\n(相对下降)", xy=(1 - m3w, cont_pct[1]), xytext=(0.1, 35),
                arrowprops=dict(arrowstyle="->", color="#1e8449", lw=1.2), fontsize=8.2, color="#1e8449", fontweight="bold")
    ax.annotate("集结率 -8.22 pp\n(未通过 >= -2.0 pp)", xy=(1, mass_pct[1]), xytext=(0.45, 58),
                arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.2), fontsize=8.2, color="#c0392b", fontweight="bold")
    ax_r.annotate("阻塞 +28 回合\n(+1.04%)", xy=(1 + m3w, bneck_turns[1]), xytext=(0.55, 2950),
                  arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.2), fontsize=8.2, color="#c0392b", fontweight="bold")

    ax.set_xticks(m3x)
    ax.set_xticklabels(m3_lbls, fontsize=9.5)
    ax.set_ylim(0, 108)
    ax_r.set_ylim(0, 3400)
    ax.set_ylabel("比例指标 (%)", fontsize=10.5, fontweight="bold")
    ax_r.set_ylabel("窄口阻塞总回合数", fontsize=10.5, fontweight="bold", color="#c0392b")
    ax.set_title("(c) 机制 3：局部磁力斥力核心遥测", fontsize=11.5, fontweight="bold")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.8, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.45)

    fig.suptitle("EXP-091：三项深化机制专用行为遥测与预注册门禁检验对比", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out4 = IMA_DIR / "exp091_mechanism_telemetry.png"
    plt.savefig(out4, dpi=300)
    plt.close(fig)

    # 图 5：分地图热力图与攻坚效率-战损散点图（1x2）
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.5), dpi=300)
    map_names = list(variants_map["baseline_421"]["by_map"].keys())
    short_maps = [m.replace("-2p-1h", "") for m in map_names]
    short_cols = ["4.2.1 对照", "EXP-091A", "091A_mcmf", "EXP-091B", "EXP-091C"]
    mat = np.array([[variants_map[v]["by_map"][m]["score_rate"] * 100.0 for v in order] for m in map_names])

    ax = axes[0]
    im = ax.imshow(mat, cmap="RdYlGn", aspect="auto", vmin=60.0, vmax=100.0)
    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels(short_cols, fontsize=9.5, rotation=15)
    ax.set_yticks(np.arange(len(short_maps)))
    ax.set_yticklabels(short_maps, fontsize=9.5)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_col = "white" if val >= 93.0 or val <= 67.0 else "black"
            ax.text(j, i, f"{val:.1f}%", ha="center", va="center", color=txt_col, fontsize=8.8, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("得分率 (%)", fontsize=10)
    ax.set_title("(a) 9 张基准地图 × 5 变体得分率热力矩阵（每个格子 40 场）", fontsize=12, fontweight="bold")

    ax = axes[1]
    sc_colors = ["#34495e", "#2b7bba", "#16a085", "#e74c3c", "#8e44ad"]
    sc_labels = ["4.2.1 对照 (87.92%)", "EXP-091A (88.89%)", "EXP-091A_mcmf (88.89%)", "EXP-091B (82.92%)", "EXP-091C (93.89%)"]
    offsets = [(0.15, -0.008), (0.15, 0.004), (-0.9, 0.004), (0.15, 0.005), (0.15, 0.004)]
    for v, col, lbl, (dx, dy) in zip(order, sc_colors, sc_labels, offsets):
        ob = variants_map[v]["overall_benchmark"]
        d2r = ob["discovery_to_raze_turns"]["mean_turns"]
        exch = ob["assault_battle_loss"]["assault_exchange_ratio"]
        ants = ob["mean_own_ants"]
        ax.scatter(d2r, exch, s=ants * 32.0, color=col, edgecolor="black", alpha=0.85, linewidth=1.3, label=f"{lbl}, ants={ants:.2f}")
        ax.text(d2r + dx, exch + dy, f"{v}\n({d2r:.2f}t, {exch:.3f})", fontsize=8.5, fontweight="bold", color=col)
    ax.set_xlabel("发现到摧毁平均回合数 (discovery_to_raze_turns，越小越快)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("攻坚战损比 (assault_exchange_ratio，越高越优)", fontsize=10.5, fontweight="bold")
    ax.set_xlim(33.5, 39.2)
    ax.set_ylim(1.48, 1.64)
    ax.set_title("(b) 攻坚速度与战损比权衡（气泡面积正比于场均己方蚂蚁数量）", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.3, frameon=True)
    ax.grid(True, linestyle="--", alpha=0.45)

    fig.suptitle("EXP-091：分地图稳定性热点与攻坚效率-战损权衡", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out5 = IMA_DIR / "exp091_map_heatmap_and_tradeoff.png"
    plt.savefig(out5, dpi=300)
    plt.close(fig)


def generate_exp092_plots() -> None:
    data = _load_json("runs/exp092/exp092_results.json")
    dp = data["dagger_progression"]

    # 图 6：EXP-092 DAgger 8 轮演进与准入核验（2x2）
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), dpi=300)

    # (a) 固定 30k 留出集跨检查点一致率进展对比 92% 门禁
    ax = axes[0, 0]
    ckpt_keys = ["exp090_linear", "exp092_pretrain"] + [f"exp092_iter{k}" for k in range(1, 9)]
    ckpt_labels = ["090_lin", "pretrain", "k1", "k2", "k3", "k4", "k5", "k6", "k7", "k8"]
    hx = np.arange(len(ckpt_keys))
    hc = dp["heldout_checkpoints"]
    overall_h = [hc[k]["overall_agreement"] * 100.0 for k in ckpt_keys]
    trans_h = [hc[k]["attack_transition_agreement"] * 100.0 for k in ckpt_keys]
    onset_h = [hc[k]["strict_onset_agreement"] * 100.0 for k in ckpt_keys]

    ax.plot(hx, overall_h, marker="o", linewidth=2.0, color="#2b7bba", label="全局动作吻合率 (overall)")
    ax.plot(hx, trans_h, marker="s", linewidth=2.2, color="#e74c3c", label="攻防转换吻合率 (attack_transition)")
    ax.plot(hx, onset_h, marker="^", linewidth=1.8, color="#27ae60", label="首发转换吻合率 (strict_onset)")
    post_trans = dp["post_k8_rollout"]["attack_transition_agreement"] * 100.0
    ax.scatter([9], [post_trans], marker="D", s=70, color="#8e44ad", zorder=5, label=f"k8 后 20k 在线复核 ({post_trans:.2f}%)")
    ax.axhline(92.0, color="#c0392b", linestyle="--", linewidth=1.7, label="EXP-092 预设准入门槛 (92.00%)")
    ax.annotate(f"k8 留出: {trans_h[-1]:.2f}%\n(缺口 -13.95 pp)", xy=(9, trans_h[-1]), xytext=(5.8, 63),
                arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.3), fontsize=9, fontweight="bold", color="#c0392b")
    ax.set_xticks(hx)
    ax.set_xticklabels(ckpt_labels, fontsize=9)
    ax.set_ylim(35, 98)
    ax.set_ylabel("动作吻合率 (%)", fontsize=11, fontweight="bold")
    ax.set_title("(a) 固定 30k 留出集（344,015 蚂蚁步决策）动作吻合率演进", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.3, frameon=True)
    ax.grid(True, linestyle="--", alpha=0.45)

    # (b) 在线 rollout 动作吻合率与分歧率
    ax = axes[0, 1]
    iters = dp["iterations"]
    kx = np.arange(1, 10)
    k_lbls = [f"k{i}" for i in range(1, 9)] + ["post_k8"]
    on_ov = [it["rollout"]["overall_agreement"] * 100.0 for it in iters] + [dp["post_k8_rollout"]["overall_agreement"] * 100.0]
    on_tr = [it["rollout"]["attack_transition_agreement"] * 100.0 for it in iters] + [dp["post_k8_rollout"]["attack_transition_agreement"] * 100.0]
    on_on = [it["rollout"]["onset_agreement"] * 100.0 for it in iters] + [dp["post_k8_rollout"]["onset_agreement"] * 100.0]
    on_dis = [it["rollout"]["disagreement_rate"] * 100.0 for it in iters] + [dp["post_k8_rollout"]["disagreement_rate"] * 100.0]

    ax.plot(kx, on_ov, marker="o", linewidth=2.0, color="#2b7bba", label="在线全局吻合率 (%)")
    ax.plot(kx, on_tr, marker="s", linewidth=2.1, color="#e74c3c", label="在线攻防转换吻合率 (%)")
    ax.plot(kx, on_on, marker="^", linewidth=1.8, color="#27ae60", label="在线首发发现吻合率 (%)")
    ax.plot(kx, on_dis, marker="x", linestyle=":", linewidth=1.8, color="#7f8c8d", label="总体分歧率 (%)")
    ax.axhline(92.0, color="#c0392b", linestyle="--", linewidth=1.5, label="92.00% 门槛线")
    ax.set_xticks(kx)
    ax.set_xticklabels(k_lbls, fontsize=9)
    ax.set_ylim(20, 96)
    ax.set_ylabel("百分比 (%)", fontsize=11, fontweight="bold")
    ax.set_title("(b) k1..k8 在线交互推演（40k/轮）与 k8 后复核吻合率", fontsize=12, fontweight="bold")
    ax.legend(loc="center right", fontsize=8.3, frameon=True)
    ax.grid(True, linestyle="--", alpha=0.45)

    # (c) 数据集累计规模增长与训练验证精度/损失
    ax = axes[1, 0]
    ax2 = ax.twinx()
    stages = ["pretrain"] + [f"k{i}" for i in range(1, 9)]
    sx = np.arange(len(stages))
    agg_k = [dp["d0_collection"]["rows"] / 1000.0] + [it["aggregated_rows"] / 1000.0 for it in iters]
    val_accs = [dp["pretrain"]["final_val_acc"] * 100.0] + [it["training"]["final_val_acc"] * 100.0 for it in iters]
    val_losses = [dp["pretrain"]["best_val_loss"]] + [it["training"]["best_val_loss"] for it in iters]

    ax.bar(sx, agg_k, 0.45, color="#aed6f1", edgecolor="#2b7bba", label="累计聚合样本行数 (千行)", alpha=0.85)
    ax2.plot(sx, val_accs, marker="o", linewidth=2.0, color="#1e8449", label="终轮验证准确率 (%) [右轴]")
    ax2.plot(sx, [v * 100.0 for v in val_losses], marker="s", linestyle="--", linewidth=1.8, color="#d35400", label="最佳验证损失 ×100 [右轴]")
    for xi, rk in zip(sx, agg_k):
        ax.text(xi, rk + 8, f"{int(rk)}k", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(sx)
    ax.set_xticklabels(stages, fontsize=9)
    ax.set_ylim(0, 460)
    ax2.set_ylim(45, 92)
    ax.set_ylabel("累计样本规模 (k 行)", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("验证准确率 (%) / 损失×100", fontsize=10.5, fontweight="bold")
    ax.set_title("(c) DAgger 样本聚合规模（80k -> 400k）与验证集拟合趋势", fontsize=12, fontweight="bold")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    # (d) 准入体积与无负载串行 Tract 推理延迟
    ax = axes[1, 1]
    adm_keys = ["exp033", "exp092_pretrain"] + [f"exp092_iter{i}" for i in range(1, 9)] + ["exp092"]
    adm_lbls = ["exp033", "pre", "k1", "k2", "k3", "k4", "k5", "k6", "k7", "k8", "exp092"]
    ax_idx = np.arange(len(adm_keys))
    adm = data["admission_checks"]
    probes = [adm[k]["probe_median_ms"] for k in adm_keys]
    infers = [adm[k]["infer_us_max"] / 1000.0 for k in adm_keys]
    aw = 0.36
    ax.bar(ax_idx - aw / 2, probes, aw, color="#3498db", edgecolor="black", label="probe_median_ms (128x128)")
    ax.bar(ax_idx + aw / 2, infers, aw, color="#9b59b6", edgecolor="black", alpha=0.85, label="infer_us_max / 1000")
    ax.axhline(30.0, color="#e74c3c", linestyle="--", linewidth=1.6, label="Gate 4-1 探针阈值 (30.0 ms)")
    ax.set_xticks(ax_idx)
    ax.set_xticklabels(adm_lbls, fontsize=8.5, rotation=20)
    ax.set_ylim(0, 44)
    ax.set_ylabel("毫秒 (ms)", fontsize=11, fontweight="bold")
    ax.set_title("(d) 全检查点准入耗时核验（S'=53,438 B / 40.77%, 202/202 往返通过）", fontsize=12, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.3, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.45)

    fig.suptitle("EXP-092：3.0x 攻防转换加权 8 轮 DAgger 蒸馏演进与门禁判定", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out6 = IMA_DIR / "exp092_dagger_progression.png"
    plt.savefig(out6, dpi=300)
    plt.close(fig)

    # 图 7：EXP-092 分对手双向对战与分地图性能分布（1x2）
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), dpi=300)

    ax = axes[0]
    opp_order = ["exp033", "exp085_fix", "exp090_linear", "MCMFTeacher", "TacticalLocalTeacher", "ThreeRoleTeacher"]
    opp_short = ["exp033", "exp085_fix", "exp090_linear", "MCMFTeacher", "TacticalLocal", "ThreeRole\n(Oracle)"]
    ox = np.arange(len(opp_order))
    ow = 0.34
    host_by_opp = data["host_env_eval"]["by_opponent"]
    sa_by_opp = data["standalone_onnx_eval"]["by_opponent"]
    delta_by_opp = data["host_vs_standalone_delta"]

    host_vals = [host_by_opp[o]["score_rate"] * 100.0 for o in opp_order]
    hb = ax.bar(ox - ow / 2, host_vals, ow, color="#2b7bba", edgecolor="black", alpha=0.9, label="宿主 Env（连续势能通道 8）")
    for idx, val in enumerate(host_vals):
        ax.text(ox[idx] - ow / 2, val + 1.2, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    sa_x = []
    sa_vals = []
    for idx, o in enumerate(opp_order):
        if o in sa_by_opp:
            sa_x.append(idx + ow / 2)
            sa_vals.append(sa_by_opp[o]["score_rate"] * 100.0)
    sb = ax.bar(sa_x, sa_vals, ow, color="#e67e22", edgecolor="black", alpha=0.88, label="独立 tinybrains ONNX（离散 {0,1}）")
    for idx, (xi, val) in enumerate(zip(sa_x, sa_vals)):
        o = opp_order[idx]
        dpp = delta_by_opp[o]["score_rate_delta_pp"]
        ax.text(xi, val + 1.2, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
        ax.text(idx, max(host_vals[idx], val) + 6.5, f"Δ={dpp:+.2f} pp", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#c0392b")

    ax.axhline(50.0, color="#7f8c8d", linestyle=":", linewidth=1.2)
    ax.set_xticks(ox)
    ax.set_xticklabels(opp_short, fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_ylabel("得分率 (%)", fontsize=11, fontweight="bold")
    ax.set_title("(a) 宿主 Env（540 场）与独立 ONNX（270 场）分对手对战得分率", fontsize=12, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.8, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.45)

    ax = axes[1]
    bm_map = data["host_env_eval"]["by_map_benchmark"]
    m_keys = list(bm_map.keys())
    m_short = [m.replace("-2p-1h", "") for m in m_keys]
    m_scores = [bm_map[m]["score_rate"] * 100.0 for m in m_keys]
    my = np.arange(len(m_keys))
    m_colors = ["#27ae60" if s >= 70.0 else ("#2b7bba" if s >= 55.0 else "#e74c3c") for s in m_scores]
    bars = ax.barh(my, m_scores, color=m_colors, edgecolor="black", alpha=0.88)
    overall_bm = data["host_env_eval"]["overall_benchmark"]["score_rate"] * 100.0
    ax.axvline(overall_bm, color="#34495e", linestyle="--", linewidth=1.6, label=f"4 冻结对手总平均分 ({overall_bm:.2f}%)")
    for bar, val in zip(bars, m_scores):
        ax.text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", ha="left", fontsize=9, fontweight="bold")
    ax.set_yticks(my)
    ax.set_yticklabels(m_short, fontsize=9.5)
    ax.set_xlim(0, 96)
    ax.set_xlabel("基准对战得分率 (%)", fontsize=11, fontweight="bold")
    ax.set_title("(b) 9 张基准地图分布偏移剖析（每张地图 40 场）", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9.2, frameon=True)
    ax.grid(axis="x", linestyle="--", alpha=0.45)

    fig.suptitle("EXP-092：终局实战评测、宿主/独立运行时差值与分地图性能退化剖析", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out7 = IMA_DIR / "exp092_eval_and_gap.png"
    plt.savefig(out7, dpi=300)
    plt.close(fig)


def main() -> None:
    generate_exp090_plots()
    generate_exp091_plots()
    generate_exp092_plots()
    print("Generated all 7 EXP-090..092 300 DPI PNG plots in tinybrain/ima/")


if __name__ == "__main__":
    main()
