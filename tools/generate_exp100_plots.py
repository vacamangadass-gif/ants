import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = [
    "Noto Sans CJK SC",
    "WenQuanYi Zen Hei",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "tinybrain" / "ima"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _read_json(rel_path: str) -> dict | list:
    path = ROOT / rel_path
    return json.loads(path.read_text(encoding="utf-8"))


def generate_training_and_dagger_telemetry() -> Path:
    stages = [
        ("pretrain", "预训练 D0 (250k)"),
        ("k1", "DAgger k1 (350k)"),
        ("k2", "DAgger k2 (450k)"),
        ("k3", "DAgger k3 (550k)"),
        ("k4", "DAgger k4 (650k)"),
    ]
    summary = _read_json("runs/exp100/pipeline_summary.json")
    d0_stats = _read_json("data/exp100_d0.stats.json")

    ep_x: list[int] = []
    train_loss: list[float] = []
    val_loss: list[float] = []
    train_acc: list[float] = []
    val_acc: list[float] = []
    boundaries: list[tuple[int, str]] = []

    cursor = 0
    for key, label in stages:
        hist = _read_json(f"runs/exp100/{key}/history.json")
        boundaries.append((cursor + 1, label))
        for item in hist["epochs"]:
            cursor += 1
            ep_x.append(cursor)
            train_loss.append(float(item["train_loss"]))
            val_loss.append(float(item["val_loss"]))
            train_acc.append(float(item["train_acc"]) * 100.0)
            val_acc.append(float(item["val_acc"]) * 100.0)

    fig, axes = plt.subplots(2, 2, figsize=(16, 11), dpi=300)

    # 1. 训练与留出验证损失曲线
    ax1 = axes[0, 0]
    ax1.plot(ep_x, train_loss, label="训练集损失 (Train Loss)", color="#1f77b4", linewidth=2.0)
    ax1.plot(ep_x, val_loss, label="对局分组留出损失 (Held-out Loss)", color="#d62728", linewidth=2.0, linestyle="--")
    for b_idx, (start_ep, label) in enumerate(boundaries):
        if b_idx > 0:
            ax1.axvline(start_ep - 0.5, color="#7f8c8d", linestyle=":", linewidth=1.2)
        ax1.text(start_ep + 0.2, max(train_loss) * 0.98, label.split()[0], fontsize=8.5, color="#34495e", rotation=90, va="top")
    ax1.set_title("EXP-100 全阶段训练与对局分组留出损失曲线 (46 个轮次)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("累计训练轮次 (Epoch)", fontsize=10.5)
    ax1.set_ylabel("交叉熵损失 (Cross-Entropy)", fontsize=10.5)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper right", fontsize=9.5)

    # 2. 训练与留出验证准确率曲线
    ax2 = axes[0, 1]
    ax2.plot(ep_x, train_acc, label="训练集准确率 (%)", color="#2ca02c", linewidth=2.0)
    ax2.plot(ep_x, val_acc, label="留出集准确率 (%)", color="#ff7f0e", linewidth=2.0, linestyle="--")
    for b_idx, (start_ep, label) in enumerate(boundaries):
        if b_idx > 0:
            ax2.axvline(start_ep - 0.5, color="#7f8c8d", linestyle=":", linewidth=1.2)
        ax2.text(start_ep + 0.2, min(val_acc) + 0.4, label.split()[0], fontsize=8.5, color="#34495e", rotation=90, va="bottom")
    ax2.annotate(
        f"k4 终态: 训练 {train_acc[-1]:.1f}% / 留出 {val_acc[-1]:.1f}%",
        xy=(ep_x[-1], val_acc[-1]),
        xytext=(ep_x[-1] - 16, val_acc[-1] - 3.5),
        arrowprops=dict(arrowstyle="->", color="#ff7f0e", lw=1.4),
        fontsize=9.5,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff5e6", edgecolor="#ff7f0e"),
    )
    ax2.set_title("EXP-100 训练与留出准确率演进 (D4 增强 + EMA 平滑)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("累计训练轮次 (Epoch)", fontsize=10.5)
    ax2.set_ylabel("动作吻合准确率 (%)", fontsize=10.5)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="lower right", fontsize=9.5)

    # 3. DAgger 分歧率收敛与单轮标注蚂蚁数量规模
    ax3 = axes[1, 0]
    iters = summary["iterations"]
    k_labels = [f"DAgger k{it['k']}\n({(250 + it['k'] * 100)}k)" for it in iters]
    dis_pct = [float(it["rollout"]["disagreement_rate"]) * 100.0 for it in iters]
    ant_m = [float(it["rollout"]["ant_decisions"]) / 1e6 for it in iters]
    x_k = np.arange(len(k_labels))

    ax3_bar = ax3.twinx()
    bars = ax3_bar.bar(x_k, ant_m, width=0.42, alpha=0.25, color="#3498db", edgecolor="#2980b9", label="推演决策蚂蚁数 (百万)")
    line = ax3.plot(x_k, dis_pct, marker="o", markersize=8, linewidth=2.4, color="#c0392b", label="教师-学生分歧率 (%)")
    for idx, (val, mval) in enumerate(zip(dis_pct, ant_m)):
        ax3.annotate(f"{val:.2f}%", xy=(idx, val), xytext=(0, 8), textcoords="offset points", ha="center", fontweight="bold", color="#c0392b", fontsize=9.5)
        ax3_bar.annotate(f"{mval:.2f}M", xy=(idx, mval), xytext=(0, 4), textcoords="offset points", ha="center", color="#2471a3", fontsize=8.5)
    ax3.set_title("EXP-100 四轮 DAgger 推演分歧率收敛与标注规模", fontsize=12, fontweight="bold")
    ax3.set_xticks(x_k)
    ax3.set_xticklabels(k_labels, fontsize=9.5)
    ax3.set_ylabel("分歧率 (%)", fontsize=10.5, color="#c0392b")
    ax3_bar.set_ylabel("蚂蚁单步决策数 (百万)", fontsize=10.5, color="#2471a3")
    ax3.set_ylim(35.0, 55.0)
    ax3_bar.set_ylim(0.0, 4.6)
    ax3.grid(True, axis="y", linestyle="--", alpha=0.4)
    handles = line + [bars]
    ax3.legend(handles, [h.get_label() for h in handles], loc="upper right", fontsize=9)

    # 4. 650,000 行分层多席位多蚁穴采样桶构成
    ax4 = axes[1, 1]
    bucket_order = ["2p-1h", "2p-multi", "4p-1h", "4p-multi", "6p-all", "basic-3p-8p"]
    bucket_names = {
        "2p-1h": "2p 单蚁穴 (22%)",
        "2p-multi": "2p 多蚁穴 (26%)",
        "4p-1h": "4p 单蚁穴 (13%)",
        "4p-multi": "4p 多蚁穴 (21%)",
        "6p-all": "6p 全部蚁穴 (13%)",
        "basic-3p-8p": "官方 3p/8p (5%)",
    }
    stage_names = ["D0 采集\n(250k)", "k1 增量\n(100k)", "k2 增量\n(100k)", "k3 增量\n(100k)", "k4 增量\n(100k)"]
    bucket_counts: dict[str, list[float]] = {b: [] for b in bucket_order}
    for b in bucket_order:
        bucket_counts[b].append(float(d0_stats["buckets"][b]) / 1000.0)
        for it in iters:
            bucket_counts[b].append(float(it["rollout"]["buckets"][b]) / 1000.0)

    palette = ["#2b7bba", "#1abc9c", "#f39c12", "#d35400", "#8e44ad", "#7f8c8d"]
    bottom = np.zeros(len(stage_names))
    x_s = np.arange(len(stage_names))
    for b, col in zip(bucket_order, palette):
        vals = np.array(bucket_counts[b])
        ax4.bar(x_s, vals, bottom=bottom, width=0.52, label=bucket_names[b], color=col, edgecolor="white", linewidth=0.6)
        bottom += vals
    for idx, tot in enumerate(bottom):
        ax4.text(idx, tot + 5.0, f"{int(tot)}k", ha="center", fontweight="bold", fontsize=9.5)
    ax4.set_title("650,000 行分层棋盘桶样本配额构成 (零线上地图重叠)", fontsize=12, fontweight="bold")
    ax4.set_xticks(x_s)
    ax4.set_xticklabels(stage_names, fontsize=9.5)
    ax4.set_ylabel("样本行数 (千行)", fontsize=10.5)
    ax4.set_ylim(0, 290)
    ax4.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax4.legend(loc="upper right", fontsize=8.5, ncol=2)

    plt.tight_layout()
    out_file = OUTPUT_DIR / "exp100_training_and_dagger_telemetry.png"
    plt.savefig(out_file, dpi=300)
    plt.close(fig)
    return out_file


def generate_stay_calibration_and_probes() -> Path:
    probes = _read_json("runs/audit_idea010/verifier/stage_b_probes_vs_085fix.json")
    sweep = _read_json("runs/exp101/stay_calibration_sweep.json")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.8), dpi=300)

    # 1. Stage B 18 张棋盘仲裁探针对比 (rounds=3 vs rounds=5 / detour_bias=6.0)
    ax1 = axes[0]
    probe_keys = ["exp085_fix", "exp100_arb_probe", "exp100_arb_r5_b0", "exp100_arb_r5_b6"]
    probe_labels = [
        "exp085_fix\n(基线 2ch)",
        "exp100_arb_probe\n(r=3, b=0 [PASS])",
        "r5_b0 探针\n(r=5, b=0 [FAIL])",
        "r5_b6 探针\n(r=5, b=6 [FAIL])",
    ]
    rank_vals = [float(probes["models"][k]["weighted_live_rank_pct"]) for k in probe_keys]
    hold_vals = [float(probes["models"][k]["overall"]["hold_rate"]) * 100.0 for k in probe_keys]
    oh_vals = [float(probes["models"][k]["overall"]["on_own_hill_hold_rate"]) * 100.0 for k in probe_keys]
    fcoll_vals = [float(probes["models"][k]["overall"]["friendly_collision_rate"]) * 100.0 for k in probe_keys]

    x = np.arange(len(probe_keys))
    w = 0.25
    ax1.bar(x - w, hold_vals, width=w, label="全局 HOLD 率 (%)", color="#e67e22", edgecolor="black", linewidth=0.7)
    ax1.bar(x, oh_vals, width=w, label="己方蚁穴 HOLD 率 (%)", color="#e74c3c", edgecolor="black", linewidth=0.7)
    ax1.bar(x + w, fcoll_vals, width=w, label="友方碰撞率 (%)", color="#3498db", edgecolor="black", linewidth=0.7)
    ax1.axhline(8.0, color="#c0392b", linestyle="--", linewidth=1.4, label="全局 HOLD 门禁上限 (8.0%)")
    ax1.axhline(5.0, color="#8e44ad", linestyle=":", linewidth=1.4, label="己方蚁穴 HOLD 门禁上限 (5.0%)")

    for idx in range(len(probe_keys)):
        ax1.text(idx - w, hold_vals[idx] + 0.5, f"{hold_vals[idx]:.2f}%", ha="center", fontsize=8.5, fontweight="bold")
        ax1.text(idx, oh_vals[idx] + 0.5, f"{oh_vals[idx]:.2f}%", ha="center", fontsize=8.5)
        ax1.text(idx + w, fcoll_vals[idx] + 0.5, f"{fcoll_vals[idx]:.2f}%", ha="center", fontsize=8.5)
        ax1.text(idx, 24.8, f"加权名次\n{rank_vals[idx]:.2f}%", ha="center", fontsize=8.8, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="#eef6fc", edgecolor="#2b7bba"))

    ax1.set_title("零次重新训练 18 张棋盘 Stage B 仲裁轮数与改道偏置探针对比", fontsize=12, fontweight="bold", pad=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels(probe_labels, fontsize=9)
    ax1.set_ylabel("行为比率 (%)", fontsize=10.5)
    ax1.set_ylim(0.0, 28.0)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", fontsize=8.5)

    # 2. STAY 对数几率偏置校准扫描曲线
    ax2 = axes[1]
    t_stay = float(sweep["teacher_stay_rate"]) * 100.0
    m100 = sweep["models"]["exp100_k4"]["sweep"]
    m101 = sweep["models"]["exp101"]["sweep"]
    pens = [float(r["stay_pen"]) for r in m100]

    s100_stay = [float(r["raw_stay_rate"]) * 100.0 for r in m100]
    s101_stay = [float(r["raw_stay_rate"]) * 100.0 for r in m101]
    s100_macc = [float(r["move_acc"]) * 100.0 for r in m100]
    s100_acc = [float(r["overall_acc"]) * 100.0 for r in m100]

    ax2.plot(pens, s100_stay, marker="o", linewidth=2.2, color="#1f77b4", label="exp100_k4 预测 STAY 率 (%)")
    ax2.plot(pens, s101_stay, marker="s", linewidth=2.2, color="#27ae60", label="exp101 预测 STAY 率 (%)")
    ax2.axhline(t_stay, color="#7f8c8d", linestyle="--", linewidth=1.6, label=f"教师参考 STAY 率 ({t_stay:.2f}%)")

    ax2_r = ax2.twinx()
    l1 = ax2_r.plot(pens, s100_macc, marker="^", linestyle="-.", linewidth=1.8, color="#d35400", label="exp100_k4 移动动作准确率 (%)")
    l2 = ax2_r.plot(pens, s100_acc, marker="d", linestyle=":", linewidth=1.8, color="#8e44ad", label="exp100_k4 总准确率 (%)")

    # 标注两个选定导出校准点 (-0.75 -> pen=0.75; -0.60 -> pen=0.60)
    idx_075 = pens.index(0.75)
    idx_060 = pens.index(0.60)
    ax2.scatter([0.75], [s100_stay[idx_075]], s=130, color="#c0392b", zorder=6)
    ax2.annotate(
        f"exp100_cal (-0.75)\nSTAY={s100_stay[idx_075]:.2f}%, 精度={s100_acc[idx_075]:.2f}%",
        xy=(0.75, s100_stay[idx_075]),
        xytext=(0.72, s100_stay[idx_075] + 7.0),
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.4),
        fontsize=8.5,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fdecea", edgecolor="#c0392b"),
    )
    ax2.scatter([0.60], [s101_stay[idx_060]], s=130, color="#16a085", zorder=6)
    ax2.annotate(
        f"exp101_cal (-0.60)\nSTAY={s101_stay[idx_060]:.2f}%",
        xy=(0.60, s101_stay[idx_060]),
        xytext=(0.12, 23.0),
        arrowprops=dict(arrowstyle="->", color="#16a085", lw=1.4),
        fontsize=8.5,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#e8f8f5", edgecolor="#16a085"),
    )

    ax2.set_title(f"零开销 STAY 对数几率偏置校准扫描 ({sweep['n_ants']:,} 只蚂蚁切片)", fontsize=12, fontweight="bold", pad=12)
    ax2.set_xlabel("head.bias[4] 扣减偏置量 (stay_pen)", fontsize=10.5)
    ax2.set_ylabel("模型 STAY 输出占比 (%)", fontsize=10.5)
    ax2_r.set_ylabel("动作吻合率 (%)", fontsize=10.5)
    ax2.set_ylim(15.0, 46.0)
    ax2_r.set_ylim(44.0, 62.0)
    ax2.grid(True, linestyle="--", alpha=0.4)
    h_all = ax2.get_lines() + l1 + l2
    ax2.legend(h_all, [h.get_label() for h in h_all], loc="lower left", fontsize=8.2)

    plt.tight_layout()
    out_file = OUTPUT_DIR / "exp100_stay_calibration_and_probes.png"
    plt.savefig(out_file, dpi=300)
    plt.close(fig)
    return out_file


def generate_live76_benchmark() -> Path:
    r_arb = _read_json("runs/exp100_arb/live76_report.json")
    r_uncal = _read_json("runs/exp101/live76_vs_085fix_report.json")
    r_uncal_arb = _read_json("runs/exp101/live76_vs_100arb_report.json")
    r_cal_085 = _read_json("runs/exp101/live76_cal_vs_085fix_report.json")
    r_cal_arb = _read_json("runs/exp101/live76_cal_vs_100arb_report.json")

    model_entries = [
        ("exp085_fix", "exp085_fix\n(前代基线)", r_cal_085["models"]["exp085_fix"], "#7f8c8d"),
        ("exp100_arb", "exp100_arb\n(仲裁补丁 2B)", r_arb["models"]["exp100_arb"], "#f39c12"),
        ("exp100", "exp100\n(650k 未校准)", r_uncal["models"]["exp100"], "#5dade2"),
        ("exp101", "exp101\n(MAPPO 未校准)", r_uncal["models"]["exp101"], "#58d68d"),
        ("exp100_cal", "exp100_cal\n(主推校准版)", r_cal_085["models"]["exp100_cal"], "#1f77b4"),
        ("exp101_cal", "exp101_cal\n(MAPPO 校准版)", r_cal_085["models"]["exp101_cal"], "#27ae60"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.5), dpi=300)

    # 1. 76 张棋盘加权及分切片名次得分率
    ax1 = axes[0, 0]
    slice_labels = ["天梯加权", "2p", "4p", "6p", "1h", "2h", "3h"]
    x_s = np.arange(len(slice_labels))
    w = 0.13
    for m_idx, (_key, label, mdata, col) in enumerate(model_entries):
        vals = [
            float(mdata["weighted_live_rank_pct"]),
            float(mdata["by_seat"]["2p"]["rank_pct"]),
            float(mdata["by_seat"]["4p"]["rank_pct"]),
            float(mdata["by_seat"]["6p"]["rank_pct"]),
            float(mdata["by_hills"]["1h"]["rank_pct"]),
            float(mdata["by_hills"]["2h"]["rank_pct"]),
            float(mdata["by_hills"]["3h"]["rank_pct"]),
        ]
        offset = (m_idx - (len(model_entries) - 1) / 2.0) * w
        ax1.bar(x_s + offset, vals, width=w, label=label.replace("\n", " "), color=col, edgecolor="black", linewidth=0.5)
    ax1.set_title("76 张线上赛季棋盘加权及分席位/蚁穴名次得分率对比", fontsize=12, fontweight="bold")
    ax1.set_xticks(x_s)
    ax1.set_xticklabels(slice_labels, fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("名次得分率 (%)", fontsize=10.5)
    ax1.set_ylim(75.0, 103.5)
    ax1.axhline(100.0, color="#95a5a6", linestyle="--", linewidth=1.0)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="lower right", fontsize=8.0, ncol=2)

    # 2. 行为健康指标对比 (HOLD%, osc2%, 友方碰撞率×10, K/D)
    ax2 = axes[0, 1]
    x_m = np.arange(len(model_entries))
    hold_pct = [float(m[2]["overall"]["hold_rate"]) * 100.0 for m in model_entries]
    osc2_pct = [float(m[2]["overall"]["osc2_rate"]) * 100.0 for m in model_entries]
    fcoll_permille = [float(m[2]["overall"]["friendly_collision_rate"]) * 1000.0 for m in model_entries]

    bw = 0.25
    ax2.bar(x_m - bw, hold_pct, width=bw, label="全局 HOLD 率 (%)", color="#e67e22", edgecolor="black", linewidth=0.6)
    ax2.bar(x_m, osc2_pct, width=bw, label="两步往返震荡 osc2 (%)", color="#8e44ad", edgecolor="black", linewidth=0.6)
    ax2.bar(x_m + bw, fcoll_permille, width=bw, label="友方碰撞率 (‰)", color="#2980b9", edgecolor="black", linewidth=0.6)
    ax2.axhline(8.0, color="#c0392b", linestyle="--", linewidth=1.4, label="HOLD 门禁线 (8.0%)")

    for idx in range(len(model_entries)):
        ax2.text(idx - bw, hold_pct[idx] + 0.5, f"{hold_pct[idx]:.2f}", ha="center", fontsize=7.8, fontweight="bold")
        ax2.text(idx, osc2_pct[idx] + 0.5, f"{osc2_pct[idx]:.1f}", ha="center", fontsize=7.8)
        ax2.text(idx + bw, fcoll_permille[idx] + 0.5, f"{fcoll_permille[idx]:.2f}", ha="center", fontsize=7.8)

    ax2.set_title("76 张棋盘配对行为健康与门禁核验 (HOLD% / osc2% / 友方碰撞‰)", fontsize=12, fontweight="bold")
    ax2.set_xticks(x_m)
    ax2.set_xticklabels([m[1] for m in model_entries], fontsize=8.5)
    ax2.set_ylabel("指标数值 (% 或 ‰)", fontsize=10.5)
    ax2.set_ylim(0.0, 31.0)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(loc="upper right", fontsize=8.3)

    # 3. 272 场配对摧毁敌方蚁穴数、损失蚁穴数与战损比 K/D
    ax3 = axes[1, 0]
    razed = [int(m[2]["overall"]["hills_razed"]) for m in model_entries]
    lost = [int(m[2]["overall"]["hills_lost"]) for m in model_entries]
    kd_vals = [float(m[2]["overall"]["kd_ratio"]) for m in model_entries]

    ax3_r = ax3.twinx()
    b_razed = ax3.bar(x_m - 0.18, razed, width=0.34, label="摧毁敌方蚁穴总数", color="#27ae60", edgecolor="black", alpha=0.88)
    b_lost = ax3.bar(x_m + 0.18, lost, width=0.34, label="己方失守蚁穴总数", color="#e74c3c", edgecolor="black", alpha=0.88)
    l_kd = ax3_r.plot(x_m, kd_vals, marker="D", markersize=7, linewidth=2.2, color="#2c3e50", label="战斗战损比 K/D")

    for idx in range(len(model_entries)):
        ax3.text(idx - 0.18, razed[idx] + 10, f"{razed[idx]}", ha="center", fontsize=8.5, fontweight="bold", color="#1e8449")
        ax3.text(idx + 0.18, lost[idx] + 10, f"{lost[idx]}", ha="center", fontsize=8.5, fontweight="bold", color="#922b21")
        ax3_r.text(idx, kd_vals[idx] + 0.04, f"{kd_vals[idx]:.3f}", ha="center", fontsize=8.5, fontweight="bold", color="#2c3e50")

    ax3.set_title("76 张棋盘 272 场配对攻防统计 (摧毁敌方蚁穴 / 己方失守蚁穴 / K/D)", fontsize=12, fontweight="bold")
    ax3.set_xticks(x_m)
    ax3.set_xticklabels([m[1] for m in model_entries], fontsize=8.5)
    ax3.set_ylabel("累计蚁穴座数", fontsize=10.5)
    ax3_r.set_ylabel("K/D 比值", fontsize=10.5)
    ax3.set_ylim(0.0, 760.0)
    ax3_r.set_ylim(0.8, 1.82)
    ax3.grid(axis="y", linestyle="--", alpha=0.4)
    h3 = [b_razed, b_lost] + l_kd
    ax3.legend(h3, [h.get_label() for h in h3], loc="upper left", fontsize=8.5)

    # 4. 60 场双人直接双向对抗得分率与 95% Wilson 置信区间
    ax4 = axes[1, 1]
    h2h_items = [
        ("exp100_arb\nvs 085_fix", r_arb["direct_h2h_2p"]["exp100_arb"], "#f39c12"),
        ("exp100\nvs 085_fix", r_uncal["direct_h2h_2p"]["exp100"], "#5dade2"),
        ("exp101\nvs 085_fix", r_uncal["direct_h2h_2p"]["exp101"], "#58d68d"),
        ("exp100_cal\nvs 085_fix", r_cal_085["direct_h2h_2p"]["exp100_cal"], "#1f77b4"),
        ("exp101_cal\nvs 085_fix", r_cal_085["direct_h2h_2p"]["exp101_cal"], "#27ae60"),
        ("exp100\nvs 100_arb", r_uncal_arb["direct_h2h_2p"]["exp100"], "#2e86c1"),
        ("exp101\nvs 100_arb", r_uncal_arb["direct_h2h_2p"]["exp101"], "#7dcea0"),
        ("exp101_b6\nvs 100_arb", r_uncal_arb["direct_h2h_2p"]["exp101_b6"], "#16a085"),
        ("exp100_cal\nvs 100_arb", r_cal_arb["direct_h2h_2p"]["exp100_cal"], "#154360"),
        ("exp101_cal\nvs 100_arb", r_cal_arb["direct_h2h_2p"]["exp101_cal"], "#145a32"),
    ]
    x_h = np.arange(len(h2h_items))
    scores = [float(d["score_rate"]) * 100.0 for _, d, _ in h2h_items]
    err_lo = [scores[i] - float(d["rank_pct_ci95"][0]) for i, (_, d, _) in enumerate(h2h_items)]
    err_hi = [float(d["rank_pct_ci95"][1]) - scores[i] for i, (_, d, _) in enumerate(h2h_items)]
    cols_h = [c for _, _, c in h2h_items]

    ax4.bar(x_h, scores, yerr=[err_lo, err_hi], capsize=4, width=0.58, color=cols_h, edgecolor="black", linewidth=0.6, alpha=0.9)
    ax4.axhline(50.0, color="#c0392b", linestyle="--", linewidth=1.4, label="均势门槛线 (50.0%)")
    ax4.axvline(4.5, color="#7f8c8d", linestyle=":", linewidth=1.2)
    for idx, (_lbl, d, _c) in enumerate(h2h_items):
        wdl = f"{d['wins']}-{d['draws']}-{d['losses']}"
        ax4.text(idx, max(scores[idx] + err_hi[idx] + 1.2, 101.2 if scores[idx] >= 99.9 else scores[idx] + err_hi[idx] + 1.2),
                 f"{scores[idx]:.1f}%\n({wdl})", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax4.set_title("30 张线上 2p 棋盘 60 场直接双向对抗得分率 (含 95% 置信区间)", fontsize=12, fontweight="bold")
    ax4.set_xticks(x_h)
    ax4.set_xticklabels([lbl for lbl, _, _ in h2h_items], fontsize=7.6)
    ax4.set_ylabel("直接 H2H 得分率 (%)", fontsize=10.5)
    ax4.set_ylim(50.0, 114.0)
    ax4.grid(axis="y", linestyle="--", alpha=0.4)
    ax4.legend(loc="lower left", fontsize=8.5)

    plt.tight_layout()
    out_file = OUTPUT_DIR / "exp100_exp101_live76_benchmark.png"
    plt.savefig(out_file, dpi=300)
    plt.close(fig)
    return out_file


def generate_exp101_mappo_dynamics() -> Path:
    hist = _read_json("runs/exp101/history.json")
    iters = [int(h["iter"]) for h in hist]
    v_loss = [float(h["value"]) for h in hist]
    anchor_kl = [float(h["anchor_kl"]) for h in hist]
    joint_kl = [float(h["joint_kl"]) for h in hist]
    entropy = [float(h["entropy"]) for h in hist]
    clipped = [float(h["clipped"]) * 100.0 for h in hist]
    ret = [float(h["mean_return"]) for h in hist]
    p_loss = [float(h["policy"]) for h in hist]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), dpi=300)

    # 1. 独立 Critic 价值损失
    ax1 = axes[0, 0]
    ax1.axvspan(0.5, 3.5, color="#f9ebea", alpha=0.7, label="Critic 独立预热阶段 (iter 1-3)")
    ax1.plot(iters, v_loss, marker="o", markersize=4.5, linewidth=2.0, color="#8e44ad", label="Value Loss")
    ax1.set_title("EXP-101 独立 Critic 预热与价值损失曲线 (无 800 倍尖峰)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("迭代步数 (Iteration)", fontsize=10.5)
    ax1.set_ylabel("价值损失 (Value Loss)", fontsize=10.5)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper right", fontsize=9)

    # 2. Anchor KL 与 Joint KL 边界控制
    ax2 = axes[0, 1]
    ax2.axvspan(0.5, 3.5, color="#f9ebea", alpha=0.5)
    ax2.plot(iters, anchor_kl, marker="o", markersize=4.5, linewidth=2.0, color="#1f77b4", label=f"anchor_kl (峰值 {max(anchor_kl):.4f})")
    ax2.plot(iters, joint_kl, marker="s", markersize=4.5, linewidth=2.0, color="#d35400", label=f"joint_kl (峰值 {max(joint_kl):.4f})")
    ax2.set_title("KL 锚定散度与棋盘级联合 KL 约束走势 (零早停触发)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("迭代步数 (Iteration)", fontsize=10.5)
    ax2.set_ylabel("KL 散度", fontsize=10.5)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="upper right", fontsize=9)

    # 3. 策略熵与 PPO 裁剪比例 (iter >= 4 策略更新期)
    ax3 = axes[1, 0]
    ppo_idx = [i for i, h in enumerate(hist) if not h["warmup"]]
    ppo_it = [iters[i] for i in ppo_idx]
    ppo_ent = [entropy[i] for i in ppo_idx]
    ppo_clip = [clipped[i] for i in ppo_idx]

    ax3_r = ax3.twinx()
    l_ent = ax3.plot(ppo_it, ppo_ent, marker="o", markersize=4.5, linewidth=2.0, color="#27ae60", label="策略熵 (Entropy)")
    l_clip = ax3_r.plot(ppo_it, ppo_clip, marker="^", markersize=4.5, linewidth=1.8, linestyle="--", color="#e74c3c", label="PPO 裁剪比例 (%)")
    ax3.set_title("策略更新阶段熵值与代理目标裁剪比例 (iter 4-33)", fontsize=12, fontweight="bold")
    ax3.set_xlabel("迭代步数 (Iteration)", fontsize=10.5)
    ax3.set_ylabel("策略熵 (nats)", fontsize=10.5, color="#27ae60")
    ax3_r.set_ylabel("裁剪比例 (%)", fontsize=10.5, color="#e74c3c")
    ax3.grid(True, linestyle="--", alpha=0.4)
    h_3 = l_ent + l_clip
    ax3.legend(h_3, [h.get_label() for h in h_3], loc="upper right", fontsize=9)

    # 4. 平均回合回报与策略损失
    ax4 = axes[1, 1]
    ax4.axvspan(0.5, 3.5, color="#f9ebea", alpha=0.5, label="Critic 预热阶段")
    ax4_r = ax4.twinx()
    l_ret = ax4.plot(iters, ret, marker="o", markersize=4.5, linewidth=2.0, color="#2980b9", label="完结对局平均回报 (mean_return)")
    l_pol = ax4_r.plot(ppo_it, [p_loss[i] for i in ppo_idx], marker="d", markersize=4.0, linewidth=1.7, linestyle="--", color="#f39c12", label="策略代理损失 (policy loss)")
    ax4.set_title("混合联赛对手池对抗平均回报与策略损失轨迹", fontsize=12, fontweight="bold")
    ax4.set_xlabel("迭代步数 (Iteration)", fontsize=10.5)
    ax4.set_ylabel("平均回报 (mean_return)", fontsize=10.5, color="#2980b9")
    ax4_r.set_ylabel("策略损失 (policy loss)", fontsize=10.5, color="#d35400")
    ax4.grid(True, linestyle="--", alpha=0.4)
    h_4 = l_ret + l_pol
    ax4.legend(h_4, [h.get_label() for h in h_4], loc="lower right", fontsize=8.8)

    plt.tight_layout()
    out_file = OUTPUT_DIR / "exp101_mappo_dynamics.png"
    plt.savefig(out_file, dpi=300)
    plt.close(fig)
    return out_file


if __name__ == "__main__":
    outputs = [
        generate_training_and_dagger_telemetry(),
        generate_stay_calibration_and_probes(),
        generate_live76_benchmark(),
        generate_exp101_mappo_dynamics(),
    ]
    for p in outputs:
        print(f"生成图表完成: {p} ({p.stat().st_size:,} 字节)")
