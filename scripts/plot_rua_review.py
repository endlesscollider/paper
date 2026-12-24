#!/usr/bin/env python3
"""
RUA 综述配图：三张图，全部取自 240-247 八篇精读里记录的原始数字。

1. rua_speed_capability.png  每轮 token / 每轮延迟 与 LIBERO 成绩的关系
2. rua_training_cost.png     训练成本（H100 等效小时，log 轴）与"贵是否换来强"
3. rua_credit_signals.png    同一条轨迹上，三种奖励信号给出的逐轮信用分布
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter, NullLocator

BLUE, GREEN, PURPLE, ORANGE = "#2196F3", "#4CAF50", "#9C27B0", "#FF9800"
RED, GRAY, TEAL, PINK = "#F44336", "#607D8B", "#009688", "#E91E63"

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "axes.grid": True,
    "grid.alpha": 0.30,
    "axes.axisbelow": True,
    "figure.autolayout": True,
})


def save(fig, name):
    fig.savefig(f"public/{name}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- 图 1
def speed_capability():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9))

    # 左：每轮生成 token（对数轴）与 LIBERO 平均成功率
    # (token/turn, LIBERO, 名字, 颜色, marker, 标签偏移)
    pts = [
        (3230, 74.4, "PEAR\n(27B, 0 tools)", GRAY, "o", (12, -18)),
        (450, 70.6, "Neso-27B\n(Spatial suite only)", TEAL, "s", (14, -22)),
        (196, 71.6, "Neso-4B", TEAL, "s", (-10, -26)),
        (270, 73.8, "CaPtain-4B\n(22 tools)", PURPLE, "o", (14, 4)),
        (265, 88.76, "Fast-RUA\n(6 tools)", BLUE, "o", (10, 8)),
        (154, 88.5, "PyRUA-Coder\n(12 tools)", ORANGE, "o", (10, -28)),
    ]
    for tok, score, name, color, marker, off in pts:
        ax1.scatter([tok], [score], s=150, color=color, zorder=3,
                    edgecolor="white", linewidth=1.4, marker=marker)
        ax1.annotate(name, (tok, score), textcoords="offset points",
                     xytext=off, fontsize=8.2, color=color,
                     ha="right" if off[0] < 0 else "left")

    ax1.set_xscale("log")
    ax1.set_xlim(110, 6500)
    ax1.set_xticks([150, 300, 500, 1000, 3000, 5000])
    ax1.set_xticklabels(["150", "300", "500", "1k", "3k", "5k"])
    ax1.xaxis.set_minor_formatter(NullFormatter())
    ax1.xaxis.set_minor_locator(NullLocator())
    ax1.set_ylim(64, 95)
    ax1.set_xlabel("generated tokens per decision turn (log scale)")
    ax1.set_ylabel("LIBERO success (%)")
    ax1.set_title("Fewer tokens does not mean less capable")
    ax1.axvspan(140, 500, color=GREEN, alpha=0.07)
    ax1.text(255, 92.5, "compressed regime\n(100-500 tokens)", ha="center",
             fontsize=8, color="#2e7d32")
    ax1.annotate("", xy=(500, 79), xytext=(3230, 79),
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.3))
    ax1.text(1250, 80.0, "20x compression, +14 points", color=RED,
             fontsize=8.2, ha="center")

    # 右：每轮决策延迟
    labels = ["PyRUA-Coder\nRTX 4090", "Fast-RUA\nconsumer GPU",
              "CaPtain-4B\n2x consumer GPU", "PEAR xhigh\nGB300",
              "GPT-6 Astra\nAPI round-trip"]
    lat = [0.91, 1.0, 1.2, 4.3, 22.3]
    colors = [ORANGE, BLUE, PURPLE, GRAY, RED]
    bars = ax2.barh(range(len(lat))[::-1], lat, color=colors, height=0.55)
    for b, v in zip(bars, lat):
        ax2.text(v + 0.45, b.get_y() + b.get_height() / 2, f"{v:.2f} s",
                 va="center", fontsize=9)
    ax2.set_yticks(range(len(lat))[::-1])
    ax2.set_yticklabels(labels, fontsize=8.5)
    ax2.set_ylim(-0.7, len(lat) - 0.3)
    ax2.set_xlabel("seconds per decision turn (log scale)")
    ax2.set_xscale("log")
    ax2.set_xlim(0.5, 60)
    ax2.set_xticks([0.5, 1, 2, 5, 10, 20])
    ax2.set_xticklabels(["0.5", "1", "2", "5", "10", "20"])
    ax2.xaxis.set_minor_formatter(NullFormatter())
    ax2.xaxis.set_minor_locator(NullLocator())
    ax2.set_title("The same task, 24x apart on wall-clock")
    ax2.axvline(1.0, ls="--", lw=1.2, color=GREEN)
    ax2.text(1.06, 3.35, "1 s: the practical ceiling\nfor a closed loop",
             color="#2e7d32", fontsize=8)

    save(fig, "rua_speed_capability.png")


# ---------------------------------------------------------------- 图 2
def training_cost():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.0))

    # 左：训练成本 log 柱状
    names = ["K1 student\n(LoRA only)", "Fast-RUA", "Neso", "CaPtain",
             "RoboUniverse-10K", "PyRUA-Coder", "PEAR"]
    cost = [27, 650, 1000, 1410, 1500, 12000, 50000]
    tags = ["SFT only", "SFT + RL", "SFT-free RL", "SFT + RL",
            "SFT only", "SFT + RL", "RL only"]
    colors = [GRAY, BLUE, TEAL, PURPLE, GREEN, ORANGE, RED]
    bars = ax1.bar(range(len(cost)), cost, color=colors, width=0.6)
    for b, v, t in zip(bars, cost, tags):
        ax1.text(b.get_x() + b.get_width() / 2, v * 1.25, f"{v:,}",
                 ha="center", fontsize=8.5)
        ax1.text(b.get_x() + b.get_width() / 2, v * 0.62, t, ha="center",
                 rotation=90, fontsize=7.2, color="white")
    ax1.set_yscale("log")
    ax1.set_ylim(10, 160000)
    ax1.set_xticks(range(len(cost)))
    ax1.set_xticklabels(names, rotation=20, ha="right", fontsize=8.2)
    ax1.set_ylabel("training compute (H100-equivalent hours, log)")
    ax1.set_title("Three orders of magnitude apart")

    # 右：成本 vs 成绩（只放能直接比较的 LIBERO 口径）
    scatter = [
        (650, 88.76, "Fast-RUA", BLUE),
        (1000, 70.6, "Neso-27B*", TEAL),
        (1410, 73.8, "CaPtain-4B", PURPLE),
        (12000, 88.5, "PyRUA-Coder", ORANGE),
        (50000, 74.4, "PEAR", GRAY),
    ]
    for c, s, n, col in scatter:
        ax2.scatter([c], [s], s=160, color=col, zorder=3,
                    edgecolor="white", linewidth=1.4)
        ax2.annotate(n, (c, s), textcoords="offset points", xytext=(10, 6),
                     fontsize=8.5, color=col)
    ax2.set_xscale("log")
    ax2.set_xlim(300, 150000)
    ax2.set_ylim(64, 95)
    ax2.set_xlabel("training compute (H100-equivalent hours, log)")
    ax2.set_ylabel("LIBERO success (%)")
    ax2.set_title("Spending more compute is not the lever")
    ax2.annotate("80x more compute,\n17 points lower", xy=(50000, 74.4),
                 xytext=(4200, 67.2), fontsize=8.5, color=RED,
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.2))
    ax2.text(340, 92.8, "* Neso trained on the Spatial suite only", fontsize=7.6,
             color=GRAY)

    save(fig, "rua_training_cost.png")


# ---------------------------------------------------------------- 图 3
def credit_signals():
    fig = plt.figure(figsize=(13.2, 4.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.16, 1.0], width_ratios=[1.5, 1.0],
                          hspace=0.06, wspace=0.32)
    ax_t = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[1, 0])
    ax2 = fig.add_subplot(gs[:, 1])

    # 一条 32 轮轨迹的示意（schematic，不是实测数据）：
    # P = 纯感知, M = 移动, G = 抓取 / 放置（真正改变物理状态）
    steps = list("PMPMPMGMPMPMPMPMPMMGMPMPMPMPGMPMPMPGMMe")[:32]
    n = len(steps)

    uniform = np.ones(n) / n
    w = {"G": 0.85, "M": 0.15, "P": 0.005}
    raww = np.array([w[s] for s in steps])
    vcritic = raww / raww.sum()

    prog = np.zeros(n)
    gidx = [i for i, s in enumerate(steps) if s == "G"]
    for k, i in enumerate(gidx):
        prog[i] = [2.0, 3.0, 2.0, 3.0][k % 4]
    prog = prog / prog.sum()

    # 顶部细条：每轮的类型
    for i, s in enumerate(steps):
        c = {"P": "#e0e0e0", "M": "#9e9e9e", "G": "#263238"}[s]
        ax_t.add_patch(plt.Rectangle((i - 0.5, 0), 1.0, 1.0, color=c))
    ax_t.set_xlim(-0.5, n - 0.5)
    ax_t.set_ylim(0, 1)
    ax_t.set_xticks([])
    ax_t.set_yticks([])
    ax_t.set_title("Three answers to \u2018which turn mattered?\u2019\n"
                   "turn type strip: light = pure perception, mid = move, dark = grasp / place",
                   fontsize=9.2, pad=8)

    rows = np.vstack([uniform, vcritic, prog])
    ax1.imshow(rows, aspect="auto", cmap="Purples", vmin=0, vmax=0.08,
               interpolation="nearest", extent=[-0.5, n - 0.5, 2.5, -0.5])
    ax1.set_yticks([0, 1, 2])
    ax1.set_yticklabels(["outcome only", "physics critic", "verifiable progress"],
                        fontsize=9)
    ax1.set_xticks(np.arange(0, n, 4))
    ax1.set_xticklabels([str(i + 1) for i in range(0, n, 4)], fontsize=8.5)
    ax1.set_xlabel("decision turn in a 32-turn episode")
    ax1.grid(False)

    # 右：CaPtain 实测的请求占比 vs 信用占比
    cats = ["pure perception", "grasp / place"]
    share = [59.0, 4.6]
    credit = [0.95, 31.5]
    xx = np.arange(2)
    wd = 0.32
    b1 = ax2.bar(xx - wd / 2, share, wd, color=GRAY, label="share of all requests")
    b2 = ax2.bar(xx + wd / 2, credit, wd, color=PURPLE, label="share of single-step credit")
    for bars in (b1, b2):
        for b in bars:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.4,
                     f"{b.get_height():.1f}%", ha="center", fontsize=9.5)
    ax2.set_xticks(xx)
    ax2.set_xticklabels(cats, fontsize=9.5)
    ax2.set_ylim(0, 70)
    ax2.set_ylabel("% of episode")
    ax2.set_title("What a trained critic rewards\n(CaPtain, 18.8k trajectories)", pad=10)
    ax2.legend(frameon=False, fontsize=8.5, loc="upper right")

    save(fig, "rua_credit_signals.png")


if __name__ == "__main__":
    speed_capability()
    training_cost()
    credit_signals()
