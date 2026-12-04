#!/usr/bin/env python3
"""
一次性脚本：为 AoE/VITA 精读（arXiv:2610.16641）生成核心结果柱状图。

数据：论文 Table 1-4。
左：LIBERO 跨任务（4 套件平均）；右：LIBERO-Plus 跨环境（总体）。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

GRAY, BLUE, RED, GREEN = "#B0BEC5", "#2196F3", "#EF5350", "#66BB6A"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=150)

def draw(ax, labels, values, colors, title):
    x = np.arange(len(labels))
    bars = ax.bar(x, values, width=0.62, color=colors)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.3,
                f"{v}", ha="center", va="bottom", fontsize=9.5,
                color="#263238", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.6)
    ax.set_ylabel("Success Rate (%)", fontsize=10.5)
    ax.set_ylim(0, 88)
    ax.set_title(title, fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

# LIBERO 跨任务（Avg）
draw(
    ax1,
    ["Action\nreplay", "Recorded video\n+ AoE", "WAN2.2\nimagined", "WAN2.2\n+ VITA",
     "Cosmos\nimagined", "Cosmos\n+ VITA"],
    [72.3, 57.0, 0.3, 47.0, 0.4, 51.7],
    [GRAY, BLUE, RED, GREEN, RED, GREEN],
    "Cross-task on LIBERO (avg of 4 suites)",
)

# LIBERO-Plus 跨环境（Overall）
draw(
    ax2,
    ["Action\nreplay", "Recorded video\n+ AoE", "WAN2.2\nimagined", "WAN2.2\n+ VITA",
     "Cosmos\nimagined", "Cosmos\n+ VITA"],
    [76.2, 47.0, 0.5, 29.9, 0.4, 30.3],
    [GRAY, BLUE, RED, GREEN, RED, GREEN],
    "Cross-environment on LIBERO-Plus (overall)",
)

fig.tight_layout()
out = "public/aoe_vita_core_results.png"
fig.savefig(out)
print(f"saved to {out}")
