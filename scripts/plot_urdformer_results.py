#!/usr/bin/env python3
"""
一次性脚本：为 URDFormer 精读（arXiv:2405.11656）生成核心结果图。

数据：论文 Table I（真机 50 次尝试成功率）与 IV-B2 节（部件检测器 F1 三级跳）。
左：四条管线的真机成功率；右：GroundingDINO 部件检测器微调/权重平均带来的 F1 提升。
配色：蓝=本文最终管线，其余为基线；Material 色板。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, PURPLE, ORANGE, GRAY, TEAL = "#2196F3", "#9C27B0", "#FF9800", "#90A4AE", "#009688"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150)

# ---------- 左：真机成功率 ----------
methods = ["OWL-ViT\nzero-shot", "Domain\nRandomization", "URDFormer\n(ICP twin)", "URDFormer\n(Targeted Rand.)"]
succ = [0.0, 18.0, 53.3, 78.0]
counts = ["0/50", "9/50", "24/45", "39/50"]
colors = [PURPLE, ORANGE, TEAL, BLUE]
bars = ax1.bar(np.arange(4), succ, 0.6, color=colors)
for b, v, c in zip(bars, succ, counts):
    ax1.text(b.get_x() + b.get_width()/2, v + 1.5, c, ha="center", va="bottom",
             fontsize=9.5, color="#263238")
ax1.set_xticks(np.arange(4)); ax1.set_xticklabels(methods, fontsize=9)
ax1.set_ylabel("real-world success rate (%)")
ax1.set_ylim(0, 92)
ax1.set_title("Zero-shot real-world success (5 cabinets, 10 tasks)", fontsize=11.5)
ax1.grid(axis="y", alpha=0.35)

# ---------- 右：部件检测器 F1 ----------
stages = ["pretrained", "finetuned", "+ Model Soup"]
f1 = [53.4, 66.2, 79.7]
bars2 = ax2.bar(np.arange(3), f1, 0.52, color=[GRAY, TEAL, BLUE])
for b, v in zip(bars2, f1):
    ax2.text(b.get_x() + b.get_width()/2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom",
             fontsize=9.5, color="#263238")
ax2.set_xticks(np.arange(3)); ax2.set_xticklabels(stages, fontsize=10)
ax2.set_ylabel("part detection F1 (%)")
ax2.set_ylim(0, 92)
ax2.set_title("Open-vocabulary part detector pipeline", fontsize=11.5)
ax2.grid(axis="y", alpha=0.35)

fig.tight_layout()
fig.savefig("/home/flageval/projects/paper/public/urdformer_results.png", bbox_inches="tight")
print("saved urdformer_results.png")
