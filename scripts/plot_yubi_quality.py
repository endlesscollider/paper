#!/usr/bin/env python3
"""
一次性脚本：为 YUBI-Real2Sim 精读（arXiv:2610.17521）生成画质指标验收员对比图。

数据：论文 Table II（场景留出协议下，各画质指标判断"排名是否可靠"的正确决策数，
满分 45 = 3 任务 × 15 匹配条件），以及"永远预测可靠"的平凡基线 35/45。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, GRAY = "#2196F3", "#90A4AE"

fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=150)

methods = ["NVS-SQA\nOBS", "LPIPS\nTest", "NVS-SQA\nTest", "PSNR\nTest", "SSIM\nTest"]
correct = [29, 28, 30, 31, 32]

bars = ax.bar(np.arange(5), correct, 0.56, color=BLUE)
for b, v in zip(bars, correct):
    ax.text(b.get_x() + b.get_width()/2, v + 0.5, f"{v}/45",
            ha="center", va="bottom", fontsize=9, color="#263238")

# 平凡基线：永远预测"可靠"
ax.axhline(35, color=GRAY, linewidth=1.6, linestyle="--")
ax.text(4.42, 35.6, "always predict 'reliable': 35/45", ha="right",
        fontsize=9, color="#607D8B")

ax.set_xticks(np.arange(5))
ax.set_xticklabels(methods, fontsize=9.2)
ax.set_ylabel("Correct reliability decisions (count / 45)", fontsize=10)
ax.set_ylim(0, 45)
ax.set_title("Every quality metric loses to the trivial baseline", fontsize=11)
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.tight_layout()
fig.savefig("/home/flageval/projects/paper/public/yubi_quality.png", bbox_inches="tight")
print("saved public/yubi_quality.png")
