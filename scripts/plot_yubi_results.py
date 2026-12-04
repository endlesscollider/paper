#!/usr/bin/env python3
"""
一次性脚本：为 YUBI-Real2Sim 精读（arXiv:2610.17521）生成核心结果图。

数据：论文 Table I（九个场景-任务对比在各条件下的排名一致数）与显著性变化计数。
左：各条件下仿真复现真机策略排名的对数（满分 9）。
右：相对 Clean 条件，Fisher 检验 p<0.05 的对比丢失/新增数。
配色已过 CVD 校验：蓝=干净参考，红=注入缺陷，紫=减少采集，绿=新增显著性。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, RED, PURPLE, GREEN, GRAY = "#2196F3", "#D32F2F", "#8E24AA", "#388E3C", "#90A4AE"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0), dpi=150)

# ---------- 左：排名一致性 ----------
conds = ["Clean", "Hole\n54°", "Hole\n90°", "Floater\nlow", "Floater\nmid",
         "Floater\nhigh", "Warp-\ning", "Pin-\nhole", "Contig\n30%", "Random\n30%"]
agree = [8, 7, 7, 7, 7, 7, 8, 8, 7, 6]
# 分组着色：Clean 蓝；六种注入缺陷红；三种减少采集紫
colors = [BLUE] + [RED]*6 + [PURPLE]*3

bars = ax1.bar(np.arange(10), agree, 0.62, color=colors)
for b, v in zip(bars, agree):
    ax1.text(b.get_x() + b.get_width()/2, v + 0.12, f"{v}/9",
             ha="center", va="bottom", fontsize=8.6, color="#263238")
ax1.axhline(8, color=GRAY, linewidth=1.2, linestyle="--")
ax1.text(9.45, 8.08, "Clean = 8/9 (88.9%)", ha="right", fontsize=8.2, color="#607D8B")
ax1.set_xticks(np.arange(10))
ax1.set_xticklabels(conds, fontsize=8.4)
ax1.set_ylabel("Agreement with real ranking (count / 9)", fontsize=10)
ax1.set_ylim(0, 10.2)
ax1.set_yticks(range(0, 10))
ax1.set_title("Injected artifacts & view loss vs. policy-ranking agreement", fontsize=11)
# 手工图例（按组）
from matplotlib.patches import Patch
ax1.legend(handles=[Patch(color=BLUE, label="Clean reconstruction"),
                    Patch(color=RED, label="Injected artifacts (6)"),
                    Patch(color=PURPLE, label="Reduced coverage (3)")],
           fontsize=8.4, loc="lower left")
ax1.grid(axis="y", linestyle="--", alpha=0.35)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

# ---------- 右：显著性丢失/新增 ----------
lost   = [0, 1, 4, 1, 1, 1, 2, 5, 3, 3]
gained = [0, 1, 0, 0, 1, 0, 1, 0, 0, 0]
x = np.arange(10)
w = 0.36
b1 = ax2.bar(x - w/2, lost,   w, color=RED,   label="Significance lost")
b2 = ax2.bar(x + w/2, gained, w, color=GREEN, label="Significance gained")
for bars in (b1, b2):
    for b in bars:
        if b.get_height() > 0:
            ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 0.08,
                     f"{int(b.get_height())}", ha="center", va="bottom",
                     fontsize=8, color="#263238")
ax2.set_xticks(x)
ax2.set_xticklabels(conds, fontsize=8.4)
ax2.set_ylabel("Comparisons crossing p < 0.05 (vs. Clean)", fontsize=10)
ax2.set_ylim(0, 5.8)
ax2.set_title("Ranking can survive while significance does not", fontsize=11)
ax2.legend(fontsize=8.8, loc="upper right")
ax2.grid(axis="y", linestyle="--", alpha=0.35)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

fig.tight_layout()
fig.savefig("/home/flageval/projects/paper/public/yubi_results.png", bbox_inches="tight")
print("saved public/yubi_results.png")
