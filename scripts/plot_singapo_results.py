#!/usr/bin/env python3
"""
一次性脚本：为 SINGAPO 精读（arXiv:2410.16499）生成核心结果图。

数据：论文 Table 1（PartNet-Mobility 测试集，真实设定，单样本）。
左：静止状态部件 Chamfer 距离（越低越好，对数轴——URDFormer 差一个量级）；
右：部件连接图拓扑正确率与部件重叠率（AOR，越低越好）。
配色：蓝=本文，橙=NAP-ICA，灰=URDFormer。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, GRAY = "#2196F3", "#FF9800", "#90A4AE"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150)

# ---------- 左：RS-CD（对数轴） ----------
methods = ["URDFormer", "NAP-ICA", "SINGAPO\n(ours)"]
cd = [0.5502, 0.0173, 0.0168]
colors = [GRAY, ORANGE, BLUE]
bars = ax1.bar(np.arange(3), cd, 0.55, color=colors)
for b, v in zip(bars, cd):
    ax1.text(b.get_x()+b.get_width()/2, v*1.12, f"{v:.4f}", ha="center", fontsize=9.5, color="#263238")
ax1.set_yscale("log")
ax1.set_xticks(np.arange(3)); ax1.set_xticklabels(methods, fontsize=10)
ax1.set_ylabel("rest-state part Chamfer (log, lower better)")
ax1.set_ylim(0.005, 1.2)
ax1.set_title("Part geometry quality on PartNet-Mobility", fontsize=11.5)
ax1.grid(axis="y", alpha=0.35, which="both")

# ---------- 右：图拓扑正确率与重叠率 ----------
acc = [32.03, 75.97, 82.47]
aor = [0.2341, 0.0120, 0.0043]
x = np.arange(3)
w = 0.32
b1 = ax2.bar(x - w/2, acc, w, color=[GRAY, ORANGE, BLUE], label="graph topology accuracy (%)")
ax2b = ax2.twinx()
b2 = ax2b.bar(x + w/2, aor, w, color=[GRAY, "#FFCC80", "#BBDEFB"], label="part overlap AOR (lower better)")
for b, v in zip(b1, acc):
    ax2.text(b.get_x()+b.get_width()/2, v+1.5, f"{v:.1f}", ha="center", fontsize=9.5, color="#263238")
for b, v in zip(b2, aor):
    ax2b.text(b.get_x()+b.get_width()/2, v+0.005, f"{v:.3f}", ha="center", fontsize=9, color="#455A64")
ax2.set_xticks(x); ax2.set_xticklabels(methods, fontsize=10)
ax2.set_ylabel("graph topology accuracy (%)")
ax2b.set_ylabel("AOR (part overlap)")
ax2.set_ylim(0, 100)
ax2b.set_ylim(0, 0.3)
ax2.set_title("Structure correctness and inter-part collision", fontsize=11.5)
h1, l1 = ax2.get_legend_handles_labels()
h2, l2 = ax2b.get_legend_handles_labels()
ax2.legend(h1 + h2, l1 + l2, fontsize=8.5, frameon=False, loc="upper left")

fig.tight_layout()
fig.savefig("/home/flageval/projects/paper/public/singapo_results.png", bbox_inches="tight")
print("saved singapo_results.png")
