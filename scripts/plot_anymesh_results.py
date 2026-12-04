#!/usr/bin/env python3
"""
一次性脚本：为 Articulate AnyMesh 精读（arXiv:2502.02590）生成核心结果图。

数据：论文 Table 1（PartNet-Mobility，对齐输入条件后的对比）。
左：旋转关节轴方向角误差，域内 vs 域外；右：轴位置误差（两条轴线间距离）。
要点：两个基线域外崩盘，本文域内外几乎持平。
配色：蓝=本文，紫/橙=基线；每组两根柱（域内/域外）。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, PURPLE, ORANGE, GRAY = "#2196F3", "#9C27B0", "#FF9800", "#90A4AE"

methods = ["URDFormer", "Real2Code", "Articulate\nAnyMesh"]
id_angle = [13.674, 7.950, 6.257]
ood_angle = [33.864, 24.035, 6.582]
id_pos = [0.144, 0.167, 0.076]
ood_pos = [0.299, 0.194, 0.083]

x = np.arange(3)
w = 0.34

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150)

b1 = ax1.bar(x - w/2, id_angle, w, color=GRAY, label="in-domain (seen categories)")
b2 = ax1.bar(x + w/2, ood_angle, w, color=[PURPLE, ORANGE, BLUE], label="out-of-domain")
for b, v in zip(b1, id_angle):
    ax1.text(b.get_x()+b.get_width()/2, v+0.4, f"{v:.1f}", ha="center", fontsize=9, color="#263238")
for b, v, c in zip(b2, ood_angle, [PURPLE, ORANGE, BLUE]):
    ax1.text(b.get_x()+b.get_width()/2, v+0.4, f"{v:.1f}", ha="center", fontsize=9, color=c)
ax1.set_xticks(x); ax1.set_xticklabels(methods, fontsize=10)
ax1.set_ylabel("axis angle error (deg)")
ax1.set_ylim(0, 40)
ax1.set_title("Revolute axis direction error", fontsize=11.5)
ax1.legend(fontsize=8.5, frameon=False)
ax1.grid(axis="y", alpha=0.35)

b3 = ax2.bar(x - w/2, id_pos, w, color=GRAY, label="in-domain")
b4 = ax2.bar(x + w/2, ood_pos, w, color=[PURPLE, ORANGE, BLUE], label="out-of-domain")
for b, v in zip(b3, id_pos):
    ax2.text(b.get_x()+b.get_width()/2, v+0.006, f"{v:.3f}", ha="center", fontsize=9, color="#263238")
for b, v, c in zip(b4, ood_pos, [PURPLE, ORANGE, BLUE]):
    ax2.text(b.get_x()+b.get_width()/2, v+0.006, f"{v:.3f}", ha="center", fontsize=9, color=c)
ax2.set_xticks(x); ax2.set_xticklabels(methods, fontsize=10)
ax2.set_ylabel("axis position error (distance between lines)")
ax2.set_ylim(0, 0.38)
ax2.set_title("Revolute axis position error", fontsize=11.5)
ax2.grid(axis="y", alpha=0.35)

fig.tight_layout()
fig.savefig("/home/flageval/projects/paper/public/anymesh_results.png", bbox_inches="tight")
print("saved anymesh_results.png")
