#!/usr/bin/env python3
"""
一次性脚本：为 ICLR 2023 自监督类别级铰接位姿精读（arXiv:2302.14268）生成核心结果图。

数据：论文 Table 1 / Table 7 平均值与 Table 4 / Table 5 消融。
左：完整/残缺点云上，自监督本文 vs 有监督 NPCS-EPN 的平均部件旋转误差；
右：等变性消融——无正则 / 全局等变 / 部件级等变三档的旋转误差与关节轴误差。
配色：蓝=本文部件级等变，紫=有监督基线，灰=消融中间档。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, PURPLE, GRAY, ORANGE = "#2196F3", "#9C27B0", "#90A4AE", "#FF9800"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150)

# ---------- 左：完整 vs 残缺点云 ----------
x = np.arange(2)
w = 0.32
npcs = [5.38, 13.34]
ours = [7.90, 8.36]
b1 = ax1.bar(x - w/2, npcs, w, color=PURPLE, label="supervised NPCS-EPN")
b2 = ax1.bar(x + w/2, ours, w, color=BLUE, label="self-supervised (ours)")
for b, v in zip(b1, npcs):
    ax1.text(b.get_x()+b.get_width()/2, v+0.15, f"{v:.2f}°", ha="center", fontsize=9.5, color=PURPLE)
for b, v in zip(b2, ours):
    ax1.text(b.get_x()+b.get_width()/2, v+0.15, f"{v:.2f}°", ha="center", fontsize=9.5, color=BLUE)
ax1.set_xticks(x); ax1.set_xticklabels(["complete point clouds", "partial point clouds"], fontsize=10)
ax1.set_ylabel("mean part rotation error (deg)")
ax1.set_ylim(0, 16)
ax1.set_title("Supervised wins on complete, loses on partial", fontsize=11.5)
ax1.legend(fontsize=9, frameon=False)
ax1.grid(axis="y", alpha=0.35)

# ---------- 右：等变性消融 ----------
variants = ["no joint reg", "global equivariance", "part-level equivariance\n(ours)"]
r_err = [11.74, 10.40, 9.21]
j_err = [np.nan, 22.01, 19.72]
x2 = np.arange(3)
b3 = ax2.bar(x2 - w/2, r_err, w, color=[GRAY, ORANGE, BLUE], label="mean rotation error")
b4 = ax2.bar(x2 + w/2, j_err, w, color=[GRAY, "#CE93D8", "#64B5F6"], label="joint axis error")
for b, v in zip(b3, r_err):
    ax2.text(b.get_x()+b.get_width()/2, v+0.25, f"{v:.2f}", ha="center", fontsize=9, color="#263238")
for b, v in zip(b4, j_err):
    if not np.isnan(v):
        ax2.text(b.get_x()+b.get_width()/2, v+0.25, f"{v:.1f}", ha="center", fontsize=9, color="#263238")
ax2.set_xticks(x2); ax2.set_xticklabels(variants, fontsize=9)
ax2.set_ylabel("error (deg)")
ax2.set_ylim(0, 27)
ax2.set_title("Ablation: which kind of equivariance helps", fontsize=11.5)
ax2.legend(fontsize=9, frameon=False)
ax2.grid(axis="y", alpha=0.35)

fig.tight_layout()
fig.savefig("/home/flageval/projects/paper/public/equi_articulated_results.png", bbox_inches="tight")
print("saved equi_articulated_results.png")
