#!/usr/bin/env python3
"""
一次性脚本：为 Real2Code 精读（arXiv:2406.08474）生成核心结果图。

数据：论文 Table 2（旋转关节预测，按部件数分组的四类物体）。
左：轴方向角误差（度，越低越好）；右：轴位置误差（对数轴）。
基线 Ditto / PARIS 在 4 部件以上组崩溃或内存溢出（PARIS 无 N/A 画为缺柱）。
配色：蓝=本文，紫/橙/灰=基线。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, PURPLE, ORANGE, GRAY = "#2196F3", "#9C27B0", "#FF9800", "#90A4AE"

groups = ["Laptop\n(2 parts)", "Box\n(2 parts)", "Fridge\n(2-3 parts)", "Storage-Furniture\n(2-4 parts)"]
r2c_axis = [7.5, 0.0, 0.63, 30.2]
ditto_axis = [40.04, 35.57, 49.77, 63.06]
paris_axis = [48.44, 32.35, 55.97, np.nan]
gpt_axis = [57.3, 10.0, 45.0, 30.0]

r2c_pos = [0.08, 0.04, 0.07, 0.05]
ditto_pos = [4.04, 2.47, 3.20, 4.16]
paris_pos = [2.67, 3.63, 2.14, np.nan]
gpt_pos = [0.26, 0.08, 0.21, 0.05]

x = np.arange(4)
w = 0.2

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)

def grouped(ax, vals_by_method, ylab, title, logy=False):
    data = [r2c_axis if vals_by_method == 'a' else None]
    ax.bar(x - 1.5*w, r2c_axis, w, color=BLUE, label="Real2Code")
    ax.bar(x - 0.5*w, ditto_axis, w, color=PURPLE, label="Ditto")
    ax.bar(x + 0.5*w, paris_axis, w, color=ORANGE, label="PARIS")
    ax.bar(x + 1.5*w, gpt_axis, w, color=GRAY, label="GPT-4 zero-shot")
    ax.set_xticks(x); ax.set_xticklabels(groups, fontsize=9)
    ax.set_ylabel(ylab); ax.set_title(title, fontsize=11.5)
    if logy:
        ax.set_yscale("log")
    ax.grid(axis="y", alpha=0.35, which="both")

grouped(ax1, 'a', "revolute axis angle error (deg)", "Axis direction error (lower is better)")
ax1.legend(fontsize=8.5, frameon=False, ncol=2)

grouped(ax2, 'a', "revolute axis position error (log)", "Axis position error (log scale)")
ax2.set_ylim(0.02, 10)

fig.tight_layout()
fig.savefig("/home/flageval/projects/paper/public/real2code_joint_results.png", bbox_inches="tight")
print("saved real2code_joint_results.png")
