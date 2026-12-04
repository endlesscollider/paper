#!/usr/bin/env python3
"""
一次性脚本：为 Anymate 精读（arXiv:2505.06227）生成核心结果图。

数据：论文表 2/表 3（Anymate-test，14K 与 225K 两种训练规模）。
左：关节位置预测的 Chamfer 距离（越低越好）；
右：连接关系预测的精确率（越高越好）。
要点：本文方法随数据量涨而涨，RigNet 涨不动甚至倒退。
配色：蓝=本文，橙=重新训练的 RigNet。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, GRAY = "#2196F3", "#FF9800", "#90A4AE"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150)

x = np.arange(2)
w = 0.3

# ---------- 左：关节 Chamfer ----------
ours_cd = [0.091, 0.077]
rignet_cd = [0.094, 0.089]
b1 = ax1.bar(x - w/2, ours_cd, w, color=BLUE, label="Anymate baseline (Bert-Regress)")
b2 = ax1.bar(x + w/2, rignet_cd, w, color=ORANGE, label="RigNet (retrained)")
for b, v in zip(b1, ours_cd):
    ax1.text(b.get_x()+b.get_width()/2, v+0.001, f"{v:.3f}", ha="center", fontsize=9.5, color=BLUE)
for b, v in zip(b2, rignet_cd):
    ax1.text(b.get_x()+b.get_width()/2, v+0.001, f"{v:.3f}", ha="center", fontsize=9.5, color=ORANGE)
ax1.set_xticks(x); ax1.set_xticklabels(["Anymate-small 14K", "Anymate-train 225K"], fontsize=10)
ax1.set_ylabel("joint Chamfer distance (lower is better)")
ax1.set_ylim(0, 0.115)
ax1.set_title("Joint prediction vs. training-set size", fontsize=11.5)
ax1.legend(fontsize=8.5, frameon=False)
ax1.grid(axis="y", alpha=0.35)

# ---------- 右：连接关系精确率 ----------
ours_pr = [61.6, 84.6]
rignet_pr = [60.6, 47.9]
b3 = ax2.bar(x - w/2, ours_pr, w, color=BLUE, label="Anymate baseline (Bert-2Branch)")
b4 = ax2.bar(x + w/2, rignet_pr, w, color=ORANGE, label="RigNet (retrained)")
for b, v in zip(b3, ours_pr):
    ax2.text(b.get_x()+b.get_width()/2, v+1.5, f"{v:.1f}", ha="center", fontsize=9.5, color=BLUE)
for b, v in zip(b4, rignet_pr):
    ax2.text(b.get_x()+b.get_width()/2, v+1.5, f"{v:.1f}", ha="center", fontsize=9.5, color=ORANGE)
ax2.set_xticks(x); ax2.set_xticklabels(["Anymate-small 14K", "Anymate-train 225K"], fontsize=10)
ax2.set_ylabel("connectivity precision (%)")
ax2.set_ylim(0, 100)
ax2.set_title("Connectivity prediction vs. training-set size", fontsize=11.5)
ax2.legend(fontsize=8.5, frameon=False)
ax2.grid(axis="y", alpha=0.35)

fig.tight_layout()
fig.savefig("/home/flageval/projects/paper/public/anymate_scaling.png", bbox_inches="tight")
print("saved anymate_scaling.png")
