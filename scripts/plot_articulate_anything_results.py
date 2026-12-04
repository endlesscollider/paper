#!/usr/bin/env python3
"""
一次性脚本：为 Articulate-Anything 精读（arXiv:2410.13882）生成核心结果图。

数据：论文图 5（全类别关节成功率）与图 6（输入模态消融）。
左：四个方法的关节成功率——75% 对基线 8.7-14.6%；
右：输入模态消融——link placement 与 joint prediction 各随输入变富而涨。
配色：蓝=本文，其余基线用 Material 色板。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, PURPLE, ORANGE, GRAY, TEAL = "#2196F3", "#9C27B0", "#FF9800", "#90A4AE", "#009688"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=150)

# ---------- 左：全类别关节成功率 ----------
methods = ["URDFormer\nDINO", "Real2Code\nOracle", "URDFormer\nOracle", "Articulate-\nAnything"]
succ = [8.7, 12.2, 14.6, 75.0]
colors = [GRAY, ORANGE, PURPLE, BLUE]
bars = ax1.bar(np.arange(4), succ, 0.6, color=colors)
for b, v in zip(bars, succ):
    ax1.text(b.get_x() + b.get_width()/2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom",
             fontsize=9.5, color="#263238")
ax1.set_xticks(np.arange(4)); ax1.set_xticklabels(methods, fontsize=9)
ax1.set_ylabel("joint prediction success (%)")
ax1.set_ylim(0, 88)
ax1.set_title("All-classes joint success on PartNet-Mobility", fontsize=11.5)
ax1.grid(axis="y", alpha=0.35)

# ---------- 右：输入模态消融 ----------
mods = ["text", "image", "video"]
link_vals = [68.6, 88.6, np.nan]
joint_vals = [48.9, 54.4, 77.7]
x = np.arange(3)
w = 0.34
bl = ax2.bar(x - w/2, link_vals, w, color=TEAL, label="link placement")
bj = ax2.bar(x + w/2, joint_vals, w, color=BLUE, label="joint prediction")
for b, v in zip(bl, link_vals):
    if not np.isnan(v):
        ax2.text(b.get_x()+b.get_width()/2, v+1.5, f"{v:.1f}", ha="center", fontsize=9, color=TEAL)
for b, v in zip(bj, joint_vals):
    ax2.text(b.get_x()+b.get_width()/2, v+1.5, f"{v:.1f}", ha="center", fontsize=9, color=BLUE)
ax2.set_xticks(x); ax2.set_xticklabels(mods, fontsize=10)
ax2.set_ylabel("success (%)")
ax2.set_ylim(0, 100)
ax2.set_title("Input modality ablation (video reveals the motion)", fontsize=11.5)
ax2.legend(fontsize=9, frameon=False)
ax2.grid(axis="y", alpha=0.35)

fig.tight_layout()
fig.savefig("/home/flageval/projects/paper/public/articulate_anything_results.png", bbox_inches="tight")
print("saved articulate_anything_results.png")
