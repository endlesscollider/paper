#!/usr/bin/env python3
"""
一次性脚本：为 OPDMulti 精读（arXiv:2303.14087）生成核心结果图。

数据：论文 Table 3（val、RGB、部件平均 mAP，+MAO = 检测+类型+轴(10°)+原点(0.25×对角线)全对）。
左：多物体场景上三种坐标系的 +MAO——全局位姿变体崩溃，逐部件位姿最好；
右：三个数据集上基线 vs 本文逐部件变体的 +MAO——数据越真实、场景越杂，分数越低。
配色：蓝=本文，橙=基线，灰=崩溃变体。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, GRAY, RED = "#2196F3", "#FF9800", "#90A4AE", "#D32F2F"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=150)

# ---------- 左：坐标系变体（OPDMulti） ----------
variants = ["OPDRCNN-C\ncamera frame\n(baseline)", "OpdFormer-C\ncamera frame", "OpdFormer-O\nglobal pose", "OpdFormer-P\nper-part pose"]
mao = [7.8, 12.1, 1.6, 16.0]
colors = [ORANGE, GRAY, RED, BLUE]
bars = ax1.bar(np.arange(4), mao, 0.58, color=colors)
for b, v in zip(bars, mao):
    ax1.text(b.get_x()+b.get_width()/2, v+0.3, f"{v:.1f}", ha="center", fontsize=9.5, color="#263238")
ax1.set_xticks(np.arange(4)); ax1.set_xticklabels(variants, fontsize=8.5)
ax1.set_ylabel("+MAO (mAP %)")
ax1.set_ylim(0, 20)
ax1.set_title("Coordinate-frame variants on multi-object scenes", fontsize=11.5)
ax1.annotate("global pose collapses\nwith multiple objects", xy=(2, 1.6), xytext=(1.35, 8.5),
             fontsize=8.5, color=RED, arrowprops=dict(arrowstyle="->", color=RED, lw=1.1))
ax1.grid(axis="y", alpha=0.35)

# ---------- 右：三个数据集难度阶梯 ----------
datasets = ["OPDSynth\n(synthetic, single)", "OPDReal\n(real, single)", "OPDMulti\n(real, multi-object)"]
base = [36.5, 14.7, 7.8]
ours = [53.4, 33.7, 16.0]
x = np.arange(3)
w = 0.32
b1 = ax2.bar(x - w/2, base, w, color=ORANGE, label="OPDRCNN-C (baseline)")
b2 = ax2.bar(x + w/2, ours, w, color=BLUE, label="OpdFormer-P (ours)")
for b, v in zip(b1, base):
    ax2.text(b.get_x()+b.get_width()/2, v+0.8, f"{v:.1f}", ha="center", fontsize=9, color=ORANGE)
for b, v in zip(b2, ours):
    ax2.text(b.get_x()+b.get_width()/2, v+0.8, f"{v:.1f}", ha="center", fontsize=9, color=BLUE)
ax2.set_xticks(x); ax2.set_xticklabels(datasets, fontsize=9)
ax2.set_ylabel("+MAO (mAP %)")
ax2.set_ylim(0, 62)
ax2.set_title("Full-motion accuracy across datasets", fontsize=11.5)
ax2.legend(fontsize=9, frameon=False)
ax2.grid(axis="y", alpha=0.35)

fig.tight_layout()
fig.savefig("/home/flageval/projects/paper/public/opdmulti_results.png", bbox_inches="tight")
print("saved opdmulti_results.png")
