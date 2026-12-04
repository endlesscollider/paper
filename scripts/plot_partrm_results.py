#!/usr/bin/env python3
"""
一次性脚本：为 PartRM 精读（arXiv:2503.19913）生成核心结果图。

数据：论文 Table 1（PartDrag-4D 评测集）。
左：各方法 PSNR；右：单次推理/编辑耗时（秒，对数轴）。
配色：蓝=本文，其余基线用 Material 色板。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, PURPLE, ORANGE, TEAL, GRAY = "#2196F3", "#9C27B0", "#FF9800", "#009688", "#90A4AE"

methods = ["DiffEditor\n(Drag-First)", "DragAPart\n(Drag-First)", "Puppet-Master\n(Drag-First)", "PartRM (ours)"]
psnr_pd4 = [22.34, 24.91, 24.42, 28.15]
times = [11.5, 8.5, 245.8, 4.2]
colors = [PURPLE, ORANGE, TEAL, BLUE]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150)

# ---------- 左：PSNR ----------
bars = ax1.bar(np.arange(4), psnr_pd4, 0.6, color=colors)
for b, v in zip(bars, psnr_pd4):
    ax1.text(b.get_x() + b.get_width()/2, v + 0.15, f"{v:.2f}", ha="center", va="bottom",
             fontsize=9.5, color="#263238")
ax1.axhline(24.91, color=GRAY, linewidth=1.2, linestyle="--")
ax1.annotate("best baseline: DragAPart", xy=(2.6, 24.91), xytext=(1.0, 26.6), fontsize=9.5, color="#455A64",
             arrowprops=dict(arrowstyle="->", color="#455A64", lw=1.1))
ax1.set_xticks(np.arange(4)); ax1.set_xticklabels(methods, fontsize=9)
ax1.set_ylabel("PSNR (dB)")
ax1.set_ylim(20, 29.5)
ax1.set_title("Novel-view rendering quality on PartDrag-4D", fontsize=11.5)
ax1.grid(axis="y", alpha=0.35)

# ---------- 右：耗时（对数轴） ----------
bars2 = ax2.bar(np.arange(4), times, 0.6, color=colors)
for b, v in zip(bars2, times):
    ax2.text(b.get_x() + b.get_width()/2, v * 1.18, f"{v:.1f}s", ha="center", va="bottom",
             fontsize=9.5, color="#263238")
ax2.set_yscale("log")
ax2.set_xticks(np.arange(4)); ax2.set_xticklabels(methods, fontsize=9)
ax2.set_ylabel("time per edit (s, log scale)")
ax2.set_ylim(2, 600)
ax2.set_title("Time per drag edit", fontsize=11.5)
ax2.grid(axis="y", alpha=0.35, which="both")

fig.tight_layout()
fig.savefig("/home/flageval/projects/paper/public/partrm_results.png", bbox_inches="tight")
print("saved partrm_results.png")
