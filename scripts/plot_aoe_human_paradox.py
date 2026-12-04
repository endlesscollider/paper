#!/usr/bin/env python3
"""
一次性脚本：为 AoE/VITA 精读（arXiv:2610.16641）生成"人眼查不出病灶"示意图。

数据：论文 Table 16（人工盲评）与附录 G.2（局部像素干预实验）。
左：WAN2.2 想象视频在人工盲评里的三项指标，加 VITA 前后对比；
右：对真实录像做 4 像素干预，执行成功率与"看起来合理"比例的对比。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

GRAY, RED, GREEN, ORANGE, BLUE = "#B0BEC5", "#EF5350", "#66BB6A", "#FF9800", "#2196F3"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4), dpi=150)

# ---- 左：盲评 vs 实际执行 ----
metrics = ["Visually\nplausible", "Looks\ndone", "Actually\nexecutes"]
zs = [75.0, 65.0, 0.5]      # WAN2.2 zero-shot (Table 16)
vita = [88.0, 77.5, 47.0]   # WAN2.2 + VITA
x = np.arange(3)
w = 0.36
b1 = ax1.bar(x - w / 2, zs, w, color=RED, label="WAN2.2 imagined (zero-shot)")
b2 = ax1.bar(x + w / 2, vita, w, color=GREEN, label="WAN2.2 + VITA")
for bars, vals, c in ((b1, zs, "#C62828"), (b2, vita, "#2E7D32")):
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{v}",
                 ha="center", va="bottom", fontsize=9.5, color=c, fontweight="bold")
ax1.set_xticks(x); ax1.set_xticklabels(metrics, fontsize=9.5)
ax1.set_ylabel("Percentage (%)", fontsize=10.5)
ax1.set_ylim(0, 100)
ax1.set_title("Humans score imagined videos highly,\nbut execution tells another story", fontsize=10.5)
ax1.legend(fontsize=9, loc="upper center")
ax1.grid(axis="y", linestyle="--", alpha=0.35)
ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

# ---- 右：4 像素局部干预 ----
conds = ["No edit", "Contact region\nshifted 4 px", "Background edit\n(matched area)"]
execs = [75.5, 23.0, 72.5]
bars = ax2.bar(np.arange(3), execs, width=0.55, color=[GRAY, RED, BLUE])
for b, v in zip(bars, execs):
    ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.4, f"{v}%",
             ha="center", va="bottom", fontsize=10, color="#263238", fontweight="bold")
ax2.axhline(86.0, color=ORANGE, lw=1.8, ls="--")
ax2.text(2.42, 91.5, "86% still rated plausible\n(after the 4 px contact shift)",
         ha="right", fontsize=8.6, color="#E65100")
ax2.set_xticks(np.arange(3)); ax2.set_xticklabels(conds, fontsize=9.2)
ax2.set_ylabel("Execution success (%)", fontsize=10.5)
ax2.set_ylim(0, 104)
ax2.set_title("A 4-pixel touch on the gripper contact\ncrashes execution; background edits do not", fontsize=10.5)
ax2.grid(axis="y", linestyle="--", alpha=0.35)
ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

fig.tight_layout()
out = "public/aoe_vita_human_paradox.png"
fig.savefig(out)
print(f"saved to {out}")
