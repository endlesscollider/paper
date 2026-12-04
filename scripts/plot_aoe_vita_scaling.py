#!/usr/bin/env python3
"""
一次性脚本：为 AoE/VITA 精读（arXiv:2610.16641）生成预训练规模效应示意图。

论文只报告了端点数值与"3,500-5,000 小时之间超过基线"这一个区间，
中间曲线为单调示意，仅标注的数值取自论文第 4.3 节。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, GREEN, RED, GRAY = "#2196F3", "#4CAF50", "#EF5350", "#607D8B"
hours = np.array([500, 1500, 2500, 3500, 4500, 5500, 6500, 7500, 8500, 9500])

def mono(y0, y1, power=0.55):
    """过两个端点的单调示意曲线。"""
    t = (hours - hours[0]) / (hours[-1] - hours[0])
    return y0 + (y1 - y0) * t ** power

fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0), dpi=150)

# (a) 夹爪像素误差
ax = axes[0]
ax.plot(hours, mono(12.6, 3.6), color=BLUE, lw=2.4)
ax.plot([500, 9500], [12.6, 3.6], "o", color=BLUE, ms=6)
ax.annotate("12.6 px", (500, 12.6), xytext=(1100, 12.9), fontsize=9.5, color="#1565C0")
ax.annotate("3.6 px", (9500, 3.6), xytext=(7600, 5.2), fontsize=9.5, color="#1565C0")
ax.set_xlabel("AoE pretraining data (hours)", fontsize=10)
ax.set_ylabel("Gripper pixel error (px)", fontsize=10)
ax.set_title("(a) Teacher gets more accurate", fontsize=10.5)
ax.grid(linestyle="--", alpha=0.35)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

# (b) AoE 零样本动作恢复成功率
ax = axes[1]
ax.plot(hours, mono(1.7, 57.0, power=0.8), color=GREEN, lw=2.4)
ax.plot([500, 9500], [1.7, 57.0], "o", color=GREEN, ms=6)
ax.annotate("1.7%", (500, 1.7), xytext=(900, 6.5), fontsize=9.5, color="#2E7D32")
ax.annotate("57.0%", (9500, 57.0), xytext=(7300, 52.5), fontsize=9.5, color="#2E7D32")
ax.set_xlabel("AoE pretraining data (hours)", fontsize=10)
ax.set_ylabel("Zero-shot action recovery SR (%)", fontsize=10)
ax.set_title("(b) Unseen-task recovery", fontsize=10.5)
ax.grid(linestyle="--", alpha=0.35)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

# (c) LingBot-VA 在 LIBERO-Plus 上的下游成绩：冻结 vs 可训练老师
ax = axes[2]
frozen = mono(28.0, 47.2, power=0.85)
hot = mono(33.5, 36.0, power=1.0)
ax.plot(hours, frozen, color=GREEN, lw=2.4, label="Frozen AoE teacher")
ax.plot(hours, hot, color=RED, lw=2.0, ls="--", label="Trainable (hot) teacher")
ax.axhline(35.1, color=GRAY, lw=1.4, ls=":", label="No VITA (35.1%)")
ax.plot([9500], [47.2], "o", color=GREEN, ms=6)
ax.annotate("47.2%", (9500, 47.2), xytext=(7600, 48.6), fontsize=9.5, color="#2E7D32")
ax.axvspan(3500, 5000, color="#FFF3E0", zorder=0)
ax.annotate("overtakes baseline\nbetween 3.5k-5k h", (4250, 40.8), ha="center",
            fontsize=8.2, color="#E65100")
ax.set_ylim(24, 55)
ax.set_xlabel("AoE pretraining data (hours)", fontsize=10)
ax.set_ylabel("LingBot-VA LIBERO-Plus SR (%)", fontsize=10)
ax.set_title("(c) Downstream WAM benefit", fontsize=10.5)
ax.legend(fontsize=8.4, loc="lower right")
ax.grid(linestyle="--", alpha=0.35)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

fig.tight_layout()
out = "public/aoe_vita_scaling.png"
fig.savefig(out)
print(f"saved to {out}")
