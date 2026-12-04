#!/usr/bin/env python3
"""
一次性脚本：为前置知识 022b 生成关节参数估计的评测指标示意图。

左：轴方向误差——真实轴与估计轴之间的夹角 α。
右：轴原点误差——真实转轴点与估计转轴点之间的距离 d，以及限位范围的偏差。
配色遵循 Material Design 色板。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, GREEN, PURPLE, ORANGE, GRAY, RED = "#2196F3", "#4CAF50", "#9C27B0", "#FF9800", "#607D8B", "#F44336"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5), dpi=150)

# ---------- 左：轴方向误差 ----------
ax = ax1
ax.set_title("Axis direction error", fontsize=12)
o = np.array([0.0, 0.0])
th_true = np.deg2rad(30)
th_est = np.deg2rad(30) + np.deg2rad(12)
L = 2.2
ax.plot([o[0], L*np.cos(th_true)], [o[1], L*np.sin(th_true)], color=BLUE, linewidth=3.0, label="true axis")
ax.plot([o[0], L*np.cos(th_est)], [o[1], L*np.sin(th_est)], color=GREEN, linewidth=3.0, linestyle="--", label="estimated axis")
t = np.linspace(th_true, th_est, 30)
ax.plot(0.9*np.cos(t), 0.9*np.sin(t), color=RED, linewidth=1.8)
ax.annotate("α = 12°", xy=(1.0*np.cos((th_true+th_est)/2), 1.0*np.sin((th_true+th_est)/2)),
            xytext=(1.25, 0.95), fontsize=11, color=RED,
            arrowprops=dict(arrowstyle="->", color=RED, lw=1.2))
ax.text(2.35*np.cos(th_true), 2.35*np.sin(th_true), "(30°)", fontsize=9, color=BLUE, ha="center")
ax.text(2.35*np.cos(th_est), 2.35*np.sin(th_est), "(42°)", fontsize=9, color=GREEN, ha="center")
ax.set_xlim(-0.3, 2.7)
ax.set_ylim(-0.3, 2.2)
ax.set_aspect("equal")
ax.axis("off")
ax.legend(loc="upper left", fontsize=9, frameon=False)

# ---------- 右：轴原点误差与限位误差 ----------
ax = ax2
ax.set_title("Pivot error and range error", fontsize=12)
# 门关闭位置和打开位置的两个轨迹圆弧（简化：画两个门位置 + 两个 pivot）
ax.plot([0, 1.6], [0, 0], color=GRAY, linewidth=2.0)
p_true = np.array([1.6, 1.3]); p_est = np.array([1.85, 1.18])
L = 1.2
for p, c, ls, lab in [(p_true, BLUE, "-", "true pivot"), (p_est, GREEN, "--", "estimated pivot")]:
    ax.plot([p[0], p[0]], [p[1], p[1]-L], color=c, linewidth=2.8, linestyle=ls)
    ax.plot([p[0]], [p[1]], "o", color=c, markersize=8)
th = np.linspace(-np.pi/2, -np.pi/2 + np.deg2rad(70), 40)
ax.plot(p_true[0] + L*np.cos(th), p_true[1] + L*np.sin(th), color=BLUE, linewidth=1.6, linestyle=":")
ax.plot(p_est[0] + L*np.cos(th), p_est[1] + L*np.sin(th), color=GREEN, linewidth=1.6, linestyle=":")
ax.annotate("", xy=p_est, xytext=p_true, arrowprops=dict(arrowstyle="->", color=RED, lw=2.0))
ax.annotate("d = 0.28 m", xy=((p_true[0]+p_est[0])/2, (p_true[1]+p_est[1])/2),
            xytext=(0.3, 1.9), fontsize=11, color=RED,
            arrowprops=dict(arrowstyle="->", color=RED, lw=1.2))
ax.text(0.1, 1.62, "true pivot (1.6, 1.3)", fontsize=9, color=BLUE)
ax.text(0.1, 1.44, "estimated (1.85, 1.18)", fontsize=9, color=GREEN)
ax.set_xlim(-0.2, 3.4)
ax.set_ylim(-0.5, 2.3)
ax.set_aspect("equal")
ax.axis("off")

fig.tight_layout()
fig.savefig("/home/flageval/projects/paper/public/articulated_joint_metrics.png", bbox_inches="tight")
print("saved articulated_joint_metrics.png")
