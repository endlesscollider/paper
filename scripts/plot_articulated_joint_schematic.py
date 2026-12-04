#!/usr/bin/env python3
"""
一次性脚本：为前置知识 022b（铰接物体的关节参数）生成关节参数示意图。

左：旋转关节（微波炉门）——转轴原点、旋转平面、限位弧。
右：平移关节（抽屉）——滑动轴、行程限位。
配色遵循 Material Design 色板，图内文字用英文避免中文字体问题。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, GREEN, PURPLE, ORANGE, GRAY, RED = "#2196F3", "#4CAF50", "#9C27B0", "#FF9800", "#607D8B", "#F44336"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5), dpi=150)

# ---------- 左：旋转关节（微波炉门） ----------
ax = ax1
ax.set_title("Revolute joint: microwave door", fontsize=12)
# 柜体（侧视为一个矩形，门在右边缘）
cabinet = plt.Rectangle((0.0, 0.0), 1.6, 1.4, fill=False, edgecolor=GRAY, linewidth=2.5)
ax.add_patch(cabinet)
# 内部分隔线示意
ax.plot([0.0, 1.6], [0.55, 0.55], color=GRAY, linewidth=1.0, linestyle=":")
# 门：关闭位置（沿 x=1.6 竖直线）与打开 60 度的位置
pivot = np.array([1.6, 1.4])
L = 1.4
ax.plot([1.6, 1.6], [0.0, 1.4], color=BLUE, linewidth=3.0, label="door (closed)")
theta_open = np.deg2rad(60)
door_end = pivot + L * np.array([np.cos(np.pi/2 + theta_open), np.sin(np.pi/2 + theta_open)])
ax.plot([pivot[0], door_end[0]], [pivot[1], door_end[1]], color=GREEN, linewidth=3.0, label="door (opened 60°)")
# 限位弧：0 到 90 度
t = np.linspace(np.pi/2, np.pi/2 + np.deg2rad(90), 60)
ax.plot(pivot[0] + 0.85*np.cos(t), pivot[1] + 0.85*np.sin(t), color=PURPLE, linewidth=1.6, linestyle="--")
ax.annotate("limits 0°–90°", xy=(pivot[0] + 0.85*np.cos(np.pi/2 + np.deg2rad(45)),
                                pivot[1] + 0.85*np.sin(np.pi/2 + np.deg2rad(45))),
            xytext=(1.55, 2.75), fontsize=10, color=PURPLE,
            arrowprops=dict(arrowstyle="->", color=PURPLE, lw=1.2))
# 轴原点
ax.plot([pivot[0]], [pivot[1]], "o", color=RED, markersize=9, zorder=5)
ax.annotate("joint origin\n(pivot)", xy=(pivot[0], pivot[1]), xytext=(1.95, 1.15),
            fontsize=10, color=RED, arrowprops=dict(arrowstyle="->", color=RED, lw=1.2))
# 轴方向标注（垂直纸面）
ax.annotate("axis: z (out of plane) ⊙", xy=(0.1, 1.28), fontsize=10, color=ORANGE)
# 角度标注 60 度
t60 = np.linspace(np.pi/2, np.pi/2 + theta_open, 30)
ax.plot(pivot[0] + 0.45*np.cos(t60), pivot[1] + 0.45*np.sin(t60), color=GRAY, linewidth=1.2)
ax.annotate("60°", xy=(pivot[0] + 0.5*np.cos(np.pi/2 + theta_open/2),
                       pivot[1] + 0.5*np.sin(np.pi/2 + theta_open/2)),
            fontsize=10, color="#263238", ha="left")
ax.plot([pivot[0], pivot[0] + L*np.cos(np.pi/2 + theta_open)], [pivot[1], pivot[1] + L*np.sin(np.pi/2 + theta_open)],
        color=GRAY, linewidth=0.8, linestyle=":")
ax.set_xlim(-0.25, 3.3)
ax.set_ylim(-0.3, 3.0)
ax.set_aspect("equal")
ax.axis("off")
ax.legend(loc="lower left", fontsize=9, frameon=False)

# ---------- 右：平移关节（抽屉） ----------
ax = ax2
ax.set_title("Prismatic joint: drawer", fontsize=12)
# 柜体
ax.add_patch(plt.Rectangle((0.0, 0.2), 1.5, 1.6, fill=False, edgecolor=GRAY, linewidth=2.5))
# 抽屉关闭位置
ax.add_patch(plt.Rectangle((0.25, 0.55), 1.0, 0.9, fill=False, edgecolor=BLUE, linewidth=3.0))
ax.text(0.35, 1.72, "closed", fontsize=9, color=BLUE)
# 抽屉打开位置（沿 x 平移 0.9）
ax.add_patch(plt.Rectangle((1.15, 0.55), 1.0, 0.9, fill=False, edgecolor=GREEN, linewidth=3.0, linestyle="--"))
ax.text(1.45, 1.72, "opened 0.9 m", fontsize=9, color=GREEN)
# 滑动轴箭头
ax.annotate("", xy=(2.75, 0.35), xytext=(0.25, 0.35),
            arrowprops=dict(arrowstyle="->", color=ORANGE, lw=2.2))
ax.text(1.15, 0.14, "axis: x,  limits 0–1.0 m", fontsize=10, color=ORANGE, ha="center")
ax.set_xlim(-0.25, 3.3)
ax.set_ylim(-0.3, 3.0)
ax.set_aspect("equal")
ax.axis("off")

fig.tight_layout()
fig.savefig("/home/flageval/projects/paper/public/articulated_joint_schematic.png", bbox_inches="tight")
print("saved articulated_joint_schematic.png")
