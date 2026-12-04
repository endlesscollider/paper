#!/usr/bin/env python3
"""
一次性脚本：为 AoE/VITA 精读（arXiv:2610.16641）生成"相机空间动作表示"示意图。

左：图像平面内夹爪起点→终点的位移（4 个归一化坐标）；
右：每条臂 12 维动作向量的组成。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle

BLUE, GREEN, ORANGE, PURPLE, GRAY = "#2196F3", "#4CAF50", "#FF9800", "#9C27B0", "#607D8B"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150,
                               gridspec_kw={"width_ratios": [1.15, 1.35]})

# ---- 左图：图像平面上的位移 ----
ax1.add_patch(Rectangle((-1, -1), 2, 2, fill=False, edgecolor=GRAY, lw=2))
ax1.set_xticks([-1, 0, 1]); ax1.set_yticks([-1, 0, 1])
ax1.set_xticklabels(["-1", "0", "+1"], fontsize=9)
ax1.set_yticklabels(["-1", "0", "+1"], fontsize=9)
ax1.tick_params(length=0)
for g in np.arange(-0.8, 1, 0.4):
    ax1.plot([-1, 1], [g, g], color="#ECEFF1", lw=0.7, zorder=0)
    ax1.plot([g, g], [-1, 1], color="#ECEFF1", lw=0.7, zorder=0)
p_s, p_e = (-0.40, -0.35), (0.45, 0.20)
ax1.plot([p_s[0], p_e[0]], [p_s[1], p_e[1]], ls=":", color=BLUE, lw=1.2, zorder=1)
ax1.add_patch(FancyArrowPatch(p_s, p_e, arrowstyle="-|>", mutation_scale=16,
                              color=GREEN, lw=2.4, zorder=3))
ax1.plot(*p_s, "o", ms=10, color=BLUE, zorder=4)
ax1.plot(*p_e, "s", ms=10, color=GREEN, zorder=4)
ax1.annotate(r"start  $(\bar u_s,\bar v_s)=(-0.40,-0.35)$", p_s,
             xytext=(-0.92, -0.62), fontsize=9, color="#1565C0")
ax1.annotate(r"end  $(\bar u_e,\bar v_e)=(+0.45,+0.20)$", p_e,
             xytext=(0.02, 0.42), fontsize=9, color="#2E7D32")
ax1.text(-0.92, 0.88, "camera image plane\n(normalized to $[-1,1]^2$)",
         fontsize=9.5, color="#37474F")
ax1.text(-0.92, -0.90, "these 4 numbers + depth =\nthe whole translation",
         fontsize=8.6, color=ORANGE)
ax1.set_xlim(-1.15, 1.15); ax1.set_ylim(-1.15, 1.15)
ax1.set_aspect("equal"); ax1.axis("off")
ax1.set_title("Where the gripper moved, in image coordinates", fontsize=11)

# ---- 右图：12 维动作向量 ----
groups = [
    (r"$\bar u_s$", BLUE), (r"$\bar v_s$", BLUE),
    (r"$\bar u_e$", GREEN), (r"$\bar v_e$", GREEN),
    (r"$^f\Delta z$", ORANGE),
    (r"$\rho_1$", PURPLE), (r"$\rho_2$", PURPLE), (r"$\rho_3$", PURPLE),
    (r"$\rho_4$", PURPLE), (r"$\rho_5$", PURPLE), (r"$\rho_6$", PURPLE),
    (r"$g$", GRAY),
]
for i, (lab, c) in enumerate(groups):
    ax2.add_patch(Rectangle((i, 0), 0.92, 1, facecolor=c, alpha=0.28,
                            edgecolor=c, lw=1.6))
    ax2.text(i + 0.46, 0.5, lab, ha="center", va="center", fontsize=11, color="#263238")
braces = [
    ("start (2)", 0, 2, BLUE), ("end (2)", 2, 2, GREEN),
    ("depth (1)", 4, 1, ORANGE), ("rotation, 6D (6)", 5, 6, PURPLE),
    ("grip (1)", 11, 1, GRAY),
]
for k, (name, x0, w, c) in enumerate(braces):
    y = -0.22 if k % 2 == 0 else -0.62
    ax2.plot([x0 + 0.04, x0 + w - 0.04], [y, y], color=c, lw=2.2)
    ax2.text(x0 + w / 2, y - 0.18, name, ha="center", va="top", fontsize=8.8, color=c)
ax2.text(6, 1.35, r"one arm  $\tilde a \in \mathbb{R}^{12}$  (two arms = two such vectors)",
         ha="center", fontsize=10.5, color="#37474F")
ax2.set_xlim(-0.15, 12.1); ax2.set_ylim(-0.95, 1.75)
ax2.axis("off")
ax2.set_title("The 12-dim camera-space action vector", fontsize=11)

fig.tight_layout()
out = "public/aoe_camera_action.png"
fig.savefig(out)
print(f"saved to {out}")
