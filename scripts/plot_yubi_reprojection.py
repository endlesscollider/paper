#!/usr/bin/env python3
"""
一次性脚本：为 YUBI-Real2Sim 精读（arXiv:2610.17521）生成鱼眼帧→九针孔投影示意。

论文设置：Insta360 左鱼眼镜头（约 200° 视场）的每一帧被重投影成 9 张
2048×2048、90°×90° 的针孔图：1 张朝前 + 8 张从前向轴倾斜 55°、方位角每隔 45° 一张。
左：俯视图（方位角布局）。右：侧视图（倾角与鱼眼视场边界）。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, PURPLE, GRAY, DARK = "#2196F3", "#8E24AA", "#90A4AE", "#263238"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5.0), dpi=150)

# ---------- 左：俯视图 ----------
R = 1.0
ax1.add_patch(plt.Circle((0, 0), R, fill=False, color=GRAY,
                         linewidth=1.2, linestyle="--"))
ax1.add_patch(plt.Circle((0, 0), R*np.sin(np.radians(100)), fill=False,
                         color=GRAY, linewidth=0.9, linestyle=":"))

# 朝前视图：圆心，小视场圆
r_fov = np.sin(np.radians(45/2))
ax1.add_patch(plt.Circle((0, 0), r_fov, color=BLUE, alpha=0.30))
ax1.plot(0, 0, "o", color=BLUE, markersize=6)
ax1.annotate("forward view\n(1)", (0, -r_fov*0.1), ha="center", va="center",
             fontsize=8.6, color="white", fontweight="bold")

# 8 个倾斜视图：极角 55° 的环上，方位角每 45°
ring = R*np.sin(np.radians(55))
r_tilt_fov = np.sin(np.radians(45/2))*1.15  # 略放大便于看清
for az in range(0, 360, 45):
    a = np.radians(90 - az)  # 方位角从正上方起算顺时针
    cx, cy = ring*np.cos(a), ring*np.sin(a)
    ax1.add_patch(plt.Circle((cx, cy), r_tilt_fov, color=PURPLE, alpha=0.28))
    ax1.plot(cx, cy, "o", color=PURPLE, markersize=5)
    # 指向外侧的短箭头表示视线方向
    ax1.annotate("", xy=(cx*1.32, cy*1.32), xytext=(cx*1.12, cy*1.12),
                 arrowprops=dict(arrowstyle="-|>", color=PURPLE, lw=1.1))

ax1.annotate("8 tilted views,\n45° apart", (ring*1.02, -ring*1.30),
             ha="center", fontsize=8.8, color=DARK)
ax1.annotate("200° fisheye frame\n(dashed outer circle)", (0.02, -1.36),
             ha="center", fontsize=8.4, color="#607D8B")
ax1.set_xlim(-1.55, 1.55); ax1.set_ylim(-1.55, 1.55)
ax1.set_aspect("equal")
ax1.set_title("Top view: azimuth layout of the 9 projections", fontsize=10.5)
ax1.axis("off")

# ---------- 右：侧视图（倾角几何） ----------
L = 1.3
ax2.annotate("", xy=(L, 0), xytext=(-0.05, 0),
             arrowprops=dict(arrowstyle="-|>", color=DARK, lw=1.6))
ax2.text(L - 0.03, 0.06, "forward axis", ha="right", fontsize=9, color=DARK)

# 鱼眼 200° 视场边界：前向轴两侧各 100°
for s in (+1, -1):
    a = np.radians(s*100)
    ax2.plot([0, L*np.cos(a)], [0, L*np.sin(a)], color=GRAY,
             linewidth=1.0, linestyle="--")
arc = np.linspace(np.radians(100), np.radians(260), 80)
ax2.plot(L*np.cos(arc), L*np.sin(arc), color=GRAY, linewidth=0.9, linestyle=":")
ax2.text(-1.26, 0.62, "fisheye FOV 200°", fontsize=8.6, color="#607D8B", rotation=52)

# 倾斜 55° 的环视图方向（上下对称展示两条）
for s in (+1, -1):
    a = np.radians(s*55)
    ax2.annotate("", xy=(L*np.cos(a)*0.9, L*np.sin(a)*0.9), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>", color=PURPLE, lw=1.4))
    # 55° 圆弧标注
    arc2 = np.linspace(0, a, 40)
    ax2.plot(0.42*np.cos(arc2), 0.42*np.sin(arc2), color=PURPLE, linewidth=1.0)
ax2.text(0.56, 0.36, "tilt 55°", fontsize=9, color=PURPLE)
ax2.text(0.56, -0.42, "tilt 55°", fontsize=9, color=PURPLE)

# 朝前视场张角 90°
arc3 = np.linspace(np.radians(-45), np.radians(45), 60)
ax2.plot(0.30*np.cos(arc3), 0.30*np.sin(arc3), color=BLUE, linewidth=1.2)
ax2.text(0.36, -0.20, "forward FOV 90°", fontsize=8.6, color=BLUE)

ax2.set_xlim(-1.45, 1.45); ax2.set_ylim(-1.30, 1.30)
ax2.set_aspect("equal")
ax2.set_title("Side view: tilt angle & fisheye coverage", fontsize=10.5)
ax2.axis("off")

fig.tight_layout()
fig.savefig("/home/flageval/projects/paper/public/yubi_reprojection.png", bbox_inches="tight")
print("saved public/yubi_reprojection.png")
