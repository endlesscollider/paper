#!/usr/bin/env python3
"""
一次性脚本：为 YUBI-Real2Sim 精读（arXiv:2610.17521）生成三种注入缺陷 + 减采集条件的示意。

论文设置（只删改背景高斯，碰撞几何与物体不动）：
Hole——从桌面中心向上的锥形删除，半角 54° 与 90° 两档；桌面自身有保护区
（碰撞脚印外扩 40 mm、表面上下 ±60 mm、桌下全保），桌面正上方天花板可删。
Floater——桌面上方 5–15 / 15–25 / 25–35 cm 三个高度带，每带 8 簇 × 4 个高斯，
簇内位置标准差 18 mm，高斯尺寸中心 31.6 mm，不透明度 0.99，离桌与物体留 10 mm。
Warping——30 个光滑圆穹把桌面区域高斯竖直顶起，高 10–30 mm、半径 30–60 mm，
重叠位移不设上限，可叠加超过 30 mm。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, RED, PURPLE, GRAY, DARK = "#2196F3", "#D32F2F", "#8E24AA", "#90A4AE", "#263238"

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.6), dpi=150)

# ---------- (a) Hole ----------
for half, label in [(54, "hole 54°"), (90, "hole 90°")]:
    a = np.radians(half)
    # 以前向竖直轴为中心、半角 half 的楔形（左右对称）
    xs = np.linspace(0, 1.7, 60)
    ax1.fill_between(xs, xs/np.tan(a), 2.0, where=xs/np.tan(a) < 2.0,
                     color=RED, alpha=0.10 if half == 90 else 0.22)
    ax1.plot([0, 1.7], [0, 1.7/np.tan(a)], color=RED, linewidth=1.4,
             linestyle="-" if half == 54 else "--")
    ax1.plot([0, -1.7], [0, 1.7/np.tan(a)], color=RED, linewidth=1.4,
             linestyle="-" if half == 54 else "--")
    ytxt = 1.7/np.tan(a)
    ax1.text(1.15, ytxt + 0.08, label, fontsize=9, color=RED,
             ha="left" if half == 54 else "left")
ax1.axhspan(1.8, 2.05, color=GRAY, alpha=0.45)
ax1.text(0, 1.92, "ceiling Gaussians (removable)", fontsize=8.2,
         color=DARK, ha="center")
# 桌面与保护区
ax1.fill_between([-0.45, 0.45], -0.06, 0.06, color=BLUE, alpha=0.55)
ax1.text(0.0, -0.30, "table (protected:\nfootprint+40 mm, ±60 mm slab)",
         fontsize=8, color=BLUE, ha="center")
ax1.set_xlim(-2.0, 2.4); ax1.set_ylim(-0.62, 2.25)
ax1.set_title("(a) Hole: upward removal cone", fontsize=10.5)
ax1.set_ylabel("height (m)", fontsize=9.5)
ax1.set_xticks([])
ax1.grid(alpha=0.2, linestyle="--")

# ---------- (b) Floater ----------
ax2.fill_between([-0.5, 0.5], -0.04, 0.04, color=BLUE, alpha=0.55)
rng = np.random.default_rng(0)
for lo, hi, name in [(0.05, 0.15, "low 5–15 cm"), (0.15, 0.25, "mid 15–25 cm"),
                     (0.25, 0.35, "high 25–35 cm")]:
    ax2.axhspan(lo, hi, color=PURPLE, alpha=0.10)
    ax2.text(0.56, (lo+hi)/2, name, fontsize=8.4, color=PURPLE, va="center")
    for _ in range(8):  # 8 簇
        cx = rng.uniform(-0.45, 0.45)
        cy = rng.uniform(lo + 0.008, hi - 0.008)
        for _ in range(4):  # 每簇 4 个高斯，簇内 σ=18 mm
            ax2.plot(cx + rng.normal(0, 0.018), cy + rng.normal(0, 0.018),
                     "o", color=PURPLE, markersize=4.2, alpha=0.85)
ax2.annotate("8 clusters × 4 Gaussians per band\nGaussian size 31.6 mm, opacity 0.99",
             (0, 0.46), ha="center", fontsize=8.4, color=DARK)
ax2.text(0, -0.17, "table + 10 mm clearance", fontsize=8, color=BLUE, ha="center")
ax2.set_xlim(-0.72, 1.06); ax2.set_ylim(-0.26, 0.55)
ax2.set_title("(b) Floaters: three height bands", fontsize=10.5)
ax2.set_ylabel("height above table (m)", fontsize=9.5)
ax2.set_xticks([])
ax2.grid(alpha=0.2, linestyle="--")

# ---------- (c) Warping ----------
xs = np.linspace(0, 1.2, 400)
profile = np.zeros_like(xs)
rng2 = np.random.default_rng(7)
centers = rng2.uniform(0.02, 1.18, 30)
for c in centers:
    h = rng2.uniform(0.010, 0.030)   # 高 10–30 mm
    r = rng2.uniform(0.030, 0.060)   # 半径 30–60 mm
    profile += h*np.exp(-((xs - c)**2)/(2*r**2))
ax3.axhline(0, color=GRAY, linewidth=1.2, linestyle="--")
ax3.text(1.185, 0.0015, "original\nsurface", fontsize=8, color="#607D8B", ha="right")
ax3.plot(xs, profile, color=BLUE, linewidth=2.0)
ax3.fill_between(xs, profile, 0, color=BLUE, alpha=0.18)
peak = profile.max()
ax3.annotate(f"30 domes, h 10–30 mm, r 30–60 mm\noverlap adds without cap → peak {peak*1000:.0f} mm",
             (xs[profile.argmax()], peak),
             xytext=(0.06, peak + 0.008), fontsize=8.4, color=DARK,
             arrowprops=dict(arrowstyle="->", color=GRAY, lw=1.0))
ax3.set_xlim(0, 1.25); ax3.set_ylim(-0.004, 0.052)
ax3.set_title("(c) Warping: vertical dome bumps", fontsize=10.5)
ax3.set_ylabel("surface displacement (m)", fontsize=9.5)
ax3.set_xlabel("table extent (m)", fontsize=9.5)
ax3.grid(alpha=0.2, linestyle="--")

fig.tight_layout()
fig.savefig("/home/flageval/projects/paper/public/yubi_artifacts.png", bbox_inches="tight")
print("saved public/yubi_artifacts.png")
