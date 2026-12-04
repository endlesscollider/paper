#!/usr/bin/env python3
"""
一次性脚本：为 SAM3D-VLA 精读（arXiv:2607.25912）画 token 网格对齐示意图。

演示三件事：
1. SAM3D 教师特征序列 reshape 成 2D 网格；
2. 双线性插值把教师网格重采样到 π0 视觉 token 网格（尺寸为示意值）；
3. 对象 mask 在学生 token 网格上展开，只有 mask=1 的 token 参与对齐损失。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

fig, ax = plt.subplots(figsize=(11, 5.2), dpi=150)

BLUE, GREEN, ORANGE, GRAY = "#2196F3", "#4CAF50", "#FF9800", "#CFD8DC"

def draw_grid(x0, y0, n, cell, color, label, sublabel):
    for i in range(n):
        for j in range(n):
            ax.add_patch(plt.Rectangle((x0 + i*cell, y0 + j*cell), cell, cell,
                                       facecolor=color, edgecolor="white", linewidth=1.2))
    ax.text(x0 + n*cell/2, y0 + n*cell + 0.55, label, ha="center", fontsize=11, fontweight="bold")
    ax.text(x0 + n*cell/2, y0 + n*cell + 0.22, sublabel, ha="center", fontsize=8.2, color="#455A64")

 # --- 左：教师网格 ---
HT = WT = 6
draw_grid(0.0, 0.0, HT, 0.72, BLUE,
          "SAM3D teacher tokens", "LT = 6×6 = 36 tokens, DT dims\n(reshaped from a flat sequence)")

# --- 右：学生网格 ---
HS = WS = 8
# mask：右下角一个 3x3 的对象区域
mask = np.zeros((HS, WS), dtype=bool)
mask[4:7, 5:8] = True
x0s = 9.0
for i in range(WS):
    for j in range(HS):
        c = ORANGE if mask[j, i] else GRAY
        ax.add_patch(plt.Rectangle((x0s + i*0.54, j*0.54), 0.54, 0.54,
                                   facecolor=c, edgecolor="white", linewidth=1.2))
ax.text(x0s + WS*0.27, HS*0.54 + 0.55, "π0 visual tokens (layer m)", ha="center",
        fontsize=11, fontweight="bold")
ax.text(x0s + WS*0.27, HS*0.54 + 0.22,
        "SC = 8×8 = 64 tokens, DS dims\norange = object mask keeps only these tokens",
        ha="center", fontsize=8.2, color="#455A64")

# --- 中间箭头标注 ---
ax.annotate("", xy=(x0s - 0.35, 2.6), xytext=(4.6, 2.6),
            arrowprops=dict(arrowstyle="-|>", color="#37474F", linewidth=2))
ax.text((4.6 + x0s - 0.35)/2, 3.0, "bilinear resize\n(interpolate the 2D grid\n6×6 → 8×8)",
        ha="center", fontsize=9, color="#263238")
ax.text((4.6 + x0s - 0.35)/2, 1.55, "then: expand mask to features,\nℓ2-normalize, masked MSE",
        ha="center", fontsize=9, color="#263238")

ax.set_xlim(-0.6, 14.2)
ax.set_ylim(-0.8, 6.4)
ax.axis("off")
ax.set_title("From teacher token grid to student token grid (sizes illustrative)", fontsize=12)

fig.tight_layout()
out = "public/sam3d_vla_token_grid.png"
fig.savefig(out)
print(f"saved to {out}")
