#!/usr/bin/env python3
"""
一次性脚本：为前置知识 021d（FAST 动作 Token 化）生成示例图。
左：8 步单关节轨迹（平滑抓取动作）；右：DCT-II 系数与能量占比。
核心信息：平滑动作的能量集中在少数低频系数 → 高频系数粗量化后塌缩为 0。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

q = np.array([0.05, 0.12, 0.35, 0.62, 0.84, 0.95, 0.97, 0.96])
H = len(q)
h = np.arange(H)
k = np.arange(H)
# DCT-II
X = np.array([sum(q[i] * np.cos(np.pi / H * (i + 0.5) * kk) for i in range(H)) for kk in k])
energy = X ** 2
cum = np.cumsum(energy) / energy.sum() * 100

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=150)

axes[0].plot(h, q, "-o", color="#2196F3", linewidth=2, markersize=6)
for i in range(H):
    axes[0].annotate(f"{q[i]:.2f}", (h[i], q[i]), textcoords="offset points",
                     xytext=(0, 9), ha="center", fontsize=8, color="#1565C0")
axes[0].set_xlabel("timestep within action chunk", fontsize=11)
axes[0].set_ylabel("joint value (normalized)", fontsize=11)
axes[0].set_title("A smooth 8-step single-joint trajectory", fontsize=12)
axes[0].set_ylim(-0.08, 1.18)
axes[0].grid(linestyle="--", alpha=0.35)

bars = axes[1].bar(k, np.abs(X), color=["#4CAF50" if c >= 99.9 else "#B0BEC5" for c in cum])
for i, b in enumerate(bars):
    axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.07,
                 f"{X[i]:+.2f}", ha="center", va="bottom", fontsize=8,
                 color="#2E7D32" if cum[i] >= 99.9 else "#607D8B")
axes[1].set_xlabel("DCT frequency index k", fontsize=11)
axes[1].set_ylabel("|coefficient|  (magnitude)", fontsize=11)
axes[1].set_title("DCT coefficients: 99.9% energy in k=0,1,2", fontsize=12)
axes[1].set_ylim(0, 5.6)
axes[1].grid(axis="y", linestyle="--", alpha=0.35)

fig.tight_layout()
out = "public/fast_dct_example.png"
fig.savefig(out)
print(f"saved to {out}")
