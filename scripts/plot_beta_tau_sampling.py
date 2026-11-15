#!/usr/bin/env python3
"""
一次性脚本：为 InternVLA-A1.5 精读生成动作 Flow Matching 的插值时间 τ 采样分布图。

论文中动作插值时间 τ ~ Beta(1.5, 1.0)（arXiv:2607.04988 式 (5)）。
Beta(a, 1) 的 PDF = a·τ^(a-1)。对比三种分布：
  - Beta(1.5, 1.0)：论文选择，密度随 τ 递增，偏"接近真实动作"一端
  - Beta(1.0, 1.0)：均匀采样
  - Beta(0.5, 1.0)：偏向噪声端（作为形状对照）
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

x = np.linspace(0.001, 1.0, 400)
curves = [
    (1.5 * x ** 0.5, "Beta(1.5, 1.0)  — InternVLA-A1.5", "#2196F3", 2.6, "-"),
    (np.ones_like(x), "Beta(1.0, 1.0)  uniform", "#607D8B", 1.6, "--"),
    (0.5 * x ** -0.5, "Beta(0.5, 1.0)  noise-biased", "#FF9800", 1.6, ":"),
]

fig, ax = plt.subplots(figsize=(6.6, 4.2), dpi=150)
for y, label, color, lw, ls in curves:
    ax.plot(x, y, label=label, color=color, linewidth=lw, linestyle=ls)
ax.axvline(0.6, color="#F44336", lw=1.3, ls="--", alpha=0.8)
ax.annotate("E[τ] = 0.6", xy=(0.6, 1.62), xytext=(0.68, 1.66),
            fontsize=9.5, color="#F44336")
ax.text(0.10, 0.24, "tau→0\nnearly pure noise", fontsize=9, ha="center", color="#607D8B")
ax.text(0.92, 0.24, "tau→1\nnearly real action", fontsize=9, ha="center", color="#607D8B")
ax.set_xlabel("interpolation time τ", fontsize=11)
ax.set_ylabel("sampling density", fontsize=11)
ax.set_title("Where training samples land on the noise→action path", fontsize=12)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.9)
ax.legend(fontsize=9, loc="upper left")
ax.grid(linestyle="--", alpha=0.35)
fig.tight_layout()
out = "public/internvla_beta_tau_sampling.png"
fig.savefig(out)
print(f"saved to {out}")
