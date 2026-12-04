#!/usr/bin/env python3
"""
一次性脚本：为 InternVLA-A1.5 精读生成"数据配比：帧数占比 vs 采样权重"双面板图。

数据来源：arXiv:2607.04988 Figure 6(a)。六个机器人数据源的帧数（百万）
与 Re-Mix + 人工调整后的组间采样权重。核心信息：帧数多的合成源被降权，
帧数少、多样性高的真机源被升权。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sources = ["InternData-A1", "AgiBotWorld", "UMI", "DROID", "Galaxea", "RoboMind 1.0"]
frames_m = [395.9, 206.3, 201.3, 27.6, 25.0, 5.4]
weights = [0.20, 0.25, 0.10, 0.15, 0.20, 0.10]
is_sim = [True, False, False, False, False, False]
colors = ["#FF9800" if s else "#2196F3" for s in is_sim]

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=150)
y = np.arange(len(sources))

b1 = axes[0].barh(y, frames_m, color=colors)
axes[0].set_yticks(y)
axes[0].set_yticklabels(sources, fontsize=9)
axes[0].invert_yaxis()
axes[0].set_xlabel("frames (millions)", fontsize=10.5)
axes[0].set_title("Raw frames per source (861.5M total)", fontsize=11.5)
for i, b in enumerate(b1):
    pct = frames_m[i] / 861.5 * 100
    axes[0].text(b.get_width() + 6, b.get_y() + b.get_height() / 2,
                 f"{frames_m[i]:.0f}M ({pct:.1f}%)", va="center", fontsize=8.6)

b2 = axes[1].barh(y, weights, color=colors)
axes[1].set_yticks(y)
axes[1].set_yticklabels(["" for _ in sources])
axes[1].invert_yaxis()
axes[1].set_xlabel("sampling weight (Re-Mix + manual)", fontsize=10.5)
axes[1].set_title("Effective sampling weight", fontsize=11.5)
axes[1].set_xlim(0, 0.32)
for i, b in enumerate(b2):
    mult = weights[i] / (frames_m[i] / 861.5)
    axes[1].text(b.get_width() + 0.005, b.get_y() + b.get_height() / 2,
                 f"{weights[i]:.2f}  (×{mult:.1f} vs frame share)",
                 va="center", fontsize=8.6)

handles = [plt.Rectangle((0, 0), 1, 1, color="#FF9800"),
           plt.Rectangle((0, 0), 1, 1, color="#2196F3")]
fig.legend(handles, ["Synthetic (46% of frames)", "Real-world (54% of frames)"],
           loc="lower center", ncol=2, fontsize=9.5, frameon=False)
fig.tight_layout(rect=[0, 0.08, 1, 1])
out = "public/internvla_data_mixture.png"
fig.savefig(out)
print(f"saved to {out}")
