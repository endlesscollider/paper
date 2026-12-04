#!/usr/bin/env python3
"""
一次性脚本：为 SAM3D-VLA 精读（arXiv:2607.25912）生成核心结果图。

数据：论文 Table 1（LIBERO）与 Table 3（Piper-X 真机）。
左：LIBERO 成功率（四个子任务套件平均 + 长任务子集）。
右：真机 Piper-X 六个任务，标准摆放（ST）与遮挡/干扰设置（OC）。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

GRAY, BLUE, ORANGE, GREEN, RED = "#B0BEC5", "#2196F3", "#FF9800", "#4CAF50", "#EF5350"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0), dpi=150)

# ---------- 左：LIBERO ----------
methods = ["OpenVLA", "π0", "OpenVLA\n-OFT", "Spatial\nVLA", "Geo\nVLA", "Spatial\nForcing", "SAM3D\n-VLA"]
avg_sr  = [76.5, 94.2, 97.1, 78.1, 97.7, 98.5, 99.1]
long_sr = [53.7, 85.2, 94.5, 55.5, 96.6, 96.0, 98.4]

x = np.arange(len(methods))
w = 0.36
b1 = ax1.bar(x - w/2, avg_sr,  w, color=BLUE,        label="Average SR")
b2 = ax1.bar(x + w/2, long_sr, w, color=ORANGE, label="LIBERO-Long SR")
for bars in (b1, b2):
    for b in bars:
        ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 1.2,
                 f"{b.get_height():.1f}", ha="center", va="bottom",
                 fontsize=7.6, color="#263238")
ax1.set_xticks(x)
ax1.set_xticklabels(methods, fontsize=8.6)
ax1.set_ylabel("Success Rate (%)", fontsize=10.5)
ax1.set_ylim(0, 112)
ax1.axhline(100, color="#90A4AE", linewidth=0.8, linestyle=":")
ax1.set_title("LIBERO: long-horizon tasks gain the most", fontsize=11)
ax1.legend(fontsize=9, loc="upper left", ncol=2)
ax1.grid(axis="y", linestyle="--", alpha=0.35)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

# ---------- 右：Piper-X 真机 ----------
tasks = ["Stack\nbowls", "Hang\ncup", "Open\ndrawer", "Cook", "Flower", "Stack", "Average"]
pi0_st   = [90, 75, 68, 15, 30, 23, 50.2]
sam3_st  = [92, 81, 62, 40, 62, 54, 65.2]
pi0_oc   = [55, 15, 30,  5, 13, 10, 21.3]
sam3_oc  = [81, 36, 40, 26, 45, 38, 44.3]

x = np.arange(len(tasks))
w = 0.2
ax2.bar(x - 1.5*w, pi0_st,  w, color=GRAY,  label="π0 · ST")
ax2.bar(x - 0.5*w, sam3_st, w, color=BLUE,  label="SAM3D-VLA · ST")
ax2.bar(x + 0.5*w, pi0_oc,  w, color=RED,   label="π0 · OC")
ax2.bar(x + 1.5*w, sam3_oc, w, color=GREEN, label="SAM3D-VLA · OC")
for xx, vals in zip(x, zip(pi0_st, sam3_st, pi0_oc, sam3_oc)):
    for off, v in zip([-1.5*w, -0.5*w, 0.5*w, 1.5*w], vals):
        ax2.text(xx + off, v + 1.2, f"{v:g}", ha="center", va="bottom",
                 fontsize=6.8, color="#263238")
# 用分隔线把 Average 行隔开
ax2.axvline(5.5, color="#90A4AE", linewidth=0.8, linestyle="--")
ax2.set_xticks(x)
ax2.set_xticklabels(tasks, fontsize=8.4)
ax2.set_ylabel("Success Rate (%)", fontsize=10.5)
ax2.set_ylim(0, 108)
ax2.set_title("Piper-X real robot: ST vs occlusion setting (OC)", fontsize=11)
ax2.legend(fontsize=8.6, loc="upper left", ncol=2)
ax2.grid(axis="y", linestyle="--", alpha=0.35)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

fig.tight_layout()
out = "public/sam3d_vla_results.png"
fig.savefig(out)
print(f"saved to {out}")
