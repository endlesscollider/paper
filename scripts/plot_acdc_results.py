#!/usr/bin/env python3
"""
一次性脚本：为 ACDC 数字表亲精读（arXiv:2410.07408）生成核心结果图。

数据：论文 Sec 3.3（真机 IKEA 柜门任务，50 仿真 / 20 真机尝试）与 Sec 3.2 图 4（开门任务随评测场景 DINOv2 距离的仿真成功率均值）。
左：四种训练配置的零样本真机成功率；
右：纯孪生 vs 8 表亲策略随评测场景偏移的成功率曲线（孪生单调下滑，表亲几乎平的）。
配色：蓝=表亲，灰=孪生，橙=加随机化变体。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, GRAY, ORANGE, GREEN = "#2196F3", "#90A4AE", "#FF9800", "#388E3C"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=150)

# ---------- 左：真机零样本 ----------
configs = ["Twin", "Twin + stronger DR", "Cousins (8)", "Twin + Cousins"]
real = [25, 55, 90, 95]
sim = [100, 70, 94, 92]
x = np.arange(4)
w = 0.32
b1 = ax1.bar(x - w/2, sim, w, color=GRAY, label="sim success")
b2 = ax1.bar(x + w/2, real, w, color=BLUE, label="real success (zero-shot)")
for b, v in zip(b1, sim):
    ax1.text(b.get_x()+b.get_width()/2, v+1.5, f"{v}", ha="center", fontsize=9, color="#455A64")
for b, v in zip(b2, real):
    ax1.text(b.get_x()+b.get_width()/2, v+1.5, f"{v}", ha="center", fontsize=9.5, color=BLUE)
ax1.set_xticks(x); ax1.set_xticklabels(configs, fontsize=8.5)
ax1.set_ylabel("success rate (%)")
ax1.set_ylim(0, 112)
ax1.set_title("IKEA cabinet door opening: sim vs real", fontsize=11.5)
ax1.legend(fontsize=9, frameon=False)
ax1.grid(axis="y", alpha=0.35)

# ---------- 右：成功率随评测场景偏移 ----------
dist = [0, 7.25, 7.59, 18.93]
twin = [90.0, 81.8, 67.5, 63.3]
cousin = [93.2, 93.3, 93.3, 75.2]
ax2.plot(dist, twin, "o-", color=GRAY, linewidth=2.2, markersize=6, label="twin policy")
ax2.plot(dist, cousin, "s-", color=BLUE, linewidth=2.2, markersize=6, label="8-cousin policy")
ax2.annotate("eval scene drifts away\n(DINOv2 distance)", xy=(12, 80), fontsize=8.5, color="#455A64")
ax2.set_xlabel("DINOv2 distance of eval scenes from training twin")
ax2.set_ylabel("door opening success (%)")
ax2.set_ylim(50, 100)
ax2.set_title("Robustness vs. scene drift (sim-to-sim)", fontsize=11.5)
ax2.legend(fontsize=9, frameon=False)
ax2.grid(alpha=0.35)

fig.tight_layout()
fig.savefig("/home/flageval/projects/paper/public/acdc_results.png", bbox_inches="tight")
print("saved acdc_results.png")
