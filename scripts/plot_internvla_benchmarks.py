#!/usr/bin/env python3
"""
一次性脚本：为 InternVLA-A1.5 精读生成"六个仿真基准：A1.5 vs 各基准次优方法"柱状图。

数据来源：arXiv:2607.04988 Tables 2-7。次优方法按每个基准的公开数字选取。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

benchmarks = ["LIBERO\n(avg)", "LIBERO-Plus\n(zero-shot)", "RoboTwin 2.0\n(avg)",
              "SimplerEnv\n(WidowX)", "EBench\n(test SR)", "DOMINO\n(zero-shot)"]
a15 = [98.9, 84.8, 93.2, 80.8, 35.2, 27.7]
runner_up = [98.7, 84.4, 92.2, 79.2, 30.9, 26.6]
ru_names = ["Xiaomi-R0", "π0.5", "LingBot-VA", "Xiaomi-R0", "LingBot-VA", "Qwen-VLA-Inst."]

x = np.arange(len(benchmarks))
width = 0.38
fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=150)
b1 = ax.bar(x - width / 2, a15, width, label="InternVLA-A1.5", color="#2196F3")
b2 = ax.bar(x + width / 2, runner_up, width, label="Best prior method", color="#B0BEC5")
for i, b in enumerate(b1):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2,
            f"{a15[i]}", ha="center", va="bottom", fontsize=9, color="#1565C0")
for i, b in enumerate(b2):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2,
            f"{runner_up[i]}", ha="center", va="bottom", fontsize=8.2, color="#607D8B")
    ax.text(b.get_x() + b.get_width() / 2, 4.5, ru_names[i], ha="center",
            va="bottom", fontsize=7.4, color="#455A64", rotation=90)
ax.set_xticks(x)
ax.set_xticklabels(benchmarks, fontsize=9)
ax.set_ylabel("Success Rate (%)", fontsize=11)
ax.set_title("InternVLA-A1.5 vs best prior method on six simulation benchmarks", fontsize=12)
ax.set_ylim(0, 110)
ax.legend(fontsize=9.5, loc="upper right")
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.tight_layout()
out = "public/internvla_benchmark_results.png"
fig.savefig(out)
print(f"saved to {out}")
