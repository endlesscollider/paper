#!/usr/bin/env python3
"""Mixture-of-Transformers (MoT) 精读配图（数值与公式均取自 arXiv:2411.04996v2 原文）。

1. mot_compute_savings.png
   左：Chameleon 7B（Text+Image 与 Text+Image+Speech）与 Transfusion 7B 下 MoT 达到 Dense 终态质量所需的相对 FLOPs / 训练步数比例。
   右：256 × A100（AWS p4de.24xlarge）上匹配 Dense 训练 loss 的实际挂钟时间（Wall-Clock Time）比例，对比 MoE-4x 在图像模态上的 1.7x 减速。

2. mot_transfusion_scaling.png
   Transfusion（自回归文本 + 扩散图像）下跨规模指标对比（163M, 760M, 1.4B）：
   左：FID（越低越好）；中：CLIP Score（越高越好）；右：COCO Caption CIDEr（越高越好）。

3. mot_vs_moe_ppf_and_scaling.png
   左：单层新增非嵌入参数量倍数（单位 D^2）：MoT 的 7(K-1) vs MoE 的 3(E-1)（体现 PpF 参数/算力比差异，论文 Section 6.1）。
   右：水平扩展（16 → 256 GPU，443M Chameleon）下 MoT 匹配 Dense 所需步数占比（论文 Section 6.2.1）。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, GREEN, PURPLE, ORANGE = "#2196F3", "#4CAF50", "#9C27B0", "#FF9800"
RED, GRAY, TEAL = "#F44336", "#607D8B", "#009688"

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "axes.grid": True,
    "grid.alpha": 0.30,
    "axes.axisbelow": True,
    "figure.autolayout": True,
})


def save(fig, name):
    fig.savefig(f"public/{name}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def plot_compute_and_wallclock():
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))

    # Left: 7B Compute / Steps to match Dense baseline (%)
    ax = axes[0]
    labels = [
        "Chameleon\nT+I Val FLOPs",
        "Chameleon\nAll Train",
        "Chameleon\nImg Train",
        "Chameleon+Sp\nSpeech Train",
        "Chameleon+Sp\nSpeech Eval",
        "Transfusion\nImg Train",
    ]
    mot_pct = [55.8, 45.5, 34.8, 22.9, 37.2, 30.0]
    x = np.arange(len(labels))
    bars = ax.bar(x, mot_pct, width=0.52, color=BLUE, label="MoT (% of Dense compute/steps)")
    ax.axhline(100.0, color=GRAY, linestyle="--", linewidth=1.3, label="Dense Baseline (100%)")
    for b, v in zip(bars, mot_pct):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 118)
    ax.set_ylabel("% of Dense Baseline (lower = faster)")
    ax.set_title("MoT Compute / Steps to Match Dense 7B Quality")
    ax.legend(loc="upper right")

    # Right: Wall-clock time on 256 A100 GPUs (Section 6.2.2)
    ax = axes[1]
    modalities = ["Image Training Loss\n(256 A100s)", "Text Training Loss\n(256 A100s)"]
    dense_wc = [100.0, 100.0]
    mot_wc = [47.2, 75.6]
    moe_wc = [170.0, 100.0]  # Section 6.2.2: 1.7x slowdown on image, no speed advantage on text

    x2 = np.arange(len(modalities))
    w = 0.24
    b1 = ax.bar(x2 - w, dense_wc, w, color=GRAY, label="Dense (100%)")
    b2 = ax.bar(x2, moe_wc, w, color=ORANGE, label="MoE-4x")
    b3 = ax.bar(x2 + w, mot_wc, w, color=GREEN, label="MoT")

    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 3.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.8)

    ax.axhline(100.0, color=GRAY, linestyle="--", linewidth=1.0, alpha=0.6)
    ax.set_xticks(x2)
    ax.set_xticklabels(modalities, fontsize=9.5)
    ax.set_ylim(0, 195)
    ax.set_ylabel("Wall-Clock Time % vs. Dense (lower = faster)")
    ax.set_title("Real Wall-Clock Training Time (AWS A100 Cluster)")
    ax.legend(loc="upper right")

    save(fig, "mot_compute_savings.png")


def plot_transfusion_scaling():
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5))
    scales = ["163M", "760M", "1.4B"]
    x = np.arange(len(scales))
    w = 0.34

    # FID (lower is better) - Section 3.4.3
    fid_dense = [27.42, 25.58, 19.32]
    fid_mot = [21.58, 15.75, 15.85]
    # CLIP (higher is better) - Section 3.4.3
    clip_dense = [0.185, 0.202, 0.206]
    clip_mot = [0.195, 0.214, 0.217]
    # CIDEr (higher is better) - Section 3.4.3
    cider_dense = [0.147, 0.251, 0.286]
    cider_mot = [0.232, 0.320, 0.335]

    panels = [
        (axes[0], fid_dense, fid_mot, "MS-COCO FID (lower = better)", "FID Score", 33, "{:.2f}", "upper right"),
        (axes[1], clip_dense, clip_mot, "MS-COCO CLIP Score (higher = better)", "CLIP Score", 0.265, "{:.3f}", "upper left"),
        (axes[2], cider_dense, cider_mot, "Captioning CIDEr (higher = better)", "CIDEr Score", 0.42, "{:.3f}", "upper left"),
    ]

    for ax, d_vals, m_vals, title, ylabel, ymax, fmt, leg_loc in panels:
        bd = ax.bar(x - w / 2, d_vals, w, color=GRAY, label="Dense (Transfusion)")
        bm = ax.bar(x + w / 2, m_vals, w, color=BLUE, label="MoT (Same FLOPs)")
        for b in bd:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + ymax * 0.015, fmt.format(v), ha="center", va="bottom", fontsize=8.5)
        for b in bm:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + ymax * 0.015, fmt.format(v), ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(scales)
        ax.set_ylim(0, ymax)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc=leg_loc)

    save(fig, "mot_transfusion_scaling.png")


def plot_ppf_and_gpu_scaling():
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))

    # Left: Added parameters per layer in units of D^2 (Section 6.1)
    ax = axes[0]
    counts = np.array([2, 3, 4, 8, 16, 32])
    moe_added = 3 * (counts - 1)   # 3(E-1)D^2 for SwiGLU FFN experts
    mot_added = 7 * (counts - 1)   # 7(K-1)D^2 for Attn (4D^2) + FFN (3D^2)
    ax.plot(counts, moe_added, marker="o", color=ORANGE, linewidth=2.2, label="MoE: 3(E - 1)D^2 (E = routed experts)")
    ax.plot(counts[:3], mot_added[:3], marker="s", color=BLUE, linewidth=2.2, label="MoT: 7(K - 1)D^2 (K = 2..4 modalities)")
    ax.scatter([3], [14], color=BLUE, s=75, zorder=5)
    ax.annotate("MoT (K=3: Text+Img+Speech)\n14 D^2 added", xy=(3, 14), xytext=(1.6, 36),
                arrowprops=dict(arrowstyle="->", color=BLUE), fontsize=8.8, color=BLUE, fontweight="bold")
    ax.annotate("MoE (E=16 experts)\n45 D^2 added", xy=(16, 45), xytext=(12, 60),
                arrowprops=dict(arrowstyle="->", color=ORANGE), fontsize=8.8, color=ORANGE, fontweight="bold")
    ax.annotate("MoE (E=32 experts)\n93 D^2 added", xy=(32, 93), xytext=(20, 82),
                arrowprops=dict(arrowstyle="->", color=ORANGE), fontsize=8.8, color=ORANGE, fontweight="bold")
    ax.set_xlabel("Number of Modalities (K) or Experts (E)")
    ax.set_ylabel("Added Params per Layer (units of D^2)")
    ax.set_title("Per-Layer Parameter Overhead: MoT (K small) vs. MoE (E large)")
    ax.set_xlim(1, 34)
    ax.set_ylim(0, 105)
    ax.legend(loc="upper left")

    # Right: Horizontal Scaling with GPU count (Section 6.2.1)
    ax = axes[1]
    gpus = ["16 GPUs", "256 GPUs"]
    x = np.arange(len(gpus))
    w = 0.30
    img_steps = [42.1, 21.6]
    txt_steps = [75.7, 50.9]
    b_img = ax.bar(x - w / 2, img_steps, w, color=BLUE, label="Image Eval Loss Matching")
    b_txt = ax.bar(x + w / 2, txt_steps, w, color=TEAL, label="Text Eval Loss Matching")
    ax.axhline(100.0, color=GRAY, linestyle="--", linewidth=1.2, label="Dense Baseline (100%)")
    for b in b_img:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    for b in b_txt:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(gpus, fontsize=10)
    ax.set_ylim(0, 115)
    ax.set_ylabel("MoT Steps to Match Dense (%)")
    ax.set_title("Horizontal Scaling (443M Chameleon, Obelisc Eval)")
    ax.legend(loc="upper right")

    save(fig, "mot_vs_moe_ppf_and_scaling.png")


if __name__ == "__main__":
    plot_compute_and_wallclock()
    plot_transfusion_scaling()
    plot_ppf_and_gpu_scaling()
