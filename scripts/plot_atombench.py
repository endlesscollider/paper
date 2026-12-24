#!/usr/bin/env python3
"""ATOM-Bench 精读配图。

所有数字取自论文 Table 1 / Table 2 与 4.2 节的 cross-model 均值，不做任何外推。

1. atombench_atom_vs_composition.png
   左/右两面板分别是 Franka Panda 与 Cobot Magic 上的 AS（原子能力上限）
   与组合集 SR（实际组合成功率），差距就是"原子会了但组合不会"的那一段。
2. atombench_failure_structure.png
   左：五个 motor atom 的 cross-model 平均 SR（物理技能难度）
   右：各模型的 CFS（组合失败中无法由原子弱解释的份额）
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, GREEN, PURPLE, ORANGE = "#2196F3", "#4CAF50", "#9C27B0", "#FF9800"
RED, GRAY, TEAL, PINK = "#F44336", "#607D8B", "#009688", "#E91E63"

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

MODELS = ["Pi0.5", "Motus", "LingBot-VLA", "GROOT N1.6", "SmolVLA"]

# (AS, compositional SR, compositional PSR, CFS) —— Table 2
FRANKA = {
    "Pi0.5":       (83.3, 15.8, 30.4, 73.7),
    "Motus":       (69.3, 10.8, 26.5, 49.4),
    "LingBot-VLA": (60.3, 3.3, 12.1, 54.5),
    "GROOT N1.6":  (66.3, 3.3, 11.6, 61.2),
    "SmolVLA":     (33.3, 0.0, 6.6, 28.3),
}
COBOT = {
    "Pi0.5":       (79.5, 16.7, 42.6, 56.8),
    "Motus":       (68.5, 7.5, 31.5, 48.3),
    "LingBot-VLA": (47.2, 0.0, 24.4, 29.3),
    "GROOT N1.6":  (48.2, 1.7, 13.7, 38.8),
    "SmolVLA":     (32.5, 0.0, 6.3, 27.3),
}


def save(fig, name):
    fig.savefig(f"public/{name}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def atom_vs_composition():
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0), sharey=True)
    x = np.arange(len(MODELS))
    w = 0.26

    for ax, data, title in (
        (axes[0], FRANKA, "Franka Panda (single-arm)"),
        (axes[1], COBOT, "Cobot Magic (dual-arm)"),
    ):
        as_ = [data[m][0] for m in MODELS]
        sr = [data[m][1] for m in MODELS]
        psr = [data[m][2] for m in MODELS]

        ax.bar(x - w, as_, w, color=GRAY, label="AS (atomic ceiling, PSR of participating atoms)")
        ax.bar(x, psr, w, color=BLUE, label="Compositional PSR (partial progress)")
        ax.bar(x + w, sr, w, color=RED, label="Compositional SR (task completed)")

        for i, (a, p, s) in enumerate(zip(as_, psr, sr)):
            ax.text(i - w, a + 1.5, f"{a:.0f}", ha="center", fontsize=7.6, color="#37474F")
            ax.text(i, p + 1.5, f"{p:.0f}", ha="center", fontsize=7.6, color=BLUE)
            ax.text(i + w, s + 1.5, f"{s:.0f}", ha="center", fontsize=7.6, color=RED)

        ax.set_xticks(x)
        ax.set_xticklabels(MODELS, rotation=18, ha="right")
        ax.set_title(title)
        ax.set_ylim(0, 100)
        ax.axhline(0, color="#263238", linewidth=0.8)

    axes[0].set_ylabel("Success rate / Atomic Score (%)")
    axes[0].legend(loc="upper right", framealpha=0.95)
    fig.suptitle("Atomic skill is not compositional skill: the same checkpoint, two very different numbers",
                 fontsize=12.5, y=1.02)
    save(fig, "atombench_atom_vs_composition.png")


def failure_structure():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9))

    # 左：motor atom 难度（cross-model 平均 SR，4.2 节）
    atoms = ["pick_place", "pour", "push", "reorient", "access"]
    sr = [74, 20, 16, 11, 9]
    colors = [GREEN, ORANGE, PURPLE, TEAL, RED]
    bars = ax1.barh(atoms[::-1], sr[::-1], color=colors[::-1], height=0.62)
    for b, v in zip(bars, sr[::-1]):
        ax1.text(v + 1.5, b.get_y() + b.get_height() / 2, f"{v}%",
                 va="center", fontsize=9.5, color="#37474F")
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("Mean SR over all five policies (%)")
    ax1.set_title("Motor atoms: precise control is still unsolved")
    ax1.axvline(0, color="#263238", linewidth=0.8)

    # 右：CFS（Table 2）
    x = np.arange(len(MODELS))
    w = 0.36
    cfs_f = [FRANKA[m][3] for m in MODELS]
    cfs_c = [COBOT[m][3] for m in MODELS]
    b1 = ax2.bar(x - w / 2, cfs_f, w, color=GRAY, label="Franka Panda")
    b2 = ax2.bar(x + w / 2, cfs_c, w, color=PINK, label="Cobot Magic")
    for bs in (b1, b2):
        for b in bs:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2,
                     f"{b.get_height():.0f}", ha="center", fontsize=7.6, color="#37474F")
    ax2.set_xticks(x)
    ax2.set_xticklabels(MODELS, rotation=18, ha="right")
    ax2.set_ylim(0, 85)
    ax2.set_ylabel("Compositional Failure Share (%)")
    ax2.set_title("CFS: how much failure survives the atomic ceiling")
    ax2.legend(loc="upper right", framealpha=0.95)
    ax2.axhline(0, color="#263238", linewidth=0.8)

    save(fig, "atombench_failure_structure.png")


if __name__ == "__main__":
    atom_vs_composition()
    failure_structure()
