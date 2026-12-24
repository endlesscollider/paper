#!/usr/bin/env python3
"""
一次性脚本：为"具身 RUA 第一梯队"8 篇精读生成核心结果图。

每篇一张，全部取自论文正文表格的原始数字。
配色沿用项目 Material Design 色板；标题用英文避免中文字体缺失。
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
    "grid.alpha": 0.35,
    "figure.autolayout": True,
})


def save(fig, name):
    fig.savefig(f"public/{name}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- CaPtain
def captains():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # 左：LIBERO-PRO 各智能体对比
    names = ["CaPtain-4B", "CaPtain-4B-SFT", "Harness VLA", "AgenticRoboRL",
             "Robo-Harness K1", "GPT-6 Astra\n(in-harness)", "OpenRUA\n(Opus 5)"]
    vals = [78.5, 59.5, 87.7, 81.3, 77.2, 68.5, 91.8]
    colors = [BLUE, GRAY, PURPLE, TEAL, ORANGE, GRAY, GRAY]
    bars = ax1.bar(range(len(names)), vals, color=colors)
    ax1.axhline(59.5, ls="--", lw=1.2, color=RED, alpha=0.8)
    ax1.text(0.1, 61, "SFT init = 59.5", color=RED, fontsize=8)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}",
                 ha="center", fontsize=8.5)
    ax1.set_xticks(range(len(names)))
    ax1.set_xticklabels(names, rotation=18, ha="right", fontsize=8.5)
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("success rate on LIBERO-PRO (%)")
    ax1.set_title("CaPtain-4B vs published RUAs (3 suites)")
    ax1.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE),
                        plt.Rectangle((0, 0), 1, 1, color=GRAY)],
               labels=["a small open 4B model (this work)", "frontier / other agents"],
               frameon=False, loc="upper left")

    # 右：消融
    abl = ["Full\n(round 128)", "w/o\ncritic credit", "w/o\nsame-$t$",
           "w/o\nearly stop", "critic-free\n(GRPO)", "SFT\nonly", "policy\nvalue head"]
    host = [72.5, 65.4, 69.6, 62.9, 49.6, 55.4, 0.0]
    strict = [66.2, 59.2, 55.8, 50.8, 34.2, 52.1, 0.0]
    x = np.arange(len(abl)); w = 0.38
    ax2.bar(x - w / 2, host, w, color=BLUE, label="host success")
    ax2.bar(x + w / 2, strict, w, color=PURPLE, label="strict success")
    ax2.set_xticks(x)
    ax2.set_xticklabels(abl, fontsize=8)
    ax2.set_ylim(0, 85)
    ax2.set_ylabel("success on 240 held-out episodes (%)")
    ax2.set_title("Ablation: every RL ingredient matters")
    ax2.legend(frameon=False)
    save(fig, "rua_captain_ablation.png")


# ---------------------------------------------------------------- PEAR
def pear():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # 左：LIBERO 四个 suite
    suites = ["Spatial", "Object", "Goal", "Long", "Avg"]
    base = [1.2, 1.8, 2.8, 0.4, 1.6]
    ours = [85.8, 97.0, 61.4, 53.2, 74.4]
    astra = [None, None, None, None, 80.6]
    sol = [None, None, None, None, 76.2]
    pi05 = [98.8, 98.2, 98.0, 92.4, 96.9]
    x = np.arange(len(suites)); w = 0.2
    ax1.bar(x - 1.5 * w, base, w, color=GRAY, label="Qwen3.8-27B base")
    ax1.bar(x - 0.5 * w, ours, w, color=BLUE, label="PEAR (sim RL)")
    ax1.bar(x + 0.5 * w, pi05, w, color=GREEN, label="pi0.5 (SFT on LIBERO)")
    ax1.plot([4], [80.6], "D", color=ORANGE, ms=8, label="GPT-6 Astra (max)")
    ax1.plot([4], [76.2], "s", color=RED, ms=7, label="GPT-6.1 Sol (max)")
    ax1.set_xticks(x); ax1.set_xticklabels(suites)
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("LIBERO success (%)")
    ax1.set_title("Trained only in simulation, scales to 74.4%")
    ax1.legend(frameon=False, fontsize=8, loc="lower left")

    # 右：零样本迁移阶梯
    stages = ["LIBERO\n(seen)", "RoboDojo\npickup", "RoboLab-120\n(3rd bench)",
              "Real YAM\n(30 trials)"]
    base_v = [1.6, 10.7, 5.4, 0.0]
    after = [74.4, 71.2, 37.3, 60.0]
    x = np.arange(len(stages)); w = 0.36
    ax2.bar(x - w / 2, base_v, w, color=GRAY, label="base model")
    ax2.bar(x + w / 2, after, w, color=TEAL, label="PEAR")
    for xi, v in zip(x, after):
        ax2.text(xi + w / 2, v + 1.5, f"{v:.0f}", ha="center", fontsize=9)
    ax2.set_xticks(x); ax2.set_xticklabels(stages, fontsize=9)
    ax2.set_ylim(0, 88)
    ax2.set_ylabel("success (%)")
    ax2.set_title("Sim-only training transfers to a real dual-arm robot")
    ax2.legend(frameon=False)
    save(fig, "rua_pear_transfer.png")


def fastrua():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    stages = ["base +\nharness", "SFT", "+ LIBERO\nRL"]
    vals = [20.0, 42.1, 50.8]
    bars = ax1.bar(stages, vals, color=[GRAY, ORANGE, BLUE], width=0.5)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center")
    ax1.axhline(5.4, ls="--", lw=1.2, color=RED)
    ax1.text(1.7, 6.2, "base without harness = 5.4", color=RED, fontsize=8, ha="right")
    ax1.set_ylim(0, 60)
    ax1.set_ylabel("zero-shot success on RoboLab-120 (%)")
    ax1.set_title("Harness, then SFT, then RL: 5.4 -> 50.8")

    tasks = ["Color-matched\ndrawers", "Sorting\ntubes", "Marker\nin cup",
             "Tree\nhandover", "Tile\nequation", "Overall"]
    before = [0, 30, 20, 30, 10, 18]
    after = [50, 80, 70, 70, 80, 70]
    x = np.arange(len(tasks)); w = 0.38
    ax2.bar(x - w / 2, before, w, color=GRAY, label="base + harness")
    ax2.bar(x + w / 2, after, w, color=BLUE, label="Fast-RUA")
    ax2.set_xticks(x); ax2.set_xticklabels(tasks, fontsize=8)
    ax2.set_ylim(0, 92)
    ax2.set_ylabel("success on real Franka (%, 10 trials/task)")
    ax2.set_title("Zero-shot on real hardware")
    ax2.legend(frameon=False)
    save(fig, "rua_fastrua_real.png")


def pyrua():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    benches = ["LIBERO", "LIBERO-PRO", "RoboDojo", "RoboTwin 2.0", "RoboLab-120"]
    pyrua = [88.5, 80.6, 34.1, 57.1, 61.2]
    pearv = [74.4, 62.1, 2.6, 12.2, 33.3]
    tokens = ["~150 tok/turn", "~2,850 tok/turn"]
    x = np.arange(len(benches)); w = 0.38
    ax1.bar(x - w / 2, pearv, w, color=GRAY, label="PEAR (~3k tokens/turn)")
    ax1.bar(x + w / 2, pyrua, w, color=BLUE, label="PyRUA-Coder (~150 tokens/turn)")
    ax1.set_xticks(x); ax1.set_xticklabels(benches, rotation=12, fontsize=9)
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("success (%)")
    ax1.set_title("Same scores with 18-45x fewer generated tokens")
    ax1.legend(frameon=False)

    labels = ["PyRUA\n(RTX 4090)", "PEAR\n(RTX 5090)", "GPT-6 Astra\n(API)"]
    lat = [0.91, 12.9, 22.3]
    bars = ax2.bar(labels, lat, color=[BLUE, GRAY, RED], width=0.5)
    for b, v in zip(bars, lat):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.2f} s", ha="center")
    ax2.set_ylim(0, 26)
    ax2.set_ylabel("seconds per decision turn")
    ax2.set_title("One local GPU beats an API round-trip by 24x")
    save(fig, "rua_pyrua_efficiency.png")


def neso():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    cols = ["Spatial\n(origin)", "Spatial\nPlus", "Spatial\nPro", "Goal\n(origin *OOD*)"]
    neso4 = [71.6, 63.6, 59.2, 26.6]
    neso27 = [70.6, 67.8, 68.2, 30.4]
    pi05 = [98.2, 89.4, 68.0, 97.8]
    x = np.arange(len(cols)); w = 0.27
    ax1.bar(x - w, pi05, w, color=GREEN, label="pi0.5 (visuomotor)")
    ax1.bar(x, neso27, w, color=BLUE, label="Neso-27B")
    ax1.bar(x + w, neso4, w, color=TEAL, label="Neso-4B")
    ax1.set_xticks(x); ax1.set_xticklabels(cols, fontsize=8.5)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("LIBERO success (%)")
    ax1.set_title("Trained on Spatial only, still stable under perturbation")
    ax1.legend(frameon=False)

    tasks = ["Bowl\nstacking", "Object\nlifting", "Category\nmatching", "Container\nselection", "Overall"]
    sr = [50, 20, 30, 20, 30]
    prog = [60, 20, 40, 35, 38.8]
    x = np.arange(len(tasks)); w = 0.38
    ax2.bar(x - w / 2, sr, w, color=BLUE, label="success rate")
    ax2.bar(x + w / 2, prog, w, color=ORANGE, label="task progress")
    ax2.axhline(38.8 / 2, ls=":", color=GRAY)
    ax2.set_xticks(x); ax2.set_xticklabels(tasks, fontsize=8.5)
    ax2.set_ylim(0, 75)
    ax2.set_ylabel("% on real OpenArm (10 trials/task)")
    ax2.set_title("No real-robot fine-tuning: 12/40 trials")
    ax2.legend(frameon=False)
    save(fig, "rua_neso_real.png")


def k1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    cats = ["Spatial", "Object", "Goal", "Avg"]
    gem = [5.0, 40.0, 5.0, 16.7]
    gem_k1 = [75.0, 80.0, 60.0, 71.7]
    astra = [45.0, 80.0, 65.0, 63.3]
    astra_k1 = [90.0, 100.0, 90.0, 93.3]
    x = np.arange(len(cats)); w = 0.2
    ax1.bar(x - 1.5 * w, gem, w, color=PINK, label="Gemini (RGB only)")
    ax1.bar(x - 0.5 * w, gem_k1, w, color=ORANGE, label="Gemini + K1")
    ax1.bar(x + 0.5 * w, astra, w, color=GRAY, label="GPT-6 Astra (RGB only)")
    ax1.bar(x + 1.5 * w, astra_k1, w, color=BLUE, label="GPT-6 Astra + K1")
    ax1.set_xticks(x); ax1.set_xticklabels(cats)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("LIBERO-PRO success (%)")
    ax1.set_title("Frozen model + perception tools, no weight update")
    ax1.legend(frameon=False, fontsize=8, ncol=2)

    tools = ["Full\ntools", "w/o depth\n& geometry", "w/o regions\n& dependents",
             "w/o cross-frame\ntracking", "w/o grasp\ncandidates"]
    libero = [70.0, 56.7, 50.0, 40.0, 60.0]
    twin = [30.0, 16.7, 13.3, 20.0, 13.3]
    x = np.arange(len(tools)); w = 0.38
    ax2.bar(x - w / 2, libero, w, color=BLUE, label="LIBERO-PRO")
    ax2.bar(x + w / 2, twin, w, color=PURPLE, label="RoboTwin 2.0")
    ax2.set_xticks(x); ax2.set_xticklabels(tools, fontsize=8)
    ax2.set_ylim(0, 82)
    ax2.set_ylabel("success (%)")
    ax2.set_title("Ablation: which perception tool earns its place")
    ax2.legend(frameon=False)
    save(fig, "rua_k1_ablation.png")


def universes():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    models = ["GPT-6.2 Astra\n(max)", "Opus 5.5\n(max)", "GPT-6 Astra\n(max)",
              "GPT-6.1 Sol\n(max)", "DeepSeek-V4.1\nFlash", "Qwen4-Max\n(xhigh)",
              "Kimi-K3.1\nPro"]
    vals = [85.8, 76.8, 54.6, 49.4, 10.0, 8.6, 5.0]
    colors = [BLUE, BLUE, ORANGE, ORANGE, TEAL, TEAL, TEAL]
    bars = ax1.barh(range(len(models)), vals, color=colors)
    for b, v in zip(bars, vals):
        ax1.text(v + 1.5, b.get_y() + b.get_height() / 2, f"{v:.1f}", va="center", fontsize=9)
    ax1.set_yticks(range(len(models)))
    ax1.set_yticklabels(models, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("zero-shot success on 500 verified tasks (%)")
    ax1.set_title("Nothing lands in the 10-49% band")

    fams = ["Pick &\nPlace", "Assembly &\nArticulation", "Deformable &\nMaterial",
            "Composite", "Co-Transport", "Co-Assembly", "Co-Deformable", "Staged", "Overall"]
    before = [0.0, 4.4, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8]
    after = [62.2, 42.6, 29.4, 21.1, 12.9, 5.1, 6.4, 10.0, 21.2]
    x = np.arange(len(fams)); w = 0.38
    ax2.bar(x - w / 2, before, w, color=GRAY, label="Qwen3.6-35B-A3B base")
    ax2.bar(x + w / 2, after, w, color=BLUE, label="RoboUniverse-35B-A3B")
    ax2.set_xticks(x); ax2.set_xticklabels(fams, rotation=20, ha="right", fontsize=8)
    ax2.set_ylim(0, 72)
    ax2.set_ylabel("success (%)")
    ax2.set_title("SFT on 0.79B tokens: 0.8 -> 21.2")
    ax2.legend(frameon=False)
    save(fig, "rua_universe_bench.png")


def curation():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.6))

    tasks = ["Square", "Three Piece", "Dual Bottles", "Kitchen",
             "Pot on Cooktop", "ALOHA Insert.", "Coffee",
             "Scissor Hang.", "LiftPeg Up."]
    bench = [69.0, 11.5, 41.5, 61.0, 42.0, 22.5, 45.0, 13.5, 51.5]
    initial = [0.0, 15.5, 85.5, 33.5, 2.5, 37.0, 42.5, 8.5, 97.0]
    final = [100.0, 97.0, 100.0, 98.0, 97.5, 99.5, 98.5, 97.0, 98.0]
    x = np.arange(len(tasks)); w = 0.27
    ax1.bar(x - w, bench, w, color=GRAY, label="official benchmark data")
    ax1.bar(x, initial, w, color=ORANGE, label="initial agent code data")
    ax1.bar(x + w, final, w, color=GREEN, label="curated code data")
    ax1.set_xticks(x)
    ax1.set_xticklabels(tasks, rotation=30, ha="right", fontsize=8.5)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("success (%)")
    ax1.set_title("Same policy class, only the data changes: mean 39.7 -> 98.0")
    ax1.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, 1.0))

    gaps = [31.0, 85.5, 58.5, 37.0, 55.5, 77.0, 53.5, 83.5, 46.5]
    order = np.argsort(gaps)
    names = [tasks[i].replace("\n", " ") for i in order]
    vals = [gaps[i] for i in order]
    colors = [BLUE if v < 50 else TEAL for v in vals]
    ax2.barh(range(len(vals)), vals, color=colors)
    ax2.set_yticks(range(len(vals)))
    ax2.set_yticklabels(names, fontsize=8.5)
    ax2.set_xlabel("points gained over the official recipe")
    ax2.set_title("Where the teacher-student gap was widest")
    ax2.set_xlim(0, 100)
    save(fig, "rua_curation_gap.png")


if __name__ == "__main__":
    captains()
    pear()
    fastrua()
    pyrua()
    neso()
    k1()
    universes()
    curation()
