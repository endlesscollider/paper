"""Universal Transformer 实验结果对比图"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ── 颜色 ────────────────────────────────────────────────────────────────
C_TRANS = "#607D8B"   # Transformer  灰蓝
C_LSTM  = "#FF9800"   # LSTM         橙
C_UT    = "#2196F3"   # UT           蓝
C_UTACT = "#4CAF50"   # UT+ACT       绿

fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle("Universal Transformer vs Baselines", fontsize=13, fontweight="bold", y=1.01)

# ── 子图1: LAMBADA test perplexity (log scale, lower is better) ──────────
ax = axes[0]
models   = ["Transformer", "LSTM", "UT (6 steps)", "UT + ACT"]
ppl      = [7321, 5174, 319, 142]
colors   = [C_TRANS, C_LSTM, C_UT, C_UTACT]
bars = ax.bar(models, ppl, color=colors, edgecolor="white", linewidth=0.8)
ax.set_yscale("log")
ax.set_ylabel("Test Perplexity (log scale, lower=better)")
ax.set_title("LAMBADA Language Modeling")
for bar, v in zip(bars, ppl):
    ax.text(bar.get_x() + bar.get_width()/2, v * 1.3,
            f"{v:,}", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax.set_xticklabels(models, rotation=15, ha="right", fontsize=9)
ax.grid(axis="y", alpha=0.3)
ax.set_ylim(50, 20000)

# ── 子图2: WMT14 En-De BLEU (higher is better) ──────────────────────────
ax = axes[1]
models2  = ["Transformer\nbase", "Weighted\nTransformer", "UT base"]
bleu     = [28.0, 28.4, 28.9]
colors2  = [C_TRANS, C_LSTM, C_UT]
bars2 = ax.bar(models2, bleu, color=colors2, edgecolor="white", linewidth=0.8)
ax.set_ylabel("BLEU (higher=better)")
ax.set_title("WMT14 En-De Machine Translation")
ax.set_ylim(27.0, 29.6)
for bar, v in zip(bars2, bleu):
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.05,
            f"{v}", ha="center", va="bottom", fontsize=10, fontweight="bold")
ax.grid(axis="y", alpha=0.3)

# ── 子图3: bAbI 10K average error (lower is better) ─────────────────────
ax = axes[2]
categories  = ["Train Single", "Train Joint"]
err_trans   = [0.4, 2.2]   # from paper text / appendix
err_lstm    = [1.1, 1.3]
err_ut      = [0.21, 0.29]
x = np.arange(len(categories))
w = 0.25
ax.bar(x - w, err_trans, width=w, color=C_TRANS, label="Transformer", edgecolor="white")
ax.bar(x,     err_lstm,  width=w, color=C_LSTM,  label="LSTM",        edgecolor="white")
ax.bar(x + w, err_ut,    width=w, color=C_UT,    label="UT",          edgecolor="white")
ax.set_ylabel("Avg Error % (lower=better)")
ax.set_title("bAbI QA (10K, 20 tasks)")
ax.set_xticks(x)
ax.set_xticklabels(categories)
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)
ax.set_ylim(0, 3.0)
for rect in ax.patches:
    h = rect.get_height()
    ax.text(rect.get_x() + rect.get_width()/2, h + 0.04,
            f"{h:.2f}", ha="center", va="bottom", fontsize=8)

plt.tight_layout()
plt.savefig("public/universal_transformer_results.png", dpi=150, bbox_inches="tight")
print("Saved: public/universal_transformer_results.png")
