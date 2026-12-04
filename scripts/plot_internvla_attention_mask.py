#!/usr/bin/env python3
"""
一次性脚本：为 InternVLA-A1.5 精读生成"训练 / 推理注意力掩码"矩阵图。

对应论文 Figure 5（arXiv:2607.04988）。行 = query token，列 = key token。
四种注意力关系用不同颜色区分：
  - VLM 内部因果注意力（Images/Instr/State/SubTask/FAST，下三角）
  - 统一专家 → VLM 上下文（可见，但 FAST 一列被屏蔽）
  - 专家组内部双向注意力（Foresight 组内 / Action 组内）
  - Action → Foresight（跨组单向因果）
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

GROUPS_TRAIN = ["Images", "Instruction", "State", "SubTask", "FAST", "Foresight", "Action"]
GROUPS_INF = ["Images", "Instruction", "State", "SubTask", "Foresight", "Action"]
VLM_SET_TRAIN = set(range(5))          # 训练时 VLM 侧 5 组
VLM_SET_INF = set(range(4))            # 推理时 VLM 侧 4 组（无 FAST）

C_CAUSAL = "#2196F3"    # VLM 因果
C_CTX = "#4CAF50"       # 专家看 VLM 上下文
C_BI = "#9C27B0"        # 组内双向
C_CROSS = "#FF9800"     # action 看 foresight


def build_mask(groups, vlm_set):
    n = len(groups)
    fast_idx = groups.index("FAST") if "FAST" in groups else None
    fs_idx = groups.index("Foresight")
    act_idx = groups.index("Action")
    M = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i in vlm_set:
                if j <= i:                       # VLM 因果：只看前面
                    M[i, j] = 1
            elif i == fs_idx:
                if (j in vlm_set and j != fast_idx) or j == fs_idx:
                    M[i, j] = 3                  # 上下文 + 组内双向
            elif i == act_idx:
                if (j in vlm_set and j != fast_idx) or j == fs_idx:
                    M[i, j] = 4 if j == fs_idx else 2
                elif j == act_idx:
                    M[i, j] = 3
    return M


def draw(ax, groups, vlm_set, title):
    M = build_mask(groups, vlm_set)
    n = len(groups)
    cmap = matplotlib.colors.ListedColormap(
        ["#ECEFF1", C_CAUSAL, C_CTX, C_BI, C_CROSS])
    ax.imshow(M, cmap=cmap, vmin=0, vmax=4)
    # 组边界
    for k in range(1, n):
        ax.axhline(k - 0.5, color="white", lw=2)
        ax.axvline(k - 0.5, color="white", lw=2)
    # FAST 整列加红色虚线框，突出"被屏蔽"
    if "FAST" in groups:
        k = groups.index("FAST")
        ax.axvline(k - 0.5, color="#F44336", lw=1.6, ls="--")
        ax.axvline(k + 0.5, color="#F44336", lw=1.6, ls="--")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(groups, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(groups, fontsize=9)
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Key (attended-to column)", fontsize=10)
    ax.set_ylabel("Query (attending row)", fontsize=10)


fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6), dpi=150)
draw(axes[0], GROUPS_TRAIN, VLM_SET_TRAIN, "Training: FAST tokens present, masked from expert")
draw(axes[1], GROUPS_INF, VLM_SET_INF, "Inference: no FAST tokens, KV cache reused")
legend = [
    Patch(facecolor=C_CAUSAL, label="VLM causal (next-token)"),
    Patch(facecolor=C_CTX, label="Expert → VLM context (FAST column blocked)"),
    Patch(facecolor=C_BI, label="Bidirectional within expert group"),
    Patch(facecolor=C_CROSS, label="Action → Foresight (one-way)"),
    Patch(facecolor="#ECEFF1", label="Masked (cannot attend)"),
]
fig.legend(handles=legend, loc="lower center", ncol=3, fontsize=8.6, frameon=False)
fig.tight_layout(rect=[0, 0.10, 1, 1])
out = "public/internvla_attention_mask.png"
fig.savefig(out)
print(f"saved to {out}")
