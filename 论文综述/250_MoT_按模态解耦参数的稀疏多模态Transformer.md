---
title: "Mixture-of-Transformers (MoT)：按模态解耦参数的稀疏多模态 Transformer 深度精读"
date: 2026-12-15
order: 456
tags: [MoT, Mixture-of-Transformers, 多模态, 稀疏架构, Chameleon, Transfusion, MoE, Meta]
category: 精读
star: 5
arxiv: "2411.04996"
---

# Mixture-of-Transformers（MoT）：按模态解耦参数的稀疏多模态 Transformer 深度精读

> **论文标题**：Mixture-of-Transformers: A Sparse and Scalable Architecture for Multi-Modal Foundation Models  
> **作者**：Weixin Liang, Lili Yu, Liang Luo, Srinivasan Iyer, Ning Dong, Chunting Zhou, Gargi Ghosh, Mike Lewis, Wen-tau Yih, Luke Zettlemoyer, Xi Victoria Lin（Meta FAIR & Stanford）  
> **发表**：arXiv:2411.04996（2024 年 11 月初版，2025 年 5 月 v2，发表于 TMLR 2025 年 3 月）  
> **官方代码**：[facebookresearch/Mixture-of-Transformers](https://github.com/facebookresearch/Mixture-of-Transformers)

> **一句话概括**：MoT 把标准多模态 Transformer 中所有**非嵌入参数**（注意力投影矩阵 $W_Q/W_K/W_V/W_O$、前馈网络 FFN、归一化层 LayerNorm）按输入 token 所属的**模态**（文本 / 图像 / 语音 / 动作等）拆成互不共享的多套参数，仅在全局自注意力阶段把各模态算好的 $Q, K, V$ 拼成完整序列交换信息——每个 token 依然只经过对应模态的一套权重，单次前向 FLOPs 与稠密基线完全相同，却让 7B 多模态预训练达到同等验证质量所需的算力降到 Chameleon 基线的 **55.8%**、语音降到 **37.2%**、Transfusion 图像扩散降到 **约 1/3**，在 256 张 A100 上的真实挂钟训练时间最高压缩到 **47.2%**。

**知识链接**：

- [稀疏专家混合（MoE）：稀疏路由、共享/路由专家与无辅助损失负载均衡](/前置知识/005n_前置知识_MoE稀疏专家混合) — 按 token 内容动态路由的稀疏架构，本文最重要的方法对照组与可组合组件
- [FFN 前馈网络：Transformer 为什么需要一个"逐 token 加工站"](/前置知识/005m_前置知识_FFN前馈网络与Transformer的两阶段设计) — 占 Transformer 非嵌入参数约 2/3 的核心模块，MoT 拆解收益的最大来源
- [VLM 视觉语言模型架构综述](/论文综述/S19_VLM视觉语言模型架构综述) — 本文实验基线 Chameleon 在统一理解生成路线中的位置
- [向量量化与离散表示学习](/前置知识/001q_前置知识_向量量化与离散表示学习) — Chameleon 将图像编成 1,024 个离散 token 的基础
- [扩散模型 DDPM](/前置知识/000b_前置知识_扩散模型DDPM) — Transfusion 路线在连续图像 patch 上使用的扩散训练目标
- [FSDP 全分片数据并行](/前置知识/001i_前置知识_FSDP全分片数据并行) — 理解第 6 节分布式通信开销与 PpF（参数/FLOPs 比）的工程底座
- [LingBot-VA：MoT 双流模型与不对称设计](/系列/lingbot_va_deep_dive/02_MoT双流模型与不对称设计) — MoT 在具身世界模型（视频流 + 动作流）中的代表性下游落地
- [Cosmos3-Nano：看懂世界和画出世界装进一个模型](/论文综述/191_Cosmos3Nano_全模态世界模型) — 推理塔与生成塔双份参数的 MoT 变体

---

## 贯穿全文的例子

> **场景**：一个统一多模态模型正在处理一条长度为 6 的交错序列：
> `[文本 "生成" (t₁), 文本 "猫" (t₂), 图像 patch₁ (i₁), 图像 patch₂ (i₂), 语音帧 s₁ (s₁), 文本 "完毕" (t₃)]`。
>
> 在传统稠密模型（如 Chameleon）里，这 6 个 token 尽管统计特性截然不同（离散语言符号 vs 空间视觉编码 vs 时序声学编码），却被迫挤进**同一套** $W_Q, W_K, W_V, W_O$、**同一个** FFN 和 **同一组** LayerNorm 里更新梯度——图像梯度猛拉共享权重时，文本表征跟着抖动；语音数据只占总 token 的一小部分时，共用通道被高频的图文梯度淹没。
>
> **MoT 的做法**是按 token 自带的模态标签 $m_i \in \{\text{text}, \text{image}, \text{speech}\}$ 当场分流：每个 token 只进自己模态专属的线性投影、归一化与 FFN；唯有在算 $\text{softmax}(QK^\top / \sqrt{d_k})V$ 这一步，所有模态的 $Q, K, V$ 按原始序列位置拼回去，让文本看得见图像、图像看得见语音。

---

## 一、核心矛盾：原生多模态为什么比单模态 LLM 贵得多

早期原生多模态大语言模型（Early-Fusion Multimodal LLM，以 **Chameleon** 为代表）把文本、图像、语音全部离散化成 token 拼在一条序列里，用一个统一的自回归 Transformer 从头预训练。这条路线虽然形式极简，但算力账单惊人：Chameleon 需要 **9.2T（万亿）** 训练 token 才能在文本能力上追平只用了 **2T** token 训练的 LLaMA-2。

为什么"多模态混训"会拖慢收敛？论文在特征空间里直接抓到了证据：对一个标准的 7B 稠密模型（Chameleon+Speech 7B Dense，对所有 token 一视同仁、不加任何模态先验）的隐藏层做主成分分析（Principal Component Analysis, PCA），从第 1 层一直到第 32 层，文本、图像、语音三类 token 在潜空间里始终**各自聚成界限分明的孤岛**。

这说明了一件本质的事：**即便模型架构强行共享同一套参数，不同模态的数据分布、优化节奏与内部表征也天然互相排斥**。硬把它们塞进同一套投影矩阵与前馈网络里，相当于让一组神经元同时承担三份互不相容的拟合任务，梯度在反向传播时彼此牵扯冲突。

传统稀疏架构 **Mixture-of-Experts（[MoE，稀疏专家混合](/前置知识/005n_前置知识_MoE稀疏专家混合)）** 尝试用"多份专家 + 可学习路由器（Router）"来缓解容量瓶颈，但它有两重硬伤：

1. **双层优化（Bi-level Optimization）与负载失衡**：路由器和专家同时从零学起，训练早期两者都欠拟合，极易出现少数专家抢走大部分 token 的路由坍塌；多模态场景下尤其致命——当语音 token 远少于图文 token 时，分布偏移会让验证集上的专家分配彻底失灵。
2. **高通信体积与推理延迟**：通常只解耦 FFN 且需要 $E$ 个（例如 4 到上百个）专家副本，还会引入 Top-K 选择、token 重排（scatter/gather）与跨卡同步等顺序依赖开销。

MoT 反其道而行之：**既然每一个输入 token 在进入模型之前就已经确定知道自己是文本、图像还是语音，为什么还要让一个可学习的神经网络去猜"它该去哪个专家"？直接按模态做确定性静态路由（Modality-Aware Sparsity），并且把解耦贯彻到整个 Transformer 块的所有非嵌入参数。**

---

## 二、MoT 架构拆解：按模态解耦一切非嵌入参数，唯独共享全局自注意力

先把结论和结构钉死：MoT 并没有改变 Transformer 的拓扑流向，也没有增加任何单次前向的浮点运算量（FLOPs）。它只是把标准 Transformer 层里的每一组可学习权重，从"全模态一份"复制并拆成"$|\mathcal{M}|$ 个模态各一份"——唯独保留跨模态的全局 $\text{Attention}$ 计算把所有 token 联结在一起。

```mermaid
flowchart LR
    X["输入序列 x = (t1, t2, i1, i2, s1, t3)"] --> ROUTE{"按确定性模态掩码分组<br/>modality_masks"}

    ROUTE -->|"文本子序列 X_text"| QKV_T["文本专属 W_Q^T, W_K^T, W_V^T"]
    ROUTE -->|"图像子序列 X_img"| QKV_I["图像专属 W_Q^I, W_K^I, W_V^I"]
    ROUTE -->|"语音子序列 X_sp"| QKV_S["语音专属 W_Q^S, W_K^S, W_V^S"]

    QKV_T --> MERGE1["按原始序列顺序拼回 Q, K, V"]
    QKV_I --> MERGE1
    QKV_S --> MERGE1

    MERGE1 --> ATTN["全局自注意力计算<br/>softmax(QK^T / sqrt d_k) V<br/>（唯一跨模态交互点）"]

    ATTN --> SPLIT2{"按模态掩码再分流"}

    SPLIT2 -->|"文本注意力输出"| POST_T["文本 W_O^T → LN_attn^T → 文本 FFN^T → LN_ffn^T"]
    SPLIT2 -->|"图像注意力输出"| POST_I["图像 W_O^I → LN_attn^I → 图像 FFN^I → LN_ffn^I"]
    SPLIT2 -->|"语音注意力输出"| POST_S["语音 W_O^S → LN_attn^S → 语音 FFN^S → LN_ffn^S"]

    POST_T --> OUT["按原始顺序合并为输出序列<br/>传给下一层 MoT Block"]
    POST_I --> OUT
    POST_S --> OUT
```

> **看图要点**：(1) 整个过程是 **全确定性分组 → 并行/独立投影 → 序列拼回做一次全局自注意力 → 再次按模态分流过 $W_O$、LayerNorm 与 FFN**；(2) 每个 token 在任一算子上都只激活且仅激活自己所属模态那一套参数，因此**单次前向与反向的总 FLOPs 与同等隐维的稠密 Transformer 完全相等**。

### 2.1 数学表达：从标准层到模态解耦层

设输入序列为 $x = (x_1, \dots, x_n)$，其中第 $i$ 个 token $x_i \in \mathbb{R}^d$ 所属的模态为 $m_i \in \mathcal{M} = \{\text{text}, \text{image}, \text{speech}\}$。

在标准稠密 Transformer 中，所有 token 共用同一组注意力参数 $\theta_{\text{attn}}$、前馈参数 $\theta_{\text{ffn}}$ 与归一化层 $\text{LayerNorm}$。MoT 把第 $i$ 个 token 的整层计算改写为由其模态 $m_i$ 索引：

$$
\begin{aligned}
a &= \text{GlobalAttn}\big(x, \{\theta_{\text{attn}}^{m}\}_{m \in \mathcal{M}}\big) \\
h_i &= x_i + \text{LayerNorm}_{\text{attn}}^{m_i}(a_i) \\
\text{output}_i &= h_i + \text{LayerNorm}_{\text{ffn}}^{m_i}\big(\text{FFN}(h_i, \theta_{\text{ffn}}^{m_i})\big)
\end{aligned}
$$

**这个公式在做什么**：把原本所有模态共用的后处理归一化与前馈加工站（FFN）拆成按模态 $m_i$ 专人专用，同时用一次全局注意力 `GlobalAttn` 把跨模态上下文聚合到每个位置 $a_i$。

::: details 📐 公式详解（点击展开）

| 子表达式 | 它是谁 | 它在干嘛 |
|---------|--------|---------|
| $\text{GlobalAttn}(x, \{\theta_{\text{attn}}^m\})$ | **跨模态情报交换站** | 用各模态自己的投影矩阵算出 $Q,K,V$，再把全序列拼一起做注意力，产出每个位置的上下文特征 $a_i$ |
| $\text{LayerNorm}_{\text{attn}}^{m_i}(a_i)$ | **模态专属校准器（注意力侧）** | 按 token $i$ 的模态 $m_i$ 调用独立的归一化缩放参数，避免图像和文本的数值尺度互相拉扯 |
| $\text{FFN}(h_i, \theta_{\text{ffn}}^{m_i})$ | **模态专属记忆/加工站** | FFN 占单层约 2/3 参数量，拆分后文本与图像各自拥有独立的高维记忆库，不互相覆盖 |
| $\text{LayerNorm}_{\text{ffn}}^{m_i}(\cdot)$ | **模态专属校准器（FFN 侧）** | 在残差相加前把不同模态 FFN 的输出幅度稳住 |

**用人话读**："先用各自模态的眼光把信号投影出来并在全序列里互相看一眼，拿到上下文之后，再各自回自己模态的专属工位做归一化和 FFN 加工。"

**为什么是这个形式**：对比两类常见替代方案——(1) 如果只拆 FFN 不拆 $W_Q/W_K/W_V/W_O$，注意力投影依然被迫用一套权重同时编码空间图像特征与离散词元，存在干扰；(2) 如果连注意力范围也拆开（只靠少数层做 Cross-Attention 交互，如 Flamingo），则交互层级浅、长序列模态混合能力弱。MoT 拆参数但不拆注意力视野，同时拿到了"零跨模态参数污染"和"全序列逐层交互"。
:::

其中跨模态交互核心 `GlobalAttn` 的具体计算如下——先分模态算 $Q_i, K_i, V_i$，拼接后在全序列上算注意力权重，再分模态做输出投影 $W_O^{m_i}$：

$$
Q_i = x_i W_Q^{m_i}, \quad K_i = x_i W_K^{m_i}, \quad V_i = x_i W_V^{m_i}, \qquad \text{GlobalAttn}_i = \left(\text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V\right)_i W_O^{m_i}
$$

**这个公式在做什么**：在计算跨模态相似度 $QK^\top$ 之前，先给不同模态配置各自专属的线性"翻译官"（$W_Q^{m_i}, W_K^{m_i}, W_V^{m_i}$），让它们把不同模态的特征投影到同一套可比的注意力头空间中；注意力聚合完之后，再用模态专属的 $W_O^{m_i}$ 把结果译回各自模态的残差流表示。

::: details 📐 公式详解（点击展开）

| 子表达式 | 它是谁 | 它在干嘛 |
|---------|--------|---------|
| $x_i W_Q^{m_i},\; x_i W_K^{m_i},\; x_i W_V^{m_i}$ | **分模态 Q/K/V 投影** | 让图像 token 和文本 token 可以学出不同的投影方向去对准彼此，而不共享矩阵 |
| $Q, K, V$（大写无下标） | **按原序重组的全序列张量** | 把文本、图像、语音的 $Q_i, K_i, V_i$ 按原本在句子里的位置恢复成连续序列 |
| $\text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$ | **全局自注意力核** | 唯一不区分参数的步骤；受因果或混合注意力掩码约束，实现跨模态对齐与信息传递 |
| $(\cdot)_i W_O^{m_i}$ | **分模态输出投影** | 把融合后的多头特征按模态 $m_i$ 映射回各自专属的隐状态子空间 |

**用人话读**："每家派自己的翻译把问题、线索和内容翻成同一种注意力语言，开一场全员大会互相参考，散会后再由各自的翻译带回本部门。"

**为什么是这个形式**：如果使用 Cross-Attention 单独接外部编码器，只有跨模态交互而缺乏全序列统一自注意力上的多模态概率归一化；而 `GlobalAttn` 直接兼容现有 FlashAttention / 因果掩码 / 混合掩码（如 Transfusion 里文本因果 + 图内双向），无需改变任何 Attention 核。
:::

### 2.2 伪代码实现（来自官方仓库核心逻辑）

MoT 论文强调，这套结构只需对标准 Transformer 做极少代码改动即可落地。核心思路是：**传入一个与序列等长的布尔模态掩码列表 `modality_masks`**，在进入 FFN 或 QKV 投影前按掩码切片送入对应 `nn.ModuleList` 中的子模块，算完再用 `merge_modalities` 按原掩码位置填回原张量。

以官方仓库 `src/simple_ModalityUntiedFeedForward.py` 与 `src/simple_ModalityUntiedAttention.py` 为例，先把**分流—计算—归位**的核心封装看清：

```python
def merge_modalities(expert_outputs, modality_masks):
    """按 modality_masks 把各模态独立算出的张量还原回原始序列位置。"""
    merged = torch.empty_like(expert_outputs[0])
    # 注意：官方实现按专家索引写入各自掩码对应位置（假设各模态掩码互不相交且覆盖全序列）
    for i in range(len(expert_outputs) - 1, -1, -1):
        merged[modality_masks[i]] = expert_outputs[i]
    return merged
```

`SimpleModalityUntiedFeedForward` 和 `SimpleModalityUntiedAttention` 都复用同一个模式。下面给出 `SimpleModalityUntiedAttention` 的关键 `forward` 流程（略去初始化与 `qk_normalize_tensor` 辅助函数）：

```python
class SimpleModalityUntiedAttention(torch.nn.Module):
    def forward(self, x, attn_mask, modality_masks):
        # 1. 按模态分流，各自用 local_experts_wq/wk/wv[i] 投影（可选 per-modality QK-Norm）
        expert_xq, expert_xk, expert_xv = [], [], []
        for i in range(self.n_modalities):
            x_m = x[modality_masks[i]]  # 仅取出属于模态 i 的 token
            xq = self.local_experts_wq[i](x_m)
            xk = self.local_experts_wk[i](x_m)
            xv = self.local_experts_wv[i](x_m)
            expert_xq.append(xq)
            expert_xk.append(xk)
            expert_xv.append(xv)

        # 2. 拼回原始序列顺序，做一次全局自注意力（唯一共享算子）
        xq = merge_modalities(expert_xq, modality_masks)
        xk = merge_modalities(expert_xk, modality_masks)
        xv = merge_modalities(expert_xv, modality_masks)
        attn_output, _ = self.attention_comp(xq, xk, xv, attn_mask=attn_mask)

        # 3. 再按模态分流，过各自的 W_O[i] 与模态专属 RMSNorm 后合并返回
        expert_out = []
        for i in range(self.n_modalities):
            out_m = self.local_experts_wo[i](attn_output[modality_masks[i]])
            out_m = self.local_experts_attention_norm[i](out_m)
            expert_out.append(out_m)
        return merge_modalities(expert_out, modality_masks)
```

代码里有两点值得注意的工程细节：
- **QK-Normalization 也是按模态独立的**：在 Chameleon 等多模态大规模训练中，QK-Norm 对稳定注意力 logits 至关重要；MoT 给每个模态配了独立的 `local_experts_q_normalization[i]` 和 `k_normalization[i]`，避免图像与文本在进入 softmax 前被同一个尺度压平。
- **Post-Norm / Pre-Norm 迁移**：官方实现把原本挂在 `TransformerBlock` 上的归一化移进了 `ModalityUntiedAttention` 和 `ModalityUntiedFeedForward` 内部，这样每路模态都拥有自己独立的 `SimpleRMSNorm`。

### 2.3 多模态目标兼容性：Chameleon 路线 vs Transfusion 路线

因为 MoT 的改动完全正交于**输入编码形式**和**训练损失函数**，它可以无缝套在两种截然不同的多模态范式上：

| 对比维度 | 路线 A：Chameleon（全离散自回归） | 路线 B：Transfusion（自回归文本 + 扩散图像） |
|---------|----------------------------------|----------------------------------------------|
| 文本表示与目标 | 离散 BPE token，Next-Token Prediction（交叉熵 $\mathcal{L}_{\text{LM}}$） | 离散 BPE token，Next-Token Prediction（交叉熵 $\mathcal{L}_{\text{LM}}$） |
| 图像表示与目标 | VQ-VAE 编成 1,024 个离散 token，与文本共做自回归交叉熵 | VAE 潜空间 + U-Net 压缩为 256 个连续 patch token，用扩散损失 $\mathcal{L}_{\text{DDPM}}$ 训练 |
| 注意力掩码规则 | 全序列统一因果掩码（Causal Mask） | 文本之间因果掩码；每张图像内部 patch 之间**双向全可见**，对外保持因果 |
| 语音扩展（+Speech） | 25Hz 语义分词器（500 词表，每 token 40ms），同样走因果自回归 | （论文未在 Transfusion 下测语音，但结构可直接加第三塔） |
| MoT 如何接入 | 给 Text / Image / (Speech) 各自配一套非嵌入层参数 | 给 Text（自回归塔）和 Image（扩散去噪塔）各自配一套非嵌入层参数，共享全局混合注意力 |

在 Transfusion 设定下，模型同时优化文本自回归损失和图像扩散损失：

$$
\mathcal{L}_{\text{Transfusion}} = \mathcal{L}_{\text{LM}} + \lambda \cdot \mathcal{L}_{\text{DDPM}}
$$

**这个公式在做什么**：用平衡系数 $\lambda$（论文取 $\lambda = 5$）把离散文本的交叉熵损失与连续图像 patch 的噪声预测均方误差绑在一起联合反向传播。

::: details 📐 公式详解（点击展开）

| 子表达式 | 它是谁 | 它在干嘛 |
|---------|--------|---------|
| $\mathcal{L}_{\text{LM}}$ | **语言自回归主考官** | 逐文本 token 计算交叉熵，保证生成文字通顺、理解图像语义 |
| $\mathcal{L}_{\text{DDPM}}$ | **图像去噪主考官** | 在 VAE 潜空间对整张图的 256 个连续 patch 计算噪声预测 MSE，负责画质与细节 |
| $\lambda$ | **多目标天平砝码** | 缩放扩散损失量级（本文设 $\lambda=5$），防止某一模态的梯度完全压垮另一模态 |

**用人话读**："文本按写作文的逐字接龙打分，画图按一步步去噪还原打分，乘上 5 倍权重一起教同一个多模态模型。"

**为什么在 MoT 下表现更好**：在稠密 Transfusion 模型里，两个量级、梯度统计和注意力方向完全不同（因果 vs 图内双向）的目标会硬撞在同一组共享矩阵上；换成 MoT 之后，Text 参数只被 $\mathcal{L}_{\text{LM}}$ 主导、Image 参数只被 $\mathcal{L}_{\text{DDPM}}$ 主导，同时图像去噪又能随时通过全局注意力参考文本提示词。
:::

---

## 三、MoT vs MoE：同样是稀疏架构，为什么 MoT 在多模态上吊打 MoE？

这是这篇论文最核心的立论之一。为了证明 MoT 的收益**不是单纯因为"总参数量变大了"**，作者在几乎所有实验里都加入了一个 **MoE-4x（4 专家 Mixture-of-Experts，采用 Expert Choice 路由）** 作为对照基线。需要注意：在 2 模态或 3 模态下，MoE-4x 的**总参数量比 MoT 还大**（每层 4 份 FFN vs MoT 的 2～3 份，且两者单 token 激活参数量/FLOPs 完全与 Dense 对齐）。

为什么总参数更少的 MoT 反而全方位胜过 MoE-4x？论文给出了理论与系统两个层面的答案：

### 3.1 学习动力学与路由稳定性的本质差异

| 对比维度 | Dense（稠密基线） | MoE-4x（内容动态路由） | MoT（模态静态路由） |
|---------|-------------------|------------------------|---------------------|
| **路由依据** | 无路由（全共享） | **可学习的路由器**：根据每个 token 的隐状态特征动态选专家 | **确定性规则**：直接读取 token 已知的模态标签 $m_i$ |
| **路由稳定性** | 稳定但有模态干扰 | **双层优化不稳定**：专家与路由器互相耦合，小众模态（如语音）易被路由忽略或过拟合验证集分布偏移 | **零路由误差与零负载均衡问题**：天然无坍塌、无需辅助损失、无需 Top-K/Expert Choice 启发式 |
| **解耦粒度** | 不解耦 | 通常只解耦 FFN，注意力矩阵和归一化仍全模态共享 | **全部非嵌入组件解耦**：QKV 投影、$W_O$、LayerNorm、FFN 全部按模态分离 |
| **自回归推理兼容性** | 原生支持 | Expert Choice 路由训练时依赖未来 token，推理阶段必须改用近似路由，存在 train-test gap | **与原生因果推理 100% 一致**，没有任何推理路由近似误差 |
| **真实集群吞吐（256×A100）** | 1.00× | 文本无加速，**图像反而慢 1.7×**（通信+散射聚合开销） | **图像提速至 47.2% 挂钟时间，文本提速至 75.6%** |

### 3.2 系统效率剖析：为什么看懂 PpF（参数/FLOPs 比）就能理解硬件吞吐

在现代云端 GPU 集群（如 AWS `p4de.24xlarge`，8×A100-80GB 节点互联）上，芯片算力的增长速度远超节点间网络带宽。因此模型训练的真实吞吐（Wall-Clock Time）越来越受制于**参数量与计算量之比（Parameter-to-FLOPs ratio, PpF）**——在 FSDP（全分片数据并行）下，每一步前向/反向都要跨卡集合通信所有分片参数，参数越多、每次算力不变，通信墙就越严重。

论文在 Section 6.1 对单层新增参数量做了一笔清晰的账：设隐藏维度为 $D$，采用 SwiGLU FFN（3 个矩阵，单专家参数 $| \text{FFN} | = 3D^2$），注意力四个线性矩阵（$W_Q, W_K, W_V, W_O$）合计 $| \text{ATTN} | = 4D^2$（忽略 $\mathcal{O}(D)$ 量级的归一化层）。

- **MoE 新增参数**（共 $E$ 个路由专家，外加路由器权重 $E \times D$）：每层新增至少 $(E - 1) \times |\text{FFN}| = 3(E - 1)D^2$。
- **MoT 新增参数**（共 $K$ 个模态，把整个注意力投影和 FFN 全拆了）：每层新增 $(K - 1) \times (|\text{ATTN}| + |\text{FFN}|) = 7(K - 1)D^2$。

虽然 MoT 每多一个模态的斜率（$7D^2$）大于 MoE 每多一个专家的斜率（$3D^2$），但现实中**模态数 $K$ 极小（通常只有 $2 \sim 4$），而 MoE 专家数 $E$ 动辄 $8 \sim 128$**！

![MoT 与 MoE 单层新增参数开销对比及水平扩展加速效果](/mot_vs_moe_ppf_and_scaling.png)

> **图解**：左图展示论文 6.1 节推导的单层新增参数账——3 模态 MoT 每层仅新增 $14D^2$ 参数，远低于 16 专家 MoE（$45D^2$）或 32 专家 MoE（$93D^2$），因此 MoT 在 FSDP 分布式通信中拥有极低的 PpF；右图展示论文 6.2.1 节在 443M Chameleon 上扩展 GPU 数量的趋势——集群从 16 张卡扩到 256 张卡、全局 batch 同步放大时，MoT 追平稠密模型验证集所需的步数比例不退反降，图像从 **42.1%** 进一步降到 **21.6%**，文本从 **75.7%** 降到 **50.9%**。

此外，在本地算子执行层面，MoE 每层都要走"门控打分 → Top-K 筛选 → 索引重排 → 分发计算 → 加权聚合"这一串**强顺序依赖**的小核操作，很难隐藏延迟；而 MoT 只需要在迭代开始时缓存一次固定的 `modality_masks` 索引（因为一条序列里哪个 token 是什么模态从头到尾不会变），甚至可以通过补零对齐或分组矩阵乘法（Group GEMM）一次完成投影，完全没有逐层动态路由的运行时开销。

---

## 四、实验精析：从 37M 到 7B，三类场景下的全面加速与消融证据

论文从头预训练了 **13 个**主要模型实例（包含 3 个 7B 模型），全部严格控制**单次前向激活 FLOPs 与 Dense 基线完全一致**。下面把最有说服力的四组实证结果放在一起拆解。

### 4.1 全局战绩与真实硬件挂钟时间（Wall-Clock Time）

先看三大实验场景下的 7B 规模核心战果，以及 256 张 A100 上的真实端到端训练时间对比：

![MoT 在 7B 规模下的计算量节省与 256 张 A100 真实挂钟训练时间对比](/mot_compute_savings.png)

> **图解**：左图汇总 7B 规模下 MoT 追平 Dense 终态质量所需的相对训练步数或 FLOPs——在 Chameleon 图文双模态下仅用 **55.8%** 验证 FLOPs、**34.8%** 图像训练步数；加入语音后，语音训练仅需 **22.9%** 步数（验证 **37.2%** FLOPs）；在 Transfusion 下，图像仅需 **30.0%** 步数。右图是真刀真枪的 AWS `p4de.24xlarge`（256×A100）挂钟计时：MoT 只需 Dense **47.2%** 的真实时间就追平图像 loss（文本 **75.6%**），而 MoE-4x 不仅没加速文本，在图像上还出现了 **1.7× 的明显减速（170.0%）**。

把各场景下的模型规格与核心结论汇总进下表，方便对照阅读：

| 实验体系 | 模态与目标 | 评测模型规模 | 核心对比结果（MoT vs Dense / MoE-4x） |
|---------|-----------|-------------|----------------------------------------|
| **Chameleon（图文）** | 文本 AR + 图像 VQ-VAE 1024 tokens AR | 37M, 94M, 443M, 1.5B, **7B** | 7B MoT 以 **45.5%** 训练步数追平总体训练 loss（图像 **34.8%**）；以 **55.8%** FLOPs 在 Obelisc / COCO / Flickr30k / Shutterstock 全部验证集追平或超越 Dense 终态 |
| **Chameleon+Speech（三模态）** | 文本 AR + 图像 AR + 语音（25Hz 500 词表）AR，语音与图文 1:6 采样 | 443M, 880M, 1.5B, **7B** | 7B MoT 仅用 **22.9%** 步数追平 Dense 语音训练 loss，用 **37.2%** FLOPs 追平 LL60K / PPL30K 语音验证 loss，同时图文仍保持 55.8% 步数优势；MoE-4x 在语音验证集上因分布偏移反而不如 Dense |
| **Transfusion（混合目标）** | 文本 AR + 图像连续 VAE + 2×2 U-Net 扩散（250 步采样） | 163M, 760M, 1.4B, **7B** | 7B MoT 用 **30%（不足 1/3）** FLOPs 追平 Dense 图像扩散 loss，COCO Caption CIDEr 从 **31.5 提至 40.6**（超 3 倍提速）；**760M MoT 用一半算力全面打赢 1.4B Dense** |

### 4.2 Transfusion 跨规模越级：760M MoT 打败 1.4B Dense

在图扩散 + 文自回归的 Transfusion 设定中，MoT 对连续视觉模态的增益尤为惊人。甚至出现了"小一号的 MoT 靠模态解耦越级打赢大一倍的稠密模型"的现象：**760M MoT**（单次前向 FLOPs 只有 1.4B 模型的一半）在所有关键图像生成与理解指标上全面超过 **1.4B Dense**：

- **MS-COCO 30K zero-shot FID**（越低越好）：760M MoT **21.145** vs 1.4B Dense **24.688**（同批实验，另一组 163M/760M/1.4B 规模曲线详见下图）
- **MS-COCO CLIP Score**（越高越好）：760M MoT **0.214** vs 1.4B Dense **0.206**
- **MS-COCO Karpathy Caption CIDEr**（越高越好）：760M MoT **0.320** vs 1.4B Dense **0.286**

横向拉通 163M、760M、1.4B 三个同 FLOPs 档位，MoT 在图像生成保真度（FID）、图文对齐（CLIP）与跨模态看图说话（CIDEr）上的绝对优势稳定存在：

![Transfusion 设定下 MoT 与 Dense 基线跨模型规模的指标对比](/mot_transfusion_scaling.png)

> **图解**：在同 FLOPs 的 163M / 760M / 1.4B 三档模型上（论文 3.4.3 节），MoT 的 FID 全面压低（760M 档从 25.58 降到 **15.75**，甚至低于 1.4B Dense 的 19.32），CLIP Score 与看图说话 CIDEr 分数全线领先。注意论文同时指出：在 Transfusion 下，MoT 对纯文本 C4/Wikipedia 验证 loss 的提升相对微弱（与 Chameleon 下文本也能省下 ~34%–45% 步数不同），原因在于 Transfusion 本身已经用不同的 loss 隔离了文本与图像，且图像扩散计算占主导，模态解耦的红利主要集中释放到了视觉生成与图文对齐能力上。

### 4.3 消融实验一：究竟拆哪个组件最划算？（Section 3.5）

在 880M Chameleon 模型上，作者把 MoT 的组件拆分做成了阶梯消融（Table 5）：

1. **只拆 FFN**（对应此前部分多模态 MoE 工作如 MoE-LLaVA 的局部做法）：已经带来大幅收益，尤其是图像模态。因为标准 Transformer 里 FFN 占约 **2/3** 参数与大量非线性记忆容量。
2. **FFN + 拆注意力 $W_Q, W_K, W_V, W_O$**：在 Obelisc 验证集上，**在只拆 FFN 的基础上又额外省下了 ~33.3% 图像 FLOPs 和 ~10% 文本 FLOPs**。这证明注意力投影矩阵里的模态冲突同样真实存在，不能只拆 FFN 就停手。
3. **再拆 LayerNorm**：在已经拆了 FFN 和 Attention 之后，进一步解耦 LayerNorm 对最终验证 loss 的边际影响非常小（可忽略不计，虽然实现上成本几乎为零）。

### 4.4 消融实验二：Leave-One-Modality-Out 揭示非对称模态竞争（Section 4）

如果手里有文本、图像、语音三种模态，一定要拆成三座塔吗？能不能把其中两种"看起来差不多"的模态合并成一个塔、只把最特殊的那个单拎出来？

作者在 443M Chameleon+Speech 上做了**留一法（Leave-One-Out, LOO）**分析，对比 5 种同等 FLOPs 的结构：
- **MoT 全拆**（Text / Image / Speech 三塔独立）
- **LOO-image**：只孤立图像，文本和语音合并
- **LOO-text**：只孤立文本，图像和语音合并
- **LOO-speech**：只孤立语音，文本和图像合并
- **Dense**：三模态全合并

实验结论非常耐人寻味，甚至有些反直觉：
1. **合谁谁吃亏**：只要把任意两个模态塞进同一个塔，两个模态的 loss 都会明显恶化；而被单独隔离出来的那个模态（例如 LOO-text 里的文本、LOO-image 里的图像）总能拿到该模态的最低 loss。
2. **模态间的竞争是非对称的**：当把图像和语音合并（LOO-text）时，**语音性能严重掉点，但图像几乎不受影响**；这说明数据量占比更大、梯度信号更强的视觉模态会单方面碾压弱势的语音模态。因此，三模态各自独享一套参数（MoT）是兼顾所有模态最优表现的必要条件。

### 4.5 把 MoT 和 MoE 叠在一起：MoT + Text MoE-4x（Section 5）

既然 **MoT 管的是"跨模态分离"**，**MoE 管的是"同模态内部细分子任务/知识扩容"**，两者并不互斥。作者把 MoT 文本塔里的 FFN 进一步替换成 4 专家 MoE（图像塔保持标准 MoT 不变），得到 **MoT + Text MoE-4x**：

- **在 Chameleon 下**：文本训练/验证 loss 相比纯 MoT 进一步明显加速下降，同时完整保留了图像侧的加速红利。
- **在 Transfusion 下**：文本训练 loss 更快，在文本和图像验证集上整体表现依然最优（反观单独的 MoE-4x，在 Transfusion 混合了离散文本和连续图像 token 后出现训练降但验证泛化失灵的问题——再次印证先把模态拆开再在单模态内做稀疏路由才安全）。

这一"混合异构（MoT 跨模态隔离 + 单模态内部 MoE）"的实验结论，后来直接启发了具身智能大模型（如 [LingBot-VLA 2.0](/论文综述/139_LingBotVLA2_从基础到应用的实用VLA) 在双塔 MoT 基础上仅对动作专家塔做稀疏 MoE）。

---

## 五、从原生多模态到机器人控制：为什么具身智能大量借用 MoT？

如果你平时读机器人操作（VLA）和世界模型（WAM）论文，会发现 `Mixture-of-Transformers` 是出现频率最高的架构词之一。原因在于，机器人策略天然面临比图文大模型更极端的**跨模态与跨目标冲突**：

1. **VLM 语义理解塔 + 连续动作生成塔（防语义侵蚀 + 异构目标解耦）**：视觉-语言理解需要离散自回归语义，动作控制需要高频连续去噪（Flow Matching / Diffusion）。直接用稠密模型回归动作，梯度会冲垮 VLM 预训练好的指令理解。
   - 代表工作：[LingBot-VLA 2.0](/系列/lingbot_vla2_deep_dive/02_双塔架构总览_VLM与动作专家逐层交替)（Qwen3-VL + Qwen2 动作专家逐层拼接 Q/K/V 做联合注意力）、[Xiaomi-Robotics-1](/论文综述/094_XiaomiRobotics1_十万小时数据Scaling_VLA)（36 层 VLM 与 36 层 DiT 逐层共享 KV-Cache）、[InternVLA-A1.5](/论文综述/186_InternVLA_A15_统一理解潜在前瞻与动作的VLA)（全注意力共享 + 专家塔分离）。
2. **视频世界模型流 + 机器人动作流（天然兼容不对称维度）**：原版 MoT 论文里各模态塔使用相同的隐层维度 $D$；在具身世界模型里，视频生成需要高维时空容量（如 3072 维），而低维关节角动作只需轻量塔（如 768 或 1024 维）。只要在 `GlobalAttn` 投影时把动作塔的 $Q,K,V$ 升维对齐到视频塔维度、输出再降回去，就能用极少新增参数（仅数百 M）白嫖 5B 视频模型的物理先验，并在推理时丢掉视频生成分支以保实时性。
   - 代表工作：[LingBot-VA](/系列/lingbot_va_deep_dive/02_MoT双流模型与不对称设计)、[Fast-WAM](/系列/fastwam_deep_dive/02_全局架构鸟瞰)、[GigaWorld-Policy-0.5](/论文综述/160_GigaWorldPolicy05_更快更强的世界动作模型)、[Zero-WAM](/论文综述/137_ZeroWAM_人类视频引导的零样本世界动作模型)。
3. **推理塔 + 多模态生成塔（单向信息流保护因果链）**：如 [Cosmos3-Nano](/论文综述/191_Cosmos3Nano_全模态世界模型) 在每层装入推理塔与生成塔两套完整参数，并在全局自注意力中强制只允许生成塔单向看见推理塔 $[\mathbf{K}_{AR}; \mathbf{K}_{DM}]$，让语言推理链彻底免受并行去噪噪声的污染。

---

## 六、局限性与工程部署注意

原版 MoT 并非没有代价，实际落地（尤其是推理阶段）要留意三件事：

1. **总显存占用随模态数线性增长**：虽然单 token FLOPs 没变，但模型需要同时把 $K$ 套权重常驻在显存里（2 模态约多 1 倍非嵌入权重，3 模态约多 2 倍）。当单个模态数据量极少时，在分布式参数分片（FSDP）之外还要平衡显存预算。
2. **批量不均与硬件利用率问题**：如果一个 local batch 里全是文本、几乎没有图像，图像分支的算子就会闲置（跨卡负载不均），或者反过来由于逐模态切分触发频繁的 CPU-GPU 掩码同步。
3. **在线服务的动态批处理（Dynamic / Continuous Batching）**：论文在 6.3 节建议，在线推理时如果单条请求里某模态 token 太少、喂不饱 Tensor Core，系统可以通过跨请求聚合同一模态的 token 凑满矩阵乘，或者在序列不太长时通过短模态 padding 用一次 batched GEMM 算完，用极少冗余计算换取低延迟。

---

## 七、总结

| 核心问题 | MoT 的设计答案 | 关键实证结论 |
|---------|---------------|-------------|
| 为什么混训多模态这么慢？ | 稠密共享权重迫使互斥模态的梯度互相拉扯（PCA 显示隐空间自然聚簇分离） | 留一法实验证实：把任意两个模态合并一塔，弱势模态即大幅退化 |
| 怎么消除干扰又不增 FLOPs？ | 所有非嵌入权重（QKV、$W_O$、LayerNorm、FFN）按确定性模态掩码解耦；唯独全局自注意力拼序列共享 | 相比稠密模型与 MoE，无路由坍塌、无推理不一致、Chameleon 7B 仅用 **55.8%** FLOPs 追平基线 |
| 比动态路由 MoE 强在哪？ | 零双层优化冲突 + 更低的参数/FLOPs 比（$7(K-1)D^2$ vs $3(E-1)D^2$） | 256×A100 集群真实挂钟时间：MoT 图像 **47.2%** 达标，MoE-4x 反而 **170%** 减速 |
| 能否和其他架构叠加？ | 完全兼容混合训练目标（Transfusion）与单模态内部 MoE | Transfusion 760M MoT 用一半算力打赢 1.4B Dense；`MoT + Text MoE-4x` 文本更强且不伤图像 |

---

## 延伸阅读

- [稀疏专家混合（MoE）：稀疏路由、共享/路由专家与无辅助损失负载均衡](/前置知识/005n_前置知识_MoE稀疏专家混合) — 深入理解内容动态路由与无辅助损失均衡机制
- [DeepSeek-V2：多头潜在注意力（MLA）深度精读](/论文综述/104_DeepSeekV2_MLA多头潜在注意力) — MoE 与低秩 KV 压缩协同降本的典范
- [Cosmos3-Nano：看懂世界和画出世界装进一个模型](/论文综述/191_Cosmos3Nano_全模态世界模型) — 推理塔 + 生成塔双份参数的 MoT 工业级全模态实践
- [LingBot-VA 代码深度解析：MoT 双流模型与不对称设计](/系列/lingbot_va_deep_dive/02_MoT双流模型与不对称设计) — 不对称隐藏维度的 MoT 如何驱动视频-动作世界模型
- [LingBot-VLA 2.0 代码深度解析：双塔架构总览](/系列/lingbot_vla2_deep_dive/02_双塔架构总览_VLM与动作专家逐层交替) — MoT 共享注意力 + MoE 动作专家的结合落地
