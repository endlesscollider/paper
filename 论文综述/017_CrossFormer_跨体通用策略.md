---
title: CrossFormer：跨体通用策略
order: 117
tags: [跨体学习, Transformer, 通用策略, 多体态, CrossFormer]
category: 精读
star: 4
---

# CrossFormer：一个策略控制操作、导航、运动和飞行 深度精读

> **论文标题**: Scaling Cross-Embodied Learning: One Policy for Manipulation, Navigation, Locomotion and Aviation  
> **作者**: Ria Doshi, Homer Walke, Oier Mees, Sudeep Dasari, Sergey Levine  
> **机构**: UC Berkeley  
> **发表**: CoRL 2024 (arXiv: 2408.11812)  
> **代码**: https://github.com/rail-berkeley/crossformer  
> **官网**: https://crossformer-model.github.io/

**标签**: `#跨体学习` `#Transformer` `#通用策略` `#操作` `#导航` `#运动` `#CrossFormer`

> **一句话**：过去的"跨体态"策略其实只覆盖不同型号的机械臂，CrossFormer 把范围扩到操作、导航、四足运动和四旋翼飞行四个类别，用同一套 Transformer 权重、靠"读出 token"汇聚信息、再按体态切换轻量动作头，在 90 万条轨迹、20 种体态上训练，于 6 种体态上均超过各自的专用策略。

**知识链接**：
- [Open X-Embodiment 数据集](./011_OpenX_大规模跨体机器人数据集与RTX模型) — 训练数据来源
- [Octo：开源通用策略](./012_Octo_开源通用机器人策略) — CrossFormer 的前身
- [HPT：异构预训练 Transformer](./016_HPT_异构预训练Transformer) — 处理异构性的另一种方案

---

## 一 为什么跨体态常常名不副实

### 1.1 从"跨体操作"到"跨类别控制"

之前的跨体态工作（RT-X、Octo、HPT）虽然号称"跨体态"，但实际评估几乎全是**操作任务**——不同型号的机械臂做 pick-and-place。真正的"通用机器人策略"应该能处理完全不同类别的机器人任务。

CrossFormer 的野心更大：

> **同一套网络权重，同时控制机械臂（操作）、轮式机器人（导航）、四足机器人（运动）和四旋翼（飞行）。**

### 1.2 技术挑战

不同类别的机器人差异比不同型号的机械臂大得多：

| 体态类别 | 动作维度 | 动作语义 | 控制频率 |
|---------|---------|---------|---------|
| 单臂 (Franka) | 7D | 末端速度 + 夹爪 | 10-20Hz |
| 双臂 (ALOHA) | 14D | 双臂关节角 | 50Hz |
| 轮式 (LoCoBot) | 2D | 线速度 + 角速度 | 5Hz |
| 四足 (A1) | 12D | 关节力矩 | 50Hz |
| 四旋翼 | 4D | 电机转速 | 100Hz |

动作维度从 2D 到 14D 不等，语义完全不同。如何用一个网络输出？

下图是论文自己画的证据：同一套策略在单臂、双臂、轮式、四足、四旋翼上都跑得起来，这是它区别于以往"跨体态"工作的核心主张。

<img src="/017crossformer_1.webp" alt="CrossFormer 总览：同一套权重控制单臂、双臂、轮式、四足和四旋翼" class="img-full">

> **图解**：上半排是机械臂类任务（单臂、双臂灵巧操作），下半排是轮式导航、四足运动和四旋翼飞行。注意它们共享同一个网络而不是各训各的——这正是下一节架构要解决的问题。

### 1.3 核心贡献

1. **第一个真正的跨类别通用策略**：操作 + 导航 + 运动 + 飞行
2. **最大规模训练**：900k 轨迹，20 种不同体态
3. **无需动作空间对齐**：不做任何跨体态的动作归一化
4. **State-of-the-art**：在 6 种体态上均达到最优，且同一权重

---

## 二、模型架构

### 2.1 核心设计

CrossFormer 的关键设计决策：**在 attention 机制中显式区分"自己的 token"和"来自条件（如语言）的 token"**。

```mermaid
flowchart TB
    subgraph Input["输入处理"]
        OBS["观测 (图像/本体)"] --> OBS_TOK["Observation Tokens"]
        TASK["任务描述 (语言/目标图)"] --> TASK_TOK["Task Tokens"]
        READ["Readout Token<br/>(可学习的)"] --> READ_TOK["[R]"]
    end
    
    subgraph Transformer["CrossFormer Transformer"]
        OBS_TOK --> CROSS["Cross-Attention:<br/>Obs attend to Task"]
        TASK_TOK --> CROSS
        CROSS --> SELF["Self-Attention:<br/>Obs tokens 互相看"]
        READ_TOK --> SELF
        SELF --> OUT["Readout 输出"]
    end
    
    subgraph Action["动作输出"]
        OUT --> HEAD["体态特定<br/>Action Head"]
        HEAD --> ACT["动作<br/>(维度随体态变)"]
    end
```

### 2.2 Readout Token

先看架构全貌：图像和本体感觉被打成 token，语言/目标图另外打成 token，另加一个可学习的读出 token [R]，全部送进 Transformer，最后只取 [R] 位置的输出送进按体态分配的动作头。

<img src="/017crossformer_2.webp" alt="CrossFormer 架构图：观测与任务分别 token 化，经 Transformer 后由动作读出 token 输出可变维度动作" class="img-full">

> **图解**：左边是可变长的观测输入，中间是 Transformer 主干，右边标着 "action readout tokens" 的输出就是决策依据。全文反复提到的"读出 token"，在这张图上就是右侧那个专门用来取结果的出口。

CrossFormer 引入了一个关键概念：**Readout Token**。

这是一个可学习的特殊 token [R]，通过 attention 聚合所有观测信息，最终被送入 action head 解码为动作。

$$
h_R = \text{Transformer}([z_{\text{obs}}, z_{\text{task}}, \text{[R]}])_{\text{[R]}}
$$

**这个公式在做什么**：让一个专门的"读出" token 通过注意力机制把所有观测和任务信息吸收进来，浓缩成一个向量，这个向量就是后续解码动作的唯一依据。

::: details 📐 公式详解（点击展开）

| 子表达式 | 它是谁 | 它在干嘛 |
|---------|--------|---------|
| $z_{\text{obs}}$ | **观测 token** | 图像/本体感知编码后的 token 序列，携带"看到了什么" |
| $z_{\text{task}}$ | **任务 token** | 语言指令或目标图编码后的 token，携带"要做什么" |
| $\text{[R]}$（Readout Token） | **可学习的"专职读者"** | 一个额外加入序列的可学习占位向量，自己不携带具体信息，靠注意力去"问"其他 token 该关注什么 |
| $\text{Transformer}([\cdot])$ | **信息交互器** | 让观测、任务、Readout 三类 token 互相做注意力交互 |
| $(\cdot)_{\text{[R]}}$ | **只取一个位置** | 交互结束后，只把 [R] 这个位置对应的输出向量取出来，其余位置的输出丢弃不用 |
| $h_R$ | **汇聚后的表征** | 浓缩了观测和任务信息的单个向量，后续直接送进体态专属的 action head |

**用人话读**："把观测和任务信息都丢进 Transformer，让一个专门的'读者' token 去看一遍所有信息，最后只取这个读者 token 的输出作为决策依据。"

**为什么是这个形式**：类比 BERT 的 [CLS] token——不用手工设计"怎么聚合"的规则（如平均池化），而是让注意力自动学出该重点关注哪些 token；而且这个聚合向量的维度和体态无关，方便后面接上不同体态、不同输出维度的 action head。
:::

### 2.3 动作空间处理

CrossFormer 不做任何跨体态的动作对齐。每种体态有独立的 action head（简单的 MLP），输出维度各不相同。

训练时通过**体态标识**选择对应的 action head：

$$
a_t = \text{Head}_e(h_R) \quad \text{where } e \in \{\text{Franka, WidowX, A1, Quadrotor, ...}\}
$$

**这个公式在做什么**：拿到 Transformer 汇聚出的通用表征后，根据当前数据来自哪种机器人，切换到对应的"翻译器"，把这个通用表征翻译成这台机器人能执行的具体动作。

::: details 📐 公式详解（点击展开）

| 子表达式 | 它是谁 | 它在干嘛 |
|---------|--------|---------|
| $h_R$ | **通用表征** | 上一步 Transformer 输出的、和体态无关的信息浓缩向量 |
| $e$ | **体态身份证** | 标记当前这条数据来自哪种机器人（Franka / WidowX / A1 / 四旋翼……） |
| $\text{Head}_e(\cdot)$ | **专属翻译官** | 每种体态各自独立的一个小型 MLP，把同一个 $h_R$ 翻译成各自的动作维度和语义 |
| $a_t$ | **最终输出动作** | 维度和含义随体态而变——可能是 2D 线速度+角速度，也可能是 14D 双臂关节角 |

**用人话读**："同一个'思考结果' $h_R$ 先算出来，再根据当前是哪种机器人，挑一个专属的小网络把它翻译成这台机器人的具体动作指令。"

**为什么是这个形式**：trunk（Transformer）共享保证不同体态之间能互相迁移通用能力（"如何根据视觉和语言规划行为"），而 action head 分离解决了动作维度/语义完全不同（2D 到 14D）这个硬约束——不需要把所有体态的动作人为对齐到同一空间，只需给每种体态配一个轻量翻译层即可。
:::

### 2.4 与 Octo 的区别

CrossFormer 可以看作 Octo 的升级版，关键区别：

| 设计选择 | Octo | CrossFormer |
|---------|------|-------------|
| 体态覆盖 | 9 种，全是操作 | 20 种，跨类别 |
| Action head | 扩散 | MLP (更快) |
| Attention 结构 | Blockwise causal | Cross + Self |
| 数据规模 | 800k | 900k |
| 训练历史 | 多帧窗口 | 单帧（效率优先） |

---

## 三 训练数据怎么配比

### 3.1 数据来源

CrossFormer 在 OXE 的基础上补充了导航和运动的数据：

| 数据类型 | 来源 | 轨迹数 |
|---------|------|-------|
| 操作 (单臂/双臂) | OXE (BridgeData, RT-1, etc.) | ~750k |
| 导航 | LoCoBot, Stretch | ~50k |
| 运动 | A1 四足 | ~50k |
| 飞行 | 仿真四旋翼 | ~50k |

### 3.2 数据不均衡处理

操作数据占绝大多数（~83%），为避免其他类别被淹没：
- 对小数据集做重采样（upsampling）
- 批次内保证每种类别至少出现一次
- 使用 per-dataset 的学习率缩放

下图是 20 种体态按类别归并后，单个训练批次里的实际配比——注意扇区大小和"轨迹总数"并不成比例，这是重采样之后的结果。

<img src="/017crossformer_3.webp" alt="训练数据配比饼图：20 种体态按类别合并后的采样权重" class="img-wide">

> **图解**：饼图是按采样权重算出的"平均一个批次里各占多少"，不是原始数据量。对比第 3.1 节的轨迹数表格可以看出，轨迹数只占零头的导航/运动/飞行类别，在批次里被放大到了可见份额。

---

## 四 六种体态上的统一评估

### 4.1 六体态统一评估

先看评估覆盖面：下列表格里的 6 种体态，对应的是论文中真实搭建的这几套任务环境。

<img src="/017crossformer_4.webp" alt="评估任务环境总览：单臂操作、双臂灵巧操作、导航与飞行任务" class="img-wide">

> **图解**：从左到右依次是单臂操作、双臂/灵巧操作、导航和飞行四组环境。表格里的每一行数字，都来自这些环境里的多次实测，而不是某个单一基准。

CrossFormer 在 6 种不同体态上评估，**同一套权重**：

| 体态 | CrossFormer | 体态专用 baseline | 差异 |
|------|-------------|-----------------|------|
| WidowX (单臂) | 72% | 65% | +7% |
| ALOHA (双臂) | 68% | 61% | +7% |
| Franka (单臂) | 75% | 70% | +5% |
| LoCoBot (导航) | 82% | 78% | +4% |
| A1 (四足) | 71% | 68% | +3% |
| 四旋翼 (飞行) | 85% | 80% | +5% |

关键发现：**跨类别联合训练对每个单独体态都有正收益**。操作数据帮助了导航（可能是共享的视觉场景理解），导航数据帮助了操作（可能是空间推理能力）。

### 4.2 与 Octo 的对比

在操作任务上直接 PK：
- Octo (93M)：WidowX 66%，Franka 68%
- CrossFormer (同规模)：WidowX **72%**，Franka **75%**

CrossFormer 在同等参数量下超越 Octo，得益于更好的 attention 结构和更多样的训练数据。

### 4.3 迁移到新体态

面对训练集中没有出现过的体态（如 xArm），只微调 action head：
- CrossFormer 微调 (50 demos)：61%
- 从头训练 (50 demos)：34%
- Octo 微调 (50 demos)：52%

---

## 五 消融实验

### 5.1 去掉非操作数据

如果只用操作数据训练，操作性能是否更好？

结论：**不会**。加入导航和运动数据后，操作性能反而小幅提升。这说明不同任务类别之间确实有正迁移——例如空间导航的理解帮助了操作中的路径规划。

### 5.2 统一 vs 分离的 trunk

如果每种类别用独立的 trunk（不共享参数），性能如何？

结论：独立 trunk 在各自类别上的性能不如共享 trunk。**共享参数带来的正则化效果和跨类别知识迁移是有价值的。**

---

## 六、总结

CrossFormer 的关键启示：

1. **跨类别正迁移存在**：操作、导航、运动、飞行之间有共享的"物理世界理解"
2. **不需要动作空间对齐**：简单的多头设计就够了，核心在于 trunk 学到好的表示
3. **数据多样性 >> 数据量**：加入不同类别的数据，即使量少，也能帮助所有类别
4. **通用策略是可行的**：一套权重确实可以控制从机械臂到四旋翼的各种机器人

---

## 延伸阅读

- [Octo：开源通用策略](./012_Octo_开源通用机器人策略) — CrossFormer 的直接前身
- [HPT：异构预训练 Transformer](./016_HPT_异构预训练Transformer) — 异构性处理的另一种方案
- [Open X-Embodiment](./011_OpenX_大规模跨体机器人数据集与RTX模型) — 基础数据集
- [π₀：通用基础模型](./014_Pi0_通用机器人基础模型) — 工业界的通用模型方案
