---
title: 随机微分方程 SDE——直觉与扩散模型的联系
order: 29
topicOrder: 4
tags: [数学基础, 深度学习, 扩散模型]
category: 生成模型·扩散与Flow基础
---

# 前置知识：随机微分方程 SDE——直觉与扩散模型的联系

> **为什么要读这篇**：扩散模型（DDPM）的连续时间理论建立在 SDE 之上。很多文章写到"前向过程是一个 SDE"就不再解释，甩出 $\mathrm{d}\mathbf{x} = f(\mathbf{x},t)\mathrm{d}t + g(t)\mathrm{d}\mathbf{W}$ 让读者自己理解。本文从零建立 SDE 的物理直觉，讲清楚每一项在说什么，以及为什么 DDPM 本质上是在解一个逆向 SDE。
> **前置要求**：读完 [ODE 直觉与数值求解](./001b_前置知识_常微分方程ODE直觉与数值求解)

**标签**: `#前置知识` `#SDE` `#随机微分方程` `#布朗运动` `#扩散模型` `#Probability Flow ODE`

**知识链接**：
- [常微分方程 ODE](./001b_前置知识_常微分方程ODE直觉与数值求解) — SDE 是 ODE 加上随机噪声
- [扩散模型 DDPM](./000b_前置知识_扩散模型DDPM) — DDPM 的离散版本，本文给出连续时间视角
- [Flow Matching](./000g_前置知识_Flow_Matching与连续归一化流) — 用 ODE 代替 SDE 的更快方案

---

## 一、SDE 是什么？一句话版本

> **SDE（Stochastic Differential Equation，随机微分方程）**：描述"确定性运动 + 随机扰动"的方程。

对比：
- **ODE**：告诉你速度 → 轨迹完全确定
- **SDE**：告诉你速度 + 每时每刻被随机推一把 → 轨迹是随机的

---

## 二、从生活例子建立直觉

### 2.1 醉汉走路（布朗运动）

想象一个喝醉的人在直线道路上走：
- 他**想**往家的方向走（确定性漂移）
- 但每一步都**随机**偏左或偏右（随机扰动）

如果用数学描述他在极短时间 $\mathrm{d}t$ 内的位移：

$$
\mathrm{d}x = \underbrace{v \cdot \mathrm{d}t}_{\text{想走的方向}} + \underbrace{\sigma \cdot \mathrm{d}W}_{\text{随机乱晃}}
$$

**这个公式在做什么**：把"醉汉在极短时间内的位移"拆成两部分——想走的方向（确定性）加上随机乱晃（随机性），这就是 SDE 最朴素的原型。

::: details 📐 公式详解（点击展开）

| 子表达式 | 它是谁 | 它在干嘛 |
|---------|--------|---------|
| $v\cdot\mathrm{d}t$ | **想走的方向** | 平均速度乘以极短时间，代表"大方向"上应该走多远 |
| $\sigma\cdot\mathrm{d}W$ | **随机乱晃** | 扩散强度乘以一个随机增量，代表"这一瞬间被随机推了多少" |
| $\mathrm{d}x$ | **实际位移** | 两部分叠加后，这一瞬间真正发生的位移 |

**用人话读**："这一瞬间实际走的距离 = 想走的方向走的那一点 + 被随机推了一把。"

**为什么是这个形式**：这是对"确定性运动 + 随机扰动"这个直觉最直接的数学翻译——加法结构意味着两种效应互不干扰、可以分别建模，这正是 SDE 区别于 ODE 的地方。
:::

### 2.2 什么是布朗运动 $W(t)$？

$W(t)$ 是数学中最重要的随机过程，又叫**维纳过程（Wiener Process）**。它的性质：

1. $W(0) = 0$（从零开始）
2. 增量 $W(t+\Delta t) - W(t) \sim \mathcal{N}(0, \Delta t)$（每段时间的变化服从正态分布）
3. 不同时间段的增量**互相独立**
4. 路径**连续但处处不可微**（到处是锯齿）

**关键直觉**：$\mathrm{d}W$ 可以理解为一个"瞬时的随机推力"，大小约为 $\sqrt{\mathrm{d}t}$ 量级的正态随机变量。

**具体数值感受**：
- 如果 $\Delta t = 0.01$，则 $\Delta W \sim \mathcal{N}(0, 0.01)$，标准差 $\approx 0.1$
- 如果 $\Delta t = 0.001$，则 $\Delta W \sim \mathcal{N}(0, 0.001)$，标准差 $\approx 0.032$

### 2.3 把 ODE 和 SDE 放在一起对比

同一个"从 A 走到 B"的任务：

| | ODE（确定性） | SDE（随机） |
|---|---|---|
| 方程 | $\mathrm{d}x = v(x,t)\,\mathrm{d}t$ | $\mathrm{d}x = v(x,t)\,\mathrm{d}t + \sigma(t)\,\mathrm{d}W$ |
| 轨迹 | 一条光滑曲线 | 一条锯齿状随机路径 |
| 相同起点的结果 | 每次都一样 | 每次都不同 |
| 描述的是 | 一个点的确定运动 | 一群粒子的统计行为 |
| 生活类比 | 清醒的人走直线 | 醉汉走路 |

```mermaid
graph LR
    subgraph "ODE: 一条确定轨迹"
        O1["起点 A"] --> O2["终点 B"]
    end
    subgraph "SDE: 多条随机轨迹"
        S1["起点 A"] --> S2a["终点 B₁"]
        S1 --> S2b["终点 B₂"]
        S1 --> S2c["终点 B₃"]
    end
```

---

## 三、SDE 的一般形式与逐项拆解

### 3.1 标准 Itô SDE

$$
\mathrm{d}\mathbf{x} = f(\mathbf{x}, t)\,\mathrm{d}t + g(t)\,\mathrm{d}\mathbf{W}
$$

**这个公式在做什么**：给"确定性运动 + 随机扰动"这个直觉一个通用的数学形式——任何 SDE，不管具体应用是什么，都长这个样子。

::: details 📐 公式详解（点击展开）

| 子表达式 | 它是谁 | 它在干嘛 |
|---------|--------|---------|
| $\mathbf{x}$ | **系统状态** | 系统在时刻 $t$ 的状态（如图像、动作），对应醉汉的位置 |
| $f(\mathbf{x}, t)\,\mathrm{d}t$ | **漂移项** | 确定性的"想去哪"的速度乘以时间微元，对应"家的方向"走一步 |
| $g(t)\,\mathrm{d}\mathbf{W}$ | **扩散项** | 随机扰动强度乘以布朗运动增量，对应"醉的程度"造成的随机踉跄 |

**用人话读**："状态的变化量 = 确定性的漂移趋势 + 随机扰动的强度乘以一个随机增量。"

**为什么是这个形式**：这是把 2.1 节醉汉走路的直觉一般化——把"想走的方向"抽象成任意函数 $f(\mathbf{x},t)$（可以依赖当前状态和时间），把"乱晃的幅度"抽象成任意函数 $g(t)$，就得到了能描述任何随机动态系统的通用 SDE 形式。
:::

### 3.2 离散化版本（Euler-Maruyama 方法）

**为什么需要离散化**：计算机不能处理"无穷小"的 $\mathrm{d}t$，必须把连续时间切成有限步。就像动画片用每秒 24 帧来模拟连续运动一样。

要在计算机上模拟 SDE，把连续时间切成离散步（步长 $\Delta t$）：

$$
\mathbf{x}_{t+\Delta t} = \mathbf{x}_t + f(\mathbf{x}_t, t) \cdot \Delta t + g(t) \cdot \sqrt{\Delta t} \cdot \boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})
$$

**这个公式在做什么**：把连续时间的 SDE 切成计算机能算的离散步——新位置 = 旧位置 + 确定性走一步 + 随机晃一下。

::: details 📐 公式详解（点击展开）

| 子表达式 | 它是谁 | 它在干嘛 |
|---------|--------|---------|
| $\mathbf{x}_t$ | **当前位置** | 离散化前一步算出的状态 |
| $f(\mathbf{x}_t, t) \cdot \Delta t$ | **确定性漂移** | 对应连续版本的 $f\cdot\mathrm{d}t$，沿"大方向"走一步，大小量级 $\sim\Delta t$ |
| $g(t) \cdot \sqrt{\Delta t} \cdot \boldsymbol{\epsilon}$ | **随机扰动** | 对应连续版本的 $g\cdot\mathrm{d}\mathbf{W}$，被随机推一把，大小量级 $\sim\sqrt{\Delta t}$ |
| $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ | **随机数发生器** | 标准正态随机向量，每一步都重新采样一次 |

**用人话读**："下一个位置 = 当前位置，加上按大方向走的一小步，再加上随机晃动的一下。"

**为什么是这个形式**：这是 Euler 方法（离散化 ODE 的标准做法）自然扩展到 SDE 的结果——把漂移项按 $\Delta t$ 缩放（和 ODE 一样），把扩散项按 $\sqrt{\Delta t}$ 缩放（这是布朗运动的特有性质，下面详解）。
:::

**为什么是 $\sqrt{\Delta t}$ 不是 $\Delta t$**？

因为 $\mathrm{d}W \sim \mathcal{N}(0, \mathrm{d}t)$，标准差 = $\sqrt{\mathrm{d}t}$。离散化时 $\Delta W \sim \mathcal{N}(0, \Delta t)$，即 $\Delta W = \sqrt{\Delta t} \cdot \boldsymbol{\epsilon}$。

这是一个非常反直觉但极其重要的性质：随机项按 $\sqrt{\Delta t}$ 缩放，而确定性项按 $\Delta t$ 缩放。

**数值例子**：$\Delta t = 0.01$，$f = 2.0$，$g = 1.0$，$\epsilon = 0.8$（本次采样到的随机数）

- 漂移项贡献：$f \cdot \Delta t = 2.0 \times 0.01 = 0.02$
- 随机项贡献：$g \cdot \sqrt{\Delta t} \cdot \epsilon = 1.0 \times 0.1 \times 0.8 = 0.08$

随机项（0.08）是漂移项（0.02）的 4 倍！这就是为什么 SDE 的路径看起来是锯齿状的——短时间内随机项完全主导了运动方向。只有在很长时间后，漂移的累积效应才能体现出来。

### 3.3 为什么 SDE 需要更多步数

对比离散化误差：

| | ODE Euler | SDE Euler-Maruyama |
|---|---|---|
| 确定性误差 | $O(\Delta t^2)$（每步） | $O(\Delta t^2)$ |
| 随机误差 | 无 | $O(\sqrt{\Delta t})$（每步） |
| 总误差 (N步) | $O(\Delta t) = O(1/N)$ | $O(\sqrt{\Delta t}) = O(1/\sqrt{N})$ |
| 精度翻倍需步数 | 2× | 4× |

**直觉**：随机噪声的"锯齿"让你必须用很小的步长才能准确跟踪概率分布的演化。这就是 DDPM 需要 20-100 步的数学原因。

---

## 四、DDPM 的 SDE 视角

### 4.1 前向过程：给数据加噪声

DDPM 的前向过程（从数据到噪声）可以写成 SDE：

$$
\mathrm{d}\mathbf{x} = -\frac{1}{2}\beta(t)\,\mathbf{x}\,\mathrm{d}t + \sqrt{\beta(t)}\,\mathrm{d}\mathbf{W}
$$

**这个公式在做什么**：把 DDPM 逐步给数据加噪声的过程写成连续时间的 SDE——一边把数据信号往零拉，一边注入随机噪声，就像一滴墨水在水中逐渐扩散变淡。

::: details 📐 公式详解（点击展开）

| 子表达式 | 它是谁 | 它在干嘛 |
|---------|--------|---------|
| $-\frac{1}{2}\beta(t)\,\mathbf{x}\,\mathrm{d}t$ | **信号衰减器** | 漂移项，把 $\mathbf{x}$ 往零拉，即缩小信号 |
| $\sqrt{\beta(t)}\,\mathrm{d}\mathbf{W}$ | **噪声注入器** | 扩散项，向系统注入随机噪声 |
| $\beta(t)$ | **加噪速度调节器** | 噪声调度函数，控制加噪速度，通常随 $t$ 递增 |

**用人话读**："每一瞬间，数据信号被轻微地拉向零，同时被注入一点随机噪声——两个效应叠加起来就是这一瞬间的变化。"

**为什么是这个形式**：漂移和扩散的系数被精心配平（都依赖同一个 $\beta(t)$），使得信号衰减的速度和噪声增长的速度同步，最终结果是整个过程中 $\mathbf{x}$ 的总方差大致保持为 1（6.1 节会详细展开这一点，这正是"Variance Preserving"名字的来源）。
:::

**物理直觉**：想象一滴墨水滴入水中。墨水（数据结构）逐渐扩散、变淡（信号衰减），最终均匀分布在整杯水中（纯噪声 $\mathcal{N}(\mathbf{0}, \mathbf{I})$）。

**数值例子**：假设 $\beta(t) = 0.1$，当前 $\mathbf{x} = [3, 5]$，$\Delta t = 0.01$：

$$
\begin{aligned}
\mathbf{x}_{\text{new}} &= [3, 5] + (-\frac{1}{2} \times 0.1) \times [3, 5] \times 0.01 + \sqrt{0.1} \times \sqrt{0.01} \times \boldsymbol{\epsilon} \\
&= [3, 5] - [0.0015, 0.0025] + 0.0316 \times \boldsymbol{\epsilon}
\end{aligned}
$$

**这个公式在做什么**：代入具体的噪声调度值和当前状态，算出一步离散化后信号衰减和噪声注入各自的大小。

::: details 📐 公式详解（点击展开）

| 子表达式 | 它是谁 | 它在干嘛 |
|---------|--------|---------|
| $[0.0015, 0.0025]$ | **信号衰减量** | 漂移项贡献的位移，量级是 $\Delta t=0.01$，非常小 |
| $0.0316\times\boldsymbol{\epsilon}$ | **噪声注入量** | 扩散项贡献的随机位移，量级是 $\sqrt{\Delta t}=0.1$，明显更大 |

**用人话读**："这一步信号只轻微衰减了 0.0015 左右，但同时被注入了量级在 0.03 左右的随机噪声，噪声的影响远大于信号的衰减。"

**为什么是这个形式**：这直接体现了 3.2 节讲的"漂移按 $\Delta t$ 缩放、扩散按 $\sqrt{\Delta t}$ 缩放"的性质——步长很小时，噪声项天然比漂移项大得多，这也是为什么扩散模型需要很多步才能把信号完全淹没成纯噪声。
:::

信号每步衰减极少（-0.0015），但噪声注入相对大得多（0.0316 × 随机），这就是为什么经过很多步后，信号会被噪声淹没。

### 4.2 逆向过程：从噪声还原数据

**为什么需要逆向 SDE**：前向 SDE 把数据变成噪声。如果我们能"倒放"这个过程——从噪声走回数据——就完成了生成！Anderson (1982) 证明了一个惊人的结果：**任何前向 SDE 都有一个逆向 SDE**，可以从终态回到初态。

$$
\mathrm{d}\mathbf{x} = \left[f(\mathbf{x},t) - g(t)^2\,\nabla_{\mathbf{x}} \log p_t(\mathbf{x})\right]\mathrm{d}t + g(t)\,\mathrm{d}\bar{\mathbf{W}}
$$

**这个公式在做什么**：把前向 SDE"倒放"，让粒子从噪声走回数据——在原来的漂移上加一个"被数据吸引的力"（score function），引导粒子从低密度区域推向高密度区域。

::: details 📐 公式详解（点击展开）

| 子表达式 | 它是谁 | 它在干嘛 |
|---------|--------|---------|
| $f(\mathbf{x},t)\,\mathrm{d}t$ | **惯性** | 和前向一样的漂移，如果没有任何引导，粒子本来会怎么动 |
| $-g(t)^2\,\nabla_{\mathbf{x}} \log p_t(\mathbf{x})\,\mathrm{d}t$ | **数据吸引力（核心）** | Score function 引导项，一个"力"，把粒子从低密度区域推向高密度区域 |
| $g(t)\,\mathrm{d}\bar{\mathbf{W}}$ | **继续随机晃动** | 逆向布朗运动的随机项，保持随机性/多样性 |
| $\nabla_{\mathbf{x}} \log p_t(\mathbf{x})$ | **数据指南针** | 对数概率密度对 $\mathbf{x}$ 的梯度，指向密度升高最快的方向 |
| $g(t)^2$ | **自适应引导强度** | 噪声越大的区域（$g$ 越大），score 引导力越强，因为越嘈杂越需要更强的引导 |

**用人话读**："粒子的运动 = 原来的漂移，加上一个把粒子往数据密度高处拉的力，再加上继续随机晃动。"

**为什么有 $g(t)^2$**：直觉上，噪声越大的地方，数据信号越弱，你需要更强的"引力"才能把粒子拉回正轨。$g(t)^2$ 恰好提供了这种自适应的引导强度——这正是 Anderson (1982) 证明的逆向 SDE 公式，理论上保证了逆向轨迹的分布和前向轨迹的分布完全一致（只是时间倒转）。
:::

**数值例子**：假设 $d=2$，$t=0.7$（接近纯噪声），$\mathbf{x} = [1.5, -0.8]$

- $f(\mathbf{x}, t) = -\frac{1}{2} \times 0.7 \times [1.5, -0.8] = [-0.525, 0.28]$（VP-SDE 漂移：往零拉）
- $g(t) = \sqrt{0.7} \approx 0.837$，$g^2 = 0.7$
- Score $\nabla \log p_t(\mathbf{x}) = [-0.5, 1.2]$（假设数据中心偏左上方）
- Score 引导力：$-0.7 \times [-0.5, 1.2] = [0.35, -0.84]$（把粒子往数据中心拉）
- 确定性部分：$[-0.525 + 0.35, 0.28 - 0.84] \times \mathrm{d}t = [-0.175, -0.56] \times \mathrm{d}t$
- 再加上随机项 $0.837 \times \mathrm{d}\bar{W}$

可以看到 score 引导（[0.35, -0.84]）实质性地改变了粒子运动方向，把它拉向数据分布。

**DDPM 在做什么**：训练一个网络 $\boldsymbol{\epsilon}_\theta(\mathbf{x}, t)$ 来估计 score function（通过预测噪声），然后用它来模拟逆向 SDE。

### 4.3 离散化 = DDPM 的采样步

**为什么要看这个公式**：这就是 DDPM 代码里那个去噪循环的核心——每一步到底在算什么。理解了它，你就理解了整个 DDPM 采样过程。

DDPM 的逆向采样公式：

$$
\mathbf{x}_{t-1} = \frac{1}{\sqrt{\alpha_t}}\left(\mathbf{x}_t - \frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\,\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)\right) + \sigma_t\,\mathbf{z}
$$

**这个公式在做什么**：这就是 DDPM 代码里去噪循环每一步真正在算的东西——把当前图像缩放一下，减掉网络预测的噪声成分，再加一点新鲜随机噪声保持多样性。

::: details 📐 公式详解（点击展开）

| 子表达式 | 它是谁 | 它在干嘛 |
|---------|--------|---------|
| $\mathbf{x}_t$ | **当前模糊的图** | 当前（含噪声的）状态 |
| $\frac{1}{\sqrt{\alpha_t}}(\cdots)$ | **缩放补偿器** | 缩放因子（$\alpha_t=1-\beta_t$，接近 1），补偿前向过程中信号被缩小的量 |
| $\frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\boldsymbol{\epsilon}_\theta(\mathbf{x}_t,t)$ | **网络给的去噪量** | 把网络预测的"标准化噪声"转换为当前步需要减去的实际噪声量——"我觉得你身上有这么多噪声，让我帮你擦掉" |
| $\sigma_t\,\mathbf{z}$ | **保鲜噪声** | 新注入的小噪声（$\mathbf{z}\sim\mathcal{N}(\mathbf{0},\mathbf{I})$），保持随机性/多样性，对应 SDE 的随机项 |
| $\bar{\alpha}_t=\prod_{i=1}^t\alpha_i$ | **累积缩放记账** | 到时间步 $t$ 为止信号被缩小了多少 |

**用人话读**："稍微清晰一点的图 = 把当前图缩放补偿一下，再减掉网络认为存在的噪声，最后加一点新的小噪声保持多样性。"

**为什么是这个形式**：这个公式本质上就是逆向 SDE（4.2 节）的 Euler-Maruyama 离散化——$\frac{1}{\sqrt{\alpha_t}}(\cdots)$ 对应确定性漂移部分（score 引导），$\sigma_t\mathbf{z}$ 对应随机项。如果去掉 $\sigma_t\mathbf{z}$（设 $\sigma_t=0$），就变成了 DDIM 的确定性采样。
:::

**为什么要加新噪声 $\sigma_t \mathbf{z}$**：这对应逆向 SDE 中的随机项 $g(t)\mathrm{d}\bar{\mathbf{W}}$。如果去掉它（设 $\sigma_t = 0$），就变成了 DDIM——确定性采样——本质上就是 Probability Flow ODE。

**数值例子**：假设 $t=5$（早期去噪步），$\alpha_t = 0.99$，$\beta_t = 0.01$，$\bar{\alpha}_t = 0.95$，$\sigma_t = 0.01$

当前状态 $\mathbf{x}_t = [0.8, -0.3]$，网络预测噪声 $\boldsymbol{\epsilon}_\theta = [0.5, -0.1]$，随机采样 $\mathbf{z} = [0.2, 0.7]$：

$$
\begin{aligned}
\mathbf{x}_{t-1} &= \frac{1}{\sqrt{0.99}}\left([0.8, -0.3] - \frac{0.01}{\sqrt{1-0.95}} \times [0.5, -0.1]\right) + 0.01 \times [0.2, 0.7] \\
&= \frac{1}{0.995}\left([0.8, -0.3] - \frac{0.01}{0.224} \times [0.5, -0.1]\right) + [0.002, 0.007] \\
&= 1.005 \times ([0.8, -0.3] - [0.0223, -0.00446]) + [0.002, 0.007] \\
&= 1.005 \times [0.7777, -0.2955] + [0.002, 0.007] = [0.783, -0.290]
\end{aligned}
$$

**这个公式在做什么**：把具体的噪声调度参数和网络预测值代入上面的去噪公式，逐步算出去噪一步之后的实际状态。

::: details 📐 公式详解（点击展开）

| 子表达式 | 它是谁 | 它在干嘛 |
|---------|--------|---------|
| $\frac{1}{\sqrt{0.99}}\approx1.005$ | **缩放系数的具体值** | 因为 $\alpha_t=0.99$ 接近 1，缩放补偿很轻微 |
| $\frac{0.01}{\sqrt{1-0.95}}\times[0.5,-0.1]\approx[0.0223,-0.00446]$ | **实际要减掉的噪声量** | 把网络预测的标准化噪声转换成这一步真正要扣除的数值 |
| $[0.002,0.007]$ | **新注入的小噪声** | $\sigma_t\mathbf{z}$ 的具体数值，量级很小 |
| $[0.783,-0.290]$ | **去噪后的新状态** | 最终结果，比原来的 $[0.8,-0.3]$ 略有变化 |

**用人话读**："代入具体数字后，当前图像从 [0.8, -0.3] 变成了 [0.783, -0.290]——变化很小，因为这是早期去噪步，一步只能去掉一点点噪声。"

**为什么是这个形式**：这组计算直接验证了去噪公式的实际效果——减去噪声后图像值略有变化，新噪声贡献很小，整个过程是渐进式的，需要很多步才能完全去噪，这也解释了为什么 DDPM 需要 20-100 步。
:::

可以看到：减去噪声后图像值略有变化（从 0.8 变为 0.783），新噪声贡献很小（0.002），整个过程是渐进式的——需要很多步才能完全去噪。

这个公式本质上就是逆向 SDE 的 Euler-Maruyama 离散化：
- $\frac{1}{\sqrt{\alpha_t}}(\cdots)$：确定性漂移部分（score 引导）
- $\sigma_t \mathbf{z}$：随机项（$\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$）

每一步去噪 = 逆向 SDE 走一步 = 一次网络前向传播 + 加一次噪声。

---

## 五、从 SDE 到 ODE：Probability Flow ODE

### 5.1 关键定理

**为什么需要这个定理**：逆向 SDE 有随机项 → 路径锯齿 → 必须小步走 → 慢。如果能去掉随机项变成确定性 ODE，就能用大步长+高阶求解器 → 快。但去掉随机项后分布还一样吗？这个定理说：**一样！**

Song et al. (2021) 证明了一个核心结果：

> 对于任意前向 SDE $\mathrm{d}\mathbf{x} = f(\mathbf{x},t)\mathrm{d}t + g(t)\mathrm{d}\mathbf{W}$，存在一个**确定性 ODE**，使得在每个时刻 $t$，ODE 解的**概率分布**和 SDE 解的概率分布**完全相同**。

这个 ODE 是：

$$
\frac{\mathrm{d}\mathbf{x}}{\mathrm{d}t} = f(\mathbf{x},t) - \frac{1}{2}\,g(t)^2\,\nabla_{\mathbf{x}} \log p_t(\mathbf{x})
$$

**这个公式在做什么**：把随机晃动去掉，但把 score 引导力从"全力"减到"半力"来补偿——粒子群的整体分布不变，只是每个粒子各自走确定路径了。

::: details 📐 公式详解（点击展开）

| 子表达式 | 它是谁 | 它在干嘛 |
|---------|--------|---------|
| $f(\mathbf{x},t)$ | **和 SDE 一样的漂移** | 与逆向 SDE 完全相同的漂移项 |
| $\frac{1}{2}g(t)^2$ | **减半的引导强度** | SDE 中 score 引导力度是 $g^2$（全力），这里减半为 $\frac{1}{2}g^2$ |
| $\nabla_{\mathbf{x}} \log p_t(\mathbf{x})$ | **同一个数据指南针** | score function，和逆向 SDE 中完全相同 |
| （没有随机项） | **确定性的代价** | 相比逆向 SDE 少了 $g\,\mathrm{d}\bar{\mathbf{W}}$，路径完全确定 |

**用人话读**："粒子走的速度 = 原来的漂移，减去半力的 score 引导，没有任何随机晃动——每个粒子路径确定，但整体分布和有随机项的版本完全一样。"

**为什么系数从 $g^2$ 变成 $\frac{1}{2}g^2$**：SDE 中 score 引导用了 $g^2$ 的力度，但同时随机项 $g\mathrm{d}\bar{\mathbf{W}}$ 也在贡献"扩散效果"。去掉随机项后，如果 score 力度不变（仍用 $g^2$），粒子会"过度集中"——分布会比 SDE 版本更窄。减半为 $\frac{1}{2}g^2$ 恰好补偿了缺失的随机扩散，让分布保持一致。这是 Song et al. (2021) 证明的核心定理：对任意前向 SDE，存在这样一个确定性 ODE，使其解的概率分布在每个时刻都与 SDE 解完全相同。
:::

**数值例子**：$d=2$，$t=0.5$，$\mathbf{x} = [1.0, 2.0]$

- 漂移 $f = -0.5 \times 0.5 \times [1.0, 2.0] = [-0.25, -0.5]$
- $g = \sqrt{0.5} = 0.707$，$\frac{1}{2}g^2 = 0.25$
- Score $\nabla \log p_t = [-0.8, -1.5]$（指向数据密度高的方向）
- ODE 速度 = $[-0.25, -0.5] - 0.25 \times [-0.8, -1.5] = [-0.25 + 0.2, -0.5 + 0.375] = [-0.05, -0.125]$

对比逆向 SDE（确定性部分）：
- SDE 确定性部分 = $[-0.25, -0.5] - 0.5 \times [-0.8, -1.5] = [-0.25 + 0.4, -0.5 + 0.75] = [0.15, 0.25]$

SDE 确定性部分更"激进"（score 引导更强），但它还有随机项在"稀释"这个集中效应。ODE 引导力更温和，但没有随机稀释——最终效果等价。

**和逆向 SDE 对比**：

$$
\begin{aligned}
\text{逆向 SDE:}\quad &\mathrm{d}\mathbf{x} = \left[f - g^2\,\nabla \log p_t\right]\mathrm{d}t + g\,\mathrm{d}\bar{\mathbf{W}} \\
\text{Probability Flow ODE:}\quad &\mathrm{d}\mathbf{x} = \left[f - \tfrac{1}{2}g^2\,\nabla \log p_t\right]\mathrm{d}t
\end{aligned}
$$

**这个公式在做什么**：把逆向 SDE 和 Probability Flow ODE 并排列出来，让两者的区别一目了然——只差在 score 系数（$g^2$ 还是 $\frac{1}{2}g^2$）和是否有随机项。

::: details 📐 公式详解（点击展开）

| 子表达式 | 它是谁 | 它在干嘛 |
|---------|--------|---------|
| 逆向 SDE 一行 | **随机版本** | score 引导用全力 $g^2$，外加随机项 $g\,\mathrm{d}\bar{\mathbf{W}}$ |
| Probability Flow ODE 一行 | **确定性版本** | score 引导减半为 $\frac{1}{2}g^2$，没有随机项 |

**用人话读**："两个方程的漂移项完全一样，区别只在于 SDE 版本用全力引导加随机晃动，ODE 版本用半力引导但完全确定。"

**为什么是这个形式**：这组对比直接把 4.2 节和 5.1 节的两个公式并排放在一起，方便读者一眼看出"确定性替代随机性"这件事在数学上具体改了哪两处。
:::

**区别**：
1. ODE 没有随机项 $g\,\mathrm{d}\bar{\mathbf{W}}$
2. score 项的系数不同（$g^2$ vs $\frac{1}{2}g^2$）——减半恰好补偿了缺失的随机扩散

### 5.2 直觉理解：为什么去掉随机项还能得到相同分布？

想象一群粒子（而不是一个粒子）：

**SDE 视角**：每个粒子各自走随机路径（布朗运动），但总体上形成的"粒子云"在确定性地演化。

**ODE 视角**：每个粒子走确定性路径，但这些路径被精心设计（通过 score function），使得粒子云的形状在每个时刻都和 SDE 版本一样。

```mermaid
graph TD
    subgraph "SDE：粒子各自随机走"
        A1["t=0<br/>粒子云 ≈ 数据分布"] --> A2["t=0.5<br/>粒子云扩散中"]
        A2 --> A3["t=1<br/>粒子云 ≈ 高斯"]
    end
    subgraph "ODE：粒子确定性走，但云的形状一样"
        B1["t=0<br/>粒子云 ≈ 数据分布"] --> B2["t=0.5<br/>粒子云扩散中"]
        B2 --> B3["t=1<br/>粒子云 ≈ 高斯"]
    end
```

单个粒子的路径完全不同，但统计性质（分布）完全相同。

### 5.3 为什么 Probability Flow ODE 比逆向 SDE 更快

| 特性 | 逆向 SDE | Probability Flow ODE |
|------|---------|---------------------|
| 有随机项？ | ✅ 有 $g(t)\mathrm{d}\bar{\mathbf{W}}$ | ❌ 纯确定性 |
| 路径性质 | 锯齿状、不可微 | 光滑曲线 |
| 可用高阶求解器？ | ❌ 随机噪声淹没高阶精度 | ✅ RK4 等方法有效 |
| 典型步数 | 20-100 | 10-20 |
| 每次采样结果 | 不同（随机） | 相同（确定） |

### 5.4 Probability Flow ODE 的局限

虽然步数少了，但仍然需要 score function $\nabla_{\mathbf{x}} \log p_t(\mathbf{x})$。这个 score 是通过训练 DDPM 的噪声预测网络间接得到的：

$$
\nabla_{\mathbf{x}} \log p_t(\mathbf{x}) \approx -\frac{\boldsymbol{\epsilon}_\theta(\mathbf{x}, t)}{\sqrt{1 - \bar{\alpha}_t}}
$$

**这个公式在做什么**：把 Probability Flow ODE 里需要的 score function，用 DDPM 已经训练好的噪声预测网络间接算出来——网络预测的"噪声方向"，归一化后取反，就是"走向数据的方向"。

::: details 📐 公式详解（点击展开）

| 子表达式 | 它是谁 | 它在干嘛 |
|---------|--------|---------|
| $\boldsymbol{\epsilon}_\theta(\mathbf{x}, t)$ | **噪声侦探** | DDPM 网络预测的噪声，即"你身上有多少噪声、什么方向的" |
| $\sqrt{1 - \bar{\alpha}_t}$ | **归一化尺子** | 当前时刻总噪声的标准差，用来把预测噪声换算成密度梯度的尺度 |
| 负号 | **方向反转器** | 噪声方向的反方向就是数据方向 |

**用人话读**："网络说'这里的噪声往这个方向偏'，那么反过来走，就是往数据方向走，这就是 score。"

**为什么取反就是 score**：score 指向数据密度高的方向 = "去噪方向"。噪声预测告诉你"噪声从哪来"，取反就是"数据在哪"——这个近似关系正是把 Probability Flow ODE（需要 score）和 DDPM（训练噪声预测网络）连接起来的桥梁，让训练好的 DDPM 网络可以直接拿来做确定性的 ODE 采样。
:::：score 指向数据密度高的方向 = "去噪方向"。噪声预测告诉你"噪声从哪来"，取反就是"数据在哪"。

**数值例子**：$t$ 较大时（噪声多），$\bar{\alpha}_t = 0.1$

- $\sqrt{1-0.1} = \sqrt{0.9} \approx 0.949$
- 如果网络预测 $\boldsymbol{\epsilon}_\theta = [0.8, -0.5]$
- Score $\approx -[0.8, -0.5] / 0.949 = [-0.843, 0.527]$
- 含义：数据在当前位置的左上方（x 方向减小，y 方向增大）

Score 估计的误差会在 ODE 积分中累积。这就是为什么 **Flow Matching 更进一步**——它直接学向量场，不经过 score function 这个中间环节。

---

## 六、SDE 家族谱：DDPM、SMLD、和 VP/VE

Song et al. (2021) 统一了不同的扩散模型为不同的 SDE：

### 6.1 VP-SDE（Variance Preserving，对应 DDPM）

$$
\mathrm{d}\mathbf{x} = -\frac{1}{2}\beta(t)\,\mathbf{x}\,\mathrm{d}t + \sqrt{\beta(t)}\,\mathrm{d}\mathbf{W}
$$

> **一句话直觉**：同时做两件事——缩小信号（$-\frac{1}{2}\beta \mathbf{x}$）和加噪声（$\sqrt{\beta}\mathrm{d}W$）。两者的力度精心配合，使得过程中 $\mathbf{x}$ 的总方差大致保持为 1（所以叫 Variance Preserving）。

**为什么漂移项是 $-\frac{1}{2}\beta(t)\mathbf{x}$**：负号表示往零拉，$\mathbf{x}$ 表示离零越远拉力越大（像弹簧），$\frac{1}{2}\beta$ 是拉力强度。如果只有漂移没有噪声，$\mathbf{x}$ 会指数衰减到零。配上 $\sqrt{\beta}$ 的噪声，最终稳态是标准正态 $\mathcal{N}(\mathbf{0}, \mathbf{I})$。

特点：过程中方差大致保持不变（先缩小信号再加噪声）。

### 6.2 VE-SDE（Variance Exploding，对应 SMLD/NCSN）

$$
\mathrm{d}\mathbf{x} = \sqrt{\frac{\mathrm{d}\sigma^2(t)}{\mathrm{d}t}}\,\mathrm{d}\mathbf{W}
$$

**这个公式在做什么**：描述另一种加噪方式——不缩小信号（没有漂移项！），只是不断地叠加越来越多的噪声，方差从小到大"爆炸式"增长，这就是 SMLD/NCSN 使用的 VE-SDE。

::: details 📐 公式详解（点击展开）

| 子表达式 | 它是谁 | 它在干嘛 |
|---------|--------|---------|
| （漂移 = 0） | **数据不动** | 没有把 $\mathbf{x}$ 往零拉的力，数据本身不动 |
| $\sqrt{\frac{\mathrm{d}\sigma^2(t)}{\mathrm{d}t}}$ | **噪声强度随时间增大** | $\sigma(t)$ 是噪声调度函数（如从 0.01 增到 100），它的导数控制了每个时刻噪声注入的速率 |
| $\mathrm{d}\mathbf{W}$ | **随机推力** | 布朗运动增量，和其他 SDE 一样 |

**用人话读**："数据本身完全不动，只是被越来越强的噪声不断叠加，直到方差爆炸式增长把信号完全淹没。"

**为什么是这个形式**：和 VP-SDE 用漂移+扩散配合来"保持方差不变"不同，VE-SDE 干脆放弃缩小信号，让方差单调增大直到远超信号本身——这是另一种同样能把数据变成噪声的设计选择，代价是终态方差 $\sigma_{\max}^2$ 需要设得足够大才能真正淹没信号。
:::

**数值例子**：假设噪声调度选用 $\sigma(t) = \sigma_{\min}\left(\frac{\sigma_{\max}}{\sigma_{\min}}\right)^t$（几何调度，$\sigma_{\min}=0.01, \sigma_{\max}=50$）。在 $t=0.5$ 附近计算扩散系数：
- $\sigma(0.5) = 0.01\times(5000)^{0.5} \approx 0.01\times70.7=0.707$
- $\sigma^2(t) = \sigma_{\min}^2\left(\frac{\sigma_{\max}}{\sigma_{\min}}\right)^{2t}$，其导数在 $t=0.5$ 处约为 $\frac{\mathrm{d}\sigma^2}{\mathrm{d}t}\Big|_{t=0.5} \approx 2\ln(5000)\times\sigma^2(0.5) \approx 2\times8.52\times0.5=8.52$
- 所以扩散系数 $g(0.5)=\sqrt{8.52}\approx2.92$

对比 $t=0$ 附近（$\sigma\approx0.01$），扩散系数几乎为 0；到 $t=1$（$\sigma\approx50$），扩散系数会远大于 2.92。这就是"方差从小到大爆炸式增长"的具体体现——注入的噪声强度随时间指数级放大，而 $\mathbf{x}$ 本身（信号部分）由于没有漂移项拉回零，始终保持原值不变，只是被越来越强的噪声淹没。

**和 VP-SDE 的关键区别**：VP 是"同时缩小信号+加噪声"来保持方差稳定；VE 是"不管信号，只管加噪声"，方差一路暴涨。

特点：只有扩散项没有漂移项，方差不断增大。

### 6.3 对比表

| | VP-SDE (DDPM) | VE-SDE (SMLD) |
|---|---|---|
| 漂移 $f$ | $-\frac{1}{2}\beta(t)\mathbf{x}$ | $\mathbf{0}$ |
| 扩散 $g$ | $\sqrt{\beta(t)}$ | $\sqrt{\frac{\mathrm{d}\sigma^2}{\mathrm{d}t}}$ |
| 终态分布 | $\mathcal{N}(\mathbf{0}, \mathbf{I})$ | $\mathcal{N}(\mathbf{0}, \sigma_{\max}^2 \mathbf{I})$ |
| 方差行为 | 大致不变 | 单调增大 |

**共同点**：都可以通过各自的 Probability Flow ODE 转化为确定性采样。

---

## 七、完整图景：从 SDE 到 Flow Matching 的进化

```mermaid
graph TD
    A["DDPM<br/>(离散 SDE)"] --> B["Score-Based SDE<br/>(连续时间统一)"]
    B --> C["Probability Flow ODE<br/>(去掉随机项)"]
    C --> D["Flow Matching<br/>(直接学向量场)"]
    
    A --> |"逆向 SDE 采样<br/>~100步"| E["慢"]
    B --> |"逆向 SDE 采样<br/>~50步"| E
    C --> |"ODE 求解<br/>~20步"| F["较快"]
    D --> |"ODE 求解<br/>~5步"| G["快"]
    
    style D fill:#e8f5e9
    style G fill:#e8f5e9
```

**进化逻辑**：

1. **DDPM**：离散步加噪/去噪 → 需要很多步
2. **Score-Based SDE**：把 DDPM 推广到连续时间 → 理论更统一，但采样仍慢
3. **Probability Flow ODE**：发现可以用确定性 ODE 得到相同分布 → 可用高阶求解器，步数减半
4. **Flow Matching**：不再通过 score 间接定义 ODE，而是直接学习最优向量场 → 路径更直，5 步搞定

---

## 八、代码示例：模拟前向 SDE

```python
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'DejaVu Sans']
rcParams['font.monospace'] = ['Noto Sans Mono CJK SC', 'DejaVu Sans Mono']
rcParams['axes.unicode_minus'] = False

def simulate_forward_sde(x0, beta_func, num_steps=100, dt=0.01):
    """
    模拟 VP-SDE 前向过程（DDPM 的连续版本）
    dx = -0.5 * beta(t) * x * dt + sqrt(beta(t)) * dW
    """
    x = x0.copy()
    trajectory = [x.copy()]
    for i in range(num_steps):
        t = i * dt
        beta_t = beta_func(t)
        drift = -0.5 * beta_t * x * dt        # 漂移项：把 x 往 0 拉
        noise = np.sqrt(beta_t) * np.sqrt(dt) * np.random.randn(*x.shape)  # 扩散项
        x = x + drift + noise
        trajectory.append(x.copy())
    return np.array(trajectory)

# 线性噪声调度 + 多条轨迹
beta = lambda t: 0.1 + 10 * t
x0 = np.array([3.0, 5.0])
np.random.seed(0)
trajs = [simulate_forward_sde(x0, beta, num_steps=100, dt=0.01) for _ in range(8)]

# ============ 可视化 ============
fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
fig.suptitle('前向 SDE 模拟：数据 → 噪声', fontsize=14, fontweight='bold')

# -- 左：2D 轨迹 --
ax = axes[0]
ax.set_title('2D 轨迹：同一起点的多条随机路径')
cmap = plt.cm.Blues(np.linspace(0.3, 0.9, len(trajs)))
for i, traj in enumerate(trajs):
    ax.plot(traj[:,0], traj[:,1], '-', color=cmap[i], alpha=0.6, lw=1)
    ax.plot(traj[-1,0], traj[-1,1], 'o', color=cmap[i], ms=4, alpha=0.7)
ax.plot(*x0, '*', color='#D32F2F', ms=16, zorder=5)
ax.text(x0[0]+0.15, x0[1]+0.15, f'起点 ({x0[0]:.0f}, {x0[1]:.0f})',
        fontsize=10, color='#D32F2F', fontweight='bold')
ends = np.array([t[-1] for t in trajs])
ax.plot(ends[:,0], ends[:,1], 'o', color='#1976D2', ms=6, zorder=4,
        label='终点（应散布在 0 附近）')
ax.axhline(0, color='#ccc', ls='--', lw=1); ax.axvline(0, color='#ccc', ls='--', lw=1)
ax.legend(fontsize=8, loc='upper left')
ax.set_xlabel('$x_1$'); ax.set_ylabel('$x_2$'); ax.grid(True, alpha=0.3)

# -- 中：各分量随时间变化 --
ax = axes[1]
ax.set_title('分量随时间变化（漂移+扩散）')
t_axis = np.linspace(0, 1, 101)
for i, traj in enumerate(trajs[:4]):
    ax.plot(t_axis, traj[:,0], '-', color='#1976D2', alpha=0.5, lw=1,
            label='$x_1$' if i == 0 else None)
    ax.plot(t_axis, traj[:,1], '-', color='#E65100', alpha=0.5, lw=1,
            label='$x_2$' if i == 0 else None)
ax.axhline(0, color='#ccc', ls='--', lw=1)
ax.set_xlabel('t'); ax.set_ylabel('x(t)'); ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
ax.text(0.02, 0.98, '漂移项 $-\\frac{1}{2}\\beta(t)x$ 把 x 拉向 0\n'
        '扩散项 $\\sqrt{\\beta(t)}dW$ 注入噪声',
        transform=ax.transAxes, fontsize=8.5, va='top',
        bbox=dict(boxstyle='round,pad=0.3', fc='#FFF3E0', ec='#FFB74D'))

# -- 右：噪声调度与信号衰减 --
ax = axes[2]
ax.set_title('噪声调度 β(t) 与信号衰减')
t_plot = np.linspace(0, 1, 200)
ax.plot(t_plot, [beta(t) for t in t_plot], '-', color='#D32F2F', lw=2,
        label='$\\beta(t) = 0.1 + 10t$')
ax.set_xlabel('t'); ax.set_ylabel('$\\beta(t)$', color='#D32F2F')
ax.tick_params(axis='y', labelcolor='#D32F2F'); ax.legend(fontsize=9, loc='upper left')
ax.grid(True, alpha=0.3)
ax2 = ax.twinx()
alpha_bar = np.exp(-0.5 * (0.1*t_plot + 5*t_plot**2))
ax2.plot(t_plot, alpha_bar, '-', color='#1976D2', lw=2, label='信号保留率 $\\bar{\\alpha}(t)$')
ax2.set_ylabel('$\\bar{\\alpha}(t)$', color='#1976D2')
ax2.tick_params(axis='y', labelcolor='#1976D2'); ax2.legend(fontsize=9, loc='center right')
ax.text(0.5, 0.5, 't=0: 纯数据\nt=1: 近似纯噪声',
        transform=ax.transAxes, ha='center', fontsize=9,
        bbox=dict(boxstyle='round,pad=0.3', fc='#E8F5E9', ec='#81C784'))

plt.tight_layout()
plt.savefig('sde_forward_simulation_demo.png', dpi=150, bbox_inches='tight')
plt.show()
```

运行结果：

<img src="/sde_forward_simulation_demo.png" alt="前向SDE模拟可视化：数据到噪声的扩散过程" class="img-wide">

> 左：同一数据点 $(3,5)$ 出发的 8 条 SDE 轨迹——每条路径因随机噪声 $dW$ 不同而走出不同的锯齿路线，终点散布在原点附近（近似 $\mathcal{N}(0,I)$）。中：$x_1$（蓝）和 $x_2$（橙）分量随时间从初始值衰减到 0 附近的过程，漂移项把信号拉向零，扩散项注入随机抖动，越到后期噪声越大（因为 $\beta(t)$ 递增）。右：噪声调度 $\beta(t)$ 随时间线性增大（红），信号保留率 $\bar\alpha(t)$ 相应指数衰减（蓝）——$t=0$ 时数据完好，$t=1$ 时几乎全是噪声，这正是扩散模型"加噪→去噪"的物理基础。

---

## 九、SDE vs ODE：何时用哪个？

| 选 SDE（逆向 SDE 采样） | 选 ODE（Probability Flow / Flow Matching） |
|---|---|
| 需要采样多样性（SDE 天然有随机性） | 需要快速推理（少步数） |
| 对质量要求高于速度 | 需要确定性结果（可复现） |
| 步数预算充裕 | 计算预算有限 |
| 想要 DDPM 类方法的成熟生态 | 想用 BPTT 做 RL 微调 |

实践中的折中方案：**在 ODE 的基础上注入少量噪声**（如 Flow Matching 推理时在初始或中间步加小扰动），既保持速度又获得一定探索性。

---

## 十、常见疑问

### Q1："$\mathrm{d}\mathbf{W}$" 到底是什么？能给个具体的数吗？

$\mathrm{d}\mathbf{W}$ 是一个无穷小的随机增量。在离散化时，它变成：

$$
\Delta \mathbf{W} = \sqrt{\Delta t} \cdot \boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})
$$

**这个公式在做什么**：把无穷小的 $\mathrm{d}\mathbf{W}$ 变成计算机能实际生成的具体数值——一个标准正态随机向量乘以时间步长的平方根。

::: details 📐 公式详解（点击展开）

| 子表达式 | 它是谁 | 它在干嘛 |
|---------|--------|---------|
| $\sqrt{\Delta t}$ | **幅度缩放器** | 把随机增量的标准差缩放到 $\sqrt{\Delta t}$，这是布朗运动的特有性质 |
| $\boldsymbol{\epsilon}\sim\mathcal{N}(\mathbf{0},\mathbf{I})$ | **随机数发生器** | 每次调用都重新采样的标准正态向量 |
| $\Delta\mathbf{W}$ | **离散化后的布朗增量** | 计算机模拟 SDE 时实际用到的那个"随机推力" |

**用人话读**："每一步的随机增量，就是从标准正态分布里抽一个数，再乘以这一步时间长度的平方根。"

**为什么是这个形式**：这是布朗运动定义本身的直接推论——$W(t+\Delta t)-W(t)\sim\mathcal{N}(0,\Delta t)$，标准差正是 $\sqrt{\Delta t}$，把一个标准正态变量乘以这个标准差就得到了正确分布的随机增量。
:::

如果 $\Delta t = 0.01$，维度 $d=2$，一次具体的实现可能是：
$$
\Delta \mathbf{W} = 0.1 \times [-0.73, 1.22] = [-0.073, 0.122]
$$

**这个公式在做什么**：代入具体的时间步长和一次随机采样结果，展示 $\Delta\mathbf{W}$ 一次实际取值长什么样。

::: details 📐 公式详解（点击展开）

| 子表达式 | 它是谁 | 它在干嘛 |
|---------|--------|---------|
| $0.1=\sqrt{0.01}$ | **本次的幅度** | $\Delta t=0.01$ 对应的标准差 |
| $[-0.73,1.22]$ | **本次采样到的随机数** | 从标准正态分布随机抽出的一个二维向量 |
| $[-0.073,0.122]$ | **本次实际的随机增量** | 两者相乘得到的具体数值 |

**用人话读**："这一步的随机增量具体是多少，取决于这一步随机抽到了什么数——换一次随机种子，结果就完全不同。"

**为什么是这个形式**：这个具体例子直接验证了 $\Delta\mathbf{W}=\sqrt{\Delta t}\cdot\boldsymbol{\epsilon}$ 这个抽象公式——每次采样都不同，这就是"随机性"的来源。
:::

每次采样都不同，这就是"随机性"的来源。

### Q2：为什么扩散模型用 SDE 而不是直接用 ODE？

历史原因 + 数学自然性：
- DDPM 的设计灵感来自物理中的**扩散过程**（本质是随机的）
- 加噪声是天然的 SDE：给图片加高斯噪声就是在做 $\mathbf{x} + \sigma\boldsymbol{\epsilon}$
- 后来才发现可以用 ODE 等价替代（Probability Flow ODE）
- Flow Matching 更进一步：从一开始就设计为 ODE，不经过 SDE 这个弯路

### Q3：Score function $\nabla_{\mathbf{x}} \log p_t(\mathbf{x})$ 到底在做什么？

Score function 是概率密度的梯度方向——它指向"数据更可能出现的方向"。

**类比**：你在一个漆黑的山谷中（低概率区域），score function 告诉你"往哪个方向走能到人多的地方（高概率区域）"。

逆向 SDE/ODE 用 score function 引导粒子从噪声回到数据：
- 粒子在噪声区 → score 指向数据区 → 粒子被拉回去

### Q4：DDIM 和 Probability Flow ODE 是什么关系？

DDIM（Denoising Diffusion Implicit Models）就是 Probability Flow ODE 的离散版本！

Song et al. 在 DDIM 论文中发现：设置 $\sigma_t = 0$（去掉逆向采样中的随机项）仍然能生成好的样本，而且可以跳步。这本质上就是在做 ODE 求解。

后来 Song et al. (2021) 的统一论文把这个观察提升到了连续时间的 Probability Flow ODE 理论。

### Q5：SDE 的 "S" 代表什么？和普通微分方程的本质区别是什么？

"S" = Stochastic（随机的）。本质区别就一个：**方程里有没有 $\mathrm{d}\mathbf{W}$（随机项）**。

- 有 → SDE → 解是随机过程（每次运行结果不同）
- 没有 → ODE → 解是确定函数（每次运行结果相同）

---

## 十一、总结

### 一句话

> SDE 就是"ODE + 随机噪声"：$\mathrm{d}\mathbf{x} = \underbrace{f(\mathbf{x},t)\mathrm{d}t}_{\text{确定性漂移}} + \underbrace{g(t)\mathrm{d}\mathbf{W}}_{\text{随机扰动}}$。DDPM 的加噪是前向 SDE，去噪是逆向 SDE，而 Probability Flow ODE 是去掉随机项后的等价确定性版本，Flow Matching 则进一步简化为直接学习最优 ODE 向量场。

### 核心要点

1. SDE = ODE + 布朗运动噪声，描述"确定趋势 + 随机扰动"
2. $f(\mathbf{x},t)$ 是漂移（想去哪），$g(t)\mathrm{d}\mathbf{W}$ 是扩散（随机晃动）
3. DDPM 前向 = VP-SDE（缩小信号 + 加噪声），逆向 = 用 score function 引导的逆向 SDE
4. Probability Flow ODE：去掉随机项，用更强的 score 引导补偿 → 分布等价，但确定性、可用高阶求解器
5. Flow Matching：不走 SDE → score → ODE 这条弯路，直接定义最优 ODE

### 知识链

```mermaid
graph TD
    ODE["001b ODE 直觉"] --> This["001c SDE 直觉"]
    This --> DDPM["000b DDPM"]
    This --> FM["000g Flow Matching"]
    DDPM --> FM
    style This fill:#e1f5fe
```

---

## 延伸阅读

- Song et al. (2021) "Score-Based Generative Modeling through Stochastic Differential Equations" ← SDE 统一框架的原始论文
- Anderson (1982) "Reverse-time diffusion equation models" ← 逆向 SDE 的数学基础
- [常微分方程 ODE](./001b_前置知识_常微分方程ODE直觉与数值求解) ← 理解 SDE 的前置
- [扩散模型 DDPM](./000b_前置知识_扩散模型DDPM) ← SDE 在生成模型中的具体应用
- [Flow Matching](./000g_前置知识_Flow_Matching与连续归一化流) ← 用 ODE 代替 SDE 的更快方案
