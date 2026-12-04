---
title: "训练配置：DeepSpeed ZeRO + AdamW + Cosine Warmup"
series:
  id: xr0_deep_dive
  chapter: 11
order: 11
---

# 第十一章：训练配置 —— DeepSpeed ZeRO + AdamW + Cosine Warmup

> **一句话**：这一章讲 XR0 训练怎么真正跑起来：Hydra 三层配置怎么合并、哪些参数要豁免权重衰减（bias/norm/rotary_emb/adaln 这类被拉向 0 会起反作用的参数）、DeepSpeed ZeRO 怎么把优化器状态切到多卡、FusedAdam 的 betas 为什么调成 (0.9, 0.95)，以及 2000 步热身加余弦衰减的学习率曲线具体怎么算。读完能对着训练日志判断学习率是否正常。

> 本章目标：理解 XR0 训练时的分布式策略、优化器参数分组逻辑，以及学习率调度公式的具体计算方式。

模型结构和数据管线都讲完后，还剩"训练怎么真正跑起来"这一环：配置怎么分层、哪些参数不让权重衰减动、多卡时显存放哪、学习率怎么随步数变化。读完你能对着一份训练日志判断学习率是否正常，也能读懂 `trainer/deepspeed.yaml` 里每个键的作用。

**前情提要**：第 7-10 章讲完了模型的前向传播和数据管线。本章看"训练"这个动作本身是怎么被组织起来的——用什么优化器、什么学习率策略、怎么分布式扩展到多机多卡。

**知识链接**：
- [数据并行与 AllReduce 基础](/前置知识/001h_前置知识_数据并行与AllReduce基础) — 分布式训练的地基概念
- [FSDP：全分片数据并行](/前置知识/001i_前置知识_FSDP全分片数据并行) — DeepSpeed ZeRO 和 FSDP 是同一类思路的不同实现

---

## 一、整体训练框架：PyTorch Lightning + Hydra

XR0 用 [PyTorch Lightning](https://lightning.ai/) 组织训练循环，用 [Hydra](https://hydra.cc/) + [OmegaConf](https://omegaconf.readthedocs.io/) 管理配置。三层配置文件分别管数据、模型、训练器：

```yaml
# configs/config.yaml
defaults:
  - _self_
  - data: midata/earphone
  - model: XR0
  - trainer: deepspeed
```

这种分层配置的好处是可以独立替换某一层而不影响其他层——比如换一个新任务只需要新增一个 `data` 配置文件（复制 `earphone.yaml` 改数据路径和归一化统计量），模型和训练器配置完全不用动。

Hydra 会把这三层配置文件按 `defaults` 里的顺序合并成一份完整的 `cfg`，再交给 `BaseRunner`。合并关系如下图，左边是磁盘上的配置文件，右边是合并后 `cfg` 里的键路径：

```mermaid
flowchart LR
    subgraph FILES["configs/ 目录"]
        direction TB
        C0["config.yaml<br/>defaults 列表"]
        C1["data/earphone.yaml<br/>action_length=30, mean/std"]
        C2["model/XR0.yaml<br/>VLM 路径, DiT 层数"]
        C3["trainer/deepspeed.yaml<br/>strategy, optimizer, scheduler"]
    end
    C0 -->|"data: ..."| C1
    C0 -->|"model: ..."| C2
    C0 -->|"trainer: ..."| C3
    C1 --> CFG["合并后的 cfg<br/>cfg.data / cfg.model / cfg.trainer"]
    C2 --> CFG
    C3 --> CFG
    CFG --> RUN["BaseRunner.configure_model<br/>MIMODEL.build(cfg.model)"]
    CFG --> OPT["configure_optimizers<br/>按 cfg.trainer.optimizer 分组"]
```

> **看图**：三个子配置之间互不引用，只在 `config.yaml` 的 `defaults` 里被拼到一起。命令行上的 `data=xxx` 就是在替换左边第一个文件，合并结果里只有 `cfg.data` 变了，另外两个分支原样不变。

`BaseRunner`（继承自 `lightning.LightningModule`）封装了模型构建、优化器构建、训练/验证步骤：

```python
class BaseRunner(LightningModule):
    def configure_model(self):
        self.model = MIMODEL.build(self._model)
        if self._pretrained:
            ckpt = torch.load(self._pretrained, map_location="cpu")
            info = self.load_state_dict(ckpt["module"], strict=False)

    def training_step(self, batch, batch_idx):
        self.log("train/token", batch["input_ids"].shape[1])
        loss_dict = self.model(batch, return_loss=True)
        for loss_name, loss_value in loss_dict.items():
            self.log(f"train/{loss_name}", loss_value.detach())
        self.log("lr", self.optimizers().param_groups[0]["lr"])
        return loss_dict
```

`training_step` 直接调用第七章讲过的 `XR0.forward(batch, return_loss=True)`，得到 `{"loss": ..., "loss_mse": ..., "loss_freq": ...}` 这个字典（第五章 `compute_loss` 的输出），逐项记录到日志（Weights & Biases），Lightning 框架会自动用 `loss_dict["loss"]` 做反向传播。

## 二、优化器参数分组：哪些参数不需要 Weight Decay

```python
no_decay = ["bias", "norm", "Norm", "ln", "Ln", "rotary_emb", "adaln"]

optimizer_grouped_parameters = [
    {"params": [p for n, p in parameters if not any(nd in n.lower() for nd in no_decay) and p.requires_grad],
     "weight_decay": module_params.get("weight_decay", 0.1)},
    {"params": [p for n, p in parameters if any(nd in n.lower() for nd in no_decay) and p.requires_grad],
     "weight_decay": 0.0},
]
```

**为什么需要这个分组**：Weight Decay（权重衰减）本质上是在损失函数里添加一个 $\lambda\|\theta\|^2$ 的正则项，鼓励参数数值不要过大，防止过拟合。但这个正则化假设"参数数值本身没有绝对含义,越小越好"——这个假设对普通的线性层权重矩阵是合理的,但对某些特殊参数并不合理：

- **Bias 和 Norm 层参数**（`bias`, `norm`）：这些参数通常代表偏移量或缩放系数,数值本身有明确的物理含义(比如 RMSNorm 的缩放系数如果被无差别地拉向 0，会削弱归一化层本应提供的自适应能力)，对它们做权重衰减容易起反作用
- **RoPE 相关的旋转参数**（`rotary_emb`）：RoPE 的频率参数是几何构造出来的（详见 [第三章](./03_Qwen3VL骨干_视觉编码与MRoPE)提到的固定频率公式），本身不是通过梯度下降"学习"出来的自由参数（或者即使可学习也不应该被"拉小"这种正则化逻辑影响）
- **AdaLN 调制参数**（`adaln`）：第四章讲过 `adaln_table` 的作用是产生 shift/scale/gate 这类调制信号，其数值范围的意义和普通权重矩阵不同，同样不适合被权重衰减无差别地压制

这种"按参数名字符串匹配来分组"的做法（检查参数名里是否包含这些关键词）是一种简单直接、在大模型训练里很常见的工程实践,不需要对每个模块单独手动标注。

分组过程就是一次遍历加字符串判断，每个参数只可能落进两组之一：

```mermaid
flowchart TB
    ALL["model.named_parameters()<br/>全部可训练参数"] --> LOOP{"参数名转小写后<br/>含 no_decay 关键词?"}
    LOOP -->|"含 bias/norm/ln<br/>rotary_emb/adaln"| G2["第 2 组<br/>weight_decay = 0.0"]
    LOOP -->|不含| REQ{"requires_grad?"}
    REQ -->|True| G1["第 1 组<br/>weight_decay = 0.1"]
    REQ -->|False| SKIP["不进入优化器"]
    G1 --> ADAM["FusedAdam<br/>两组共享同一份 lr/betas"]
    G2 --> ADAM
```

> **看图**：判断顺序是先看名字、再看是否需要梯度。名字里的关键词一旦命中就归零衰减，这就是为什么 `adaln`、`norm` 这类参数不会和其他权重一起被往 0 拉。

## 三、DeepSpeed ZeRO：分布式训练策略

```yaml
strategy:
  type: deepspeed
  params:
    allgather_bucket_size: 5e8
    reduce_bucket_size: 5e8
```

DeepSpeed 的 ZeRO（Zero Redundancy Optimizer）系列策略，核心思路是把模型的参数、梯度、优化器状态**切分**到多个 GPU 上分别存储，而不是像标准数据并行那样让每个 GPU 都完整保留一份全部拷贝——这和 [FSDP：全分片数据并行](/前置知识/001i_前置知识_FSDP全分片数据并行)是同一类思路的不同实现（FSDP 是 PyTorch 原生方案，DeepSpeed ZeRO 是另一个成熟的开源实现）。对于 XR0 这种包含 4.7B 参数 VLM 骨干的模型，如果每张 GPU 都要完整保存一份优化器状态（AdamW 需要额外保存动量和二阶矩估计，通常是参数量的 2 倍显存），显存开销会非常可观，ZeRO 通过切分分摊这部分开销，让训练能在有限的多卡资源下跑起来。

`allgather_bucket_size` 和 `reduce_bucket_size` 是通信层面的调优参数，控制梯度/参数在不同 GPU 之间同步时,一次通信操作打包多大的数据块——太小会导致通信次数过多、开销累积；太大会导致单次通信占用过多显存缓冲区。这类参数通常需要根据具体的硬件配置（GPU 型号、网络带宽）做经验性调优，5e8（5 亿个元素）是一个中等规模的默认值。

## 四、优化器：FusedAdam

```yaml
optimizer:
  type: "deepspeed.ops.adam.FusedAdam"
  params:
    lr: 1.
    betas: [0.9, 0.95]
    weight_decay: 0.1
    eps: 1.0e-08
```

`FusedAdam` 是 DeepSpeed 提供的 AdamW 优化器的一个融合（fused）实现——把 AdamW 更新公式里的多个逐元素操作（一阶矩更新、二阶矩更新、参数更新）合并成更少的 CUDA kernel 调用，减少显存访问和 kernel 启动开销，在大模型训练中能带来明显的速度提升,行为上和标准 AdamW 完全等价。

**注意这里 `lr: 1.`**：这不是真正生效的学习率，而是一个占位值——真正的学习率完全由下面的调度器（`lr_lambda` 函数）动态计算并覆盖，优化器配置里的 `lr` 字段在这种"每一步都由调度器重新赋值"的用法下变得不太重要（详见下一节）。

`betas=[0.9, 0.95]`（一阶矩、二阶矩的指数衰减系数）和标准 AdamW 默认值 `[0.9, 0.999]` 略有不同——降低二阶矩的衰减系数（从 0.999 降到 0.95）意味着优化器对"梯度数值范围变化"的适应速度更快,这在大模型训练中是一个常见的调整,能让优化器更快地响应训练过程中损失landscape的变化。

## 五、学习率调度：Cosine Warmup 公式详解

```python
def lr_lambda(current_step):
    if current_step < num_warmup_steps:
        lr = min(max_lr, warmup_lr_start + (max_lr - warmup_lr_start) * current_step / max(num_warmup_steps, 1))
        return lr
    progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
    lr = (max_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress)) + min_lr
    return lr
```

配置为 `num_warmup_steps=2000`, `warmup_lr_start=5e-7`, `max_lr=1e-4`, `min_lr=5e-7`, `num_training_steps=30000`（即 `trainer.max_steps`）。

### 5.1 热身阶段（Warmup）：线性上升

**为什么需要这个公式**：训练刚开始时，模型参数是随机初始化（或者从预训练权重加载后接触到新任务分布），如果直接用较大的学习率更新，容易在训练早期造成剧烈震荡甚至发散。让学习率从一个很小的值线性增长到目标峰值，给模型一段"适应期"，逐步进入正常的高学习率训练节奏。

$$
\text{lr}(\text{step}) = \text{lr}_{\text{start}} + (\text{lr}_{\max} - \text{lr}_{\text{start}}) \times \frac{\text{step}}{\text{num\_warmup\_steps}}, \qquad \text{step} < \text{num\_warmup\_steps}
$$

**这个公式在做什么**：让学习率从一个很小的起始值，随着训练步数增加线性爬升到峰值——给模型一段"适应期"，避免训练刚开始就用大学习率导致震荡。

::: details 📐 公式详解（点击展开）

| 子表达式 | 它是谁 | 它在干嘛 |
|---------|--------|---------|
| $\text{lr}_{\text{start}}$ | **起跑线** | 热身阶段的起始学习率，XR0 配置为 $5\times10^{-7}$ |
| $\text{lr}_{\max}$ | **冲刺终点** | 热身结束时要达到的峰值学习率，XR0 配置为 $1\times10^{-4}$ |
| $\text{step}/\text{num\_warmup\_steps}$ | **计时器进度条** | 从 0 线性增长到 1，标记热身走到哪一步了（XR0 总热身步数 2000） |
| $(\text{lr}_{\max}-\text{lr}_{\text{start}})\times(\cdot)$ | **按进度分配的增量** | 把起点到终点的总差值，按进度条比例分配出去，加回起始值上 |

**用人话读**："学习率 = 起始值 + (峰值 - 起始值) × 当前进度百分比"——进度条走多远，学习率就朝峰值线性靠近多远。

**为什么是这个形式**：模型参数（尤其是刚加载预训练权重时）还没适应新任务分布，直接用大学习率容易造成剧烈震荡甚至发散；线性爬升给了一段温和过渡期。
:::

**数值例子**：取 $\text{step}=1000$（热身进行到一半）：

$$
\text{lr}(1000) = 5\times10^{-7} + (1\times10^{-4} - 5\times10^{-7})\times\frac{1000}{2000} = 5\times10^{-7} + 4.975\times10^{-5} = 5.025\times10^{-5}
$$

**这个公式在做什么**：把 $\text{step}=1000$ 代入热身公式，验证"走到一半时学习率应该差不多是峰值的一半"。

::: details 📐 公式详解（点击展开）

| 子表达式 | 它是谁 | 它在干嘛 |
|---------|--------|---------|
| $\text{step}=1000$ | **代入的具体进度** | 热身进行到第 1000 步，总共 2000 步，进度恰好 50% |
| $\frac{1000}{2000}=0.5$ | **算出的进度条数值** | 确认走到了热身的一半 |
| $5\times10^{-7}+4.975\times10^{-5}$ | **最终代入结果** | 起始值加上"一半的增量"，得到 $5.025\times10^{-5}$ |

**用人话读**："热身走到一半时，学习率也差不多是峰值的一半"——验证了公式的线性性质。

**为什么要验证这一点**：确认调度器实现和公式定义一致，也帮读者建立"进度百分之几，学习率大概到哪"的直觉，方便调试训练日志时快速判断学习率是否正常。
:::

大约是峰值学习率的一半，符合线性增长的直觉。

### 5.2 余弦衰减阶段：从峰值缓慢降到底值

**为什么需要这个公式**：训练后期需要逐渐降低学习率,让参数更新的步长变小,帮助模型收敛到损失曲面上更精细的最优点附近，而不是持续用较大的学习率在局部反复震荡。余弦函数提供了一种平滑的衰减曲线——相比线性衰减,余弦衰减在中间阶段下降更快,在两端（刚进入衰减阶段和接近训练结束）变化更缓慢，这种非线性节奏在实践中被广泛验证效果更好。

$$
\text{lr}(\text{step}) = (\text{lr}_{\max}-\text{lr}_{\min}) \times \frac{1+\cos(\pi\times\text{progress})}{2} + \text{lr}_{\min}, \qquad \text{progress} = \frac{\text{step}-\text{num\_warmup\_steps}}{\text{num\_training\_steps}-\text{num\_warmup\_steps}}
$$

**这个公式在做什么**：用余弦曲线把学习率从峰值平滑地降到底值——降得快慢不是线性的，而是"中间快、两端慢"，让训练后期能在更精细的步长下收敛。

::: details 📐 公式详解（点击展开）

| 子表达式 | 它是谁 | 它在干嘛 |
|---------|--------|---------|
| $\text{progress}$ | **衰减阶段的进度条** | 从 0（刚进入衰减）到 1（训练结束），衡量走到衰减阶段的哪里了 |
| $\cos(\pi\times\text{progress})$ | **余弦摆动值** | 在 $[0,\pi]$ 区间取值，从 1 摆到 -1，制造非线性的下降节奏 |
| $\frac{1+\cos(\cdot)}{2}$ | **归一化衰减系数** | 把摆动值搬到 $[0,1]$ 区间：进度 0 时系数为 1（贴着峰值），进度 1 时系数为 0（贴着底值） |
| $(\text{lr}_{\max}-\text{lr}_{\min})\times(\cdot)+\text{lr}_{\min}$ | **把系数映射回真实学习率区间** | 用衰减系数在峰值和底值之间插值，再加上底值兜底 |

**用人话读**："学习率在峰值和底值之间按余弦曲线滑落——刚开始降得快，接近训练结束时降得很慢，最终稳定在一个很低的值。"

**为什么用余弦而不是线性衰减**：余弦衰减在训练中段下降更快、两端更平缓，相比线性衰减能让模型有更长时间在"较低学习率"区域精细收敛，这种非线性节奏在实践中被广泛验证效果更好。
:::

**数值例子**：取 $\text{step}=16000$（热身 2000 步之后，进入衰减阶段的进度是 $(16000-2000)/(30000-2000)=14000/28000=0.5$，即衰减阶段的中点）：

$$
\text{lr}(16000) = (1\times10^{-4}-5\times10^{-7})\times\frac{1+\cos(0.5\pi)}{2}+5\times10^{-7} = 9.995\times10^{-5}\times\frac{1+0}{2}+5\times10^{-7} \approx 5.0\times10^{-5}
$$

**这个公式在做什么**：把 $\text{step}=16000$（衰减阶段正中点）代入余弦衰减公式，验证"走到衰减中点时学习率应该恰好落在峰值和底值正中间"。

::: details 📐 公式详解（点击展开）

| 子表达式 | 它是谁 | 它在干嘛 |
|---------|--------|---------|
| $\text{progress}=0.5$ | **衰减走到正中间** | $(16000-2000)/(30000-2000)=0.5$，衰减阶段刚好过半 |
| $\cos(0.5\pi)=0$ | **余弦摆动值归零** | 余弦函数在 $\pi/2$ 处正好取 0，这是余弦曲线的对称中点 |
| $\frac{1+0}{2}=0.5$ | **衰减系数正好一半** | 归一化后系数恰好是 0.5，意味着学习率落在峰值和底值的正中间 |
| $\approx 5.0\times10^{-5}$ | **最终代入结果** | 峰值 $10^{-4}$ 和底值 $5\times10^{-7}$ 的中点，约等于 $5\times10^{-5}$ |

**用人话读**："衰减走到一半时，学习率恰好卡在峰值和底值的正中间"——这是余弦曲线在中点对称的直接体现。

**为什么要验证这一点**：确认调度器公式和代码实现一致，也说明余弦衰减在中点附近的下降速率最快（对应余弦曲线斜率绝对值最大的区域），这正是它和线性衰减节奏不同的地方。
:::

刚好是峰值和底值的中间值（因为 $\cos(0.5\pi)=0$，衰减系数恰好是 0.5）——符合余弦曲线在中点附近对称的性质。

### 5.3 整体学习率曲线形状

```mermaid
flowchart LR
    A["step 0<br/>lr=5e-7"] -->|"线性上升<br/>2000步"| B["step 2000<br/>lr=1e-4 (峰值)"]
    B -->|"余弦衰减<br/>28000步"| C["step 30000<br/>lr=5e-7"]
```

> **看图**：整条曲线分左右两段，左段是直线、右段是余弦。峰值只出现一次，在 step 2000 那个拐点上。

上图只标了三个端点，下面这张把两个数值例子的位置也标出来，可以对照着看"进度条走到哪"和"学习率落在哪"的关系：

```mermaid
flowchart TB
    subgraph WARM["Warmup 段 0→2000 步"]
        W0["step 0<br/>lr=5e-7"] -->|"线性"| W1["step 1000<br/>lr≈5.03e-5<br/>(约峰值一半)"]
        W1 --> W2["step 2000<br/>lr=1e-4 峰值"]
    end
    subgraph DECAY["Cosine 衰减段 2000→30000 步"]
        D0["step 2000<br/>progress=0"] -->|"余弦曲线下降"| D1["step 16000<br/>progress=0.5<br/>lr≈5.0e-5"]
        D1 --> D2["step 30000<br/>progress=1<br/>lr=5e-7"]
    end
    W2 -.连续衔接.-> D0
```

> **看图**：两段在 step 2000 处数值相同，曲线连续。Warmup 段中点是峰值的一半，衰减段中点也是首尾的中点——两个"中点"恰好都落在 `5e-5` 附近，这是线性与余弦在中点对称的共同结果。

整条学习率曲线呈现"快速线性爬升到峰值，再缓慢余弦下降回接近 0"的形状,这是大模型训练里非常标准的一种学习率调度策略（类似的模式在 GPT、LLaMA 等大模型的预训练配方里都能看到）。

## 六、Checkpoint 与训练监控

```python
cfg.trainer["callbacks"] = [
    ModelSummary(max_depth=2),
    ModelCheckpoint(save_top_k=-1, save_last=True, every_n_train_steps=cfg.trainer.pop("save_interval", 10000), ...),
]
logger = [WandbLogger(project=..., name=..., entity="rfm", config=cfg)]
```

`save_top_k=-1` 表示保存所有 checkpoint（不做"只保留最好的 k 个"这种筛选），配合 `every_n_train_steps` 每隔固定步数存一次（配置里 `save_interval=5000`），这样即使训练中途中断，也能从任意一个存档点恢复（对应 `trainer.ckpt_path` 参数支持传入 `"last"`、`"best"` 或具体路径）。训练指标（loss、学习率、token 数等）通过 Weights & Biases（`WandbLogger`）实时可视化，方便监控训练是否正常收敛。

## 七、本章小结：训练配置的关键数字

| 配置项 | 取值 | 作用 |
|--------|------|------|
| 精度 | bf16-mixed | 降低显存占用，加速计算 |
| 分布式策略 | DeepSpeed ZeRO-2 | 切分优化器状态/梯度到多卡 |
| 优化器 | FusedAdam, betas=(0.9,0.95) | 融合实现提速，二阶矩衰减更快 |
| 学习率峰值/底值 | 1e-4 / 5e-7 | 训练主体阶段的学习率范围 |
| 热身步数 | 2000 | 避免训练初期震荡 |
| 总训练步数 | 30000 | 官方实验用 8 GPU 训练达到此步数 |
| 梯度裁剪 | norm=1.0 | 防止梯度爆炸 |
| 权重衰减豁免 | bias/norm/rotary_emb/adaln | 避免对不适合正则化的参数施加衰减 |

**下一章预告**：[第 12 章](./12_推理与部署_同步异步执行模式)看训练好的模型怎么部署成一个推理服务，以及第八章讲过的 Prefix Conditioning 机制在真实机器人执行时具体怎么被用来支撑同步/异步两种执行模式。
