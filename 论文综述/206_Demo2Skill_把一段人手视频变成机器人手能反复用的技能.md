---
title: "Demo2Skill：把一段人手视频，变成机器人手能反复用的技能"
date: 2026-11-30
tags: [Demo2Skill, Real2Sim, 动作迁移, 灵巧手, 技能复用, 具身智能, 项目页]
category: 精读
order: 431
---

# Demo2Skill：把一段人手视频，变成机器人手能反复用的技能

> **论文标题**：Demo2Skill — Equipping Robot-Use Agents with Dexterous Skills through Demonstration and Simulation
> **作者与机构**：项目页与代码仓库均未标注作者名单和所属机构（项目页署名只有研究项目预览；GitHub 账号为 OrangeRangeAngeNge）
> **发表**：暂无正式论文，目前只有项目页与代码仓库（README 写着 "Code and resources are coming soon"）
> **项目页**：https://orangerangeangenge.github.io/Demo2Skill/ 　**代码**：https://github.com/OrangeRangeAngeNge/Demo2Skill

> **一句话**：给一段第一人称拍的人手操作视频，这个工作让程序自己搭出能动手的仿真场景、把人手动作改成机器人手的动作、再把验证过的那套做法存成可以反复调用的技能——重建精度在三个公开数据集上都排第一，人手动作搬到机器人手上的成功率达到 92%，同一套动作换三种不同的机器人手都能跑通，最后在真机上把一个大模型的任务成功率从 1/11 提到 8/11。

<img src="/demo2skill_teaser.jpg" alt="Demo2Skill 项目页首屏：从人手示范到机器人技能" class="img-wide">

> **图解**：项目页首屏。整条线一句话可以概括：人的视频进去，能跑的仿真世界、能执行的机器人动作、能被反复调用的技能出来。首屏还并列标出了 4D 重建、真机、π0.5 策略、Qwen 这几条验证路线，后面的所有实验都挂在这几条线上。

**知识链接**：
- [数字表亲与 Real2Sim 数据增广](/前置知识/010b_前置知识_数字表亲与Real2Sim数据增广) — 为什么"把真实场景搬进仿真"是机器人学习的常见第一步
- [Chamfer 距离：点云形状相似性度量](/前置知识/011b_前置知识_Chamfer距离_点云形状相似性度量) — 本文重建实验里的 CD 指标就是它
- [铰接物体与关节参数](/前置知识/022b_前置知识_铰接物体与关节参数) — 微波炉门、弹簧钳、螺纹螺栓这三类"会动的物体"的通用讲法
- [Real2Sim 评估的证据边界](/前置知识/017g_前置知识_Real2Sim评估的证据边界) — 读这类"仿真里成功率高"的结论时该保留多少怀疑
- [灵巧手方案综述](/硬件基础/H05_灵巧手方案综述) — 本文换的三种机器人手在硬件上是什么
- [URDFormer：一张照片铸出可开门的仿真场景](/论文综述/195_URDFormer_一张照片铸出可开门的仿真场景) — 同样从图像造可交互场景，但只造结构不造动作
- [RecGen：把形状和位姿一起生成](/论文综述/162_RecGen_生成式联合形状位姿重建) — 重建环节的另一条路线
- [Kaedim 资产保真度与 Real2Sim 评测差距](/论文综述/188_Kaedim_资产重建保真度与Real2Sim评测差距) — 资产做得像不像，怎么影响后面的评测
- [SuperMimic：从单个互联网视频生成人形机器人动作](/论文综述/175_SuperMimic从单个互联网视频生成人形机器人动作) — 同样是"看视频学动作"，但只做人形机器人、不做物体
- [YUBI-Real2Sim：3DGS 场景验证与策略排名评测](/论文综述/194_YUBIReal2Sim_3DGS场景验证与策略排名评测) — 场景建得准不准，会怎样改变策略排序
- [Ego 数据在机器人操作中的应用](/工程项目/Ego数据在机器人操作中的应用) — 第一人称人手数据这条数据线的全景

---

## 贯穿全文的例子

> **场景**：桌上放一把带弹簧的钳子。人用右手拇指和食指捏住它，一捏、一松，钳口咬合再弹开。这段动作被第一人称摄像头拍下来，时长几秒。
> **要做的事**：让一只二十个自由度的机器人手，把这把钳子捏开、放松，并且以后换一把尺寸不同的钳子也照样会捏。
> **为什么选它**：捏钳子这个动作把三个难点同时压在一起——物体本身会动（弹簧要回弹），人手和机器人手的结构完全不同（人有五根手指、能对掌，机器人手不一定），而且判断成功与否不只看"抓没抓住"，还要看"钳口到底合上没有"。后面每个阶段都拿它当参照。

---

## 一、这项工作要解决什么问题

项目的开场白把问题拆成三个连在一起的问题，这句话值得原样抄下来：

> "Demo2Skill starts from an egocentric video and asks three connected questions: what world makes this interaction possible, how can a robot reproduce it, and what can be reused on the next task?"
> （Demo2Skill 从一段第一人称视频出发，问三个连在一起的问题：什么样的世界让这个交互成为可能、机器人怎样才能复现它、下一个任务里什么东西可以接着用。）

这三个问题分别对应三件在网上随手能拿到、但在机器人手里全都不可用东西的"翻译工作"：

**视频里有像素，没有物理。** 视频告诉你钳子长什么样、在画面哪个位置，但不告诉你钳口能张开多少度、弹簧的回复力有多大、捏到什么程度算合上。直接拿视频训策略，等于让网络去猜这些看不见的量。

**人手不是机器人手。** 人有五根手指、大拇指能对掌、手掌能包住物体；机器人手可能只有三根手指、没有对掌自由度、指尖是刚性塑料。把人手关节角按比例缩放塞给机器人手，最常见的结局是手指互相穿模、或者物体从指缝里滑出去。

**一次成功不等于会做。** 一次演示只覆盖了一个物体、一个摆放、一种初始状态。要让它成为"技能"，得在尺寸、形状、姿态都变了的物体上还能跑通，而且跑不通的时候能自己发现、自己改。

作者给出的答案是一条三段的流水线，而且三段的输出首尾相接：

> "The output of each stage becomes the starting point for the next: an interactive scene supports motion synthesis, and verified motions become the foundation of reusable skills."
> （每一阶段的输出都是下一阶段的起点：可交互的场景支撑动作合成，验证过的动作又成为可复用技能的地基。）

```mermaid
flowchart LR
    A["第一人称人手视频"] --> B["一 重建<br/>物体 + 相互关系<br/>+ 会动的机构"]
    B --> C["可交互仿真场景"]
    C --> D["二 动作搬家<br/>接近 / 建立接触 / 操作<br/>换成机器人手"]
    D --> E["仿真里验证过的<br/>机器人动作"]
    E --> F["三 技能化<br/>保留目标与结构<br/>动作随物体变"]
    F --> G["可调用的技能"]
    G --> H["真机执行"]
    G --> I["训策略 π0.5"]
    G --> J["给大模型当工具 Qwen"]
    style B fill:#E3F2FD,stroke:#2196F3
    style D fill:#FFF3E0,stroke:#FF9800
    style F fill:#E8F5E9,stroke:#4CAF50
```

> 三个蓝、橙、绿方块是三个阶段，对应后文的三节。注意右边三条出口——同一个技能库可以走真机执行、可以拿去当训练数据训策略、也可以挂给一个会调工具的大模型，这是它和"只做一个动作生成器"的工作最不一样的地方。

<br>

<video src="/demo2skill_film.mp4" poster="/demo2skill_film_poster.jpg" autoplay muted loop playsinline preload="metadata"></video>

> **看片**：项目页的三十秒宣传片。前段是人手在各种物体上的第一人称操作，中段切到仿真里的同一批动作，后段是机器人手在真机上复现。看的时候留意一件事：画面里出现的物体——微波炉、钳子、螺栓、量尺、美工刀、剪刀——全都在后文的实验表里出现过，片子里没有演示任何没测过的东西。

## 二、第一阶段：把视频读成一个能动手的世界

### 2.1 这一步在做什么

这一阶段的输入是一段视频，输出是一个"能动手的仿真场景"：物体摆在该在的位置、彼此之间有正确的支撑和接触关系、该会动的部件真的会动。项目页对做法的描述很短，但每一句都是关键：

> "First, the agent reconstructs the objects and their relationships from the demonstration. It compares the simulated scene with the video, then tests whether the objects can interact as expected."
> （首先，程序从演示里重建物体和它们之间的关系。它把仿真场景和视频作对比，然后测试物体能不能按预期交互。）

注意这里的主语不是某个网络，而是"程序"（agent）——一个会自己动手试、看结果、再改的循环。这个循环里有两种反馈，作者特意点了名：

> "Visual feedback improves appearance and geometry; physical feedback reveals problems that matching an image alone would miss."
> （视觉反馈改进外观和几何；物理反馈揭示出"只对着图像比对"永远发现不了的问题。）

<img src="/demo2skill_method_real2sim.webp" alt="Demo2Skill 第一阶段：重建、比对、测试、回流" class="img-full">

> **图解**：项目页的第一张方法图。左边是视频与重建结果，中间是"仿真场景和视频比对"，右边是"物理测试"，两条回流箭头分别标着外观/几何修正和物理修正，最下面一格是"建模技能库"——把验证过的建模流程存起来，下一次重建从它出发。看这张图最该注意的是它不是一条直线：修正会回流，而且回流的经验会沉淀成可复用的流程。

```mermaid
flowchart LR
    V["视频帧"] --> R["重建物体<br/>形状 / 摆放 / 关系"]
    R --> S["仿真场景"]
    S --> C{"和视频对比<br/>外观 / 几何对得上吗"}
    C -- "对不上" --> R
    C -- "对得上" --> P{"物理测试<br/>物体能按预期动吗"}
    P -- "不能" --> R
    P -- "能" --> K["存入建模技能库"]
    K -. "下次重建的起点" .-> R
    style C fill:#FFF9C4,stroke:#F9A825
    style P fill:#FFF9C4,stroke:#F9A825
    style K fill:#E8F5E9,stroke:#4CAF50
```

> 两个黄色判断框是整个阶段的核心。上面那个判"像不像"，下面那个判"动不动得起来"。下面这个判断是本文和普通三维重建工作的分水岭——普通重建做到"像"就结束了。

### 2.2 会动的物体：三个例子

项目页专门做了一个可以转、可以拖滑块的小演示，列了三件"有机构"的物体。它们正好代表三类最常见的机构：

<img src="/demo2skill_object_microwave.png" alt="可交互物体之一：微波炉，门能开合" class="img-wide">

> **图解**：微波炉。滑块拖到 0% 门关着，拖到 100% 门全开，中间任意位置停住，门就停在那儿。这类物体的关键是"转轴在哪、开合角度到多少"——一个参数错，后面所有开门动作的轨迹全错。

<img src="/demo2skill_object_pliers.png" alt="可交互物体之二：弹簧钳，捏合后能弹回" class="img-wide">

> **图解**：弹簧钳，也就是本文贯穿例子里那把。滑块控制捏合程度，松手后钳口回到张开状态。这类物体的关键是"回复力"——它决定了机器人手捏下去要花多大力气、松手之后要不要主动把手指张开。

<img src="/demo2skill_object_bolt_and_nut.png" alt="可交互物体之三：螺纹螺栓与螺母，转动时沿轴向移动" class="img-wide">

> **图解**：螺纹螺栓和螺母。拖动旋转滑块，螺母不只是原地转，还会沿着螺栓轴向移动。这类物体的关键是"转动和移动是绑在一起的"——只让螺母转不让它走，画面看着像，一上手就穿模。

项目页用一句话总结了这一层在干什么：把视频里的交互"回收"成一套能动的机构（器物上哪些部件会转、会弹、会走）。

> "This loop also recovers the mechanisms behind the action, such as a spring returning or a screw advancing as it turns."
> （这个循环也会把动作背后的机构还原出来，比如弹簧回弹、或者螺丝一边转一边前进。）

### 2.3 为什么必须做物理测试

到这里可以回答"为什么要多走一步"这个问题了。只用图像比对，你判断的是"渲染出来像不像视频"：钳子的轮廓对上了、颜色对上了、位置对上了，打分很高，任务完成。但渲染得像，不代表物理对——一把钳子的弹簧如果根本没被建出来，渲染图上看不出任何区别，因为静态图里钳子本来就不动。等到第二阶段机器人手真的去捏，手指压下去钳口不张、松手钳口不回，整个动作从第一步就废了。

物理测试补的就是这个缺口：让物体在仿真里真的被推一下、压一下、转一下，看它是不是按视频里的规律动。这一步的代价是仿真要真的跑起来，好处是有问题的建模在第二阶段之前就被拦下来了。

同样的道理也解释了那张图下方的"建模技能库"：如果每次重建都从零开始试，那些"弹簧要这样建""螺纹要这样绑"的经验就浪费了。把它们存下来，下一次遇到同类物体直接从验证过的流程出发，这才是"技能库"这三个字的字面意思——这里存的是**建模仿法**，不是机器人动作，和第三阶段的技能不是一回事。

## 三、第二阶段：把人手动作搬到机器人手上

### 3.1 这一步在做什么

有了能动手的场景，下一步是把人手的动作改写成一串机器人手能执行的关节角。项目页的做法分两半看，前半是"把动作切成段"，后半是"逐段换手"：

> "It organizes the interaction into connected operations—approach, establish contact, and manipulate—while adapting the human motion to the robot hand."
> （它把交互整理成几个连起来的操作——接近、建立接触、操作——同时把人手动作适配到机器人手上。）

这三个词不是随便起的，它们对应三种在物理上性质完全不同的动作：

| 操作段 | 这段在干什么 | 这段的难点 | 这段失败的典型表现 |
|--------|--------------|------------|------------------|
| 接近 | 手指从自由空间移动到物体旁边，还没碰上 | 路径不能撞到别的物体，末端的姿态要为抓取做准备 | 手指蹭到桌面或旁边的物体，把物体碰移位 |
| 建立接触 | 手指落到物体表面，开始施加力 | 接触位置要落在"能抓稳"的地方，力不能大到把物体推走 | 抓空了、抓偏了、或者把物体推出去 |
| 操作 | 手指发力，让物体状态改变（捏合、转动、抬升） | 力要够，而且物体要真的到达目标状态 | 钳口没合上、螺母没转、物体中途滑落 |

然后是一句很轻、但分量很重的话：

> "Each operation continues from the previous one's actual outcome, preserving contact and continuity across the full interaction."
> （每一个操作都从上一个操作的实际结果接着做，在整个交互过程中保持接触和连续。）

### 3.2 为什么"接着上一个的实际结果"是关键

这句话在实现上意味着：机器人执行完"接近"，系统读取的是它**实际停在哪**，而不是"计划停在哪"，然后从这个实际位置开始做"建立接触"。两者听起来差不多，实际差得很远。

人手演示里，接近结束时手指是贴着物体表面的；机器人执行同样的轨迹，可能因为关节限位差了两毫米、因为物体位置估计差了三毫米，最后停在离表面两毫米的地方。如果"建立接触"仍然按原计划从"贴表面"开始，手指就会多走两毫米，把物体顶出去；或者反过来，手指以为自己已经碰上了，实际上还悬空着，于是"操作"阶段一发力，手指在空中捏了个空。

分成三段、每段从实际结果续上，等于在每一段之间插了一个"重新对齐"的机会。代价是动作不能提前整段规划好，必须边执行边判断；好处是接触不会断——而抓取这件事，接触一断就全废。

```mermaid
flowchart LR
    H["人手动作"] --> O1["接近"]
    O1 --> A1["机器人实际落点"]
    A1 --> O2["建立接触"]
    O2 --> A2["实际接触状态"]
    A2 --> O3["操作"]
    O3 --> T{"仿真检查<br/>抓稳了吗 / 物体到目标状态了吗"}
    T -- "否" --> F["改动作，再试"]
    F --> O1
    T -- "是" --> OK["通过"]
    style T fill:#FFF9C4,stroke:#F9A825
    style OK fill:#E8F5E9,stroke:#4CAF50
```

> 关键在中间那两条竖着的"实际落点/实际接触状态"：它们是每段之间必须重新读一次的真实状态，不是计划值。右边黄色判断框是仿真里的验收——抓没抓稳、物体有没有到目标状态，两个都过了才算这一段成立。

### 3.3 换手：为什么不是按比例缩放关节角

项目页的图把"适配手部动作"放在很靠前的位置，但没有展开。这里补一层常识性的解释，方便理解为什么这一步难。

人手和机器人手的差别不只是尺寸。人的食指有三个关节能弯、能侧摆，很多灵巧手的食指只能弯不能摆；人的大拇指根部有一个能对掌的关节，让拇指能转到和四指相对的位置，有些机器人手的大拇指是固定的。这意味着"人手指尖的位置"在机器人手上可能根本到不了——不是差一点，是几何上不可达。

所以换手的正确做法不是缩放，而是：先在仿真里定义"这一段动作要达成什么"（指尖要碰到物体的哪个区域、往哪个方向施力），再在机器人手的关节空间里找一组能达成这个目标的关节角，然后跑仿真看手指是不是真的抓稳、物体是不是真的动了。跑不通就改，改完再跑。

同一个思路也解释了后文那个"换三种手"的实验：如果换手这一步依赖的是"目标"而不是"关节角"，那么换一只自由度更多、手指更长的 Sharpa Wave，只要目标描述不变，动作就能重新解出来——实验里三种手的成功率都是 83.3%，正是这个设计的结果。

<img src="/demo2skill_method_skill.webp" alt="Demo2Skill 方法图二：从示范到可复用技能" class="img-full">

> **图解**：项目页的第二张方法图。从左到右四格：整理动作、适配手部动作、精修接触、在形状各异的物体上测试。前两格对应本节，后两格对应下一节。看这张图注意最右边一格画的是好几个不同形状的物体——技能面对的不是一个物体，而是一类物体。

### 3.4 动作在画面里长什么样

项目页做了一个可以拖动换视角的对照，把人的示范和机器人的重放并排摆在一起。三个例子都是家里常见的细长工具。

<div class="video-row">
<figure><video src="/demo2skill_demo_tape_measure.mp4" autoplay muted loop playsinline preload="metadata"></video><figcaption>卷尺：抽出来、量、收回</figcaption></figure>
<figure><video src="/demo2skill_demo_knife.mp4" autoplay muted loop playsinline preload="metadata"></video><figcaption>美工刀：推出刀片、使用、推回</figcaption></figure>
<figure><video src="/demo2skill_demo_scissors.mp4" autoplay muted loop playsinline preload="metadata"></video><figcaption>剪刀：套进指环、开合剪</figcaption></figure>
</div>

> 这三个动作放在一起是有讲究的：卷尺是"抽拉"（一个直线方向的移动），美工刀是"推出"（同样是直线但需要更精细的力控），剪刀是"套指环再开合"（需要手指分别进入两个环，然后协同发力）。三者的接触方式各不相同，正好覆盖"接近—接触—操作"三段里最容易出错的几种情形。

<video src="/demo2skill_replay_scissors_cycles.mp4" autoplay muted loop playsinline preload="metadata"></video>

> **看片**：剪刀动作的机器人重放，连续剪好几下。重点看两件事：手指是不是一直套在指环里（接触没断），以及剪开之后刀口是不是每次都回到原来的开合范围（动作没有越剪越偏）。这类连续重复动作最能暴露"每段从计划值开始"的问题——第一次差一点，第十次就偏出画面了。

## 四、第三阶段：把验证过的过程变成可调用的技能

### 4.1 这一步在做什么

> "Finally, the agent converts verified interactions into callable skills. A skill preserves the goal and the structure of the operation while allowing its motion to adapt to different objects."
> （最后，程序把验证过的交互转成可调用的技能。技能保留操作的目标和结构，同时允许它的动作去适配不同的物体。）

这句话里的"保留目标与结构、放开动作"是整篇工作最核心的一句设计说明。拆开看：

- **保留目标**：这个技能要达成的是"把钳口捏合到闭合"，不是"手指走这条曲线"。
- **保留结构**：接近 → 建立接触 → 操作 这个三段式不变，每段之间的接触连续性检查不变。
- **放开动作**：具体走多长、用多大角度、手指落在哪个点，随物体尺寸和摆放重新解。

为什么这样切？因为只有这样，技能才可能在新物体上跑通。如果技能存的是"一条轨迹"，换一个更大的钳子，轨迹的第一段就落空了；如果技能存的是"目标和结构"，大钳子只是让"建立接触"这一段多走几毫米，"操作"这一段多合一两度，其他都不变。

### 4.2 在形状各异的物体上试跑

技能做出来之后，作者用"在各种几何形状上大量试跑"来检验它到底能覆盖多远：

> "Rollouts across varied geometry test how far the skill generalizes and guide further refinement."
> （在形状各异的物体上反复试跑，既检验技能能推广多远，也指导下一步怎么改。）

试跑的结果被总结成一个数字：四个技能合起来，靠试跑加修正，能跑通的情形从 61 个随机情形里的 11 个，扩到 55 个。

<img src="/demo2skill_results_three_panels.png" alt="三块结果：动作搬家成功率、执行成功率与手自穿透率、技能覆盖面" class="img-full">

> **图解**：左中右三块。左块是"人手动作搬到机器人手"的成功率，Demo2Skill 那根橙柱在最右；中块是仿真里执行任务的成绩，深色是成功率，浅色是手指自己穿模的比例；右块是技能的覆盖面，61 个随机情形里从 11 个扩到 55 个，虚线是 61 这个上限。三块图看的是同一件事的三个侧面：能不能搬过去、搬过去能不能跑完、跑完的这套东西能覆盖多少种情况。

### 4.3 三个出口

技能做好之后，项目页给了三条用法，三条都做了实验：

**直接上真机**，六个任务，人在做、仿真里做、机器人做，三路画面对齐放在一起。

**拿去当训练数据**，微调 π0.5 策略，只在仿真里训，真机上考。

**挂给会调工具的大模型**，让 Qwen 27B 在需要精细抓取的时候调用一个学出来的技能。

这三条出口是这项工作在定位上最值得说的地方：它不只是一个"从视频生成动作"的工具，而是一个**能往三个方向供货的技能库**。后文的实验也按这三条线分开报，读的时候别把它们混成一个成绩。

## 五、实验结果

项目页把自己的实验分成重建、动作搬家、任务执行、换手、技能的覆盖面、真机六块。下面按这个顺序把数字原样搬过来。

### 5.1 重建：三个数据集上都是第一

重建考的是"从视频里把物体和手的三维形状还原得准不准"。三个数据集分别是 DexYCB、HOI4D、OakInk2，每个 25 段视频。指标有三个：F 分数（在 5 毫米、10 毫米两个容差下算形状重合的比例，越高越好）、Chamfer 距离（两组点云互相到对方最近点的平均距离，越低越好）。

| 方法 | DexYCB F-5 ↑ | DexYCB F-10 ↑ | DexYCB CD ↓ | HOI4D F-5 ↑ | HOI4D F-10 ↑ | HOI4D CD ↓ | OakInk2 F-5 ↑ | OakInk2 F-10 ↑ | OakInk2 CD ↓ |
|------|------|------|------|------|------|------|------|------|------|
| HO | 31.89 | 57.34 | 4.02 | 38.96 | 65.50 | 2.72 | 28.46 | 52.18 | 4.64 |
| IHOI | 19.92 | 39.51 | 6.44 | 16.79 | 31.69 | 6.24 | 13.22 | 24.29 | 7.75 |
| HORSE | 20.65 | 38.90 | 6.35 | 15.60 | 28.96 | 7.33 | 14.85 | 31.97 | 6.94 |
| MCC-HO | 33.93 | 58.21 | 3.60 | 32.77 | 56.95 | 3.13 | 27.61 | 50.35 | 4.14 |
| G-HOP | 12.73 | 22.70 | 5.47 | 41.68 | 68.53 | 1.67 | 24.69 | 43.87 | 4.94 |
| FoundationPose | 31.86 | 57.26 | 3.57 | 38.98 | 64.37 | 2.69 | 30.92 | 53.20 | 4.26 |
| Any6D | 46.30 | 69.62 | 2.25 | 47.32 | 71.98 | 1.56 | 47.31 | 68.19 | 2.91 |
| Do as I Do | 36.45 | 53.97 | 2.42 | 65.00 | 88.48 | 0.86 | 49.84 | 61.15 | 2.24 |
| **Demo2Skill** | **57.46** | **80.68** | **1.88** | **66.80** | **89.70** | **0.78** | **61.99** | **79.28** | **2.22** |

> 每个数据集 25 段视频。F 分数单位是百分比，阈值 0.05 / 0.10。CD 的单位是 10⁻²。↑ 表示越高越好，↓ 表示越低越好。表里数字照项目页原样抄录。

<img src="/demo2skill_recon_f10.png" alt="重建结果：三个数据集上 10 毫米阈值下的 F 分数" class="img-wide">

> **图解**：上表里 10 毫米阈值那一列画成柱状图，按 Demo2Skill 的成绩从高到低排。看三组柱子的相对高度：Demo2Skill 在三个数据集上都在最前面，但领先幅度差别很大——在 HOI4D 上比第二名只高一点，在 DexYCB 和 OakInk2 上领先得多。另外一个值得注意的细节：Do as I Do 在 HOI4D 上排第二，到 OakInk2 上却掉到第四，说明不同方法擅长的场景并不一样，单看一个数据集容易下错结论。

### 5.2 动作搬家与执行

动作搬家考的是"人手动作换成机器人手之后，任务做成了没有"。成功率的定义很直接：机器人手的动作在仿真里跑完，物体有没有到达目标状态。另外两个指标衡量动作质量：末端位置误差、末端旋转误差，都是和参考轨迹比。

| 方法 | 成功率 ↑ | 位置误差（米）↓ | 旋转误差（弧度）↓ |
|------|------|------|------|
| Dex-Retargeting | 4% | 0.19 | 1.30 |
| SPIDER MJWP-act | 8% | 0.14 | 0.53 |
| SPIDER MJWP | 24% | 0.12 | 0.90 |
| Do as I Do | 88% | 0.039 | 0.21 |
| **Demo2Skill** | **92%** | **0.036** | **0.18** |

> OakInk2 上 25 段视频。误差是相对参考轨迹算的。

| 方法 | 成功率 ↑ | 生成耗时（分钟）↓ | 手自穿透率（%）↓ | 手自穿透深度（毫米）↓ |
|------|------|------|------|------|
| CHORD | 41.6% | 1618.8 | 68.99 | 1.620 |
| Do as I Do | 50.0% | 21.1 | 77.49 | 2.148 |
| **Demo2Skill** | **83.3%** | **18.6** | **15.29** | **0.542** |

> EgoDex 上 12 段序列。耗时只算动作生成本身。手自穿透率/深度指机器人手指自己互相穿进对方身体的比例和平均深度。

后一张表里最刺眼的不是成功率，是"手自穿透"这一列：对比方法有将近七成到接近八成的动作里，手指自己戳穿了自己的另一根手指；Demo2Skill 只有一成五。这不是个好看的细节——手指互相穿模意味着这条轨迹在真机上根本不可能执行，等于前面那些成功率在物理上是虚的。同一个数字也解释了为什么它的成功率能上到 83%，而其他方法卡在四到五成。

### 5.3 换一只手机还能不能做

| 机器人手 | 成功率 ↑ | 手自穿透率（%）↓ | 手自穿透深度（毫米）↓ |
|------|------|------|------|
| Wuji Hand · 20 自由度 | 83.3% | 5.04 | 0.309 |
| Shadow Hand · 20 自由度 | 83.3% | 3.37 | 0.318 |
| Sharpa Wave · 22 自由度 | 83.3% | 15.29 | 0.542 |

> EgoDex 上同一批任务，换三种手。自由度指手部能独立控制的关节数。

三种手成功率完全一致，都是 83.3%，但穿模率差了三倍多——Wuji 和 Shadow 都在 3% 到 5%，Sharpa Wave 到了 15%。这个对照很说明问题：**成功率这个指标对"手换得对不对"不敏感，穿模率才敏感**。换句话说，如果只看成功率，你会以为换手是一个已经解决的问题；把穿模率摆出来，才看得出不同手的适配难度差很多。Sharpa Wave 有 22 个自由度、比另外两只多两个，多出来的自由度在这种协同动作里反而更容易让手指互相挤到，这也提示"自由度越多越好"在动作迁移里不一定成立。

### 5.4 真机：六个任务，三路画面对齐

这一节是整篇工作最直观的部分。六个任务，每个都给出三段视频：人在真机上做、仿真里做、机器人在真机上做。

<img src="/demo2skill_filmwall.jpg" alt="项目页首屏背景照片墙：六个任务的人手示范、仿真画面、真机执行三路画面对照" class="img-full">

> **图解**：项目页首屏当背景用的这面照片墙，把后面六个任务的三路画面铺在一起。横着一排就是同一条任务链——最左是人手怎么做，中间是仿真里长什么样，最右是机器人手上做出来什么样；竖着往下换任务。先扫一眼这面墙，能看出三路的场景、物体、相机视角是刻意对齐的，这是后面逐个任务做对照的前提。

<div class="video-row">
<figure><video src="/demo2skill_task_plug_insertion_human.mp4" autoplay muted loop playsinline preload="metadata"></video><figcaption>插插头 · 人</figcaption></figure>
<figure><video src="/demo2skill_task_plug_insertion_sim.mp4" autoplay muted loop playsinline preload="metadata"></video><figcaption>插插头 · 仿真</figcaption></figure>
<figure><video src="/demo2skill_task_plug_insertion_real.mp4" autoplay muted loop playsinline preload="metadata"></video><figcaption>插插头 · 真机</figcaption></figure>
</div>

> 插插头。这个任务最能看出"建立接触"这一段的价值：插头要对准、要压进去，中途歪一点就插不进。对比三段画面，看的是机器人那一版有没有出现"对准了但压不进"或者"压进去了但歪着"的情况。

<div class="video-row">
<figure><video src="/demo2skill_task_sweeping_human.mp4" autoplay muted loop playsinline preload="metadata"></video><figcaption>扫 · 人</figcaption></figure>
<figure><video src="/demo2skill_task_sweeping_sim.mp4" autoplay muted loop playsinline preload="metadata"></video><figcaption>扫 · 仿真</figcaption></figure>
<figure><video src="/demo2skill_task_sweeping_real.mp4" autoplay muted loop playsinline preload="metadata"></video><figcaption>扫 · 真机</figcaption></figure>
</div>

> 扫。这是六个任务里唯一一个"接触之后还要持续施力并且移动"的动作。看真机那一段：工具和桌面之间的接触有没有中断，是这类任务成不成的分界。

<div class="video-row">
<figure><video src="/demo2skill_task_green_pliers_human.mp4" autoplay muted loop playsinline preload="metadata"></video><figcaption>夹钳 · 人</figcaption></figure>
<figure><video src="/demo2skill_task_green_pliers_sim.mp4" autoplay muted loop playsinline preload="metadata"></video><figcaption>夹钳 · 仿真</figcaption></figure>
<figure><video src="/demo2skill_task_green_pliers_real.mp4" autoplay muted loop playsinline preload="metadata"></video><figcaption>夹钳 · 真机</figcaption></figure>
</div>

> 夹钳，也就是贯穿例子里那把弹簧钳的真实版本。三段里最值得对照的是"松手之后"：仿真里钳口会弹回，真机上要看机器人手有没有及时张开手指、让钳口自己回弹，还是被手指按着回不去。

<div class="video-row">
<figure><video src="/demo2skill_task_beaker_pour_human.mp4" autoplay muted loop playsinline preload="metadata"></video><figcaption>倒液体 · 人</figcaption></figure>
<figure><video src="/demo2skill_task_beaker_pour_sim.mp4" autoplay muted loop playsinline preload="metadata"></video><figcaption>倒液体 · 仿真</figcaption></figure>
<figure><video src="/demo2skill_task_beaker_pour_real.mp4" autoplay muted loop playsinline preload="metadata"></video><figcaption>倒液体 · 真机</figcaption></figure>
</div>

> 倒液体。这六个任务里唯一涉及"物体内容物状态"的动作，判断成功与否不能只看手，还要看容器倾角够不够。

<div class="video-row">
<figure><video src="/demo2skill_task_rotation_toy_human.mp4" autoplay muted loop playsinline preload="metadata"></video><figcaption>拧 · 人</figcaption></figure>
<figure><video src="/demo2skill_task_rotation_toy_sim.mp4" autoplay muted loop playsinline preload="metadata"></video><figcaption>拧 · 仿真</figcaption></figure>
<figure><video src="/demo2skill_task_rotation_toy_real.mp4" autoplay muted loop playsinline preload="metadata"></video><figcaption>拧 · 真机</figcaption></figure>
</div>

> 拧。对应第三件可交互物体（螺纹螺栓）。这类动作里"手指要跟着物体一起转"，手指停在原地而物体在转，接触就会打滑。

<div class="video-row">
<figure><video src="/demo2skill_task_oreo_human.mp4" autoplay muted loop playsinline preload="metadata"></video><figcaption>拿放 · 人</figcaption></figure>
<figure><video src="/demo2skill_task_oreo_sim.mp4" autoplay muted loop playsinline preload="metadata"></video><figcaption>拿放 · 仿真</figcaption></figure>
<figure><video src="/demo2skill_task_oreo_real.mp4" autoplay muted loop playsinline preload="metadata"></video><figcaption>拿放 · 真机</figcaption></figure>
</div>

> 拿放。六个任务里最简单的一个，放在这里的作用是当基线：如果连拿放都做不好，前面五个更难的结论就不可信。看真机那一段是否一次抓稳、有没有中途滑落。

### 5.5 只在仿真里训策略：π0.5

这一组实验回答的是"技能能不能当训练数据用"。做法是：拿 500 条仿真轨迹微调 π0.5，**不用任何真机示范**，然后在真机上每个任务考 11 次。

> "π0.5 is fine-tuned on 500 simulated trajectories per task, with no real-robot training demonstrations. Results are measured over 11 real-world trials per task."
> （π0.5 每个任务用 500 条仿真轨迹做微调，没有任何真机训练示范。结果是在真机上每个任务考 11 次测的。）

| 任务 | 成功率 | 次数 |
|------|------|------|
| 拿放 | 72.7% | 8 / 11 |
| 双臂倒液体 | 45.5% | 5 / 11 |
| 手持喷涂 | 54.5% | 6 / 11 |

<div class="video-row">
<figure><img src="/demo2skill_pi05_pick-place_human.jpg" alt="拿放任务的人手示范"><figcaption>拿放 · 人</figcaption></figure>
<figure><img src="/demo2skill_pi05_pick-place_sim.jpg" alt="拿放任务的仿真画面"><figcaption>拿放 · 仿真</figcaption></figure>
<figure><img src="/demo2skill_pi05_pick-place_robot.jpg" alt="拿放任务的真机执行"><figcaption>拿放 · 真机</figcaption></figure>
</div>

> 拿放，三个任务里成绩最好的一个（8/11）。三张图从左到右是同一条任务链：人怎么做、仿真里长什么样、机器人实际做出来什么样。

<div class="video-row">
<figure><img src="/demo2skill_pi05_bimanual_human.jpg" alt="双臂倒液体任务的人手示范"><figcaption>双臂倒液体 · 人</figcaption></figure>
<figure><img src="/demo2skill_pi05_bimanual_sim.jpg" alt="双臂倒液体任务的仿真画面"><figcaption>双臂倒液体 · 仿真</figcaption></figure>
<figure><img src="/demo2skill_pi05_bimanual_robot.jpg" alt="双臂倒液体任务的真机执行"><figcaption>双臂倒液体 · 真机</figcaption></figure>
</div>

> 双臂倒液体，成绩最低的一个（5/11）。这个任务需要两只手协同，也是三个任务里对"两只手之间的相对位置"要求最高的一个——只要仿真里的两手协作关系和真机差一点，倒出来的位置就不对。

<div class="video-row">
<figure><img src="/demo2skill_pi05_in-hand_human.jpg" alt="手持喷涂任务的人手示范"><figcaption>手持喷涂 · 人</figcaption></figure>
<figure><img src="/demo2skill_pi05_in-hand_sim.jpg" alt="手持喷涂任务的仿真画面"><figcaption>手持喷涂 · 仿真</figcaption></figure>
<figure><img src="/demo2skill_pi05_in-hand_robot.jpg" alt="手持喷涂任务的真机执行"><figcaption>手持喷涂 · 真机</figcaption></figure>
</div>

> 手持喷涂（6/11）。任务是握着喷罐对着目标喷，难点在"握的姿态要一直保持住"——手一松，喷口方向就飘了。

三个任务的成功率摆在一起看，有一个规律值得注意：任务越依赖"手和物体之间的精细相对关系"，成功率越低（拿放 72.7%，喷涂 54.5%，双臂倒液体 45.5%）。纯仿真的训练数据能教会策略大体该干什么，但精细的接触关系恰好是最难在仿真里建准、也最容易被仿真和真机之间那点差距毁掉的部分。这不能算 Demo2Skill 的失败，它恰恰划出了"纯仿真训策略"现阶段的天花板在哪。

### 5.6 给大模型当工具：Qwen 27B

最后一组实验回答"技能能不能直接给一个会调工具的大模型用"。做法是：给 Qwen 27B 加一个学出来的"薄壁抓取技能"，任务是把蓝色碗放到黄色盘子上。

> "Adding a learned thin-wall grasping skill raises Qwen 27B's real-world task success from 1/11 to 8/11."
> （加入一个学出来的薄壁抓取技能，把 Qwen 27B 在真机上的任务成功率从 1/11 提到 8/11。）

| 指标 | 有技能 | 无技能 |
|------|------|------|
| 整个任务 | 8 / 11（72.7%） | 1 / 11（9.1%） |
| 抓取这一步 | 9 / 11（81.8%） | 3 / 11（27.3%） |

<video src="/demo2skill_qwen_unstack.mp4" autoplay muted loop playsinline preload="metadata"></video>

> **看片**：Qwen 拆碗的视频。项目页在画面上标了两段速度：前一段"Unstacking 3×"是拆碗本身（放慢三倍播，方便看清手指怎么伸进碗缝），后一段"Inference & execution 39.2×"是模型推理加执行（快放近四十倍，因为思考本身很慢）。**这两段速度不同不是剪辑花招，而是在提示一件事：真正拖慢整个流程的是模型思考，不是手。**

这张表里最值得琢磨的是"抓取"和"整个任务"之间的差距。没有技能时，抓取只有 3/11，整个任务 1/11——抓不住，后面全免谈。有技能之后，抓取 9/11，整个任务 8/11——抓到之后几乎都能完成。也就是说，整个任务的失败几乎全部发生在抓取这一步，技能补的正是这个短板。这也解释了为什么作者把技能定位成"给 agent 的新动作"，而不是"替代 agent"：大模型负责决定做什么，技能负责把一个具体动作做到位。

## 六、这项工作在已有工作里的位置

把 Demo2Skill 和几类相邻的工作摆在一起，能看清它到底新在哪。下面这几条对照只基于项目页写明的信息，旁边的判断是读这些工作时的常识性区分。

| 类别 | 代表工作 | 输入 | 输出 | 缺什么 |
|------|----------|------|------|--------|
| 图像造场景 | URDFormer、RecGen 一路 | 单张图 / 视频 | 可交互的场景或资产 | 不产出机器人动作 |
| 视频学动作 | SuperMimic 一路 | 单个互联网视频 | 人形机器人动作 | 不做物体，也不保证接触 |
| 动作搬家（把人的关节角改写成机器人的） | SPIDER、Dex-Retargeting | 人手关节轨迹 + 机器人手模型 | 机器人关节轨迹 | 只做几何映射，不看物理后果 |
| 静态重建评测 | HO、IHOI、FoundationPose、Any6D | 图像 | 物体形状 | 只到"像"为止 |
| **Demo2Skill** | — | 第一人称视频 | 场景 + 动作 + 技能 | 见下一节 |

这张表里最关键的一行是"动作搬家"那一类。它们在动作搬家这个单项上的成功率是 4%、8%、24%，而 Demo2Skill 是 92%。差距不在"算法更聪明"，而在**判分标准变了**：前者的目标是让关节角尽量贴近参考轨迹，后者还要在仿真里真的跑一遍、看物体有没有到状态。SPIDER 的 24% 不是它做得差，而是它的目标里根本没有"物体到没到状态"这一项。换句话说，这个 92% 和那个 24% 不能直接比谁更厉害——它们回答的是两个不同的问题。

同理，重建那一节里 Demo2Skill 赢过 Any6D 和 Do as I Do，也不完全是因为算法更好：它多走了一步物理测试，模型在"像"之外还被迫满足"动得起来"，这个额外约束会反过来把几何也拉得更准（尤其是会动的部件）。

## 七、局限与事实边界

这一节比前几节都重要，因为这项工作目前没有正式论文可以核对细节，所有信息都来自项目页和代码仓库。

**关于信息来源**：目前没有 arXiv 论文，项目页与 GitHub 仓库是唯一的一手材料，仓库 README 写着代码与资源 "coming soon"，也就是说代码本身还不存在。本文所有方法描述都来自项目页的散文段落，所有数字都照抄项目页的表格。项目页没有给出方法的技术细节——用什么模型提物体形状、用什么算法做重定向、仿真器是哪一个、训练用什么数据，全都没有写。凡本文没有提到的实现细节，都是因为项目页没有提，而不是我漏掉了。

**关于仿真平台**：项目页全文没有点名任何仿真引擎、资产生成工具或物理引擎。这一点需要特别注意——网上转述这类工作时经常会顺手补上"用的某某引擎"，但那不是原文说的。本文不猜测。

**关于"技能"这个词**：项目页里"skill"出现了两种不同的含义。第一种是第一阶段图里那个"建模技能库"（存的是怎么建模），第二种是第三阶段的可调用技能（存的是机器人怎么动）。这两者不是一回事，读原文时容易混。本文在第二节末尾专门区分过。

**关于成功的定义**：项目页没有定义每个任务"成功"的具体判据（比如插插头插到什么程度算成功、倒液体倒出多少算成功）。真机实验每个任务 11 次，样本量不大，单个任务差两三次就会让百分比动十几个点。π0.5 那三个任务里最低的 45.5%（5/11）和最高的 72.7%（8/11）之间，差距只有三次。

**关于"能推广多远"这类说法的强度**：技能覆盖面那一项说"从 11 扩到 55 of 61"，61 是四个技能合起来的随机情形总数，不是每个技能 61 个。项目页没有给出逐技能的拆分，所以不能反推"某个技能覆盖了多少"。

**关于换手实验**：三种手的成功率完全一致（都是 83.3%），这在统计上很可能只是 12 段序列里成功 10 段的结果——12 段的 83.3% 正好是 10/12。这意味着"三种手成功率一样"这个结论的精度只到"差不多"，说不了"完全等价"。真正有分辨力的是穿模率那一列。

**关于作者与机构**：项目页未署名，GitHub 账号也不是可辨识的研究机构账号。本文不推测作者身份。

**关于嵌入的素材**：项目页里三件可交互物体是可拖拽的三维模型（微波炉约 3.1MB、钳子约 3.3MB、螺栓约 16.2MB），体积太大不适合放进文章，这里换成了静态截图，机构演示的交互效果需要回项目页亲手拖一下才看得到。所有视频都是从项目页直接引用的原片。

## 八、总结

Demo2Skill 的做法可以用一句话说完：**不把"看视频学动作"当成一个别人给什么就得出什么、中间看不见的大黑箱，而是拆成"造世界、搬动作、存技能"三步，每一步都有明确的验收标准，而且每一步的产物都是下一步的输入。**

三个设计选择值得记住：

**第一个是"物理测试"这一步。** 重建工作通常做到"渲染像"就停，这里多做一步"物体能不能真的动起来"。这一步的成本是仿真要真的跑，收益是有问题的建模在动作生成之前就被拦下来。弹簧钳和螺纹螺栓这两个例子说明，只有物理测试能发现"图像完全看不出来的错误"。

**第二个是"每段从实际结果续上"。** 动作被切成接近、接触、操作三段，段与段之间读的是实际状态而不是计划状态。这个设计让接触不会因为累积误差而断掉，也解释了为什么它的手指穿模率能压到 15%，而对比方法在 70% 上下。

**第三个是"技能存目标和结构，不存轨迹"。** 这是换三种手都能跑通、换尺寸不同的物体也能跑通的前提。存轨迹的方法换一个物体就废，存目标的方法只需要把动作重新解一遍。

而它的边界同样清楚：所有成绩都建立在"仿真建得够准"这个前提上，纯仿真训出来的策略在真机上仍然有明显的折损（三个任务 45% 到 73%），技能能补上"抓不住"这个具体短板，但补不了仿真和真机之间所有差距。这项工作最有价值的地方也许不是那些百分比，而是它给出了一个可以照着做的分工：**让大模型决定做什么，让建得像的仿真决定怎么做，让技能把怎么做做稳。**

## 延伸阅读

- 概念地基：[数字表亲与 Real2Sim 数据增广](/前置知识/010b_前置知识_数字表亲与Real2Sim数据增广)、[Real2Sim 评估的证据边界](/前置知识/017g_前置知识_Real2Sim评估的证据边界)
- 指标与物体：[Chamfer 距离](/前置知识/011b_前置知识_Chamfer距离_点云形状相似性度量)、[铰接物体与关节参数](/前置知识/022b_前置知识_铰接物体与关节参数)
- 硬件背景：[灵巧手方案综述](/硬件基础/H05_灵巧手方案综述)
- 相邻路线：[URDFormer](/论文综述/195_URDFormer_一张照片铸出可开门的仿真场景)、[RecGen](/论文综述/162_RecGen_生成式联合形状位姿重建)、[SuperMimic](/论文综述/175_SuperMimic从单个互联网视频生成人形机器人动作)
- 评测视角：[YUBI-Real2Sim](/论文综述/194_YUBIReal2Sim_3DGS场景验证与策略排名评测)、[Kaedim 资产保真度](/论文综述/188_Kaedim_资产重建保真度与Real2Sim评测差距)、[SIMPLER](/论文综述/149_SIMPLER_仿真评估真实机器人操作策略)、[real2sim-eval](/论文综述/151_real2sim_eval_高斯泼溅软体仿真评估)
- 同题材的另一种切法：[ACDC 数字表亲](/论文综述/204_ACDC_一张照片复制一队数字表亲)
- 数据来源这条线：[Ego 数据在机器人操作中的应用](/工程项目/Ego数据在机器人操作中的应用)
