# 第 6 章：强化学习、RLVR 与 Agent 后训练

> **写作位次**：第 11 篇（第四阶段收官：进阶研究方法｜建立完整基础认知）
> **连续案例演进（Ch04/Ch05 → Ch06）**：将 Ch04–Ch05 进化搜索产出的 **RMSNorm** 多轮优化轨迹转化为后训练数据与奖励设计案例，完整推导 **PPO → GRPO → RLVR** 与 **多轮 Credit Assignment**，并结合 **2 × RTX 5070 Ti（2 × 16 GB）** 客观界定“推理时搜索”与“小规模后训练”的现实边界。
> **证据标签**：`[论文方法]`、`[作者报告]`、`[第三方复现]`、`[本项目实测]`、`[教学示例]`、`[研究推断]`、`[待核实]`。

---

## 1. 本章解决什么问题

前面各章全部基于**冻结权重的现成大模型（Training-Free 推理时搜索）**。但 2025–2026 年另一个重要流派是直接用强化学习训练专用 Kernel 模型（如 `CUDA-L1`、`Kevin-32B`、`QiMeng-Kernel`）。即便你现阶段受 2 × RTX 5070 Ti（2 × 16 GB）限制、主力做无需训练大模型的研究，也必须透彻掌握 RLVR 的底层数学与工程机制，原因有三：

1. **读懂前沿论文并客观对比**：知道 `Kevin-32B`、`CUDA-L1` 为什么强、训练代价多大、哪些收益来自多轮交互、哪些可能受早期基线影响；
2. **理解验证器为何决定 RL 生死**：在 RLVR 中，梯度更新会把评测器里哪怕极微小的漏洞跨 prompt 放大成全局 Reward Hacking——你设计的验证框架（Ch07–Ch08）天然是 RLVR 的核心组件；
3. **打通搜索与小模型蒸馏的桥梁**：推理时搜索（Ch04）产出的高质量成功轨迹，本身就是做小规模（1.5B–7B LoRA SFT / 轻量蒸馏）后训练的绝佳数据源。

**本章解决的核心问题**：从零推导 **PPO、GRPO、RLVR、多轮 Credit Assignment 与复合奖励塑形**，提供可手算的小型数值示例，并厘清在 2 × 16 GB 硬件上什么能做、什么不能做。

---

## 2. 前置知识与学习目标

- **前置知识**：已掌握 Ch02（Agent 状态机）、Ch08（Reward Hacking）；具备基础微积分（梯度、期望、对数概率）知识。**不假设**已系统学过强化学习。
- **核心学习目标（学完后可独立运用的能力）**：
  1. 能完整写出并解释 **PPO 截断代理目标** 与 **GRPO 组相对优势（Group Relative Advantage）** 的公式，并手算一组 4 个 RMSNorm 候选的 GRPO 优势值。
  2. 能解释多轮代码 Agent RL 中 **Credit Assignment（信用分配）** 的难点，以及 `Kevin-32B` / `Murphy` / `TCPO` 的解决思路。
  3. 能设计面向 GPU Kernel 的分层复合奖励函数，并预判其中隐藏的 Reward Hacking 风险。
  4. 能准确区分推理时搜索与 RL 后训练在 2 × RTX 5070 Ti 下的资源可行性边界。

---

## 3. 技术背景与演进

1. **从 RLHF 到 RLVR（可验证奖励强化学习，2024–2025）**：传统 RLHF 需要用人类偏好数据训练一个黑盒神经奖励模型（Reward Model），在代码和数学任务上既昂贵又容易被模型钻偏置空子。**RLVR（Reinforcement Learning with Verifiable Rewards）** 直接用确定性外部程序（编译器 + 单元测试 + GPU 计时器）提供客观奖励。`DeepSeek-R1`（`arXiv:2501.12948`, 2025.01）用无 Critic 的 **GRPO** + 规则验证奖励在基座模型上直接激发出长链推理与自我验证能力，迅速成为代码与推理后训练的默认范式。
2. **面向 GPU Kernel 的专用 RL 系统（2025.07）**：
   - **`CUDA-L1`**（Li et al., `arXiv:2507.14111`, 2025.07）：`[论文方法]` 提出对比式 RL（Contrastive RL），通过跨多个 CUDA 变体的执行性能对比构造学习信号；
   - **`Kevin-32B`**（Stanford & Cognition AI, `arXiv:2507.11948`, 2025.07）：`[论文方法]` 基于 QwQ-32B 做多轮强化学习（multi-turn RL），让模型在“写代码 → 编译报错 → 执行测速 → 迭代改写”的多轮轨迹上端到端训练，并显式注入防 reward hacking 检查。
3. **多轮 Credit Assignment 与 RLVR Reward Hacking 理论深化（2025 末–2026）**：`[论文方法]` 同期工作（如 `Murphy`、`TCPO`）聚焦将稀疏终态奖励拆解为轮次级（turn-level）优势估计；同时多篇 RLVR 机制分析证实**“可验证奖励不等于防作弊”**——跨参数共享会使策略网络在一个 prompt 上学到的测试漏洞捷径迅速泛化放大到全局。

---

## 4. 数学公式、完整推导与可手算示例（核心）

### 4.1 策略梯度与 PPO（Proximal Policy Optimization）

在 LLM 中，给定提示词 $q$，模型自回归生成完整回复（代码/思考）$o = (o_1, \dots, o_{|o|})$ 的条件概率为 $\pi_\theta(o \mid q) = \prod_{t=1}^{|o|} \pi_\theta(o_t \mid q, o_{<t})$。

若直接用朴素策略梯度最大化期望奖励 $\mathbb{E}[R(q, o)]$，单次步子迈太大容易把语言模型直接训崩。**PPO** 引入新旧策略概率比 $r_t(\theta) = \frac{\pi_\theta(o_t \mid q, o_{<t})}{\pi_{\theta_{\text{old}}}(o_t \mid q, o_{<t})}$ 与优势估计 $\hat{A}_t$（表示当前动作比基线预期好多少），通过 **Clip 截断** 限制单步策略更新幅度：
$$\mathcal{J}_{\text{PPO}}(\theta) = \mathbb{E}\!\left[\frac{1}{|o|}\sum_{t=1}^{|o|} \min\!\Big(r_t(\theta)\hat{A}_t,\ \text{clip}\big(r_t(\theta),\ 1-\varepsilon,\ 1+\varepsilon\big)\hat{A}_t\Big)\right]$$
- **直觉**：当 $\hat{A}_t > 0$（好代码）时，提高其生成概率，但概率比超过 $1+\varepsilon$（如 1.2）后梯度截断为 0，防止过拟合单条样本；当 $\hat{A}_t < 0$（烂代码）时，压低其概率，但跌破 $1-\varepsilon$ 后同样截断。
- **PPO 的显存痛点**：为了计算低方差的优势 $\hat{A}_t$（通常用 GAE），PPO 必须额外维护并训练一个与策略模型同等大小的 **Critic（价值网络 $V_\phi$）**——对于 32B 模型，单是 Critic 权重、梯度与优化器状态就会吃掉海量显存。

### 4.2 GRPO（Group Relative Policy Optimization）完整推导与手算示例

**GRPO**（DeepSeekMath / DeepSeek-R1 `[A9]`）的核心天才之处在于：**彻底删掉 Critic 价值网络！** 做法是对同一个问题 $q$，用旧策略 $\pi_{\theta_{\text{old}}}$ 一次性并行采样一组 $G$ 个完整输出 $\{o^{(1)}, o^{(2)}, \dots, o^{(G)}\}$，分别交由外部验证器打分得到标量奖励 $\{R_1, R_2, \dots, R_G\}$，直接用**组内均值和标准差**归一化出每个样本的相对优势：
$$\hat{A}_i = \frac{R_i - \operatorname{mean}(R_1, \dots, R_G)}{\operatorname{std}(R_1, \dots, R_G) + \delta}$$
随后把同一样本 $o^{(i)}$ 的所有 token 赋予相同的优势 $\hat{A}_i$，并加上与参考策略 $\pi_{\text{ref}}$ 的 KL 散度正则项防止模型忘掉通用语言能力：
$$\mathcal{J}_{\text{GRPO}}(\theta) = \frac{1}{G}\sum_{i=1}^{G} \left[ \frac{1}{|o^{(i)}|}\sum_{t=1}^{|o^{(i)}|} \min\!\Big(r_{i,t}(\theta)\hat{A}_i,\ \text{clip}(r_{i,t}(\theta), 1-\varepsilon, 1+\varepsilon)\hat{A}_i\Big) - \beta\, \mathbb{D}_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}}) \right]$$

**可手算小型数值示例（RMSNorm 4 个候选的 GRPO 优势计算）**（`[教学示例]`）：
对同一个 RMSNorm 任务 $q$，采样 $G = 4$ 个候选并经 Ch07–Ch10 验证器打分（规则：编译失败 $0$，编译通过但错算 $0.2$，正确且提速 $s$ 则给 $1.0 + \text{clip}(s - 1.0, 0, 2.0)$）：
- $o^{(1)}$（编译失败）：$R_1 = 0.0$
- $o^{(2)}$（编译通过但素数维度越界）：$R_2 = 0.2$
- $o^{(3)}$（正确，`1.0×` 基线速度）：$R_3 = 1.0$
- $o^{(4)}$（正确，`float4` 提速 `1.5×`）：$R_4 = 1.5$

分步计算：
1. 组均值：$\bar{R} = (0.0 + 0.2 + 1.0 + 1.5) / 4 = 2.7 / 4 = 0.675$；
2. 组方差：$\frac{(0-0.675)^2 + (0.2-0.675)^2 + (1.0-0.675)^2 + (1.5-0.675)^2}{4} = \frac{0.4556 + 0.2256 + 0.1056 + 0.6806}{4} = \frac{1.4675}{4} \approx 0.3669$；标准差 $\sigma \approx 0.6057$；
3. 组相对优势：
   - $\hat{A}_1 = (0.0 - 0.675)/0.6057 \approx \mathbf{-1.11}$（强负梯度，抑制编译错误写法）；
   - $\hat{A}_2 = (0.2 - 0.675)/0.6057 \approx \mathbf{-0.78}$（负梯度，抑制有越界 bug 的写法）；
   - $\hat{A}_3 = (1.0 - 0.675)/0.6057 \approx \mathbf{+0.54}$（温和正梯度）；
   - $\hat{A}_4 = (1.5 - 0.675)/0.6057 \approx \mathbf{+1.36}$（强正梯度，强化 `float4` 向量化写法）。
- **失效边界**：当 $G$ 个采样**全错（全 0）或全拿一样分数**时，$\sigma = 0$，所有 $\hat{A}_i = 0$，**梯度完全消失**！因此 GRPO 极度依赖任务难度与当前模型能力匹配（需要有正有负的组内方差）。

### 4.3 多轮 Agent RL 的核心难题：Credit Assignment（信用分配）

当任务扩展到 $K$ 轮交互轨迹 $\tau = (a_1, o_1, a_2, o_2, \dots, a_K, o_K)$ 时，如果只给整条轨迹的最终结果一个标量奖励 $R(\tau)$ 并把同一个 $\hat{A}(\tau)$ 均摊到第 $1 \dots K$ 轮的所有 token 上，会出现严重的**信用分配错位**：
- 假设第 1 轮模型写出了极聪明的 `float4` 框架但漏了 `#include <cuda_fp16.h>`，第 2 轮修好编译拿到 `1.5×`，第 3 轮胡乱改坏了变成崩溃，第 4 轮又回滚成 `1.5×`。纯终态奖励会给**胡乱改坏的第 3 轮也打上正优势**！
- **主流解法**（参考 `Kevin-32B`、`Murphy`、`TCPO`）：
  1. **折扣回报（Discounted Return-to-Go）**：在每一轮 $k$ 计算该轮产生的新增确定性验证分 $r_k$（如编译分、正确分、speedup 增量），第 $k$ 轮的回报 $G_k = \sum_{j=k}^{K} \gamma^{j-k} r_j$（$\gamma \in (0, 1]$），让靠近关键突破的那一轮分到更大权重；
  2. **掩码外部观测 Token（Observation Masking）**：计算策略梯度时，**绝对不能对工具返回的 `nvcc` 报错或耗时日志（`role="tool"` 的 token）算梯度**，只对模型自己生成的 `assistant` token 算梯度！

---

## 5. 奖励设计、Reward Hacking 与 2 × RTX 5070 Ti 现实可行性

### 5.1 GPU Kernel 复合奖励设计铁律
一个稳健的分层阶跃奖励（Tiered Reward）示例（`[教学示例]`）：
$$R(c) = \begin{cases} 0.0, & \text{编译失败} \\ 0.1, & \text{编译通过，但未通过 Ch07/Ch08 契约与防作弊检查} \\ 1.0 + \text{clip}\!\left(\ln(\text{speedup}),\ 0,\ 1.5\right) \cdot \mathbb{I}_{\text{mem\_ok}}, & \text{全部验证通过} \end{cases}$$
- **为何必须有清晰阶跃（0.1 到 1.0 的巨大鸿沟）？** 防止模型沉迷于“只骗编译分”而放弃追求正确性；
- **为何对 `speedup` 取对数并做上界截断（`clip`）？** 防止某个偶然漏网的 100× 作弊样本产生极端巨大的梯度（Outlier Gradient），瞬间毁掉整个策略权重！

### 5.2 在 2 × RTX 5070 Ti（2 × 16 GB）上什么能做、什么不能做？

| 训练范式 | 显存与算力需求 | 2 × RTX 5070 Ti（2 × 16 GB）可行性 |
|---|---|---|
| 32B 模型全参多轮 RLVR（如 `Kevin-32B`） | 需多机 H100/A100 集群（推理 rollout + 训练 + 独立 GPU 沙箱池） | **不可行**（远超 32 GB 总显存） |
| 1.5B–3B / 7B 4-bit QLoRA **离线 SFT / 轨迹蒸馏**（用 Ch04 进化搜索产出的高质量 RMSNorm/通用算子成功轨迹微调小模型） | 单卡 16 GB 可跑 1.5B–7B QLoRA SFT | **可行**（可作为推理时搜索之后的加分延伸实验） |
| 1.5B–3B 小模型轻量 GRPO 教学/消融实验（GPU 0 跑 QLoRA 训练，GPU 1 跑隔离沙箱验证） | 紧平衡（需极小 batch 与短上下文，吞吐偏慢） | **勉强可行**（仅适合验证小规模奖励设计/防作弊机制，不建议与大厂拼绝对榜单） |

`[研究推断]` **核心战略判断**：在 2 × RTX 5070 Ti 上，与其硬拼小模型 RLVR 训练，不如把主力放在**无训练的推理时搜索、可信分层验证与多 Shape 泛化 Harness**，并把本章的 RLVR 知识用于**设计“抗 RL 优化压力”的验证器**与应对面试深度追问。

---

## 6. Takeaways

- **GRPO 用组内相对归一化取代 Critic 网络**，大幅降低显存开销，成为 RLVR 默认基线；但组内全错或全同分时梯度消失。
- **多轮代码 RL 必须做两件事**：一是用轮次级回报（Turn-Level Credit Assignment）解决信用分配，二是严格 mask 掉工具观测 token 不算梯度。
- **对 speedup 奖励取对数 + 截断（clip）+ 防作弊强验证器**，是防止策略梯度把微小漏洞跨 prompt 放大的生命线。
- **硬件现实**：2 × 16 GB 显存不适合 32B 多轮 RL，但完全支持将 Ch04 进化搜索的优质轨迹做小模型（1.5B–7B）QLoRA 蒸馏。

---

## 7. 面试问题、参考答案与进一步追问

### Q1：GRPO 相比 PPO 省了什么？在代码/Kernel 生成任务中会遇到什么特有问题？
- **参考答案**：GRPO 省掉了与策略模型同等规模的 Critic 价值网络，改为对同一 prompt 采样 $G$ 个输出，用组内奖励均值和标准差直接计算相对优势 $\hat{A}_i$，大幅降低显存与工程复杂度。在 Kernel 任务中的特有问题：① 若算子太难导致 $G$ 个采样全编译失败（全 0 分），组内方差为 0、梯度消失；② 采样 $G$ 个候选并在真实 GPU 沙箱中编译、对拍、测速的 rollout 延迟远高于纯文本数学题；③ 一旦验证器存在作弊漏洞，超高加速比作弊解会拿到极大正优势并迅速主导梯度更新。
- **进一步追问**：为什么在多轮 Agent RL 训练中，不能对 `role="tool"` 返回的 `nvcc` 报错文本计算损失梯度？→ *思路*：工具输出是外部环境给的观测状态（$o_t$），不是策略模型 $\pi_\theta$ 的动作（$a_t$）；对环境文本算策略梯度会让模型去拟合编译器报错格式而非优化自身决策。

---

## 8. 原始参考文献

### 核心必读（精选 3 篇）
1. **DeepSeek-R1**: DeepSeek-AI, *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*, 2025.01 (`arXiv:2501.12948`). `[A9]`
2. **Kevin-32B**: Stanford & Cognition AI, *Kevin: Multi-Turn RL for Generating CUDA Kernels*, 2025.07 (`arXiv:2507.11948`). `[B10]`
3. **CUDA-L1**: Xiaoya Li et al., *CUDA-L1: Improving CUDA Optimization via Contrastive Reinforcement Learning*, 2025.07 (`arXiv:2507.14111`). `[B9]`

### 扩展阅读
4. **PPO 经典**: John Schulman et al., *Proximal Policy Optimization Algorithms*, 2017 (`arXiv:1707.06347`).
5. **多轮代码 RL 信用分配**: `Murphy` / `TCPO`（arXiv 2025 末–2026，精确 arXiv ID `[待核实]`）。`[A10]`
