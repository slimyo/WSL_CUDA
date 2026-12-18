# 第 4 章：推理时搜索、树搜索与 LLM 驱动的程序进化

> **写作位次**：第 7 篇（第三阶段：搜索与泛化）
> **连续案例演进（Ch03/Ch07/Ch08/Ch10 → Ch04）**：在已具备可信验证与交错计时的底座之上，把 Ch03 中的 `SearchPolicy` 从“单链贪心试错”升级为**岛屿程序进化 + 新颖性过滤 + Autotuning 解耦**，并在 **2 × RTX 5070 Ti** 固定等预算（Equal-Budget）下对比 6 种搜索范式优化 FP16/FP32 **RMSNorm** 与 **GEMM/Softmax** 的表现。
> **证据标签**：`[论文方法]`、`[作者报告]`、`[第三方复现]`、`[本项目实测]`、`[教学示例]`、`[研究推断]`、`[待核实]`。

---

## 1. 本章解决什么问题

在 Ch01–Ch03 中，我们的最小 Agent 只维护一条串行轨迹：每次都基于当前最新代码修修补补。当目标只是“修通编译错误”时，单链反思通常 2–3 轮就能收工；但当目标升级为**把一个正确的 RMSNorm 或 GEMM 优化到逼近硬件上限**时，单链试错会迅速暴露三大结构性缺陷：

1. **局部最优陷阱（Local Optima）**：如果第 1 轮 Agent 选了“纯 shared memory 树归约”的路线，它可能会花 10 轮在循环展开和 bank padding 上抠 3% 提速，却永远跳不出来改写成“warp shuffle + 向量化 `float4` + 寄存器缓存”这条上限高得多的路线。
2. **上下文锚定退化**：单链越走越长，错误或平庸的历史思路锚定在上下文里，条件改进概率 $p_t$ 断崖式衰减（Ch01 思考题 3 已量化证明）。
3. **搜索空间混杂导致样本浪费**：让 LLM 每次花 5,000 token 去猜 `BLOCK_SIZE` 该取 `128`、`256` 还是 `512`，无异于拿大炮打蚊子——离散超参搜索本是传统 Autotuner（如 `triton.autotune` / Ansor）的强项，LLM 应该专注在**算法与访存结构级改写**。

**本章解决的核心问题**：系统比较 **单链迭代、Best-of-N、Beam Search、MCTS/UCT、进化式搜索（FunSearch → AlphaEvolve → ShinkaEvolve）** 在**相同预算（Equal-Budget）**下的数学机制、优缺点与失效边界，并阐明 **LLM Agent 与传统 Autotuning 的最优协作分工**。

---

## 2. 前置知识与学习目标

- **前置知识**：已掌握 Ch03（`SearchPolicy` 与 `Candidate DB` 接口）、Ch07–Ch08（防作弊验证）与 Ch10（可信中位耗时与统计）；了解基础概率与树数据结构。
- **核心学习目标（学完后可独立运用的能力）**：
  1. 能独立推导并手算 **Best-of-N**、**Beam Search**、**MCTS / UCT（UCB1）** 与 **多目标帕累托进化** 的核心公式与搜索成本。
  2. 能在固定评测预算 $B$ 下，准确分析不同搜索范式的“探索（Exploration）vs 利用（Exploitation）”权衡与并行度适配性（针对 2 × RTX 5070 Ti）。
  3. 能看懂 `FunSearch`、`AlphaEvolve`、`ShinkaEvolve` 与 `KernelEvolve` 各自的创新点与样本效率机制。
  4. **核心实战能力**：能实现一个带新颖性拒绝采样（Novelty Rejection）与 `Autotuner` 解耦的轻量化进化式 `SearchPolicy`，无缝替换 Ch03 的贪心策略。

---

## 3. 技术背景与演进

1. **前 LLM 时代的自动算子生成与超优化（2013–2020）**：
   - `Halide`（Ragan-Kelley et al., PLDI 2013）提出“算法（Algorithm）与调度（Schedule）解耦”；
   - `STOKE`（Schkufza et al., ASPLOS 2013）用 MCMC 随机采样在汇编空间做超优化，结合快速测试与 SMT 等价验证；
   - `TVM`（Chen et al., OSDI 2018）与 `Ansor`（Zheng et al., OSDI 2020）在预定义层级调度原语空间内，用进化搜索 + 学习型代价模型（cost model）自动生成高性能张量程序。
   - *核心局限*：传统编译器搜索只能在固定调度原语内组合（保证正确性），但无法像人类专家一样发明新算法（如将 3-pass Softmax 重写为 2-pass Online Softmax）。
2. **LLM 驱动的程序进化跃迁（2023–2026）**：
   - `FunSearch`（DeepMind, *Nature* 2024）首创“预训练 LLM 作为语义变异算子 + 自动评测器 + 岛屿种群模型”，在数学与组合优化中发现超越人工启发式的新程序；
   - `AlphaEvolve`（DeepMind, 2025.05–06）将其扩展到多文件代码库与 Google 生产基础设施级优化；
   - `ShinkaEvolve`（Sakana AI, 2025.09 / ICLR 2026）直击传统进化需要数千次评测的痛点，提出**父代采样平衡、代码新颖性拒绝采样（Novelty Rejection）与 Bandit 动态 LLM 集成**，`[作者报告]` 用约 150 次样本即可达到传统数千次样本的进化效果；
   - `KernelEvolve`（Meta, `arXiv:2512.23236`, 2025.12）把树/图搜索、RAG 历史检索与多 profiler 诊断落地到异构加速器（NVIDIA/AMD/MTIA）大规模 kernel 生成。

---

## 4. 核心概念与底层机制：相同预算下 6 种搜索范式横向比较

假设总 GPU 评测预算固定为 $B$ 次（例如 $B = 100$ 次候选评估，且每次评估都经过 Ch07/Ch08/Ch10 的防作弊与可信计时）：

| 搜索范式 | 结构形态 | 探索 vs 利用 | 2×5070 Ti 并行度 | 适用场景 | 典型失败模式 |
|---|---|---|---|---|---|
| **1. 单链迭代（Reflexion）** | 宽度 1 × 深度 $B$ | 极偏利用（强依赖上一步反馈） | 极差（严格串行，双卡闲置一半） | 已有好框架、只需逐步排错微调 | 锚定局部最优，死磕一条烂路线 |
| **2. Best-of-N** | 宽度 $B$ × 深度 1 | 纯探索（每次独立采样，零跨轮学习） | 极佳（完美并行喂满双卡） | 初始多样性探测、极易一次写对的小算子 | 无法修复只差 1 行 bug 的高潜力解；难做多步深层组合优化 |
| **3. Beam Search** | 宽度 $W$ × 深度 $D$（$W \cdot D = B$） | 固定比例折中（每层只留 Top-$W$） | 良好（每层 $W$ 路并行） | 已知优化有清晰阶段（如先正确 → 再向量化 → 再流水线） | 缺乏多样性保护时，$W$ 条光束很快坍缩成几乎相同的变体 |
| **4. MCTS / UCT** | 动态不对称搜索树 | **自适应平衡**（用 UCT 在高均值节点与少访问节点间切换） | 中等（需 virtual loss 避免并行全挤同一分支） | 深层结构探索（如 `KernelEvolve`），需要随时回溯到早期好节点分叉 | 评估次数少（如 $B < 40$）时树太浅，统计均值方差大 |
| **5. 岛屿程序进化（FunSearch / ShinkaEvolve）** | 多独立子种群（Islands）+ 周期迁移 + 精英交叉/变异 | **高探索 + 持续累积**（靠岛屿隔离与新颖性过滤维持多样性） | 极佳（各岛异步生成、双卡满载） | **单机有限预算（$B = 50\text{–}300$）下寻找跨路线结构突破的首选** | 对评测器漏洞极度敏感（必须配 Ch08 防作弊）；无新颖性过滤易早熟 |
| **6. Agent + Autotuning 协同** | **外层 LLM 改结构，内层 Autotuner 扫离散超参** | 结构探索与参数精调彻底解耦 | 极佳（结构评估少、内层批量扫参快） | **几乎所有生产级 CUDA/Triton/TileLang 优化** | 若内层超参空间过大（数千组合），会反过来吃光总预算 $B$ |

### LLM Agent 与传统 Autotuning 的黄金边界

- **交给 LLM Agent（结构级改写）**：改变算法复杂度或访存遍数（3-pass Softmax → 2-pass Online Softmax）、改变归约拓扑（shared memory 树 → warp shuffle）、引入 `float4`/`half2` 向量化、算子融合（RMSNorm + Residual Add）、双缓冲软件流水线。
- **交给 Autotuner（参数级精调）**：`BLOCK_SIZE`（64/128/256/512/1024）、`num_warps`（2/4/8）、`num_stages`（2/3/4）、unroll factor。让 LLM 写带 `@triton.autotune` 或编译期宏模板的**参数化 kernel**，然后由确定性脚本扫 8–16 组核心超参，能把 LLM 的每一轮探索价值放大数倍！

---

## 5. 数学公式、必要推导与复杂度分析

### 5.1 Best-of-N 的极值收益与衰减规律

设单次独立采样产出正确且加速比超过 $s$ 的概率为 $P(S > s) = 1 - F(s)$。独立采样 $N$ 次取最大值 $S_{\max}^{(N)} = \max_{1 \le i \le N} S_i$，其分布满足：
$$P(S_{\max}^{(N)} > s) = 1 - \left[F(s)\right]^N$$
- **直觉与代价**：若某高阶技巧（如无 bank conflict 的 swizzling）单次独立采样命中率仅 $q = 0.02$，想以 90% 置信度命中至少 1 次，需要 $1 - (1-0.02)^N \ge 0.90 \implies N \ge \frac{\ln 0.1}{\ln 0.98} \approx 114$ 次独立评估！这解释了为什么纯 Best-of-N 在高难度优化上样本效率极低。

### 5.2 MCTS 中的 UCT（Upper Confidence Bound for Trees）完整推导与手算示例

在树搜索中，节点 $v$ 代表一份候选 kernel 代码，每次从 $v$ 出发让 LLM 生成一个改写子节点 $v'$ 并测得归一化奖励 $r \in [0, 1]$（例如截断后的归一化 speedup，错误记 0）。

为了决定下一步扩展哪个节点，UCT 算法选择最大化以下打分的子节点 $v'$：
$$\text{UCT}(v') = \underbrace{\frac{W(v')}{N(v')}}_{\bar{Q}(v'):\ \text{利用项（历史平均收益）}} + \underbrace{c \sqrt{\frac{\ln N(v)}{N(v')}}}_{\text{探索项（不确定性奖励）}}$$
- **变量定义**：$N(v)$ 为父节点被访问总次数；$N(v')$ 为子节点被访问次数；$W(v')$ 为经过 $v'$ 的累计奖励（在 kernel 优化中也常用子树最大值 $\max_{u \in \text{sub}(v')} r(u)$ 替代均值，因为我们关心最优解而非平均解）；$c > 0$ 为探索常数（典型取 $c \in [0.5, \sqrt{2}]$）。
- **推导直觉（Hoeffding 不等式来源）**：由 Hoeffding 界，采样 $N(v')$ 次得到的经验均值 $\bar{Q}(v')$ 偏离真实期望 $\mu(v')$ 超过 $\delta$ 的概率至多为 $e^{-2 N(v') \delta^2}$。令失效率随父节点访问次数按 $N(v)^{-2}$ 衰减，反解即得置信上界半径 $\delta = \sqrt{\frac{\ln N(v)}{N(v')}}$——这就是“面对不确定性保持乐观（Optimism in the Face of Uncertainty）”。
- **可手算小型数值示例**（`[教学示例]`）：
  设根节点 `v0`（朴素 RMSNorm）已访问 $N(v_0) = 20$ 次（$\ln 20 \approx 3.00$），取 $c = 0.5$，有两个子分支：
  - 分支 A（Shared Memory 归约）：已试 $N(A) = 16$ 次，平均归一化得分 $\bar{Q}(A) = 0.72$；
  - 分支 B（Warp Shuffle + `float4`）：刚试 $N(B) = 4$ 次，平均归一化得分 $\bar{Q}(B) = 0.60$。
  计算 UCT：
  - $\text{UCT}(A) = 0.72 + 0.5 \sqrt{3.00 / 16} = 0.72 + 0.5 \times 0.433 = 0.937$；
  - $\text{UCT}(B) = 0.60 + 0.5 \sqrt{3.00 / 4} = 0.60 + 0.5 \times 0.866 = 1.033 > 0.937$。
  **结论**：尽管分支 B 当前平均分略低，但因为探索次数少、不确定性高，UCT 自动切换到分支 B 继续深挖，从而跳出分支 A 的局部最优！
- **失效边界**：当 $B$ 极小（例如只有 15 次评测）或奖励被噪声/作弊污染时，UCT 无法区分真优解与噪声毛刺；且并行采样时若不加 **Virtual Loss**（在某节点正在 GPU 评估期间临时假定其已访问 $+1$ 且收益为 0），多卡会全部涌向同一个节点。

### 5.3 进化搜索的新颖性过滤与多目标帕累托支配（Pareto Dominance）

在真实生产优化中，目标往往不止单一 shape 的 speedup，还包括 **峰值显存 $M$** 与 **OOD shape 鲁棒性**。设每个候选 $x$ 的目标向量为 $\mathbf{f}(x) = (\text{speedup}(x),\ -M(x))$（越大越好）：
- 若对所有维度 $k$ 均有 $f_k(x) \ge f_k(y)$ 且至少一维严格大于，称 $x$ **帕累托支配** $y$（$x \succ y$）；
- 进化池保留**非支配解集合（Pareto Front）**，避免被一个“快 5% 但显存暴涨 4×”的畸形解霸占种群。
- **新颖性拒绝采样（源自 ShinkaEvolve `[A8]`）**：计算新生成代码与种群中已有代码的相似度（如 AST/Token Jaccard 或向量嵌入余弦相似度 $\text{sim}(c_{\text{new}}, c_{\text{old}})$）；若 $\max \text{sim} > \tau_{\text{dup}}$（如 0.92），**在送入昂贵的 GPU 编译与验证之前直接拒绝重采样**，用极低成本防止重复试错。

---

## 6. 系统架构、数据流与伪代码

### 6.1 岛屿进化 + Autotune 解耦架构

```mermaid
flowchart TD
    subgraph Islands["多种群岛屿档案池 (e.g., 3 Islands)"]
        I1["Island 1\n(偏 Warp Shuffle 路线)"]
        I2["Island 2\n(偏 Shared Mem / 向量化路线)"]
        I3["Island 3\n(偏 Triton / 寄存器缓存路线)"]
    end

    I1 -.->|"周期迁移最优精英"| I2
    I2 -.->|"周期迁移最优精英"| I3

    Sel["父代采样器\n(Softmax Fitness + 探索温度)"] --> Mut["LLM 语义变异/交叉\n(注入父代代码 + 差异化反思提示)"]
    Islands --> Sel
    Mut --> Nov{"新颖性拒绝过滤\n(AST/Token 相似度 < 阈值?)"}
    Nov -->|太相似| Mut
    Nov -->|新颖| Eval["GPU 0/1 隔离沙箱\n编译 -> 分层契约验证 -> 内层轻量 Autotune (4-8 组 BLOCK_SIZE)"]
    Eval -->|"更新岛屿帕累托档案"| Islands
```

### 6.2 岛屿进化 `SearchPolicy` 教学实现（`[教学示例]`，承接 Ch03 接口，未实机运行）

```python
import math, random
from dataclasses import dataclass, field

@dataclass
class IslandEvolutionPolicy:
    """兼容 Ch03 SearchPolicy 接口的轻量化岛屿进化策略（含新颖性过滤与周期迁移）"""
    num_islands: int = 3
    temperature: float = 0.25
    migration_every: int = 12
    novelty_threshold: float = 0.90
    islands: list[list] = field(init=False)
    step_count: int = 0

    def __post_init__(self):
        self.islands = [[] for _ in range(self.num_islands)]

    def add_record(self, island_id: int, rec) -> None:
        if rec.compile_ok and rec.correct_ok and rec.speedup is not None:
            self.islands[island_id].append(rec)
            # 仅保留各岛 Top-K 精英，控制记忆体积
            self.islands[island_id].sort(key=lambda r: r.speedup, reverse=True)
            self.islands[island_id] = self.islands[island_id][:8]

    def select_parent(self, island_id: int, fallback_seed):
        self.step_count += 1
        # 周期性环状迁移：将第 i 岛最优精英复制到第 (i+1) 岛，打破局部孤立
        if self.step_count % self.migration_every == 0:
            for i in range(self.num_islands):
                if self.islands[i]:
                    nxt = (i + 1) % self.num_islands
                    best_i = self.islands[i][0]
                    if all(r.code_hash != best_i.code_hash for r in self.islands[nxt]):
                        self.islands[nxt].append(best_i)

        pool = self.islands[island_id]
        if not pool:
            return fallback_seed
        # Boltzmann / Softmax 概率采样：兼顾高分利用与次优解探索
        weights = [math.exp(r.speedup / self.temperature) for r in pool]
        return random.choices(pool, weights=weights, k=1)[0]

    def is_novel(self, new_code: str, island_id: int) -> bool:
        """轻量 Token Jaccard 新颖性检查（零 GPU 开销，过滤高度雷同变异）"""
        tok_new = set(new_code.split())
        if not tok_new:
            return False
        for r in self.islands[island_id]:
            tok_old = set(r.code.split())
            jaccard = len(tok_new & tok_old) / max(1, len(tok_new | tok_old))
            if jaccard > self.novelty_threshold:
                return False
        return True
```

---

## 7. 代表论文与真实开源源码分析

1. **`ShinkaEvolve: Towards Open-Ended And Sample-Efficient Program Evolution`**（Lange et al., Sakana AI, 2025.09 / ICLR 2026）：
   - `[论文方法]` 针对 FunSearch / AlphaEvolve 动辄需要数千次评测的样本低效瓶颈，组合了三项低成本高收益机制：① 探索-利用平衡的父代采样；② 代码新颖性拒绝采样过滤重复变体；③ 基于 Bandit 算法动态选择底层多个 LLM 变异器。
   - `[作者报告]` 在圆堆积与 MoE 负载均衡等任务上用约 150 个样本达到传统数千样本的进化质量——对 2 × RTX 5070 Ti 单机有限预算极具直接借鉴价值。
2. **`KernelEvolve: Scaling Agentic Kernel Coding for Heterogeneous AI Accelerators at Meta`**（Meta, `arXiv:2512.23236`, 2025.12）：
   - `[论文方法]` 把异构加速器 kernel 优化建模为树/图搜索，结合选择策略、适应度函数、检索增强历史经验（RAG）与 Torch Profiler / NCU / Proton 反馈，并在 KernelBench 250 题与 160 个 ATen 算子上验证。
3. **经典自动调优参照：`Ansor`**（Zheng et al., OSDI 2020）与 **`STOKE`**（Schkufza et al., ASPLOS 2013）：
   - `[论文方法]` Ansor 的层级搜索空间（Sketch 生成 + Annotation 填参）与我们“LLM 改结构（Sketch）+ Autotuner 扫超参（Annotation）”的两层架构在思想上完全同构，区别在于 LLM 突破了固定 Sketch 规则表的上限。

---

## 8. 具体案例推演：等预算 $B=60$ 下优化 RMSNorm 的策略对比（`[教学示例]`）

假设在 2 × RTX 5070 Ti 上，我们锁定总评测预算 $B = 60$ 次（使用 Ch07–Ch10 完整防作弊+冷缓存交错计时），目标算子为 `[4096, 4096]` FP16 RMSNorm：
- **单链 Reflexion（$1 \times 60$）**：前 3 轮修通编译，第 5 轮加上 `half2` 提速到 `1.25×`；之后 55 轮全部在 `half2` 基础上微调循环展开与共享内存大小，始终没想到改为 `float4` + 寄存器缓存两遍合并，最终停在 `1.30×`，且 GPU 1 全程闲置。
- **Best-of-60（$60 \times 1$）**：双卡满载飞快跑完，其中有 1 个样本想到了 `float4` + 寄存器缓存，但因为漏写尾部标量处理被 Ch07 契约拦截，由于没有多轮修复，这个高潜力思路直接作废，最终最好正确解仅 `1.28×`。
- **3-Island 进化 + 内层 `BLOCK_SIZE` Autotune（$3 \text{ 岛} \times 20 \text{ 代}$）**：
  - 岛 1 迅速收敛到 `half2` 路线；岛 2 探索出 `float4` + 寄存器缓存并在第 6 代修复了尾部标量边界；岛 3 探索出 Triton 参数化版本；
  - 每次结构评估内层自动测试 `BLOCK_SIZE ∈ {128, 256, 512, 1024}`（无需 LLM 浪费轮数猜数字）；
  - 第 12 代触发精英迁移，岛 2 的 `float4` 思路迁移到岛 1 并叠加更优 warp 归约，最终产出稳定高加速且边界安全的 RMSNorm。

---

## 9. 失败条件、适用边界与常见误区

1. **误区 1：把搜索目标设成单 shape 耗时，导致进化出严重过拟合的畸形解**
   - *后果*：进化算法极其擅长放大目标函数的任何缺陷——单 shape 目标会迅速进化出硬编码 `4096` 与无边界保护的脆弱 kernel（Ch11 专章解决）。
2. **误区 2：内层 Autotune 网格设得过大，反噬搜索预算**
   - *做法*：搜索内循环里内层 autotune 只扫 4–8 个最具代表性的核心配置（如 4 档 `BLOCK_SIZE`），完整大规模网格调优留到搜索结束、选出最终 Top-3 结构后再做一次性精调。
3. **误区 3：新颖性过滤阈值设太严，把“仅改 1 行修致命 bug”的补丁给拒掉了**
   - *关键修正*：**新颖性过滤仅作用于“已经正确的父代做性能优化变异”分支；对于“修复编译/正确性 bug”的补丁，绝不能启用新颖性拒绝**（因为修 bug 往往只改 1–2 行，Jaccard 相似度高达 0.99！）。

---

## 10. 与 Agent Kernel 研究方向的联系

- **直接衔接 Ch11（多维泛化）**：本章建立了单目标进化搜索底座；Ch11 将直面“进化搜索极易过拟合开发 shape 与产生选择偏差（Winner's Curse）”的核心科研问题。
- **直接衔接 Ch05（硬件反馈）**：将本章的“盲目结构变异”升级为“由 Roofline/NCU 瓶颈定向指导的结构变异”，可进一步提高样本效率。

---

## 11. Takeaways

- **等预算（Equal-Budget）下对比搜索策略**：单链易陷局部最优、Best-of-N 浪费近乎正确的半成品；**多种群岛屿进化 / 树搜索 + 新颖性过滤**是在有限预算下平衡探索与利用的最佳折中。
- **LLM 改结构（Sketch），Autotuner 扫超参（Annotation）**：永远不要让昂贵的 LLM 去猜 `BLOCK_SIZE = 256` 还是 `512`。
- **UCT 公式本质是“均值 + Hoeffding 不确定性奖励”**：并行树搜索需加 Virtual Loss 避免多卡挤在同一节点。
- **新颖性过滤只用于性能变异，不可用于 Bug 修复**。

---

## 12. 面试问题、参考答案与进一步追问

### Q1：LLM Agent 优化 GPU Kernel 与 TVM/Ansor 这类传统自动调优器有什么本质区别？两者该如何结合？
- **参考答案**：传统 auto-scheduler（如 Ansor）在编译器预定义的合法调度原语空间内搜索循环分块、重排与绑定，**正确性由编译器按构造保证，但无法跳出原语表发明新算法**（如把 3-pass Softmax 重写为 2-pass Online Softmax）。LLM Agent 在自由源码空间工作，能做算法与结构级创新，但失去了正确性保证且不擅长精细数值超参网格搜索。最佳结合是**分层解耦**：外层 LLM 做算法与内存访问结构改写（生成参数化模板），内层由 Triton/CUTLASS Autotuner 扫离散超参。
- **进一步追问**：为什么 `ShinkaEvolve` 能把程序进化的评估样本量从数千降到百级？→ *思路*：核心靠三点——探索/利用平衡的父代采样、在昂贵评估前过滤雷同代码的**新颖性拒绝采样**，以及用 Bandit 动态调优多模型变异器选择。

### Q2：MCTS 的 UCT 公式在 GPU Kernel 优化中直接套用会遇到什么坑？怎么改？
- **参考答案**：三个常见坑：① 经典棋类 MCTS 优化的是胜率均值 $\bar{Q}$，而 kernel 优化关心的是**找到历史最高 speedup（极值）**，因此常需用子树最大值或 Top-K 均值替代纯均值；② 初始大量编译失败节点（奖励 0）会拉低高潜力分支得分，需把“修 bug 步”与“结构探索步”分层；③ 多 GPU 并行扩展同一棵树时必须引入 Virtual Loss，否则多张卡会同时重复扩展当前 UCT 最高的同一个节点。

---

## 13. 思考题及参考分析（无需实机运行）

### 思考题 1：在 2 × RTX 5070 Ti 上设计等预算对照实验
你要对比 `Best-of-N`、`单链 Reflexion` 与 `3-Island 进化` 在 15 个算子上的优劣，且保证完全公平。请问你的预算单位应该选“步数 $N$”、“LLM Token 数”还是“总墙钟时间”？如果选墙钟时间，为什么单链 Reflexion 会吃亏？
- **参考分析**：三者反映不同维度，严谨论文应以 **总 GPU 评测次数 $B$ + 总 API Token/费用** 为主对齐预算，同时汇报墙钟时间（Wall-Clock Time）。单链 Reflexion 因为无法利用 2 张 GPU 并行，在相同评测次数 $B$ 下墙钟时间接近并行方法的 2 倍——这恰恰是它真实的系统级劣势，应如实呈现而非隐藏。

---

## 14. 原始参考文献

### 核心必读（精选 3 篇）
1. **ShinkaEvolve**: Robert Tjarko Lange et al. (Sakana AI), *ShinkaEvolve: Towards Open-Ended And Sample-Efficient Program Evolution*, 2025.09 / ICLR 2026. `[A8]`
2. **KernelEvolve**: Meta, *KernelEvolve: Scaling Agentic Kernel Coding for Heterogeneous AI Accelerators at Meta*, 2025.12 (`arXiv:2512.23236`). `[B15]`
3. **Ansor**: Lianmin Zheng et al., *Ansor: Generating High-Performance Tensor Programs for Deep Learning*, USENIX OSDI 2020. `[D2]`

### 扩展阅读
4. **FunSearch**: Bernardino Romera-Paredes et al., *Mathematical discoveries from program search with large language models*, *Nature* 2024. `[A6]`
5. **AlphaEvolve**: Alexander Novikov et al. (Google DeepMind), *AlphaEvolve: A coding agent for scientific and algorithmic discovery*, 2025.05–06. `[A7]`
6. **Halide & STOKE**: Jonathan Ragan-Kelley et al., *Halide*, PLDI 2013; Eric Schkufza et al., *STOKE*, ASPLOS 2013. `[D2]`
