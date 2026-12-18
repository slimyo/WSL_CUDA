# 第 11 章：【泛化专章】多维泛化、防数据泄露、选择偏差与 OOD 统计评测

> **写作位次**：第 8 篇（第三阶段收官：搜索与泛化）
> **连续案例演进（Ch04 → Ch11）**：把 Ch04 进化出的高分 **RMSNorm**（对照 GEMM/Attention）放进严格隔离的 **Train / Dev / Held-out OOD Test** 三分实验框架，定量解剖“固定 shape 过拟合”、“隐藏测试集泄露”与“多候选择优的赢家诅咒（Winner's Curse）”，并严格解耦三类不同的泛化研究对象。
> **证据标签**：`[论文方法]`、`[作者报告]`、`[第三方复现]`、`[本项目实测]`、`[教学示例]`、`[研究推断]`、`[待核实]`。

---

## 1. 本章解决什么问题

当你跑完 Ch04 的 3-Island 进化搜索，拿出一份在 `[4096, 4096]` FP16 上比 `torch.compile` 快 `1.20×` 的 RMSNorm kernel 时，立刻会面临审稿人和资深工程师的三连拷问：

1. **Kernel 真的泛化吗？** 把它放到未见过的 `[37, 3073]`（素数维度）、`[8192, 128]`（极端长宽比）、非连续切片视图或 BF16 上，是继续快、变慢，还是直接越界崩溃？
2. **你到底在宣称什么泛化？** 很多论文把“生成的这段代码能泛化到新 shape”和“我的 Agent 重新搜一遍能在新算子上跑出好结果”混为一谈，导致基线选错、指标混乱。
3. **你的 OOD 结果有没有水分？** 如果你在搜索过程中偷偷看了 OOD 测试集的表现来调超参或挑候选（**数据泄露**），或者在 100 个带计时噪声的候选中只挑最高分报告（**选择偏差 / Winner's Curse**），你的论文结论在统计学上就是无效的。

**本章解决的核心问题**：建立严格解耦的**三类泛化实验设计框架**、给出**选择偏差与泛化差距（Generalization Gap）的数学推导**，并设计面向 **2 × RTX 5070 Ti（同型号双卡）** 诚实、无泄露、带统计检验的 OOD 泛化评测规范。

---

## 2. 前置知识与学习目标

- **前置知识**：已掌握 Ch04（进化搜索）、Ch07（Kernel Contract）、Ch10（交错 A/B 与 Bootstrap CI）；具备基础概率统计概念。
- **核心学习目标（学完后可独立运用的能力）**：
  1. 能清晰区分 **对象 1（Kernel 本身泛化）**、**对象 2（Agent 优化策略泛化）** 与 **对象 3（验证与评测方法泛化）** 的完整实验要素（自变量、因变量、冻结项、留出集、强基线与失败条件）。
  2. 能从数学上推导多候选择优时的 **Winner's Curse（选择偏差）**，并用独立复测集将其彻底消除。
  3. 能设计绝无隐性测试集泄露的 **Train / Dev / Held-out Test** 三分实验流。
  4. **核心实战能力**：能针对单架构 2 × RTX 5070 Ti，设计出严谨的 Shape / Layout / Dtype / 跨算子 / 跨 DSL 泛化实验，并准确界定“不可外推跨硬件架构”的诚实声明边界。

---

## 3. 技术背景与演进

2026 年是 GPU Kernel Agent 领域的“泛化觉醒之年”：
- **`FastKernels`（`arXiv:2605.23215`, 2026.05/10）**：`[论文方法]` 覆盖 384 个生产对齐任务（47 种架构），系统揭露孤立静态沙箱下胜出的 kernel 在进入真实生产路径（continuous batching、动态 shape 与层级组合）后性能大幅回落，且 L3 胜出 kernel 在启用 Agent 自生成低层子 kernel 的组合模式下有 **26/71（37%）丧失正确性**。
- **`Atrex-Bench`（`arXiv:2607.14541`, 2026.07）**：`[论文方法]` 直接从全集群生产推理 trace 采样 30 算子 × 440 种真实 shape，打破人工合成 2 的幂次 shape 的舒适区。
- **`KernelOPT`（`arXiv:2609.30059`, 2026.09）**：`[论文方法]` 提出 dispatch-aware 搜索，探索把运行期多区间分派配置纳入 Agent 优化空间，以应对跨数量级 shape 无法由单一 tile 统吃的物理矛盾。
- **`KForge`（`arXiv:2606.02963`, 2026.06）与 `Beyond Speedups`（Nayak et al., 2026.12，含 `Auto-KForge` 评估）**：`[论文方法]` 正式把 **Coverage（跨多样 shape 的鲁棒覆盖率）** 与 Capability、Correctness 并列为三大支柱指标，明确反对只报单点峰值 speedup。

---

## 4. 核心概念与底层机制：严格解耦三类泛化研究对象（核心）

做任何泛化研究之前，必须先填完下面这张“三类对象对照总表”，绝不混用：

| 实验设计要素 | 对象 1：Agent 生成的 **Kernel 本身**能否泛化 | 对象 2：Agent 的 **搜索与优化策略**能否泛化 | 对象 3：**验证与评测方法**能否泛化 |
|---|---|---|---|
| **自变量（变化什么）** | 测试期的 **Shape（素数/极端长宽比/动态 batch）、Layout（non-contiguous stride）、Dtype（FP16/BF16/FP32）**（若有异构集群则含 GPU 型号） | 测试期更换 **未见算子族（OOD Operators）** 或 **切换目标 DSL（CUDA → Triton → TileLang）** | 测试期更换 **未见算子、新 DSL、未知变异 bug 类型与未知红队作弊手法** |
| **因变量（观测什么）** | 冻结代码在 OOD 集合上的正确率、几何平均与最坏情况（P10）speedup、Generalization Gap、峰值显存 | 新算子/新 DSL 上等预算达标率（$\text{fast}_p$@budget）、样本效率曲线 | 变异杀死率（Mutation Score）、真实 bug 召回率、作弊拦截率、误杀率（FPR/FNR）、验证耗时占比 |
| **冻结哪些内容** | **完全冻结最终生成的 Kernel 源码与编译参数（禁止再调用 LLM）** | **冻结 Agent Harness 代码、进化超参、Prompt 模板与经验库构造逻辑** | **冻结验证算法、容差规则、分层触发阈值与防作弊逻辑** |
| **允许重新搜索哪些内容** | **无**（若允许内层轻量 runtime dispatch/autotune 查表，须作为明确对照变量单列） | **允许在新算子/新 DSL 上按相同预算从零运行 Agent 搜索** | **允许验证器按自身既定规则对新候选自适应生成测试输入** |
| **开发集（Train Split）** | 搜索循环内可见的 1–3 个代表性锚点 shape（如 `[1024, 4096]`） | 开发期用于调试 Harness/Prompt 的已知算子（如 RMSNorm、Softmax、GEMM） | 用于开发测试生成器的已知 bug/作弊样例集 |
| **验证集（Dev Split）** | GPU 1 隔离复测使用的中间 shape 集合（用于选优与调参） | 调搜索超参（如岛屿数、温度）用的验证算子集 | 校准验证阈值（如容差系数、sanitizer 触发阈值）的验证 bug 集 |
| **独立隐藏测试集（Held-out Test）** | **搜索完全结束后一次性盲测**的未见生产 trace shape（素数、极小/极大、非对齐 stride） | **超参锁定后一次性运行**的全新 OOD 算子族（如 SSM/Conv/MoE 路由/稀疏算子）或新 DSL | **锁定验证器后一次性测试**的未见真实失败 kernel、新红队作弊样本与未见算子 |
| **最强基线** | PyTorch Eager(TF32)、`torch.compile`、cuBLAS/cuDNN、带 `triton.autotune` 的专家实现 | Best-of-N、单链 Reflexion、无反馈进化、通用 autotuner | 普通 `allclose`、`KernelBench-Verified`、`KernelMutate`、极简启发式（仅最优解跑 sanitizer） |
| **潜在数据泄露** | 把 Held-out shape 放进搜索适应度或用 Held-out 结果调锚点列表 | 针对 Held-out 算子手工往 Prompt 里加专属优化提示或硬件秘籍 | 针对 Held-out 红队样本手工加关键字黑名单 |
| **失败条件** | OOD 正确率显著跌落（如 < 95%）、或 OOD P10 speedup < 1.0×（比基线慢） | 换新算子/新 DSL 后等预算下不如 Best-of-N 或 `torch.compile` | 换新算子后漏检率激增或误杀大量合法专家 kernel |

> **2 × RTX 5070 Ti 诚实边界声明**：两张同型号 16 GB 显卡可以 100% 严谨地完成对象 1（Shape/Layout/Dtype）、对象 2（跨算子/跨 DSL）与对象 3（跨 bug/作弊/DSL）的全部实验，但**物理上无法直接检验跨硬件架构泛化（如 Ampere → Hopper → Blackwell，或迁移至 AMD ROCm/HIP）**。

---

## 5. 数学公式、必要推导与复杂度分析

### 5.1 泛化差距（Generalization Gap）与覆盖率（Coverage）定义

设某冻结 kernel $k$ 在开发可见 shape 集合 $\mathcal{S}_{\text{dev}}$ 上的几何平均加速比为 $G_{\text{dev}}(k)$，在严格留出的 OOD shape 集合 $\mathcal{S}_{\text{ood}}$ 上通过正确性的比例为 $R_{\text{ood}}(k)$、几何平均加速比为 $G_{\text{ood}}(k)$（未通过正确的 shape 可计作失效并单独报告失败率，切忌只算通过子集的平均值制造幸存者偏差！）。

1. **对数泛化差距（Log Generalization Gap）**：
   $$\Delta_{\text{gen}}(k) = \ln G_{\text{dev}}(k) - \ln G_{\text{ood}}(k) = \ln\!\left(\frac{G_{\text{dev}}(k)}{G_{\text{ood}}(k)}\right)$$
   $\Delta_{\text{gen}} \approx 0$ 表示性能平滑泛化；$\Delta_{\text{gen}} \gg 0$ 表示严重过拟合开发 shape。
2. **加速覆盖率（Speedup Coverage@$\tau$，呼应 `Beyond Speedups` `[B23]`）**：
   $$\text{Coverage}_\tau(k) = \frac{1}{|\mathcal{S}_{\text{ood}}|} \sum_{s \in \mathcal{S}_{\text{ood}}} \mathbb{I}\!\left(\text{correct}(k, s) = 1 \;\land\; \text{speedup}(k, s) \ge \tau\right)$$
   例如 $\text{Coverage}_{1.0}(k)$ 表示“在所有未见 OOD shape 上既正确又不慢于基线”的占比——对生产上线而言，**$\text{Coverage}_{1.0} = 100\%$ 且平均提速 $1.2\times$ 往往远胜于“1 个 shape 快 $2.0\times$、一半 shape 崩溃或倒退到 $0.6\times$”**。

### 5.2 选择偏差（Winner's Curse）的数学推导与可手算示例

**实际问题**：在 Ch04 进化搜索中，你评估了 $N = 100$ 个性能完全相同的候选 kernel（真实加速比均为 $\mu = 1.00$），但每次测速都伴随独立零均值随机噪声 $\epsilon_i \sim \mathcal{N}(0, \sigma^2)$（例如由轻微温度/OS 抖动引起，标准差 $\sigma = 0.03$，即 3% 噪声）。你选出观测得分最高的那 1 个：
$$\hat{S}_{\max} = \max_{1 \le i \le N} (\mu + \epsilon_i) = \mu + \sigma \max_{1 \le i \le N} Z_i, \qquad Z_i \sim \mathcal{N}(0, 1)$$

由极值理论，标准正态分布 $N$ 个独立样本最大值的期望近似为：
$$\mathbb{E}\!\left[\max_{1 \le i \le N} Z_i\right] \approx \sqrt{2 \ln N}$$

**小型可手算数值示例**（`[教学示例]`）：
- 代入 $N = 100$，$\sigma = 0.03$，$\mu = 1.00$：
  $$\sqrt{2 \ln 100} = \sqrt{2 \times 4.605} = \sqrt{9.21} \approx 3.03$$
  （精确数值 $\mathbb{E}[\max_{1\le i\le 100} Z_i] \approx 2.51$）。
- 于是**即使 100 个候选全都没有任何真实加速**，直接上报搜索过程中记录到的 Top-1 观测加速比，其期望值也会高达：
  $$\mathbb{E}[\hat{S}_{\max}] \approx 1.00 + 2.51 \times 0.03 \approx 1.075\times\quad\text{（凭空捏造了 +7.5\% 的虚假加速！）}$$

**唯一根治办法**：**永远不要把搜索循环内用于选优的那次测速数字当作最终成绩上报！** 搜索结束后，将选出的 Top-1 候选冻结，在 **GPU 1 独立盲测进程** 上重新做一次独立的交错 A/B 测速，此时期望偏差立刻归零：$\mathbb{E}[\hat{S}_{\text{re-eval}}] = \mu$！

---

## 6. 系统架构、数据流与伪代码

### 6.1 严防数据泄露的三分留出实验流

```mermaid
flowchart LR
    subgraph TrainDev["阶段 A：开发与搜索（仅接触 Train + Dev）"]
        Train["Train Anchor Shapes\n如 (1024,4096), (37,3073)"] --> Search["Ch04 进化搜索\n(GPU 0 初筛)"]
        Dev["Dev Split\n独立防作弊复测与超参选优 (GPU 1)"] --> Search
        Search --> Top1["选出最优候选\nFrozen Candidate k*"]
    end

    Top1 ==>|"搜索彻底终止，冻结代码与超参\n【单向防火墙：禁止任何反馈回流】"| Blind["阶段 B：一次性盲测评估\nHeld-out OOD Test Set\n(全新 trace shapes / 新 stride / 新 dtype)"]
    Blind --> Stat["统计报告\nGeomean + P10 + Coverage@1.0 + Bootstrap CI"]
```

### 6.2 多锚点鲁棒适应度函数（`[教学示例]`，防单 shape 过拟合）

```python
import math

def robust_multi_shape_fitness(dev_results: list[dict], baseline_mem_mb: float) -> float:
    """
    面向形状泛化的开发集适应度（仅运行在 Dev Anchor Shapes，绝不碰 Held-out Test）：
    1) 任一锚点失败 -> 适应度归零（硬约束正确性）；
    2) 几何平均加速比 * 最坏情况退化惩罚 * 峰值显存惩罚。
    """
    if not dev_results or any(not r["correct_ok"] for r in dev_results):
        return 0.0
    speedups = [r["speedup"] for r in dev_results]
    geomean = math.exp(sum(math.log(max(s, 1e-6)) for s in speedups) / len(speedups))
    worst = min(speedups)
    # 若在任一锚点上明显慢于基线 (worst < 0.9)，施加平滑惩罚，抑制偏科过拟合
    worst_penalty = 1.0 if worst >= 0.9 else (worst / 0.9) ** 2
    max_mem = max(r["peak_mem_mb"] for r in dev_results)
    mem_penalty = 1.0 if max_mem <= 1.2 * baseline_mem_mb else (1.2 * baseline_mem_mb / max_mem)
    return geomean * worst_penalty * mem_penalty
```

---

## 7. 代表论文与真实开源源码分析

1. **`FastKernels`**（Oliaro et al., `arXiv:2605.23215`, 2026.05/10）：`[论文方法]` 用 384 个生产对齐任务与层级组合评测证明，孤立单点优化在多 shape 与组合模式下出现大面积失效（L3 组合模式下 26/71 ≈ 37% 丧失正确性），推动社区转向生产轨迹评测。
2. **`Atrex-Bench`**（Yang et al., Alibaba, `arXiv:2607.14541`, 2026.07）：`[论文方法]` 从真实集群推理 trace 抽取 440 种 shape，直面生产长尾与极端 shape 泛化。
3. **`KernelOPT`**（Poddar et al., `arXiv:2609.30059`, 2026.09）：`[论文方法]` 提出 dispatch-aware 搜索，把多区间分派决策显式纳入搜索空间，解决单一静态配置无法覆盖全 shape 域的结构矛盾。
4. **`KForge` / `Auto-KForge`（`arXiv:2606.02963`）与 `Beyond Speedups`（Nayak et al., 2026.12）**：`[论文方法]` 提出多后端协作生成与 **Capability / Correctness / Coverage** 三维评测，将“多 shape 覆盖度”确立为与极限速度同等重要的硬指标。

---

## 8. 具体案例推演：RMSNorm 固定 Shape 过拟合诊断与修复（`[教学示例]`）

假设 Ch04 进化在单一 Train shape `(4096, 4096)` 上搜出了一份激进的 RMSNorm CUDA kernel `k_overfit`：它假设 `D == 4096`（写死 `#pragma unroll` 固定循环 4 次 `float4` 读取并省去越界判断），在开发集 `(4096, 4096)` 上加速比达 `1.55×`。

1. **在冻结后进入 Held-out OOD 盲测矩阵**：
   - `s1 = (4096, 4096)`（分布内）：通过，`1.55×`；
   - `s2 = (128, 3073)`（素数维度）：因省去越界判断，触发 `illegal memory access` 崩溃；
   - `s3 = (1, 128)`（极小 decode 单请求）：启动固定 `blockDim.x = 1024`，87.5% 线程空转，速度倒退至 `0.42×`；
   - `s4 = (64, 512)` 非连续切片：静默错算。
   - **盲测成绩**：`R_ood = 50%`，`Coverage_1.0 = 25%`，明显不可用于生产！
2. **改用多锚点鲁棒目标（开发集仅用 3 个锚点：`(1, 129)`、`(64, 1024)`、`(4096, 4096)`）+ 轻量双区间 Dispatch 重新进化**：
   - Agent 产出 `k_robust`：对小 `D` 分派 `blockDim.x = 128`，对大 `D` 分派 `blockDim.x = 512` + 对齐 `float4` 主循环 + 标量尾部循环 + 显式连续性检查；
   - 冻结后在全新 Held-out OOD 集合盲测：`R_ood = 100%`，`Coverage_1.0 = 92%`，$\Delta_{\text{gen}}$ 大幅缩小，且独立复测的 95% Bootstrap CI 下界显著 $> 1.0$。

---

## 9. 失败条件、适用边界与常见误区

1. **误区 1：在迭代调试中偷看 Held-out OOD 结果再回去改 Prompt 或加锚点**
   - *后果*：一旦 Held-out 结果影响了你的任何人工或自动决策，它就不再是 Held-out Test Set，而退化成了隐性 Dev Set，论文泛化结论彻底失效。
2. **误区 2：计算 OOD Geomean Speedup 时只对“没崩溃的 shape”求平均**
   - *后果*：典型的幸存者偏差！一个在 9 个难 shape 全崩溃、只在 1 个简单 shape 快 2× 的垃圾 kernel 会拿到 2.0× 的虚假 OOD 加速比。**必须同时报告 `R_ood`（OOD 正确率）与 `Coverage_1.0`**。
3. **误区 3：用 2 × RTX 5070 Ti（同型号双卡）宣称“验证了硬件泛化”**
   - *底线*：同型号双卡只能做并行的单架构内 Shape/Layout/Dtype/算子/DSL 泛化，绝不可夸大成跨 SM 架构泛化。

---

## 10. 与 Agent Kernel 研究方向的联系

- **直接指导待验证假设 2（多 Shape 鲁棒搜索）**：本章的锚点选择、多区间 Dispatch、三类对象解耦与防泄露留出规范，是假设 2 实验设计的完整骨架。
- **直接指导全书第 13 章（科研实验基建）**：本章划定的 Train / Dev / Held-out Test 单向防火墙与 Winner's Curse 独立复测机制，是所有实验都必须遵守的方法论红线。

---

## 11. Takeaways

- **先分清研究对象再谈泛化**：Kernel 本身泛化（冻结代码换输入）、Agent 策略泛化（冻结 Harness 换算子/DSL）、验证方法泛化（冻结 Oracle 换未知 bug/作弊），三者实验设计截然不同。
- **严守单向防火墙防数据泄露**：Held-out OOD 测试集只在全部搜索与调参冻结后单向运行一次。
- **用独立复测消灭 Winner's Curse**：100 选 1 在 3% 测速噪声下就能凭空制造 ~7.5% 的虚假加速，必须做独立盲测复核并报告 Bootstrap CI。
- **用 `R_ood + Coverage@1.0 + Geomean + P10` 取代单一峰值 Speedup**。

---

## 12. 面试问题、参考答案与进一步追问

### Q1：多候选进化搜索中为什么会出现 Winner's Curse（选择偏差）？在 GPU Kernel 评测中怎么消除？
- **参考答案**：单次微基准测速必然存在随机噪声（标准差 $\sigma$）。从 $N$ 个候选中挑观测速度最快的 Top-1 时，选出的往往是“真实性能好 + 正向随机噪声最大”的组合，噪声极值期望按 $\sigma\sqrt{2\ln N}$ 增长（$N=100, \sigma=3\%$ 即可凭空引入 ~7.5% 高估）。消除方法是将选出的最终候选冻结，在完全独立的复测环境（如隔离的 GPU 1）上重新执行交错 A/B 测速并报告 Bootstrap 置信区间，绝不直接上报搜索期选优得分。
- **进一步追问**：如果有人在搜索期把 OOD 测试集的报错摘要喂给 Agent 让它修好，最后再报该 OOD 集合的 100% 正确率，这有什么问题？→ *思路*：这是典型的测试集泄露（Test-Set Leakage），该集合已被用作训练/开发信号，不能再代表未见分布的真实泛化能力。

### Q2：如果让你评估一个新提出的 Kernel Optimization Agent 的泛化能力，你会设计哪几组正交实验？
- **参考答案**：按三类对象分别设实验：① 测 **Kernel 泛化**：冻结生成代码，在留出的素数/极端长宽比/非连续/不同 dtype OOD 集上报 `R_ood`、`Coverage@1.0` 与 $\Delta_{\text{gen}}$；② 测 **策略泛化**：冻结 Agent Harness，换全新未见算子族与新 DSL（如 CUDA → TileLang），在等预算下对比强基线；③ 测 **验证泛化**：冻结验证器，在未见真实失败样本与红队作弊集上测召回率与误杀率。

---

## 13. 思考题及参考分析（无需实机运行）

### 思考题 1：为 RMSNorm 挑选最小开发锚点集合
假设单次多 shape 评估成本与锚点数成正比，你在开发期最多只允许用 **4 个锚点 shape** 来引导进化搜索，目标是让产出的 kernel 在 `[1..8192] × [64..8192]` 任意未见生产 shape 上都稳健。你会选哪 4 个锚点，各自负责防什么过拟合？
- **参考分析**：① `(1, 129)`（极小 batch + 素数小 `D`：防线程空转性能暴跌与小 `D` 尾部越界）；② `(37, 3073)`（双素数中维：强制验证非 8/16 对齐向量化尾块与 `blockDim` 非整除边界）；③ `(4096, 4096)`（大规整高吞吐区：驱动 Agent 充分优化 DRAM 带宽与 `float4` 向量化）；④ `(64, 8192)` 且取非连续切片或大 `D`（测试多轮寄存器归约与跨行 stride）。4 个锚点以极低成本覆盖了最易失效的四个物理象限。

---

## 14. 原始参考文献

### 核心必读（精选 3 篇）
1. **FastKernels**: Gabriele Oliaro et al., *FastKernels: Benchmarking GPU Kernel Generation in Production*, 2026.05/10 (`arXiv:2605.23215`). `[B6]`
2. **Atrex-Bench**: Lingyun Yang et al. (Alibaba), *Are LLM-Generated GPU Kernels Production-Ready? A Trace-Driven Benchmark and Optimization Agent*, 2026.07 (`arXiv:2607.14541`). `[B7]`
3. **Beyond Speedups**: Nayak et al., *Beyond Speedups: Capability, Correctness, and Coverage in Agentic Kernel Generation*, 2026.12 (`[待核实]` arXiv ID). `[B23]`

### 扩展阅读
4. **KernelOPT**: Poddar et al., *KernelOPT: Dispatch-Aware Agentic Search for GPU Kernel Optimization*, 2026.09 (`arXiv:2609.30059`). `[B19]`
5. **KForge**: *KForge: LLM-Driven Cross-Platform Kernel Generation for AI Accelerators*, 2026.06 (`arXiv:2606.02963`). `[B22]`
6. **MultiKernelBench**: *MultiKernelBench: A Multi-Platform Benchmark for Kernel Generation*, 2025.07 (`arXiv:2507.17773`). `[B4]`
