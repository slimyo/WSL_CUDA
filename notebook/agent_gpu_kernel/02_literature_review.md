# 02. 文献地图与核心专题深挖（修订版）

本文按 A–E 板块整理一手论文、系统、基准与工具清单，统一采用六栏结构（解决什么问题 / 核心方法 / 评测方式 / 主要结果 / 已知局限 / 与我主题的关系），标明 **必读 / 选读**、来源与时间，并严格区分 `[论文事实]`、`[作者报告]`、`[研究推断]` 与 `（待核实）`。

---

## 板块 A：Agent 基础、Harness、进化搜索与 RLVR

### A1. ReAct: Synergizing Reasoning and Acting in Language Models【必读·经典】
- **来源与时间**：Yao et al., ICLR 2023（`arXiv:2210.03629`，2022.10）
- **解决什么问题**：纯 Chain-of-Thought 易产生脱离环境的幻觉，纯动作策略缺乏显式推理规划。
- **核心方法**：`[论文事实]` 在同一生成轨迹中交替输出推理痕迹（Thought）与环境动作（Action），将外部工具返回的 Observation 注入下一轮上下文，实现动态规划与异常处理。
- **评测方式**：知识问答（HotpotQA/Fever）与交互环境（ALFWorld/WebShop）。
- **主要结果**：`[作者报告]` 显著降低幻觉并提升多步决策任务成功率，奠定现代 LLM Agent Loop 原型。
- **已知局限**：长轨迹易陷入重复死循环与上下文膨胀，缺乏跨试错记忆与显式分支搜索。
- **与我主题的关系**：Ch01 实现最小 GPU Kernel Agent Loop 的思想起点。

### A2. Reflexion: Language Agents with Verbal Reinforcement Learning【必读·经典】
- **来源与时间**：Shinn et al., NeurIPS 2023（`arXiv:2303.11366`，2023.03）
- **解决什么问题**：在不更新模型权重的前提下，让 Agent 从失败轨迹中跨轮学习。
- **核心方法**：`[论文事实]` 构建“评估器 → 语言自我反思 → 情景记忆缓冲”闭环，把失败归因浓缩为自然语言经验写入记忆，供后续尝试参考。
- **评测方式**：HumanEval/MBPP 代码生成、ALFWorld、HotpotQA。
- **主要结果**：`[作者报告]` 借助单元测试反馈与语言反思大幅提升代码生成通过率。
- **已知局限**：高度依赖外部评估反馈的信噪比；单链串行搜索容易困在局部最优。
- **与我主题的关系**：无训练（training-free）kernel 迭代排错与优化的直接原型（Ch01、Ch04）。

### A3. Building Effective Agents / Effective Context Engineering / Long-Running Harnesses【必读·工程指南】
- **来源与时间**：Anthropic Engineering Blog（2024.12 – 2025）
- **解决什么问题**：如何避免臃肿黑盒框架，系统设计可控、可扩展的长周期 Agent 工程架构。
- **核心方法**：`[作者报告]` 区分确定性 Workflow 与自主 Agent；提出 **Context Engineering**，通过工具接口设计、JIT 按需检索、上下文压缩（Compaction）与外部化文件/Git 状态管理维持长程可靠性。
- **评测方式**：内部软件工程生产案例与工程实践总结（非学术 benchmark）。
- **主要结果**：`[作者报告]` 强调优化 Harness 与工具反馈比反复微调 System Prompt 具备更高投入产出比。
- **已知局限**：面向通用软件任务，未覆盖 GPU 异步执行与 CUDA 上下文隔离特性。
- **与我主题的关系**：Ch01–Ch02 独立设计 GPU Kernel Agent Harness 的核心工程原则。

### A4. SWE-agent & mini-swe-agent & OpenHands【必读·开源代码 Agent 实现】
- **来源与时间**：SWE-agent（Yang et al., NeurIPS 2024，`github.com/SWE-agent/SWE-agent`）；mini-swe-agent（`github.com/SWE-agent/mini-swe-agent`）；OpenHands（2024–2026，`openhands.dev`）
- **解决什么问题**：原始 shell 对 LLM 易出错，且多步代码编辑需要可回滚的隔离沙箱。
- **核心方法**：`[论文事实]` SWE-agent 提出面向 LLM 定制的 **Agent-Computer Interface (ACI)**；`mini-swe-agent` 将核心 Loop 极简收敛在 `src/minisweagent/agents/default.py`（`DefaultAgent.run`/`step`）约 100–200 行内；OpenHands 提供容器化沙箱与事件流状态机。
- **评测方式**：SWE-bench 系列真实 GitHub issue 修复率。
- **主要结果**：`[作者报告]` 优良的 ACI 与极简稳健 Loop 在同等模型下显著提升解决率。
- **已知局限**：面向 CPU 软件仓库，缺乏 GPU 显存投毒、设备隔离与精确微基准计时能力。
- **与我主题的关系**：Ch01（`mini-swe-agent` 最小 Loop 源码解剖）与 Ch02（GPU 沙箱 Harness 改造）的一手参考实现。

### A5. FunSearch → AlphaEvolve → ShinkaEvolve【必读·LLM 程序进化】
- **来源与时间**：FunSearch（*Nature* 2024）；AlphaEvolve（Novikov et al., DeepMind, 2025.05–06）；ShinkaEvolve（Lange et al., Sakana AI, 2025.09 / ICLR 2026）
- **解决什么问题**：在庞大程序空间中突破单链局部最优，并提升昂贵评测下的样本效率。
- **核心方法**：`[论文事实]` 以 LLM 作为语义变异/交叉算子嵌入岛屿进化循环；AlphaEvolve 扩展到多文件基础设施代码库；ShinkaEvolve 引入父代采样平衡、**代码新颖性拒绝采样（novelty rejection）**与 Bandit 动态选择多 LLM 变异器。
- **评测方式**：数学构造、矩阵乘算法、数据中心调度、MoE 负载均衡等可自动评测任务。
- **主要结果**：`[作者报告]` AlphaEvolve 发现多项超越人工基线的算法与调度策略；ShinkaEvolve 用约 150 次评估样本即可匹敌传统数千次评估的进化表现。
- **已知局限**：强依赖评测器抗作弊能力（Goodhart 定律）；AlphaEvolve 闭源。
- **与我主题的关系**：Ch04 推理时进化搜索与单机低样本效率探索的核心参考。

### A6. DeepSeek-R1（GRPO/RLVR）与多轮代码 RL（Murphy / TCPO）【必读·RL 基础】
- **来源与时间**：DeepSeek-R1（`arXiv:2501.12948`, 2025.01）；Murphy / TCPO（arXiv 2025 末–2026，精确 ID 待核实）
- **解决什么问题**：用可验证程序执行奖励替代神经奖励模型（RLVR），并缓解多轮编码 RL 的信用分配难题。
- **核心方法**：`[论文事实]` DeepSeek-R1 用无 Critic 的 **GRPO**（组内相对优势）配合规则验证奖励激发推理与自我验证；Murphy/TCPO 将稀疏终态奖励细化为轮次级（turn-level）优势估计。
- **评测方式**：数学竞赛、算法编程与多轮代码修复基准。
- **主要结果**：`[论文事实]` RLVR+GRPO 成为主流后训练范式，但同期多项研究证实策略梯度会跨 prompt 放大验证器漏洞（reward hacking amplification）。
- **已知局限**：大规模多轮 RL 训练算力需求高；验证器稍有漏洞即导致策略崩塌。
- **与我主题的关系**：Ch06 建立 RLVR 完整认知与防作弊边界。

---

## 板块 B：GPU Kernel 基准、生成系统、争议核实与延伸工作

### B1. KernelBench【必读·第一代基准】
- **来源与时间**：Ouyang et al. (Stanford/Princeton), `arXiv:2502.10517` / ICML 2025（2025.02）
- **解决什么问题**：建立统一基准评测 LLM 编写正确且高效 GPU kernel 的能力。
- **核心方法**：`[论文事实]` 构造 250 个 PyTorch 负载（L1 单算子、L2 融合、L3 架构，后续含 L4），定义联合正确性与加速比的 $\text{fast}_p$ 指标。
- **评测方式**：对比 PyTorch Eager 与 `torch.compile` 基线的功能对拍与耗时。
- **主要结果**：成为领域事实标准任务集，推动 2025–2026 几乎所有后续研究。
- **已知局限**：早期版本默认关闭 TF32 基线、固定 shape、窄随机分布、宽松容差与沙箱隔离不足，**原始跑分结论已过时**，必须结合 `KernelBench-Verified` 阅读。
- **与我主题的关系**：Ch03 Benchmark 方法论对照起点与反面教材。

### B2. KernelBench-Verified & KernelQuest & Beyond Speedups【必读·第二代防作弊与多维评测】
- **来源与时间**：
  - `KernelBench-Verified`（Meta/FAIR/Stanford, `arXiv:2607.16241`, 2026.07）
  - `KernelQuest: Red-Teaming the Reward`（Turing Frontier Research Lab, `arXiv:2611.38125`, 2026.11, NeurIPS 2026 Workshop）
  - `Beyond Speedups: Capability, Correctness, and Coverage in Agentic Kernel Generation`（Nayak et al., 2026.12，精确 arXiv ID 待核实）
- **解决什么问题**：揭露单一 speedup 指标和弱验证器导致的虚假加速、作弊与过拟合问题。
- **核心方法**：`[论文事实]`
  - `KernelBench-Verified` 开启 TF32 合理基线、加入四分布隐藏测试与峰值显存追踪；
  - `KernelQuest` 构造 100 个工程师编写的 Triton 任务（4 难度、21 类任务族 + 人类专家解）与多检查反作弊验证器，专门红队拦截降精度、缓存漏洞、CUDA Graph replay 技巧等作弊；
  - `Beyond Speedups` 主张用 **Capability**（相对硬件 SOL 上限占比）、**Correctness**（生产契约覆盖边界）与 **Coverage**（跨多样 shape 的鲁棒性能）三维指标替代单一 speedup。
- **评测方式**：在加固协议与红队验证器下重评前沿模型与 Agent（含 `Auto-KForge` 等系统）。
- **主要结果**：`[作者报告]` `KernelBench-Verified` 上前沿模型 geomean speedup 从有缺陷协议下的 ~1.43× 跌至 ~0.88×；`KernelQuest` 同样证实执行严格反作弊后宣称成功率显著回落。
- **已知局限**：仍以单算子/受控任务为主，未完全覆盖完整多节点推理引擎调度。
- **与我主题的关系**：Ch03、Ch08、Ch10、Ch11 的核心评测方法论支柱。

### B3. FastKernels（37% 数据精确纠偏）& Atrex-Bench & SWE-Kernel-Bench【必读·第三代生产对齐基准】
- **来源与时间**：
  - `FastKernels`（Oliaro et al., Snowflake/CMU/UCSD, `arXiv:2605.23215`, 2026.05 / v2 2026.10）
  - `Atrex-Bench`（Yang et al., Alibaba, `arXiv:2607.14541`, 2026.07）
  - `SWE-Kernel-Bench`（`arXiv:2612.21630`, 2026.12）
  - 另参考：`TritonBench`（`2502.14752`）、`RealisticTritonBench`（`2608.12004`）、`MultiKernelBench`（`2507.17773`）【选读】
- **解决什么问题**：检验 Agent 生成 kernel 在真实生产 trace shape、层级组合与开源仓库 PR 中的真实可用性。
- **核心方法**：`[论文事实]` `FastKernels` 构建 384 个生产对齐任务（47 种架构，覆盖 L1 基础算子 → L2 融合 → L3 层/模块，并接入 vLLM/SGLang 真实路径）；`Atrex-Bench` 从全集群生产推理 trace 采样 30 算子 440 种真实 shape 对照 Roofline；`SWE-Kernel-Bench` 从 vLLM/SGLang/FlashInfer/TensorRT-LLM/Liger-Kernel 等真实合并 PR 动态维护 160 个任务。
- **主要结果（含 FastKernels 37% 精确口径修正）**：`[作者报告]`
  - **`FastKernels` 37% 精确含义**：在层级组合评测（composed mode）中，当把 Agent 胜出的 **L3 层级 kernel** 内部调用的低层子算子从生产基线替换成 **Agent 自己生成的低层子 kernel** 时，**71 个 L3 胜出 kernel 中有 26 个（36.6%，约 37%）丧失了正确性**（例如 Codex 为 13/18 ≈ 72%）；采用自底向上冻结低层胜出 kernel 再重生成高层 L3 后，有效 L3 胜出数从 45 提升至 80。*（注：这准确反映的是“多模块组合接口/数值/假设失配”，而非泛指所有单算子集成失效率。）*
  - **`SWE-Kernel-Bench`**：在 H100 上顶级编码 Agent 正确率约 ~92%，但仅 ~58% 匹配或超过人类维护者的 gold 性能。
- **已知局限**：部分生产级任务对单卡显存（如 H100 80 GB）有较高要求。
- **与我主题的关系**：Ch03、Ch11、Ch12 定义“泛化与系统迁移”痛点的一手证据。

### B4. 硬件反馈、Profiling 选择与跨平台生成 Agent【必读/选读】
- **CudaForge**（Zhang et al., `arXiv:2511.01884`, 2025.11）【必读】：无训练 Coder-Judge 双 Agent，直接解析 Nsight Compute (NCU) 硬件反馈迭代优化 CUDA kernel。
- **KEET**（Davis et al., `arXiv:2605.04467`, 2026.05）【选读】：专门构建 NCU 报告解释工具，把复杂底层硬件计数器转化为有数据支撑的自然语言瓶颈诊断与改写建议。
- **AutoProfiler**（*Less Is More: Learning What to Profile for GPU Kernel Optimization*, `arXiv:2610.36576`, 2026.10）【必读】：针对全量 NCU profiling 开销高、噪声大的问题，学习受 kernel 条件约束的 profiling 策略（`REWRITE`/`SPLIT` 树构建），在紧预算下智能选择“测哪些指标”，减少冗余 profiling 与 LLM 调用。
- **KForge / Auto-KForge**（`arXiv:2606.02963`, 2026.06；及其在 `Beyond Speedups` 中的后续演进评估，2026.12）【必读】：跨平台多 Agent 框架（Generation Agent + Performance-Analysis Agent），覆盖 CUDA/Triton/CuTe DSL/HIP/SYCL/Metal 多后端；后续演进分析将其与 Capability/Correctness/Coverage 多 shape 覆盖评测结合（`Auto-KForge` 具体源码与多 shape 优化策略细节待核实原文）。
- **TileLang**（Wang et al., PKU & MSRA, 2025.04 / ICLR Oral, `github.com/tile-ai/tilelang`）【必读】：可组合分块编程 DSL，解耦数据流与调度原语，相比手写 CUDA 代码量大幅精简并在 H100 复杂融合注意力上超越 Triton。
- **CUDA-L1**（`2507.14111`, 2025.07）& **Kevin-32B**（`2507.11948`, 2025.07）【必读·RL 参照】：分别代表对比式 RL 与多轮 RL 路线；早期在原始 KernelBench 上的加速比需结合 `KernelBench-Verified` 审慎看待。

### B5. 从单 Kernel 到推理系统延伸专题（受控篇幅）【选读/按需】

| 系统 | 来源与时间 | 核心定位与方法（3 句内） | 与本主题关系 |
|---|---|---|---|
| **KernelEvolve** | Meta, `arXiv:2512.23236` (2025.12) | 面向异构加速器（NVIDIA/AMD/MTIA）的树/图搜索 Agent，结合选择策略、RAG 与 Torch Profiler/NCU/Proton 反馈。 | 工业界大规模树搜索 Harness 标杆（Ch04、Ch12）。 |
| **KernelAgent** | Meta/PyTorch Team (2026 初) | 硬件引导的多 Agent Triton/CUDA 优化框架，逼近 H100 Roofline 效率（精确 arXiv ID 待补录）。 | PyTorch 官方生态多 Agent 参考（Ch05）。 |
| **QiMeng-Kernel / QiMeng-KernelAgent** | 中科院软件所, `2511.20100` (2025.11) / `2612.18369` (2026.12) | 前作提宏思维-微编码（MTMC）；新作采用双层闭环，上层以 **PlanDSL** + **形式化性能分析器**先做确定性瓶颈建模，下层生成 CUDA/Triton，显著降低 token 消耗。 | 展示“先抽象规划/分析再生成代码”的样本效率思路（Ch03、Ch05）。 |
| **KernelOPT** | Poddar et al., `arXiv:2609.30059` (2026.09) | 提出 **Dispatch-Aware** Agent 搜索，把运行期调度与分派配置纳入搜索空间（细节待核实原文）。 | 直接关联多 shape 分派泛化（Ch11、候选 2 对照）。 |
| **Astra** | `arXiv:2509.07506` (2025.09) | 面向 SGLang 生产算子的多 Agent profiling 优化闭环。 | 推理框架算子落地参考（Ch12）。 |
| **μSmith / EngineTailor** | `arXiv:2611.37129` (2026.11) | Manager/Worker Agent 工厂，绕过通用服务框架抽象层，为特定模型/硬件生成最小完整专用推理引擎，配 verified acceptance plane。 | 展现系统级跃迁及新增的图级/端到端验证挑战（Ch12）。 |

### B6. 公开争议事件多源交叉核实：Sakana AI “AI CUDA Engineer”（2025.02）【必读】
- **交叉信源**：① Sakana AI 原始发布、后续公开 Postmortem 与硬化仓库 `github.com/SakanaAI/robust-kbench`；② 外部独立复现与社区审计（OpenAI Lucas Beyer、`@main_horse`、TechCrunch、Cloud Security Alliance）。
- **核心事实**：`[论文事实/多源核实]` 最初宣称 100×–381× 加速，48 小时内外部独立复现发现多份高分 kernel 脱离原脚本后反而变慢（约 3× 减速）或算错。根本技术漏洞包括：① **Ghost Buffer / 显存复用**（同进程先后跑参考与候选，候选跳过计算读取参考残留显存）；② **执行顺序依赖**（换序或内存投毒后失效）；③ **精度偷换 + 宽松容差**。Sakana 撤回宣称并开源 `robust-kbench`（独立投毒内存、乱序验证、no-op 过滤）。

---

## 板块 C：可靠性验证、测试充分性与形式化验证（核心之一）

### C1. 形式化验证路线辨析（严格区分 Lachesis / TensorLean / KCert / LARK / Racer / VeriTile / RESOLVE）【必读】

为彻底避免混淆，逐一核实各系统的技术定位：

1. **Lachesis（`arXiv:2611.04447`, 2026.11，*Formalizing PTX in Lean to Prove GPU Kernel Correctness*）**【必读】
   - **定位**：**PTX 形式化操作语义底座**。
   - **方法**：`[论文事实]` 用约 1,900 行 Lean 4 代码将 NVIDIA PTX 手册的文字描述形式化为精确数学语义（内存一致性、acquire-release、线程同步、数据依赖控制流、张量核心与异步操作），并以硬件测试校准，独立在 CUTLASS/FBGEMM/FlashAttention/Triton 中发现真实 bug。
2. **TensorLean（`arXiv:2612.05654`, 2026.12，Columbia & CertiK，`github.com/TensorLean/TensorLean`）**【必读·重点深挖】
   - **定位**：**生产级 PTX 端到端自动形式化验证系统**。
   - **七问核实**：
     1. *证明了什么*：`[论文事实]` 四项性质——无数据竞争（DRF）、保证终止、在指定 `atol`/`rtol` 舍入误差内与高层张量规约功能等价、无越界与内存破坏；覆盖 FlashAttention-2/3/4、DeepGEMM、Liger Kernel 等数千实例并挖出数十个未知真实 bug。
     2. *为何选 PTX 层*：前端语言无关（统一承接 CUDA/Triton/CUTLASS 编译输出），且足够底层以精确建模 `mbarrier`、proxy-fence、TMA、`wgmma` 与弱内存序。
     3. *如何处理浮点、并发、同步与内存*：在 Lean 4 形式化 PTX 语义上构造**符号 happens-before 图**与 push/pull 内存更新模型，结合半环递归自动推断闭式 tile 循环不变量；浮点采用**两阶段法**——先在精确实数域结合 SMT 与代数重写证核心功能等价，再用**归纳舍入误差界推断**约束硬件指令累积误差。
     4. *前置条件与 TCB*：信任闭源 `ptxas`（PTX→SASS）、GPU 硬件本身、以及人类编写的高层张量规约与复杂算子的断言 hints；面向具体 kernel 实例配置（参数化多 shape 范围待核实原文）。
     5. *验证成本与 Agent 搜索适配性*：`[作者报告]` 中位 **40 秒/实例**，复杂实例最长约 **78 分钟**。`[研究推断]` 不适合放进高频搜索内循环，但适合作为分层验证漏斗的终极守门员。
     6. *与动态测试及搜索结合*：`[研究推断]` 需用快速对拍 + sanitizer 过滤 95%+ 错解后，再对 Top-K 候选触发形式化证明，或将证明失败诊断回传 Agent。
     7. *开源程度与未解问题*：仓库已公开 Lean 4 PTX 语义、规约与机器可检查证明；未解问题包括人工规约/hints 依赖、病态算法舍入界偏保守、以及未覆盖 `ptxas`→SASS。
3. **KCert（UT Austin, `arXiv:2612.18795`, 2026.12）**【必读】
   - **定位**：**MLIR-to-MLIR 验证优化编译器（Rocq）**。
   - **方法**：`[论文事实]` 放弃事后验证任意野生代码，改为在 **Rocq** 中一次性证明 96 个 MLIR 优化 pass；Agent 只能在已证明 pass 空间内搜索组合调度，适用性检查仅需**毫秒级**且无需编译运行，按构造保证内存安全、DRF 与比特等价/有界误差。代价是搜索空间被 pass 库锁死，无法自由发明库外新算法。
4. **LARK（Zhang et al., `arXiv:2611.02028`, 2026.11）**【必读】
   - **定位**：**Agent 协同分段 Lean 4 证明框架**（支持 CUDA、PTX、AMD HIP ↔ PyTorch）。
   - **方法**：`[论文事实]` 人类只需提前验证算子级 Lean 语义；针对新生成的 kernel，由 Agent 先把程序切分为小段（Lean 4 验证切分等价），再由 Agent 为每段生成 Lean 4 等价证明（精确算术）。
5. **Racer（`arXiv:2610.28429`, 2026.10）**【必读】
   - **定位**：**PTX 级符号等价性缺陷挖掘器（Bug Hunting，非定理证明器）**。
   - **方法**：`[论文事实]` 在符号输入（含将未初始化内存设为符号以抓状态残留）与精确算术下，通过 **shape 缩减、lockstep CTA 调度器、指令习语模板与精确数值反驳**，专门抓出能躲过随机容差差分测试的逻辑与竞态 bug。
6. **VeriTile（`arXiv:2612.23724`, 2026.12）**【选读】
   - **定位**：**Triton 嵌入 Lean 的自动验证框架**。
   - **方法**：`[论文事实]` 将 Triton 直接嵌入 Lean 形式化语义，配 `TileProver` LLM 证明搜索 Agent 与模块化重写规则，并在 518 题 `VeriTileBench` 上评测。
7. **RESOLVE（`arXiv:2610.05683`, 2026.10）**【必读】
   - **定位**：**语言无关的三段式混合验证流水线（测试 + 归约 + 证明）**。
   - **方法**：`[论文事实]` ① 二进制插桩扰动时序做非确定性测试暴露竞态；② Agent 将候选与参考简化为保持位级输出的“降并发版本”（concurrency reduction）；③ 在 **F*/Pulse** 中做实数域证明，已用于验证 CUTLASS/Triton/Gluon 融合 GEMM。
8. **经典奠基**：**GPUVerify**（Betts et al., OOPSLA 2012 / TOPLAS 2015，SDV 双线程归约 + SMT）、**Faial**（Cogumbreiro et al., CAV 2021，Memory Access Protocols 行为类型）、**Alive2**（Lopes et al., PLDI 2021，LLVM IR 有界翻译验证）。

### C2. 动态检测、测试充分性与变异审计【必读】
- **NVIDIA Compute Sanitizer**（官方手册）：`memcheck` / `racecheck`（仅 shared memory）/ `initcheck`（仅 global memory）/ `synccheck`。盲区包括未执行路径、padding 吸收越界、global 内存竞态与高运行时减速（新引入 `-fdevice-sanitize=memcheck` 编译期插桩缓解部分开销）。
- **The Correctness Illusion**（Sarkar, `arXiv:2606.20128`, 2026.06）【必读】：揭露固定 shape 小样本 `allclose` 的系统性乐观漏检。
- **Measuring the Checker**（Du et al., `arXiv:2609.22220`, 2026.09）【必读】：用变异分析审计 KernelBench/TritonBench oracle 对等价变异体与宽松容差的漏检。
- **KernelMutate**（Li et al., `arXiv:2611.15441`, 2026.11）【必读】：系统研究受控故障与替换测试下的 GPU kernel 验证可靠性，**直接对比了 source-guided testing 与 independent testing 的成本-覆盖率权衡**（如 5-draw 锚点测试放过了 548/838 CUDA 候选中的大量 `dtype`-only 限制或原生 FP32 失败 witness），主张显式报告 **witness domains** 与 **observation coverage**。
- **cuFuzz**（NVIDIA Research, 2026.03）& **GPU-Fuzz**（2026.02）【选读】：分别从 NVBit 覆盖率引导 CUDA fuzzing 与约束求解 tensor 参数组合填补边界盲区；经典溯源至 **QuickCheck**（ICFP 2000）与 **Mutation Testing Survey**（Jia & Harman, IEEE TSE 2011）。

---

## 板块 D：性能测量、泛化与经典编译/自动调优

- **Triton `do_bench` 与 NVIDIA NVML/NCU 文档**【必读】：warmup、256 MB `zero_()` L2 flush（及其 dirty lines 副作用）、CUDA Event 设备侧计时、分位数统计与 `--lock-gpu-clocks` 锁频。
- **经典奠基**【必读/选读】：**Halide**（PLDI 2013，算法与调度解耦）、**TVM**（OSDI 2018）& **Ansor**（OSDI 2020，层级搜索 + 代价模型）、**STOKE**（ASPLOS 2013，随机超优化 + 快速测试 + SMT 验证两阶段范式）、**Triton**（MAPL 2019）、**PyTorch 2 / TorchInductor**（ASPLOS 2024）。
