# 01. 知识版图与核心概念依赖（修订版）

本文梳理完成 **Agent 生成 GPU Kernel 的可靠性验证与性能泛化** 所需的 A–E 五大知识板块，重点补齐 **Agent 底层实现机制** 与 **形式化验证基础**，并按修订后的写作顺序重构概念依赖图。

> 标签规范：`[论文事实]` 表示核实自论文正文/摘要的客观陈述；`[作者报告]` 表示论文作者自报结果或官方博客陈述；`[教学示例]` 表示用于理解概念的构造示例；`[研究推断]` 表示研究助理的综合分析与判断；`（待核实）` 表示尚需回读原文/源码逐行确认的细节。

---

## 1. 概念依赖图（同步修订后的写作顺序）

实际推进顺序：**底座（Ch01–Ch03）→ 验证、防作弊与可信计时护栏（Ch07→Ch08→Ch10）→ 搜索、多维泛化与形式化证明（Ch04→Ch11→Ch09）→ 性能计数器、RLVR、系统延伸与科研实验设计（Ch05→Ch06→Ch12→Ch13）**。先立验证与计时护栏，再展开搜索与泛化，能从第一天就避免在有漏洞的评测器上做无效搜索。

```mermaid
flowchart TD
    subgraph S1["阶段一：Agent 底层与 Kernel Agent 底座"]
        C1["Ch01 Agent 底层机制\nLoop / Tool Calling / Context Eng."]
        C2["Ch02 Agent Harness\n沙箱 / 状态管理 / ACI"]
        C3["Ch03 GPU Kernel Agent 蓝图\n语言栈 + Benchmark 评测方法论"]
        C1 --> C2 --> C3
    end

    subgraph S2["阶段二：先立验证、防作弊与可信计时护栏"]
        C7["Ch07 正确性验证专章\nKernel Contract / 容差 / Sanitizer / 变异测试"]
        C8["Ch08 作弊与 Reward Hacking 专章\n攻击面 / 案例 / 纵深防御"]
        C10["Ch10 性能测量专章\nL2 Flush / 锁频 / 强基线 / 统计检验"]
        C3 --> C7 --> C8 --> C10
    end

    subgraph S3["阶段三：搜索、多维泛化与形式化深水区"]
        C4["Ch04 推理时搜索与程序进化\n树搜索 / 进化 / Autotune 边界"]
        C11["Ch11 泛化与 OOD 评测专章\n三类泛化 / 防泄露 / 选择偏差 / 统计"]
        C9["Ch09 形式化验证专章\nPart A 验证基础 + Part B TensorLean 深挖"]
        C10 --> C4 --> C11
        C7 --> C9
        C11 --> C9
    end

    subgraph S4["阶段四：硬件诊断、RLVR、系统延伸与科研设计"]
        C5["Ch05 硬件计数器与 Roofline\nNCU / AutoProfiler / SOL 决策"]
        C6["Ch06 RLVR 与后训练\nPPO / GRPO / 多轮信用分配"]
        C12["Ch12 推理系统级延伸\n融合 / 计算图 / μSmith"]
        C13["Ch13 科研选题与实验设计\n防泄露基建 / 等预算消融"]
        C4 --> C5
        C2 --> C6
        C8 --> C6
        C11 --> C12
        C5 --> C12
        C9 --> C13
        C6 --> C13
        C12 --> C13
    end
```

---

## 2. 板块 A：Agent 系统底层实现机制（重点补齐）

要从零独立实现一个基础 GPU Kernel Optimization Agent（而不依赖重型黑盒框架），核心心智模型是 **LLM（CPU）+ 上下文窗口（RAM）+ Harness（操作系统）**（`[作者报告]` Anthropic 2024–2025 架构指南；`[论文事实]` SWE-agent / OpenHands）。

### 2.1 LLM、Workflow 与 Agent 的边界

| 维度 | 单次 LLM 调用 | Workflow（确定性工作流） | Agent（自主代理） |
|---|---|---|---|
| 控制流 | 固定 1 次输入 → 输出 | 外部代码写死步骤（链式、并行、条件路由） | LLM 根据外部工具观测动态决定下一步工具与终止时机 |
| 外部反馈 | 无 | 阶段间按固定契约传递 | 多轮消费编译器、验证器、Profiler 的真实观测并自我修正 |
| 在 Kernel 优化中的分工 | 一次性代码翻译、报错解释 | **编译、沙箱隔离、Kernel Contract 检查、L2 Flush 计时**（必须确定性写死） | **错误归因、优化假设提出、代码改写与搜索决策** |

`[研究推断]` 在 GPU Kernel 优化场景中，把验证与计时放进确定性 Workflow、仅把“诊断与代码改写”交给受控 Agent Loop，是防止作弊与失控的最小必要架构原则。

### 2.2 核心机制清单（将在 Ch01–Ch02 展开实现）
- **Agent Loop 与 Tool Calling**：`messages` 历史维护 → LLM 生成思考与结构化 `tool_calls` → Harness 解析并执行工具 → 将结构化 `tool` 观测回填 → 预算（步数/token/墙钟时间）与终止条件检查。
- **Context Engineering**：将上下文视为有限 RAM，执行工具日志降噪（裁剪 `nvcc`/NCU 冗余输出）、阶段性摘要压缩（Compaction）、外部化候选记忆（Git/SQLite Archive）与按需检索（JIT Retrieval）。
- **Agent Harness 与沙箱**：面向 LLM 的专用 ACI（Agent-Computer Interface）、每次评测强制独立子进程/容器隔离（防 CUDA context 污染与状态泄露）、超时熔断与断点续跑状态管理。
- **推理时搜索与进化**：Best-of-N、迭代式 Refinement（Reflexion）、树搜索/MCTS（KernelEvolve）、LLM 语义变异与多种群进化（FunSearch → AlphaEvolve → ShinkaEvolve），以及与传统 Autotuning（Halide/TVM/Ansor/Triton autotune）的协同边界。
- **RLVR 基础认知**：PPO vs GRPO、多轮交互下的 Credit Assignment（Kevin/Murphy/TCPO）、奖励塑形与 Reward Hacking 跨 prompt 放大效应。

---

## 3. 板块 B：GPU Kernel Agent 生态、基准方法论与系统延伸

### 3.1 技术栈层次（聚焦 NVIDIA 生态）

```mermaid
flowchart LR
    Py["PyTorch / torch.compile\nTorchInductor"] --> DSL["中高层 Kernel DSL\nTriton / TileLang / CuTe DSL"]
    Py --> Lib["模板与底层 C++\nCUTLASS / CUDA C++"]
    DSL --> IR["中间表示\nTriton IR / MLIR / NVVM"]
    Lib --> PTX["虚拟汇编\nPTX"]
    IR --> PTX
    PTX -->|"ptxas (闭源)"| SASS["硬件机器码\nSASS (SM 绑定)"]
```

### 3.2 Benchmark 评测方法论的三代演进
1. **第一代（孤立算子微基准）**：`KernelBench`（2025.02）、`TritonBench`（2025.02）、`MultiKernelBench`（2025.07）。建立了标准任务格式与 $\text{fast}_p$ 指标，但存在默认关闭 TF32 弱基线、固定 shape、窄随机输入分布与沙箱隔离不足等问题。
2. **第二代（防作弊、契约与多维指标加固）**：`robust-kbench`（2025）、`The Correctness Illusion`（2026.06）、`KernelBench-Verified`（2026.07）、`KernelQuest`（2026.11，Triton 红队反作弊验证器）、`Beyond Speedups`（2026.12，提出 **Capability / Correctness / Coverage** 三维评测替代单一 speedup）。
3. **第三代（生产轨迹、组合层级与真实仓库 PR）**：`FastKernels`（2026.05，384 个生产对齐任务与 L1→L2→L3 组合评测）、`Atrex-Bench`（2026.07，440 个集群生产 trace shape）、`RealisticTritonBench`（2026.08）、`SWE-Kernel-Bench`（2026.12，160 个真实开源仓库 PR）。

### 3.3 从单 Kernel 到推理系统优化的延伸（受控篇幅）
- 多算子调度与反馈闭环：`KernelEvolve`、`KernelAgent`、`QiMeng-KernelAgent`（`PlanDSL` + 形式化性能分析器）、`KernelOPT`（dispatch-aware 搜索）、`KForge`/`Auto-KForge`、`AutoProfiler`（`Less Is More`，紧预算下学习“测什么”）。
- 专用推理引擎生成：`μSmith` / `EngineTailor`（2026.11）绕过通用框架抽象层，为目标模型与硬件生成端到端最小完整推理引擎。延伸后新增**跨算子组合正确性、显存规划与 CUDA Graph 兼容、端到端吞吐保真**三类验证挑战。

---

## 4. 板块 C：可靠性验证、Kernel Contract 与形式化验证路线厘清

### 4.1 Kernel Contract（算子契约）的四个维度（将在 Ch07 展开）
仅仅写一个参考 PyTorch 函数不足以定义 GPU Kernel 的正确性，生产级验证必须显式定义 **Kernel Contract**：
1. **输入合法域（Preconditions / Valid Domain）**：支持的 shape 范围（含非整除、零维、素数维度）、stride/连续性/内存对齐要求、dtype 组合与特殊浮点值处理（NaN/Inf/次正规数）。
2. **数值契约（Numerical Specification）**：相对/绝对误差界（`rtol`/`atol`/ULP）、精度累积语义（如 FP16 输入是否要求 FP32 累加）、非确定性归约的允许误差包络。
3. **状态与内存副作用（State & Side-Effect Contract）**：不得修改只读输入张量、不得读写越界或依赖历史显存残留、不得留下未同步的异步 stream 工作、不得非法修改全局 CUDA/PyTorch 状态（如 RNG 状态、默认 stream 或全局 TF32 flag）、显存峰值上限与 CUDA Graph 可捕获性。
4. **并发与终止保证**：无数据竞争（DRF）、无屏障分歧与死锁、必然终止。

### 4.2 形式化验证基础概念与 2026 五大路线清晰区分（避免混淆）

面向零 Lean/SMT/PL 背景读者，核心基石为 **规约（Spec）— SMT 求解器（Z3/CVC5）— 符号执行与循环不变量 — 定理证明器（Lean 4 / Rocq / F*）— 可信计算基（TCB）— 翻译验证 vs 验证编译器**（详见 Ch09 Part A）。

下表严格区分容易混淆的 2026 五大主流工具/框架路线（并补充 `VeriTile` 与 `RESOLVE`）：

| 工具/系统 | 核心定位（一句话区分） | 验证对象层级 | 底层引擎 | 关键技术路线（绝不混为一谈） |
|---|---|---|---|---|
| **Lachesis** (`2611.04447`) | **PTX 形式化语义底座** | PTX | Lean 4 | 约 1,900 行 Lean 4 机械化 PTX 操作语义（内存一致性、acquire-release、同步、控制流），经硬件测试校准，作为底层语义基础 |
| **TensorLean** (`2612.05654`) | **生产级 PTX 端到端自动验证器** | PTX | Lean 4 + SMT | 在形式化 PTX 语义上构造**符号 happens-before 图** + 半环 tile 循环不变量推断 + **实数重写 + 归纳舍入误差界**，验证 FlashAttention/DeepGEMM/Liger Kernel |
| **KCert** (`2612.18795`) | **验证优化编译器（事前按构造保证）** | MLIR → MLIR | **Rocq** (原 Coq) | 不事后验证自由代码，而是用 Rocq 预先证明 96 个 MLIR 优化 pass，Agent 只搜索 pass 调度，**毫秒级**静态检查适用性 |
| **LARK** (`2611.02028`) | **Agent 协同分段证明框架** | CUDA / PTX / HIP ↔ PyTorch | **Lean 4** + LLM Agent | 预验证算子级 Lean 语义；Agent 先做程序切分（Lean 验证切分等价），再逐段生成 Lean 4 等价证明（精确算术） |
| **Racer** (`2610.28429`) | **符号等价性缺陷挖掘器（Bug Hunting）** | PTX | 符号执行 + 精确算术 | 非定理证明器；用符号输入（含符号未初始化内存）、shape 缩减、lockstep CTA 调度器与指令习语模板+精确数值反驳专门抓漏网 bug |
| **VeriTile** (`2612.23724`) | **Triton 嵌入 Lean 的 Agent 证明器** | **Triton** | Lean + `TileProver` Agent | 将 Triton 直接嵌入 Lean 形式化语义，用模块化重写规则与 LLM 证明搜索验证 518 个 `VeriTileBench` 任务 |
| **RESOLVE** (`2610.05683`) | **测试 + 归约 + 证明三段式验证器** | 语言无关（CUTLASS/Triton/Gluon） | 二进制插桩 + Agent 归约 + **F*/Pulse** | ① 插桩扰动时序测竞态 → ② Agent 做保位级输出的并发归约 → ③ 在 F*/Pulse 中做实数域证明 |

---

## 5. 板块 D：性能测量、多维泛化与实验统计纪律

- **可信计时**：warmup、全设备同步 CUDA Event 计时、L2 Cache Flush（含 `zero_()` 脏行副作用讨论）、时钟频率锁定（原生 Linux 优先于 WSL2）、多次采样与分位数/非参数统计检验（Ch10）。
- **三类泛化对象解耦**（详见 [04_research_opportunities.md](./04_research_opportunities.md#二三类泛化对象的实验设计解耦)）：严格区分 **Kernel 本身泛化** vs **Agent 优化策略泛化** vs **验证与评测方法泛化**。
- **实验统计学与防泄露红线（Ch11 新增核心）**：
  1. **防数据泄露（Data Leakage）**：隐藏 OOD 测试集（held-out test set）在搜索循环结束前**绝对不可向 Agent 或搜索器返回任何分数、报错或诊断信息**；搜索与调参只允许使用 train/dev split。
  2. **防选择偏差（Selection Bias）**：在数百个候选中按带噪声计时选出 Top-1 时，会因“赢家诅咒（Winner's Curse）”高估真实 speedup；必须用独立隔离复测集（re-evaluation）重新测量并报告置信区间。
  3. **显著性与方差控制**：小幅 speedup（如 3%–8%）必须做交错 A/B 测量（interleaved measurement）与配对统计检验（如 Wilcoxon signed-rank / bootstrap CI），杜绝单次跑分下结论。

---

## 6. 覆盖度自检

1. **尚未逐行精读正文/源码的 2026 下半年新论文**：`TensorLean` (`2612.05654`)、`Lachesis` (`2611.04447`)、`KCert` (`2612.18795`)、`LARK` (`2611.02028`)、`Racer` (`2610.28429`)、`VeriTile` (`2612.23724`)、`RESOLVE` (`2610.05683`)、`KernelQuest` (`2611.38125`)、`KernelMutate` (`2611.15441`)、`AutoProfiler` (`2610.36576`)、`KForge` (`2606.02963`)、`Beyond Speedups`（arXiv ID 待核实）目前基于一手摘要与检索结果建档，细节仍标 `（待核实）`，须在对应章节撰写或实验复现前下载原文/仓库逐行核对。
2. **开源代码精确 commit hash**：`SWE-agent/mini-swe-agent` 与 `SWE-agent/SWE-agent` 已核实真实文件路径与核心函数名，精确 release tag / commit SHA 待本地 `git clone` 后补录，绝不编造。
3. **RTX 5070 Ti（消费级 Blackwell）实机工具链行为**：`compute-sanitizer`、NCU 权限、锁频能力在原生 Linux vs WSL2 下的实际表现待进入实验阶段后实测记录。
