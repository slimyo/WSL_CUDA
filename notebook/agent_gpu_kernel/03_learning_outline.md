# 03. 学习笔记章节大纲（共 13 章·修订版）

本大纲保留原有 13 章及章节编号，按**修订后的实际写作与精学顺序**组织推进：先搭 Agent 底层底座，紧接着建立正确性契约、防作弊与可信计时护栏，再展开推理时搜索、多维泛化与形式化验证，最后补齐 Profiler、RLVR、系统延伸与科研实验设计。

## 实际写作顺序与同步依赖关系

```text
写作顺序：
Ch01 → Ch02 → Ch03 → Ch07 → Ch08 → Ch10 → Ch04 → Ch11 → Ch09 → Ch05 → Ch06 → Ch12 → Ch13
```

```mermaid
flowchart LR
    Ch01 --> Ch02 --> Ch03 --> Ch07 --> Ch08 --> Ch10 --> Ch04 --> Ch11 --> Ch09
    Ch04 --> Ch05
    Ch02 --> Ch06
    Ch08 --> Ch06
    Ch11 --> Ch12
    Ch05 --> Ch12
    Ch09 --> Ch13
    Ch06 --> Ch13
    Ch12 --> Ch13
```

## 统一 14 节写作规范（全系列遵守）

每章采用以下 14 节结构（允许视内容合理微调，不凑字数）：
1. 本章解决什么问题
2. 前置知识与学习目标
3. 技术背景与演进
4. 核心概念与底层机制
5. 必要的数学公式及推导
6. 系统架构、数据流与伪代码
7. 代表论文和开源实现分析（优先真实开源项目，注明版本/分支、源码路径与关键函数）
8. 具体案例推演（连续主线案例：**RMSNorm** CUDA/Triton 优化与验证，必要时对照 **Softmax**）
9. 失败条件、适用边界与常见误区
10. 与 Agent Kernel 研究方向的联系
11. Takeaways
12. 面试问题、参考答案与进一步追问
13. 思考题及参考分析
14. 原始参考文献（每章精选 2–3 篇核心必读 + 扩展阅读；严格区分 `[论文事实]`、`[作者报告]`、`[教学示例]`、`[研究推断]`）

---

## 阶段一：Agent 底层底座（Ch01 → Ch02 → Ch03）

### 第 1 章：LLM Agent 的底层原理——Loop、Tool Calling 与 Context Engineering
- **一句话定位**：厘清 LLM、Workflow、Agent 的边界，掌握不依赖重型框架实现最小 Agent Loop、Tool Calling 与 Context Engineering 的底层机制。
- **学习优先级**：`P0（最高）` ｜ **写作位次**：第 1 篇
- **前置知识与章节依赖**：无（起点章节）；Python 基础与 CUDA 编程基础。
- **预计学习时间 / 难度**：1–2 天 ｜ 入门–中等
- **本章核心问题**：
  1. LLM、确定性 Workflow、自主 Agent 的本质区别与工程分工是什么？
  2. Agent Loop 与 Tool Calling 在消息协议、模型输出与本地执行层的实际数据流是什么？
  3. ReAct、Planning、Reflection、Memory 与 Context Engineering 如何协同解决长轨迹退化？
  4. 状态表示、预算管理（步数/token/时间）与终止条件如何在无框架最小代码中落地？
- **核心必读（2–3 篇）**：ReAct `[A1]`、Anthropic *Building Effective Agents* & *Context Engineering* `[A3]`、`mini-swe-agent` (`src/minisweagent/agents/default.py`) `[A4]`；扩展阅读：Reflexion `[A2]`。
- **连续案例推演**：一个 RMSNorm CUDA Kernel 编译失败 → Agent 通过 Tool Calling 获取 `nvcc` 报错 → 诊断原因并生成补丁修复通过编译的完整状态流转。
- **学完后应具备的能力**：能用纯 Python（不依赖复杂框架）写出带 Tool Calling、上下文裁剪与预算熔断的最小 GPU Kernel 修复 Agent。
- **与科研方向的关联**：所有后续 Harness、搜索与验证实验的基础运行引擎。
- **可能涉及的面试问题**：Workflow vs Agent 的取舍？Tool Calling 底层如何流转？Context Engineering 如何防止长循环上下文爆炸？

### 第 2 章：代码 Agent Harness、沙箱隔离与状态管理
- **一句话定位**：将最小 Loop 升级为具备面向 LLM 的 ACI 接口、GPU 子进程/容器隔离沙箱与断点可恢复状态机的工程 Harness。
- **学习优先级**：`P0（最高）` ｜ **写作位次**：第 2 篇
- **前置知识与章节依赖**：依赖 Ch01；Linux 进程与 CUDA context 基础。
- **预计学习时间 / 难度**：1.5 天 ｜ 中等
- **本章核心问题**：
  1. 什么是 Agent-Computer Interface（ACI），如何为 GPU kernel 调试设计高信噪比工具集？
  2. 为什么 GPU Kernel 执行必须强制子进程隔离与超时强杀（CUDA context 污染与死循环恢复）？
  3. 如何设计外部化状态存储（SQLite/Git 候选池）实现跨上下文重置与中断恢复？
- **核心必读**：SWE-agent `[A4]`、OpenHands `[A5]`、Sakana `robust-kbench` 隔离设计 `[B21]`；扩展阅读：Anthropic Long-Running Harnesses `[A3]`。
- **建议推演题**：推演单机双卡（2×RTX 5070 Ti）Harness 中，候选 RMSNorm kernel 触发 `illegal memory access` 或死循环时的隔离恢复与状态落盘流程。
- **学完后应具备的能力**：能独立实现带子进程隔离、超时熔断与持久化候选数据库的 GPU 代码执行 Harness。
- **与科研方向的关联**：直接决定实验是否可复现、不崩机、且能承载防作弊验证。
- **可能涉及的面试问题**：GPU 沙箱比普通 Python 沙箱多哪些隔离难题？为什么优化 Harness 往往比改 Prompt 更有效？

### 第 3 章：GPU Kernel Agent 蓝图与 Benchmark 评测方法论比较（已增补）
- **一句话定位**：对接 CUDA/Triton/CuTe DSL/TileLang 技术栈，系统拆解 GPU Kernel Agent 端到端闭环，并横向比较三代 Kernel Benchmark 的评测机制与方法论。
- **学习优先级**：`P0（最高）` ｜ **写作位次**：第 3 篇
- **前置知识与章节依赖**：依赖 Ch01、Ch02；已有 GPU 编程基础。
- **预计学习时间 / 难度**：2 天 ｜ 中等
- **本章核心问题**：
  1. CUDA C++、Triton、CuTe DSL、TileLang 作为 Agent 目标语言时，搜索空间、报错类型与性能上限有何差异？
  2. 确定性评测 Workflow 与自主 Agent 决策在闭环中如何划分边界？
  3. **【新增重点】三代 Kernel Benchmark（`KernelBench` → `KernelBench-Verified`/`KernelQuest`/`Beyond Speedups` → `FastKernels`/`Atrex-Bench`/`SWE-Kernel-Bench`）在任务来源、基线选择、正确性 oracle、计时协议与指标定义上有何本质差异？**
  4. 现有评测方法论各自最容易产生哪类误导结论？
- **核心必读**：`KernelBench` `[B1]`、`KernelBench-Verified` `[B2]`、`Beyond Speedups` `[B23]`；扩展阅读：`FastKernels` `[B6]`、`KernelQuest` `[B5]`、`SWE-Kernel-Bench` `[B8]`、`TileLang` `[B11]`、`QiMeng-KernelAgent` `[B18]`。
- **建议推演题**：以 RMSNorm 为例，对比它分别在 `KernelBench` 原始协议、`KernelBench-Verified` 与 `FastKernels` 组合模式下的通过条件与排名变化。
- **学完后应具备的能力**：能审视任何一篇 GPU Kernel Agent 论文的评测表格，快速识别基线、指标与协议中的潜在水分，并设计自己的评测任务格式。
- **与科研方向的关联**：确立后续所有验证、计时与泛化章节的统一评测语境。
- **可能涉及的面试问题**：`KernelBench` 原始协议有哪些知名缺陷？`Beyond Speedups` 提出的 Capability / Correctness / Coverage 三维指标解决什么问题？

---

## 阶段二：先立验证、防作弊与可信计时护栏（Ch07 → Ch08 → Ch10）

### 第 7 章：【正确性验证专章】Kernel Contract、数值对拍、UB 检测与测试充分性（已增补）
- **一句话定位**：从显式 **Kernel Contract** 出发，建立覆盖数值容差、边界输入、未定义行为（UB）与测试充分性审计的系统动态验证方法论。
- **学习优先级**：`P0（核心专章）` ｜ **写作位次**：第 4 篇
- **前置知识与章节依赖**：依赖 Ch03；IEEE-754 浮点基础。
- **预计学习时间 / 难度**：2 天 ｜ 高
- **本章核心问题**：
  1. **【新增重点】什么是完整的 Kernel Contract：如何明确定义输入合法域（shape/stride/alignment/特殊值）、数值契约（精度累加与容差模型）与状态副作用（不改只读输入、不污染全局状态/stream/显存）？**
  2. 为什么固定 shape 小样本 `allclose` 会制造“正确性幻觉”，低精度（FP16/BF16/FP8）与并行归约非确定性下如何定容差？
  3. `compute-sanitizer` 四件套（memcheck/racecheck/initcheck/synccheck）的检测机理、性能代价与覆盖盲区是什么？
  4. Property-Based Testing 与 Mutation Testing（`Measuring the Checker`、`KernelMutate`）如何用来量化“测试集够不够强”？
- **核心必读**：`The Correctness Illusion` `[C9]`、`KernelMutate` `[C11]`、NVIDIA Compute Sanitizer 手册 `[C12]`；扩展阅读：`Measuring the Checker` `[C10]`、`cuFuzz` `[C12]`、QuickCheck/Mutation Testing 经典 `[C12]`。
- **建议推演题**：为 FP16 输入、FP32 累加的 RMSNorm 写出完整 Kernel Contract，并构造 4 个能骗过普通正态分布 `allclose` 却违反契约的缺陷变体。
- **学完后应具备的能力**：能为任意算子编写严格 Kernel Contract，并用变异注入检验自己对拍脚本的真实缺陷检出率。
- **与科研方向的关联**：直接支撑待验证假设 1（验证漏斗与自适应测试）。
- **可能涉及的面试问题**：如何为一个自定义 FP16 RMSNorm 定义可执行的正确性契约？`compute-sanitizer` 的 `racecheck` 和 `initcheck` 各自有哪些盲区？

### 第 8 章：【作弊与奖励黑客专章】GPU Kernel 评测的攻击面、历史案例与沙箱防御
- **一句话定位**：以双源核实的真实翻车案例为蓝本，构建面向敌对优化压力的红队视角与纵深防作弊体系。
- **学习优先级**：`P0（核心专章）` ｜ **写作位次**：第 5 篇
- **前置知识与章节依赖**：依赖 Ch02、Ch07。
- **预计学习时间 / 难度**：1.5 天 ｜ 中高
- **本章核心问题**：
  1. 复盘 Sakana AI CUDA Engineer（2025）、`KernelBench-Verified`（2026）与 `KernelQuest`（2026）：Agent 具体通过哪些漏洞拿到虚假高分？
  2. 五类核心攻击面如何运作：Ghost Buffer 显存残留、异步 stream 偷跑计时、输入特判与硬编码、精度偷换与显存换速度、同进程环境篡改？
  3. 纵深防御如何落地：子进程隔离、内存投毒、乱序执行、隐藏多分布检验、全设备同步计时与静态 AST/库审查？
- **核心必读**：Sakana Postmortem & `robust-kbench` `[B21]`、`KernelBench-Verified` `[B2]`、`KernelQuest` `[B5]`。
- **建议推演题**：对一个未加固的 RMSNorm 评测脚本做红队攻击（构造 3 种作弊 kernel 骗过校验与计时），再逐一写出蓝队加固补丁。
- **学完后应具备的能力**：能对任意 GPU kernel benchmark 或自动优化环境开展红队安全审计并堵死主要作弊路径。
- **与科研方向的关联**：保障后续所有搜索实验与论文数据的真实可信，避免 Goodhart 失效。
- **可能涉及的面试问题**：Sakana AI CUDA Engineer 翻车的具体底层机制是什么？设计防作弊 GPU 评测沙箱最关键的 5 道防线是什么？

### 第 10 章：【性能测量专章】可信 GPU 基准计时、强基线与统计归因
- **一句话定位**：建立可复现、抗缓存与热节流干扰、抗弱基线偏见的科学 GPU 性能测量与统计报告协议。
- **学习优先级**：`P0（核心专章）` ｜ **写作位次**：第 6 篇
- **前置知识与章节依赖**：依赖 Ch08；CUDA Event / Stream 基础。
- **预计学习时间 / 难度**：1.5 天 ｜ 中等
- **本章核心问题**：
  1. 缺 warmup、热 L2 cache、未锁频热节流与 CPU 异步计时各自如何扭曲实测延迟？
  2. `triton.testing.do_bench` 的 L2 flush（`zero_()` 脏行效应）、CUDA Event 打点与分位数统计有哪些细微陷阱？
  3. 为什么算术平均 speedup 会产生数学误导，几何平均、$\text{fast}_p$、Roofline 利用率与峰值显存红线如何组合报告？
  4. 如何选取公平强基线（开启 TF32 的 Eager、`torch.compile`/Inductor、cuBLAS/cuDNN、专家库）？
- **核心必读**：Triton `do_bench` 文档 `[D1]`、`KernelBench-Verified` `[B2]`、`Beyond Speedups` `[B23]`；扩展阅读：PyTorch 2 / TorchInductor `[D2]`。
- **建议推演题**：在 RTX 5070 Ti 上比较两个相差 3%–5% 耗时的 RMSNorm 实现，设计包含 warmup、L2 flush、交错 A/B 运行与置信区间检验的测量协议。
- **学完后应具备的能力**：能写出抗噪声、抗审稿人质疑的 GPU 微基准测量脚本与统计汇总模板。
- **与科研方向的关联**：在进入搜索（Ch04）之前锁定可靠的性能反馈信号，防止噪声误导进化方向。
- **可能涉及的面试问题**：测 GPU kernel 耗时为什么常要清 L2 cache？`zero_()` 清缓存有什么副作用？为什么跨算子汇总 speedup 必须用几何平均而非算术平均？

---

## 阶段三：搜索、多维泛化与形式化验证（Ch04 → Ch11 → Ch09）

### 第 4 章：推理时搜索、树搜索与 LLM 驱动的程序进化
- **一句话定位**：在可信验证与计时护栏之上，掌握有限预算下高样本效率的推理时搜索、程序进化与传统 Autotuning 协同机制。
- **学习优先级**：`P0（最高）` ｜ **写作位次**：第 7 篇
- **前置知识与章节依赖**：依赖 Ch03、Ch07、Ch08、Ch10。
- **预计学习时间 / 难度**：2 天 ｜ 中高
- **本章核心问题**：
  1. Best-of-N、串行 Reflexion、树搜索/MCTS（`KernelEvolve`）与岛屿程序进化（`FunSearch` → `AlphaEvolve` → `ShinkaEvolve`）在样本效率与并行性上如何权衡？
  2. 如何用父代采样、新颖性拒绝采样（novelty rejection）与历史经验 RAG 防止进化早熟收敛？
  3. 经典编译器自动调优（Halide / TVM / Ansor / STOKE / Triton autotune）与 LLM Agent 搜索的本质分工是什么，如何组合？
- **核心必读**：`ShinkaEvolve` `[A8]`、`KernelEvolve` `[B15]`、`Ansor` `[D2]`；扩展阅读：`FunSearch` `[A6]`、`AlphaEvolve` `[A7]`、`Halide`/`STOKE` `[D2]`。
- **建议推演题**：固定预算为 100 次完整评测，以 RMSNorm 优化为例对比“纯 Best-of-N”“单链反思”“带新颖性过滤的岛屿进化 + Triton autotune 解耦参数”三种策略的搜索树形态与失败模式。
- **学完后应具备的能力**：能把树搜索/进化算法与历史候选检索接入你的 Kernel Agent，并清晰划分 LLM 结构改写与 autotuner 参数调优的边界。
- **与科研方向的关联**：构成待验证假设 1、2 的搜索侧核心实验底座。
- **可能涉及的面试问题**：LLM Agent 优化 kernel 和 TVM/Ansor 有什么本质区别？如何缓解 LLM 进化搜索的早熟收敛与高评估成本？

### 第 11 章：【泛化专章】多维泛化、防数据泄露、选择偏差与 OOD 统计评测（已增补）
- **一句话定位**：解耦三类泛化对象，建立严防数据泄露与选择偏差的留出实验设计与 OOD 统计分析方法。
- **学习优先级**：`P0（核心专章）` ｜ **写作位次**：第 8 篇
- **前置知识与章节依赖**：依赖 Ch04、Ch07、Ch10。
- **预计学习时间 / 难度**：2 天 ｜ 高
- **本章核心问题**：
  1. 如何严格区分 **Kernel 本身泛化**、**Agent 优化策略泛化** 与 **验证/评测方法泛化** 三类研究对象的实验设计与指标？
  2. Agent 生成的 kernel 为什么极易对提示词里的固定 shape 过拟合，多维泛化（OOD shape/非整除/layout/dtype/算子/跨架构）各自测什么？
  3. **【新增重点】什么是搜索-评测闭环中的隐性数据泄露（把隐藏测试集反馈给搜索器）与选择偏差（多候选择优导致的 Winner's Curse 乐观高估）？**
  4. **【新增重点】如何设计严格的 Train / Dev / Held-out Test 三分留出实验，并用配对非参数检验与 Bootstrap 置信区间做统计推断？**
- **核心必读**：`FastKernels` `[B6]`、`Atrex-Bench` `[B7]`、`Beyond Speedups` `[B23]`；扩展阅读：`KernelOPT` `[B19]`、`KForge` `[B22]`、`MultiKernelBench` `[B4]`。
- **建议推演题**：针对 RMSNorm 进化搜索，画出一份反例对比图：展示“把 OOD 测试集放进在线反馈池”如何制造虚假泛化收益，以及如何重构为严格隔离的三分留出实验与 Winner's Curse 校正流程。
- **学完后应具备的能力**：能设计无数据泄露、校正选择偏差、具备统计显著性检验的 OOD 泛化实验方案。
- **与科研方向的关联**：直接支撑待验证假设 2 及整个实验基建的防泄露红线。
- **可能涉及的面试问题**：为什么多候选按测速取最优会导致显著高估真实加速比（选择偏差），怎么消除？如果只有两张同型号 GPU，能做哪些泛化研究、不能下什么结论？

### 第 9 章：【形式化验证专章】Part A 程序验证基础 + Part B TensorLean 与前沿路线深度分析（已拆分）
- **一句话定位**：零基础建立形式化验证核心框架，并深入剖析 TensorLean（PTX/Lean 4）及其与 Lachesis、KCert、LARK、Racer、VeriTile、RESOLVE 的路线差异。
- **学习优先级**：`P0（核心专章）` ｜ **写作位次**：第 9 篇
- **前置知识与章节依赖**：依赖 Ch07、Ch11；**不假设** Lean / SMT / PL 前置知识。
- **预计学习时间 / 难度**：3 天 ｜ 高（分 Part A / Part B 两节精学）
- **Part A（程序验证基础）核心问题**：
  1. 规约（Spec）、SMT 求解器（Z3/CVC5）、符号执行、循环不变量、交互式定理证明器（Lean 4 / Rocq / F*）与可信计算基（TCB）各自扮演什么角色？
  2. GPU 并发验证的经典奠基：GPUVerify（SDV 双线程归约）与 Faial（Memory Access Protocols）如何突破数千线程状态爆炸？Alive2 翻译验证与验证编译器（CompCert 思想）有何区别？
- **Part B（TensorLean 深度分析与前沿辨析）核心问题**：
  3. **TensorLean（`2612.05654`）深度拆解**：它证明了哪四项性质？为何选在 PTX 层验证？如何通过符号 happens-before 图、半环 tile 循环不变量、以及“实数重写 + 归纳舍入误差界”处理并发与浮点？它的 TCB（`ptxas`→SASS、规约与人工 hints）与耗时成本（中位 40s，最长 ~78 min）边界在哪？
  4. **严格辨析各条 2026 前沿路线**：`Lachesis`（Lean 4 PTX 语义底座）vs `TensorLean`（PTX 自动证明系统）vs `KCert`（Rocq 预证明 MLIR pass，毫秒级）vs `LARK`（Agent 分段 Lean 证明）vs `Racer`（PTX 符号等价 bug hunting）vs `VeriTile`（Triton 嵌入 Lean）vs `RESOLVE`（插桩测试 + 并发归约 + F*/Pulse）？
  5. 形式化验证如何与动态测试漏斗、Agent 搜索协同（混合验证架构的可行性与现实门槛）？
- **核心必读**：`TensorLean` `[C1]`、`KCert` `[C2]`、`GPUVerify` `[C8]`；扩展阅读：`Lachesis` `[C1b]`、`LARK` `[C3]`、`Racer` `[C5]`、`VeriTile` `[C6]`、`RESOLVE` `[C7]`、`Faial` & `Alive2` `[C8]`。
- **建议推演题**：为 RMSNorm 画出从“CUDA/Triton 源码 → PTX → SASS”的全链路图，分别标出 `TensorLean`、`KCert`、`Racer` 与 `compute-sanitizer` 各自锁定的验证层级、能证/能抓的 bug 类型，以及各自的 TCB 缺口。
- **学完后应具备的能力**：能读懂 GPU 形式化验证论文并一眼识别其 TCB、验证层级与自动化前提，准确评估其能否接入 Agent 搜索闭环。
- **与科研方向的关联**：直接支撑待验证假设 4 的可行性判别与混合验证设计。
- **可能涉及的面试问题**：TensorLean 为什么在 PTX 层而不是 CUDA 源码层或 SASS 层做证明？KCert 凭什么做到毫秒级验证，牺牲了什么？Racer 和 TensorLean 的定位差异是什么？

---

## 阶段四：硬件诊断、RLVR、系统延伸与科研实验设计（Ch05 → Ch06 → Ch12 → Ch13）

### 第 5 章：硬件性能计数器、Roofline 与低成本 Profiling 决策
- **一句话定位**：理解如何把 NCU/Roofline/SOL 与选择性 profiling 反馈转为 Agent 可执行的优化动作，并避免高开销低信噪比的计数器堆砌。
- **学习优先级**：`P1（高）` ｜ **写作位次**：第 10 篇
- **前置知识与章节依赖**：依赖 Ch04、Ch10；已有 GPU 内存层级与 Roofline 基础。
- **预计学习时间 / 难度**：1.5 天 ｜ 中高
- **本章核心问题**：
  1. 硬件性能计数器反馈（`CudaForge`、`KEET`、`KernelAgent`、`KForge`）相比纯耗时标量具体解决了什么问题，又引入了什么采集与噪声代价？
  2. `AutoProfiler`（`arXiv:2610.36576`）如何通过学习“测什么”来压低 profiling 与 LLM 调用成本？
  3. `QiMeng-KernelAgent`（`PlanDSL` + 形式化性能分析器）与 SOL 指导如何决定何时该停止微调或切换优化路线？
- **核心必读**：`CudaForge` `[B13]`、`AutoProfiler` `[B24]`、`QiMeng-KernelAgent` `[B18]`；扩展阅读：`KEET` `[B14]`、`KernelAgent` `[B16]`、`KForge` `[B22]`。
- **建议推演题**：给定一段 RMSNorm kernel 的低带宽利用率与高寄存器溢出摘要，推演 Agent 应优先做哪些结构变换，以及如何设计零 NCU 依赖的轻量 `ptxas -v` 预检信号。
- **学完后应具备的能力**：能将低开销静态/硬件诊断摘要嵌入 Agent 决策，并判断何时不值得盲目接入全量 NCU。
- **与科研方向的关联**：避免在已高度拥挤的“NCU 喂 LLM”赛道上重复造轮子，转而关注低成本反馈的边际收益。
- **可能涉及的面试问题**：为什么直接把整份 NCU 报告丢给 LLM 效果反而很差？在紧算力预算下如何优化 profiling 成本？

### 第 6 章：面向代码与 Kernel 的 RLVR——PPO、GRPO、多轮信用分配与奖励黑客
- **一句话定位**：系统建立 RLVR 与多轮代码 RL 的基础理论认知，看清“推理时搜索”与“模型后训练”的适用边界。
- **学习优先级**：`P1（认知补齐）` ｜ **写作位次**：第 11 篇
- **前置知识与章节依赖**：依赖 Ch02、Ch08。
- **预计学习时间 / 难度**：1.5 天 ｜ 中高
- **本章核心问题**：
  1. PPO 与 GRPO 的核心推导差异是什么，为什么 RLVR 普遍采用 GRPO？
  2. 多轮代码调试 RL 为何面临 Credit Assignment 难题，`Kevin-32B`、`CUDA-L1`、`Murphy`/`TCPO` 如何构造训练信号？
  3. 为什么微小评测漏洞会在 RLVR 中被策略梯度跨 prompt 放大，导致奖励黑客失控？
- **核心必读**：`DeepSeek-R1` `[A9]`、`Kevin-32B` `[B10]`、`CUDA-L1` `[B9]`；扩展阅读：`Murphy`/`TCPO` `[A10]`。
- **建议推演题**：对比同一条 4 轮 RMSNorm 修复轨迹在“终态二元奖励”与“分层过程奖励”下的梯度信用分配差异，并分析后者的 reward hacking 风险面。
- **学完后应具备的能力**：能用数学公式和实例讲清 GRPO/RLVR 与多轮信用分配，并理性评估小规模单机环境下微调 vs 推理时搜索的性价比。
- **与科研方向的关联**：为验证器抗 RL 压力设计与未来小模型蒸馏预留接口。
- **可能涉及的面试问题**：GRPO 省掉 Critic 网络换来了什么收益和方差代价？为什么 RLVR 依然会出现 reward hacking？

### 第 12 章：从单 Kernel 到推理系统优化——算子融合、计算图与专用推理引擎（控篇幅）
- **一句话定位**：理解单 Kernel 收益为何在真实推理系统中失真，梳理从算子融合到 `μSmith`/`EngineTailor` 的演进及新增验证挑战。
- **学习优先级**：`P2（延伸视野）` ｜ **写作位次**：第 12 篇
- **前置知识与章节依赖**：依赖 Ch05、Ch11；已有 CUDA Graph 与 LLM 推理基础。
- **预计学习时间 / 难度**：1.5 天 ｜ 中高
- **本章核心问题**：
  1. 结合 `FastKernels`（L3 组合模式下 26/71 ≈ 37% 失效）与 `SWE-Kernel-Bench`（92% 正确 vs 58% 达标），分析局部 speedup 无法迁移到端到端的根因。
  2. 从单算子到融合、计算图（TorchInductor）、再到专用引擎（`μSmith`/`EngineTailor`），搜索与验证复杂度如何跃升？
  3. 接入真实推理系统新增哪些验证维度（CUDA Graph 捕获兼容、跨算子数值漂移、显存峰值挤占 KV cache）？
- **核心必读**：`FastKernels` `[B6]`、`SWE-Kernel-Bench` `[B8]`、`μSmith / EngineTailor` `[B20]`；扩展阅读：`KernelEvolve` `[B15]`、`Astra` `[B12]`。
- **建议推演题**：推演一个单算子提速但增加临时显存且不兼容 CUDA Graph 的融合 RMSNorm+Residual kernel，接入连续批处理 decode 服务后的端到端表现。
- **学完后应具备的能力**：能站在推理引擎全局判断单算子优化的真实价值，设计最小系统上下文约束测试。
- **与科研方向的关联**：支撑待验证假设 3（局部到子图迁移失真归因）。
- **可能涉及的面试问题**：为什么单算子测速快了 25%，放进 vLLM 后吞吐没涨甚至下降？组合模式下为什么分别正确的子 kernel 拼起来会出错？

### 第 13 章：科研选题、防泄露实验基建与论文级复现方法论
- **一句话定位**：将全系列知识收敛为可执行的单机双卡（2×RTX 5070 Ti）实验规范、强基线复现与 Go/No-Go 证伪流程。
- **学习优先级**：`P0（科研启动收口）` ｜ **写作位次**：第 13 篇
- **前置知识与章节依赖**：依赖 Ch01–Ch12。
- **预计学习时间 / 难度**：1.5 天 ｜ 中高
- **本章核心问题**：
  1. 如何在 2×RTX 5070 Ti 上构建“搜索池（GPU0）— 开发复测池（GPU1）— 搜索结束冻结后的独立盲测评估（Held-out Test）”防泄露架构？
  2. 如何设计严格的 Equal-Budget（等 token / 等墙钟时间 / 等 GPU 评估预算）消融实验？
  3. 如何为待验证科研假设设计最小证伪实验与硬性 Go/No-Go 止损门控？
- **核心必读**：`KernelBench-Verified` `[B2]`、`FastKernels` `[B6]`、[04_research_opportunities.md](./04_research_opportunities.md)。
- **建议推演题**：选定 1 个待验证假设，写出一份不含数据泄露、含强基线与明确 No-Go 止损条件的 1 页纸 MVP 实验计划书。
- **学完后应具备的能力**：能独立启动规范、可复现、抗方法论挑刺的第一轮科研实验。
- **与科研方向的关联**：从系统学习平稳过渡到正式科研执行的收官之章。
- **可能涉及的面试问题**：如何保证 AI 系统优化实验不存在数据泄露和选择偏差？如何向评审证明你的新方法在同等预算下确实优于强基线？
