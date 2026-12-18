# 逐章自主审核与修订日志（REVIEW_LOG）

本文件记录每章完成后的 12 项自主审核检查结果、发现的问题以及具体修订动作。

## Ch01 初始审核记录（待第六阶段统一终审）
- **状态**：正文已完成，格式与数值复算通过基础扫描。
- **待第六阶段统一修订项**：
  1. 核验 `mini-swe-agent` 与 `SWE-agent` 精确 release tag 或标注原因；
  2. 统一全书 GPU 架构示例说明（Ch01 示例中使用了 `sm_89` 并加注 Blackwell 架构待核实，终审时统一对 RTX 5070 Ti 的架构说明口径）；
  3. 核对与 Ch02–Ch13 连续 RMSNorm 案例的函数签名及 `AgentState` 接口一致性。

## Ch02 自主审核记录
- **审核结果**：通过（14 节完整，5,188 中文字，禁用空话 0 命中）。
- **核查要点**：`spawn` vs `fork` CUDA 冲突、`os.killpg` 进程组回收、预热一次性子进程池摊销模型、SQLite WAL + 内容寻址去重逻辑自洽；`SWE-agent`/`OpenHands`/`robust-kbench` 源码路径已核实，commit SHA 诚实标为 `[待核实]`。

## Ch03 自主审核记录
- **审核结果**：通过（14 节完整，4,766 中文字，禁用空话 0 命中）。
- **核查要点**：覆盖 7 大模块接口、$\text{fast}_p$ 与短路门控公式、三代 9 个 Benchmark 横向对比表、`KernelBench` `src/eval.py` 真实函数签名与执行链、以及 RMSNorm + Softmax 连续闭环推演。

## Ch07 / Ch08 / Ch10 自主审核记录（第二阶段）
- **Ch07**：通过（14 节完整，禁用空话 0 命中）。覆盖 Kernel Contract 四维、Higham 浮点误差界与手算示例、`compute-sanitizer` 四件套盲区、Property-Based & Mutation Testing（`KernelMutate` / `Measuring the Checker`）、分层漏斗数学推导与 RMSNorm 4 缺陷揪出推演。
- **Ch08**：通过（14 节完整，禁用空话 0 命中）。完成 Sakana / `KernelBench-Verified` / `KernelQuest` 双源复盘、$1-(1-\text{FPR})^{N_0}$ 放大推导、五大攻击面与进程级物理隔离独立验证器架构、4 个 RMSNorm 红队回归样例。
- **Ch10**：通过（14 节完整，禁用空话 0 命中）。核实 `triton-lang/triton` `python/triton/testing.py` 与 `third_party/nvidia/backend/driver.py` 源码机制，推导几何平均 vs 算术平均悖论、加权总耗时与 Bootstrap CI，明确微基准与端到端适用边界。

## Ch04 / Ch11 自主审核记录（第三阶段）
- **Ch04**：通过（14 节完整，禁用空话 0 命中）。覆盖等预算下 6 种搜索范式对比、Best-of-N/UCT（含 Hoeffding 来源与手算数值示例）/帕累托支配/新颖性过滤数学推导、岛屿进化代码骨架以及与 TVM/Ansor/Triton autotune 的解耦。
- **Ch11**：通过（14 节完整，禁用空话 0 命中）。完整解耦三类泛化对象的 11 维实验要素，推导 Generalization Gap、Coverage@τ 与 Winner's Curse 选择偏差（$N=100, \sigma=3\% \implies +7.5\%$ 虚假加速），落实 Train/Dev/Held-out 单向防火墙。

## Ch09-A / Ch09-B / Ch05 / Ch06 自主审核记录（第四阶段）
- **Ch09-A**：通过（禁用空话 0 命中）。零 PL/SMT/Lean 前置假设覆盖 10 大基础概念、RMSNorm 平方和 4 条 Hoare 证明义务完整手算推导、三态输出铁律（`VERIFIED`/`REFUTED`/`UNKNOWN`）。
- **Ch09-B**：通过（禁用空话 0 命中）。深度拆解 TensorLean 七问与 TCB，完整横向对比 9 大系统（GPUVerify/Faial/Lachesis/TensorLean/KCert/Racer/LARK/VeriTile/RESOLVE），诚实将未本地验证的 `.lean` 精确路径标为 `[待核实]`。
- **Ch05**：通过（禁用空话 0 命中）。推导 Roofline/SOL 下界并手算 RMSNorm vs GEMM，覆盖 `CudaForge`/`KEET`/`AutoProfiler`/`QiMeng-KernelAgent` 及零 NCU 替代方案，客观给出科研撞车警示。
- **Ch06**：通过（禁用空话 0 命中）。完整推导 PPO 截断目标、GRPO 组相对优势（含 4 候选 RMSNorm 手算示例）、多轮 Credit Assignment 与观测 token 掩码，明确 2×RTX 5070 Ti 下的训练边界。

## Ch12 / Ch13 与第六阶段全书终审记录
- **Ch12**：通过（禁用空话 0 命中）。精准延续 RMSNorm 回装 Transformer Block 案例，准确引用 FastKernels L3 组合 26/71 (37%) 失效与 SWE-Kernel-Bench 92% vs 58% 事实，控制篇幅并提出单机 16 GB 可落地的 3 项系统上下文代理检查。
- **Ch13**：通过（禁用空话 0 命中）。按 11 维严格重评估 H1–H4 四项待验证假设，保持不确定性诚实（允许 No-Go），提供针对 2×RTX 5070 Ti 的 14 天两周 MVP 计划。
- **第六阶段全书统一修订**：
  1. 统一 Ch01 证据标签口径与全书一致（`[论文方法]` / `[作者报告]` / `[第三方复现]` / `[本项目实测]` / `[教学示例]` / `[研究推断]` / `[待核实]`）；
  2. 补齐 `appendix/` 四份辅助索引（`glossary.md`、`formulas_and_metrics.md`、`opensource_code_index.md`、`interview_index.md`）；
  3. 同步更新 `README.md`、`PROGRESS.md` 与 `UNVERIFIED.md`，全书所有相对链接、LaTeX 公式定界符、Mermaid 代码块与禁用空话均通过自动化脚本验收。
