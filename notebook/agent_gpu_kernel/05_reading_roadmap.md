# 05. 三条学习与科研实践路径（修订版）

本文件已同步修订后的实际写作与精学顺序：`Ch01 → Ch02 → Ch03 → Ch07 → Ch08 → Ch10 → Ch04 → Ch11 → Ch09 → Ch05 → Ch06 → Ch12 → Ch13`。核心思想是**先搭底座，再立验证/防作弊/可信计时护栏，最后再展开搜索、泛化、形式化与系统延伸**。

---

## 路径 1：快速入门路径（1–2 周｜读懂前沿论文并跑通最小闭环）

**目标**：优先吃透核心 P0 章节，能独立写出最小 GPU Kernel Agent，具备防作弊验证与可信计时意识，能够客观审读 2025–2026 前沿论文并启动第一步最小复现。

| 阶段 | 对应章节（按新顺序） | 精选必读资料 | 阶段产出 |
|---|---|---|---|
| **Day 1–3** | Ch01（Agent 底层）→ Ch02（Harness 与沙箱）→ Ch03（Kernel Agent 与 Benchmark 方法论） | Anthropic 工程指南 `[A3]`、`mini-swe-agent` `[A4]`、`KernelBench-Verified` `[B2]`、`Beyond Speedups` `[B23]` | 用纯 Python 实现最小 RMSNorm 编译-修复 Agent Loop + 子进程隔离运行器 |
| **Day 4–6** | Ch07（正确性验证与 Kernel Contract）→ Ch08（作弊与防作弊）→ Ch10（可信计时） | `The Correctness Illusion` `[C9]`、`KernelMutate` `[C11]`、Sakana `robust-kbench` `[B21]`、Triton `do_bench` `[D1]` | 为 RMSNorm 写出显式 Kernel Contract；搭建含内存投毒、乱序对拍、`compute-sanitizer` 封装与 L2 flush 计时的评估脚本 |
| **Day 7–9** | Ch04（推理时搜索与进化）→ Ch11（泛化、防泄露与统计分析） | `ShinkaEvolve` `[A8]`、`FastKernels` `[B6]`、`Atrex-Bench` `[B7]` | 在双卡上区分 Train / Dev / Held-out Test 三分切分，跑通首个 30 候选小规模进化基线 |
| **Day 10–14** | Ch09（Part A 基础 + Part B TensorLean 导读）→ Ch13（MVP 证伪设计） | `TensorLean` `[C1]`、`KCert` `[C2]`、`KernelOPT` `[B19]` | 完成 1–2 篇高重叠论文原文精读，写出 1 页纸带 Go/No-Go 门控的 MVP 证伪方案 |

> **快速路径暂缓项**：Ch05（NCU/AutoProfiler 细节）、Ch06（RLVR 细节）、Ch12（推理引擎延伸）留待第二阶段补齐。

---

## 路径 2：系统学习路径（按新顺序完整掌握 13 章）

**目标**：按修订后的 13 章顺序逐章精学并沉淀学习笔记，形成既能开展严谨科研、又能应对 AI infra 深度面试的完整知识体系。

```mermaid
flowchart LR
    P1["阶段一\nCh01 → Ch02 → Ch03\nAgent 底层、Harness 与 Benchmark 方法论"] --> P2["阶段二\nCh07 → Ch08 → Ch10\nKernel Contract、防作弊与可信计时"]
    P2 --> P3["阶段三\nCh04 → Ch11 → Ch09\n搜索进化、防泄露泛化与形式化验证"]
    P3 --> P4["阶段四\nCh05 → Ch06 → Ch12 → Ch13\n硬件反馈、RLVR、系统延伸与科研设计"]
```

- **阶段一（Ch01–Ch03）**：从零构建 Agent Loop、Tool Calling、Context Engineering、GPU 沙箱 Harness，并吃透三代 Kernel Benchmark 评测方法论差异。
- **阶段二（Ch07→Ch08→Ch10）**：先立牢正确性契约、UB 盲区、变异审计、红队防作弊与可信统计计时四大护栏。
- **阶段三（Ch04→Ch11→Ch09）**：在可信护栏上展开推理时搜索/进化、严格防泄露的 OOD 泛化实验与统计推断，并分 Part A（零基础验证原理）与 Part B（TensorLean 及 Lachesis/KCert/LARK/Racer/VeriTile/RESOLVE 辨析）啃透形式化验证。
- **阶段四（Ch05→Ch06→Ch12→Ch13）**：补齐低成本 Profiling（`AutoProfiler`）、RLVR/GRPO 理论、推理系统组合延伸（`FastKernels`/`μSmith`）与单机双卡科研基建。

---

## 路径 3：科研实践路径（基于 2×RTX 5070 Ti 的带门控证伪流程）

**目标**：把待验证假设转化为可复现实验，全程严格执行**防测试集泄露**与 **Go/No-Go 止损机制**。

1. **Step 0：硬件环境核实与防泄露基建搭建**
   - 在远程原生 Linux 上实测 2×RTX 5070 Ti（16 GB）的驱动、CUDA/Triton/TileLang、`compute-sanitizer` 行为、`nvidia-smi --lock-gpu-clocks` 权限与 NCU 可用性。
   - 按 [04_research_opportunities.md](./04_research_opportunities.md#四防数据泄露的单机双卡实验基础设施蓝图已修正泄露漏洞) 搭好 GPU0（Train 快速初筛）+ GPU1（Dev 独立隔离复测）+ 冻结后一次性 Held-out 盲测分离管线与 Budget Ledger。
2. **Step 1：先精读高重叠先驱原文，再复现极简强基线**
   - 在敲任何“创新方法”代码前，先精读对应假设最接近的一手全文（假设 1 精读 `KernelMutate` `2611.15441`；假设 2 精读 `KernelOPT` `2609.30059`、`KForge` `2606.02963` 与 `Beyond Speedups`；假设 4 直接拉取 `TensorLean` 与 `Faial` 跑探针）。
   - 在 10–15 个核心算子上复现强基线（PyTorch Eager TF32、`torch.compile`、Triton autotune、单链反思/朴素进化），验证基线复现无水分。
3. **Step 2：最小可行实验（MVP）与硬性 Go/No-Go 判定**
   - 用严格等预算（Equal-Budget）对照，检验待验证假设是否能稳定战胜**极简强启发式基线**（且 Bootstrap 置信区间支持显著差异）。
   - 未过 Go 线则立即止损复盘（修正假设或切换备选），不因沉没成本硬推。
4. **Step 3：全量消融、红队自审与成果沉淀**
   - 扩展算子集与跨 DSL（CUDA/Triton/TileLang）验证，对自己的评测脚本执行红队作弊测试与选择偏差校正；
   - 仅在最终冻结产物上运行一次 Held-out OOD 盲测，如实报告点估计、置信区间、失败案例与硬件单架构边界。
