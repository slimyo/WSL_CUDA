# CuTe 学习计划：DSL → C++ CuTe → CUTLASS → 项目实战（5-6 周）

> 定位：ROUTE.md **M6（Kernel 实现路线）** 的纵深支线学习计划。
> 主线理论（M0-M2）已完成或进行中、triton/ 系列已学的前提下，用 5-6 周把
> CuTe 两条线（Python DSL + C++）学到 L2-L3，并落进 P2/P3 项目。
> 相关文件：[cute_dsl/00_README.md](cute_dsl/00_README.md) ·
> [cutlass_cute/00_README.md](cutlass_cute/00_README.md) ·
> [projects/P0_overview.md](projects/P0_overview.md)

---

## 0. 这条路为什么值得 5-6 周（动机确认，先读）

1. **面试**：ROUTE.md 白板题 7（"选 Triton 还是 CUTLASS"）、14 章 §5 自测题都要求
   能讲清 CuTe layout 和 CUTLASS 分层——🟡L2 是底线，做过项目可到 L3。
2. **源码精读的前置**：FlashInfer / vLLM kernel 层 / FA3-FA4 全是 CuTe 语言，
   不学就看不懂 source_reading/03。
3. **生态趋势**：18 章 §5.1——CuTe DSL 是 NVIDIA 官方推的新一代 kernel 开发方式
   （FA4 用它写），会它 = 简历差异化。

**前置检查（开始前自测）**：
- [ ] triton/ 01-03 已学（会写 fused softmax、matmul）——CuTe 的 tile 思维对照它学最快
- [ ] tensor_cores_intro.md 已读（知道 fragment/mma.sync 是什么）
- [ ] bank_conflict_learning.md 已读（swizzle 章节的动机）
- [ ] P1 Profiling 训练馆进行中或已完成（所有 kernel 验收都要 ncu 证据）

不满足前三条：先补，本计划等得起。

## 1. 总览图与里程碑

```
周 1   [Phase A] CuTe DSL 地基: 01-03 篇          里程碑: layout 手算全对
周 2   [Phase A] CuTe DSL 实战: 04-05 篇          里程碑: axpby/RMSNorm 跑通并达标
周 3   [Phase A] CuTe DSL 目标: 06-08 篇 + 练习    里程碑: flash 骨架能默写结构
周 4   [Phase B] C++ CuTe: 01-02 篇              里程碑: tutorial 跑通 + CuTe HGEMM ≥60% cuBLAS
周 5   [Phase C] CUTLASS 分层: 03 篇 → P2 Step 4  里程碑: CUTLASS GEMM + epilogue 数据进 P2 报告
周 6   [Phase D] 收口: 04 篇 → P3 复述 + 自检清单  里程碑: 白板自检清单 7/7
```

与 P0 时间线的关系：**本计划整体嵌进 P0 的"周 2-4 P2"和"周 4-6 P3"之间**——
Phase C 就是 P2 Step 4 的展开，Phase D 与 P3 并行。若 P0 总时间紧张，
优先级：**Phase B/C（C++ + CUTLASS，直接服务 P2）> Phase A 的 01-03 > 其余**。

## 2. 每周计划

### 周 1 · CuTe DSL 地基（cute_dsl 01-03 篇）

| 天 | 任务 | 产出 |
|---|------|------|
| 1 | 装环境（`pip install nvidia-cutlass-dsl`）；01 篇通读 + 所有代码跑一遍 | 环境 OK |
| 2 | 01 篇 layout 手算练习；10 篇练习 1 | 手算 vs 代码验证一致 |
| 3 | 02 篇 tensor/slicing；练习 2-3 | local_tile 切片偏移全对 |
| 4 | 03 篇 atom 概念；对照 tensor_cores_intro 复习 fragment | 能讲 atom 是什么 |
| 5 | 复盘：默写 Layout=(Shape,Stride) 的定义和 composition 含义 | 一页纸笔记 |

**退出标准**：10 篇练习 1-3 全过；能口答"Layout 为什么是函数"。

### 周 2 · CuTe DSL 实战（04-05 篇）

| 天 | 任务 | 产出 |
|---|------|------|
| 1 | 04 篇向量化 kernel：axpby | 练习 4 达标（>250 GB/s） |
| 2 | 04 篇 RMSNorm；练习 5 | >200 GB/s |
| 3 | 05 篇 tiled GEMM 通读；远程 5070 Ti 上实跑 | 结构能默画 |
| 4 | 05 篇 double buffering 精读；对照 hgemm_optimization.md | 能讲软流水原理 |
| 5 | 复盘 + 补欠账 | — |

**退出标准**：练习 4-5 达标；能讲 double buffering 为什么隐藏延迟。
**远程 5070 Ti 预案**：05 篇 GEMM 在远程实跑（blackwell_geforce/dense_gemm.py 跑通）；
本机 2060 上只做"读 + 概念理解"。

### 周 3 · CuTe DSL 目标篇（06-08 篇 + 练习收口）

| 天 | 任务 | 产出 |
|---|------|------|
| 1-2 | 06 篇 flash attention：对照 triton 04 篇逐段比对 | 结构对照表 |
| 3 | 07 篇 autotune/AOT + 08 篇调试；练习 9-10 | 会 autotune GEMM |
| 4 | 10 篇练习 6-8（GEMM 相关）补做 | 练习 6-8 过 |
| 5 | 09 篇框架集成（快读）；DSL 系列复盘 | — |

**退出标准**：能默写 flash attention 的分块结构（Q tile 外循环、K/V tile 内循环、
两轮 gemm 夹 online softmax）；练习完成 ≥8/12。
**远程 5070 Ti 预案**：06 篇在远程跑 ampere/flash_attention_v2.py（mma.sync 版）；
tcgen05 版 fmha 只读思路。

### 周 4 · C++ CuTe（cutlass_cute 01-02 篇）——本计划主战场

| 天 | 任务 | 产出 |
|---|------|------|
| 1 | 01 篇：layout_playground.cu 把所有片段 print 一遍 | host 端全跑通 |
| 2 | 02 篇 §1-3：tiled_copy.cu + tiled_copy_if.cu 跑通改造 | 练习 1 过 |
| 3 | 02 篇 §4：sgemm_1.cu → sgemm_2.cu 精读，画与 P2 v2/v4 对应图 | 对应图 |
| 4 | 02 篇 §5：写 CuTe HGEMM（SM80 mma.sync atom，m16n8k16） | 正确性 PASS |
| 5 | ncu 对比 CuTe HGEMM vs P2 v4 vs cuBLAS；sgemm_sm80 可跑 | ncu 截图 + 一句话差异 |

**退出标准**：02 篇练习 3-5 全过（CuTe HGEMM ≥60% cuBLAS，有 ncu 证据）。

### 周 5 · CUTLASS 分层（03 篇 → 并进 P2 Step 4-5）

| 天 | 任务 | 产出 |
|---|------|------|
| 1 | 03 篇 §1-2 五层拆解；读 `media/docs/efficient_gemm.md` 分层图 | 五层图能默画 |
| 2 | 实例化 sm_120 device GEMM；换 3 组 tile 出 GFLOPS 表 | 练习 1-2 数据 |
| 3 | 换 LinearCombinationRelu epilogue；量化融合收益 | 练习 3 数据 |
| 4 | 3.x collective 只读（hopper/ + 51_hopper_gett）；画 producer/consumer 图 | 练习 4 图 |
| 5 | 全部数据写进 P2 实验报告；完成 P2 Step 5 三方对比 | P2 报告成型 |

**退出标准**：P2 项目交付（含 CUTLASS 路线）；口述题录音 2 分钟不打磕绊。

### 周 6 · 收口（04 篇 + P3 并行）

| 天 | 任务 | 产出 |
|---|------|------|
| 1 | 04 篇双语对照表过一遍；默写 DSL→C++ 翻译 5 条 | 对照表进速查 |
| 2-3 | 用 CuTe 语言复述 P3 flash kernel（三种语言对照讲） | 一页对照讲稿 |
| 4 | 04 篇 §5 白板自检清单逐条过 | 7/7 |
| 5 | 机动：补欠账 / 读 FlashInfer 一个 kernel（三问法） | 源码笔记一则 |

**退出标准**：自检清单 7/7；能把"同一个 flash 用 Triton/CuTe DSL/C++ CuTe 三种语言
讲结构"讲通。

## 3. 每日节奏模板（每天 2-3h）

```
30min  读当天章节 + 跑/抄代码
60min  动手：练习或 tutorial 改造（卡 40 分钟就查官方示例，不硬憋）
30min  ncu/验证 + 记录数据到项目报告（P0 铁律：证据链逐版本留存）
15min  写三行日记：今天卡在哪 / 哪个概念通了 / 明天第一件事
```

## 4. 风险与调整

| 风险 | 预案 |
|------|------|
| 远程 5070 Ti 环境没装好/连不上 | 先确认 `CUTE_DSL_ARCH=sm_120`、nvcc 支持 sm_120；本机 2060 仍可跑 01-04 篇 |
| CUTLASS 编译慢、模板报错离谱 | P2 常见坑已记：对照 `tools/library` 已知组合；报错先看 tile 三元组是否匹配架构 |
| 6GB 显存 OOM（本机 2060） | 矩阵规模按 P0 建议减半，不影响学习目的；远程 16GB 基本无此问题 |
| 时间不够 | 砍周 3 的 09 篇和周 6 的源码选读；**周 4-5（C++ + CUTLASS + P2）不许砍** |
| 学完就忘 | 99_interview_cheatsheet.md 增补 CuTe 条目；面试前刷 04 篇 §5 清单 |

## 5. 完成后的能力声明（简历/自述可用）

> "掌握 CuTe 的 Layout 抽象（Python DSL 与 C++ 双语）：手算 layout 代数、
> 用 TiledCopy/TiledMMA 写过 sm_120 (Blackwell GeForce) tensor-core GEMM（达 cuBLAS xx%）、
> 能按五层拆解 CUTLASS GEMM 并替换 epilogue 做融合、
> 能从 CuTe 视角解读 FlashInfer/vLLM 的 attention kernel 源码。"

对应的 ROUTE.md 能力项：M6 的 🟡（CuTe layout / epilogue fusion / 选型论证）
全部做实，其中 GEMM 部分到 🔴L3。
