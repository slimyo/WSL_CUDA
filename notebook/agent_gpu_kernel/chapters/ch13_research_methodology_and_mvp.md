# 第 13 章：科研问题重评估、防泄露实验基建与两周最小验证计划

> **写作位次**：第 13 篇（第五阶段收官：科研实践与实验方法论）
> **全书收口**：综合 Ch01–Ch12 全部知识与一手文献，重新冷静审视 4 个**待验证科研假设（Pending Hypotheses）**，明确保留“若证伪或撞车则坚决止损”的科研纪律，并为 **2 × RTX 5070 Ti（2 × 16 GB）** 给出一份可执行、无数据泄露的 **两周最小验证计划（2-Week MVP Plan）**。
> **证据标签**：`[论文方法]`、`[作者报告]`、`[第三方复现]`、`[本项目实测]`、`[教学示例]`、`[研究推断]`、`[待核实]`。

---

## 1. 本章解决什么问题

读完 12 章技术内容后，做研究最容易犯的错误不是“懂的不够多”，而是**在没有做完撞车查重、没有搭好防泄露基建、没有定死 Go/No-Go 止损线之前，就一头扎进写代码，干了两个月才发现基线没打过或者早已被 2026 年底的新论文做过**。

**本章解决的核心问题**：
1. 结合 Ch01–Ch12 全书视野，用统一的 11 维严格清单重新审视 4 个待验证科研假设（不预设任何假设一定能发论文）；
2. 固化面向 **2 × RTX 5070 Ti（16 GB）** 的防泄露、等预算（Equal-Budget）实验规范；
3. 交付一份精确到天的 **两周最小验证计划（2-Week MVP Plan）**，用最低沉没成本完成“强基线复现 → 核心假设证伪/证实 → Go/No-Go 决策”。

---

## 2. 四项待验证科研假设的全书级重评估

> **科研纪律声明**：以下 4 项均为**待验证假设**。在完成对应高重叠论文原文精读与 MVP 探针之前，**不强行推荐其中任何一项作为最终论文选题**；若触碰 No-Go 条件，立即止损。

### 假设 H1：在线搜索循环中的预算感知分层验证调度（面向契约与并发缺陷）
- **已有研究与最接近工作**：`KernelMutate` (`2611.15441`)、`Measuring the Checker` (`2609.22220`)、`KernelBench-Verified` (`2607.16241`)、`KernelQuest` (`2611.38125`)、`cuFuzz` (`2026.03`)。
- **支持创新性的证据**：`[研究推断]` 现有变异测试与 `compute-sanitizer` 均偏离线重审计；在线进化搜索中，固定总墙钟预算下如何动态平衡“更多候选探索”与“昂贵深度检查（sanitizer/多分布契约）的触发时机”，直接影响端到端搜索效率与最终产物可靠性。
- **否定创新性的反证**：① `KernelMutate` 已直接对比 source-guided 与 independent testing 的成本-覆盖率权衡，若其已覆盖在线分层策略则差异化极弱；② 极简强启发式（“仅对每次刷新当前最优 speedup 的候选触发全量 `compute-sanitizer` + 深度对拍”）可能已接近帕累托最优。
- **当前仍未解决的问题**：尚缺少在真实多轮搜索轨迹上，把“极简启发式”与“风险感知动态分层调度”放在严格 Equal-Budget 下做系统消融的实证数据。
- **可证伪的研究假设**：在固定总 GPU 墙钟预算下，基于静态/契约风险动态决定 L2/L3 验证升级的调度策略，相比“每轮全检”和“仅对刷新最优解触发 L3 的极简启发式”，能否在保持最终产物真值缺陷率不升高的前提下，显著提升有效探索吞吐或最终达标性能？
- **最小验证实验**：在 12–15 个算子（含 RMSNorm、Softmax、LayerNorm、归约、小 GEMM）上先离线缓存一套真实 Agent 搜索候选池（含真值全量 sanitizer 与多分布标签），零额外 API 费用复放对比各调度策略。
- **强基线**：① 普通 `allclose`；② `KernelBench-Verified` 四分布对拍；③ **极简强启发式（刷新最优才跑 L3）**；④ `KernelMutate` source-guided 思路。
- **资源结构（定性）**：完全适配 2×RTX 5070 Ti（不需大显存/集群）；离线候选池复放阶段几乎零 API 消耗。
- **消融设计**：移除静态风险评分 / 改变 L3 触发阈值 / 跨 CUDA 与 Triton 两种 DSL 检验泛化（对象 C）。
- **主要评价指标**：真值缺陷漏检率（FNR）、验证耗时占总预算比、等预算下最终有效 $\text{fast}_{1.0}$ 与 Geomean Speedup。
- **Go/No-Go 条件**：精读 `KernelMutate` 全文确认无实质撞车，且离线复放明确证明显著优于“极简强启发式” → **Go**；否则将其直接沉淀为工程组件，**No-Go**。

---

### 假设 H2：多 Shape 覆盖与分派鲁棒性感知的推理时进化 Harness
- **已有研究与最接近工作**：`KForge`/`Auto-KForge` (`2606.02963`)、`Beyond Speedups` (`2026.12`)、`KernelOPT` (`2609.30059`)、`FastKernels` (`2605.23215`)、`Atrex-Bench` (`2607.14541`)、`ShinkaEvolve` (`ICLR 2026`)。
- **支持创新性的证据**：`[研究推断]` 固定单 shape 优化的过拟合问题普遍存在；在严格防泄露的 Train/Dev/Held-out Test 框架下，如何用极少开发锚点引导 Agent 产出高 `Coverage@1.0` 且与轻量 dispatch/autotune 解耦的通用 kernel，切中生产痛点。
- **否定创新性的反证**：① 与 `KernelOPT`（dispatch-aware）和 `Beyond Speedups`/`Auto-KForge`（Coverage）存在中到高度潜在重叠；② 仅靠“强 Prompt 要求边界保护 + `triton.autotune`”可能已解决大部分简单算子的 OOD 崩溃；③ 同型号 2×5070 Ti 无法验证跨 SM 架构泛化。
- **当前仍未解决的问题**：极少锚点集合的自适应挑选策略，以及在严格防泄露盲测下对比“强 Prompt + Autotune”的真实净增益尚待检验。
- **可证伪的研究假设**：在严格留出的 Held-out OOD shape（素数、极端长宽比、非连续 stride）上，基于边界锚点选择 + 最坏情况退化约束 + 分派解耦的进化目标，在等预算下能否统计显著地优于“单 shape 进化 + 强 Prompt”与“均匀多 shape 均值进化”？
- **最小验证实验**：10 个核心算子（RMSNorm/Softmax/RoPE/SwiGLU/GEMM 等），严格划分 3–4 个开发锚点与 12+ 个 Held-out OOD shape。
- **强基线**：`torch.compile`、Triton `autotune`、单 shape 进化 + 强泛化 Prompt、均匀多 shape 均值进化。
- **资源结构（定性）**：适配 2×RTX 5070 Ti（原生 Linux 锁频优先）；需控制多锚点计时开销与 API 轮数。
- **消融设计**：去掉最坏情况惩罚 / 去掉素数边界锚点 / 对比单 kernel vs 轻量多区间 dispatch。
- **主要评价指标**：Held-out `R_ood`、`Coverage@1.0`、OOD Geomean & P10 Speedup、Generalization Gap $\Delta_{\text{gen}}$、Bootstrap 95% CI。
- **Go/No-Go 条件**：精读 `KernelOPT`、`KForge`/`Beyond Speedups` 确认差异化，且 MVP 证明“强 Prompt + Triton autotune”在 OOD 上仍有显著退化、所提方法带来 CI 不跨零的显著改善 → **Go**；否则 **No-Go**。

---

### 假设 H3：局部 Kernel Speedup 向推理子图/端到端迁移的失真归因与代理评测
- **已有研究与最接近工作**：`FastKernels` (`2605.23215`)、`SWE-Kernel-Bench` (`2612.21630`)、`μSmith / EngineTailor` (`2611.37129`)。
- **支持创新性的证据**：孤立微基准与真实推理存在系统断层（CUDA Graph 兼容、显存挤占、组合失效），构建低成本系统上下文代理评测可提前拦截纸面优化。
- **否定创新性的反证**：16 GB 显存只能跑 1.5B–7B 小模型，缺乏 70B+ 多卡 TP 调度复杂性，外部有效性受限；框架接入工程成本偏高。
- **当前仍未解决的问题**：在小模型单卡尺度下，孤立微基准与端到端 decode TPOT 的失真程度是否足够显著。
- **可证伪的研究假设**：在单卡 3B–7B 可控 decode 引擎中，加入 CUDA Graph 捕获测试 + 显存红线 + 迷你 Block 组合对拍作为代理指标，能否显著提升候选排序与真实端到端 TPOT 排序的 Spearman 秩相关性 $\rho$？
- **最小验证实验**：搭建精简可控的 2 层/完整 3B decode 测试台，对 15–20 个已有 RMSNorm/Attention/MLP 候选实测孤立耗时 vs 代理得分 vs 端到端 TPOT。
- **强基线**：孤立微基准排序（`KernelBench` 风格）vs 真实端到端压测（真值）。
- **资源结构（定性）**：16 GB 显存可跑 3B–7B 量化/FP16 推理，API 消耗低，主要消耗工程集成时间。
- **消融设计**：逐项移除 CUDA Graph 检查 / 显存惩罚 / 迷你 Block 组合，观察 Spearman $\rho$ 变化。
- **主要评价指标**：Spearman 秩相关系数 $\rho$、Top-3 候选命中端到端真值最优的比例、端到端集成失效率。
- **Go/No-Go 条件**：先做纯诊断测量——若在 3B–7B 真实 decode 上孤立排序与端到端排序确有明显失真（如 $\rho < 0.6$ 或集成失效明显）→ **Go**；若高度单调一致则 **No-Go**。

---

### 假设 H4：动态搜索与形式化验证（TensorLean/Faial/Racer）的终态协同
- **已有研究与最接近工作**：`TensorLean` (`2612.05654`)、`Lachesis` (`2611.04447`)、`KCert` (`2612.18795`)、`LARK` (`2611.02028`)、`Racer` (`2610.28429`)、`VeriTile` (`2612.23724`)、`RESOLVE` (`2610.05683`)。
- **支持创新性的证据**：把动态漏斗末端 Top-K 接入现有形式化工具并利用 `REFUTED` 反例指导 Agent 修复，兼具自由搜索上限与数学高可信度。
- **否定创新性的反证**：零 Lean 4/SMT 基础起步门槛极高；野生 Agent 生成的 PTX 缺少人工 assertion hints，极易大面积触发 `UNKNOWN` 超时；专业形式化大组已在密集推进同类方向。
- **当前仍未解决的问题**：现有开源形式化工具在**未经大量人工补写 hints** 的 Agent 生成野生 kernel 上的真实自动化通过率未知。
- **可证伪的研究假设**：对通过 L3 `compute-sanitizer` 的 Agent 生成 Top-K kernel，运行现有开源形式化工具（探针 `TensorLean` / `Faial`）能否以可接受的自动化率捕获动态漏检缺陷并驱动修复？
- **最小验证实验（纯探针）**：clone `TensorLean` 与 `Faial`，在 10 个 Agent 生成的野生 RMSNorm/Softmax/小 GEMM 候选上实测自动化通过率、耗时与 `UNKNOWN` 比例。
- **强基线**：Ch07–Ch08 完整动态漏斗 + `compute-sanitizer` 修复闭环。
- **资源结构（定性）**：主要消耗 CPU 核数、系统 RAM（Lean 4/SMT 求解）与前期工具链学习人力时间。
- **消融设计**：对比无形式化门控 vs 仅 `Faial` DRF 预检 vs `TensorLean` 终态门控（严格保留 `UNKNOWN` 三态不误杀）。
- **主要评价指标**：自动化判定率（非 `UNKNOWN` 比例）、额外捕获的动态漏检 bug 数、反例驱动修复成功率、额外总耗时占比。
- **Go/No-Go 条件**：2 周探针内无需手工逐题重写大量 hints 即可在 ≥ 5 个野生候选上产出有效 `VERIFIED`/`REFUTED` 结果 → **Go**；否则 **坚决 No-Go**。

---

## 3. 面向 2 × RTX 5070 Ti（2 × 16 GB）的两周最小验证计划（2-Week MVP Plan）

本计划不急于发明复杂新算法，而是用 **14 天** 先把“可信、防泄露、可复现的最小底座”立起来，并完成对首选假设（推荐先测 H1 或 H2，可并行对 H4 做 1 天环境探针）的硬性 Go/No-Go 证伪。

| 天数 | 阶段目标 | 具体动作与双卡分工 | 交付与验收标准 |
|---|---|---|---|
| **Day 1–2** | 硬件环境核验与防泄露基建启动 | 在远程原生 Linux 上核实 2×RTX 5070 Ti 驱动、CUDA/Triton、`compute-sanitizer` 行为、`nvidia-smi --lock-gpu-clocks` 权限与 NCU 可用性（写入 `UNVERIFIED.md` 消项）；搭建 Ch02 独立 `spawn` 子进程执行器与 SQLite `ArtifactStore`。 | 故意运行 1 个越界崩溃 kernel 和 1 个死循环 kernel，主控进程零污染、100% 强杀回收显存。 |
| **Day 3–4** | 落地 Ch07–Ch08–Ch10 可信评测管线 | 实现 RMSNorm + Softmax 的完整 Kernel Contract（4 分布 + 素数 shape + 非连续 stride + `NaN` 投毒 + 只读检查）；跑通 Ch08 的 4 个红队作弊回归样本；实现 GPU 1 交错 A/B + 256 MB L2 Flush + Bootstrap CI 计时脚本。 | 红队作弊样本 100% 拦截；合法 PyTorch/`torch.compile` 基准 0 误杀；连续 3 次复测中位耗时波动 < 2%。 |
| **Day 5–6** | 高重叠先驱论文全文精读与查重 | 精读 `KernelMutate` (`2611.15441`)、`KernelOPT` (`2609.30059`)、`KForge` (`2606.02963`) 与 `Beyond Speedups` 原文，精确标出与假设 H1/H2 的重合点与空白点；同时决定 MVP 主攻 H1 还是 H2。 | 输出 1 页纸“差异化边界核查表”，确认非重复造轮子。 |
| **Day 7–9** | 复现极简强基线与缓存诊断数据 | 在 10 个核心算子子集上运行 Ch03–Ch04 最小 Agent（GPU 0 初筛 + GPU 1 Dev 独立复测），记录统一 Budget Ledger（tokens + GPU 时间），同步跑完强基线（PyTorch Eager TF32、`torch.compile`、Triton `autotune`、单 shape 进化）。 | 得到无水分的 Baseline Leaderboard，并确认是否存在真实的漏检问题（H1）或 OOD 退化问题（H2）。 |
| **Day 10–12** | 运行最小假设 MVP 对照实验 | 仅在 Train/Dev Split 上实现并运行所选假设的最小原型，与极简强基线做严格 **Equal-Budget** 对照；完成后**冻结全部代码与超参**，在严格留出的 Held-out OOD Test Set 上执行一次性盲测。 | 产出包含点估计、95% Bootstrap CI、失败案例解剖与 Budget 账单的对照表。 |
| **Day 13–14** | 统计复盘与硬性 Go/No-Go 决策 | 对照预先写死的 Go/No-Go 门槛做冷酷复盘：① 若过线 → 扩展算子集（40+ 算子）、跨 DSL（CUDA/Triton/TileLang）与完整消融；② 若未过线 → 定位根因，果断切换备选假设或将底座沉淀为开源工程作品集。 | 形成书面 Go/No-Go 决策备忘录，杜绝盲目沉没成本。 |

---

## 4. Takeaways

- **先查重、再立防泄露底座、再跑极简强基线、最后才写新方法**：这是个人在 2 × RTX 5070 Ti 上避免白干两个月的最高效科研节律。
- **严格守住 Train / Dev / Held-out Test 单向防火墙与 Equal-Budget 账本**，是论文与面试经得起顶级专家追问的唯一护身符。
- **敢于 No-Go 也是科研能力**：如果极简启发式已经打平复杂算法，果断将其沉淀为开源工程资产并转向真问题，远胜于硬凑伪创新。
