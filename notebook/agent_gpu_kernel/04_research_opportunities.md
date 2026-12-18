# 04. 待验证科研假设分析与防泄露实验基建（修订版）

本文把全部科研候选明确界定为**待验证假设（Pending Hypotheses）**。修订说明：
- 已删除缺乏实证支撑的主观打分（如 `4.5/5`）、确定性资源/费用/周期估计（改为定性资源瓶颈结构与待实测项），以及一切论文发表前景预测；
- 已重新核实 `KernelMutate`（`arXiv:2611.15441`）与假设 1、`KForge`/`Auto-KForge`（`arXiv:2606.02963`）及 `Beyond Speedups` 与假设 2 的实质重叠；
- 已彻底修正实验基础设施架构中的**隐藏测试集泄露漏洞**（严禁 Held-out Test Set 向搜索器或 Agent 回传任何信号）。

> 标注说明：以下分析中，关于已有工作进展的客观陈述标 `[论文事实]` / `[作者报告]`；关于空白与风险的判断标 `[研究推断]`。

---

## 一、对 8 个初始科研线索的客观核查

| 线索 | 已有工作核查（2025–2026 一手文献） | 真实空白与主要风险 `[研究推断]` |
|---|---|---|
| **1. 低成本判断 Agent 生成 Kernel 是否真正正确** | `[论文事实]` `KernelBench-Verified` (`2607.16241`)、`KernelQuest` (`2611.38125`)、`The Correctness Illusion` (`2606.20128`) 揭示弱校验缺陷；`TensorLean` (`2612.05654`) 中位 40s、`KCert` (`2612.18795`) 限 96 pass 毫秒级、`RESOLVE` (`2610.05683`) 做三段式离线验证。 | 在线搜索循环中“验证精度 vs 吞吐预算”的动态权衡仍是真实问题，但需先与 `KernelMutate` 划清边界。 |
| **2. 自动生成暴露数值/边界/并发错误的测试用例** | `[论文事实]` `KernelMutate` (`2611.15441`) 已系统对比 source-guided 与 independent testing；`cuFuzz` (`2026.03`) 做 NVBit 引导 CUDA fuzzing；`GPU-Fuzz` (`2026.02`) 做张量参数约束求解。 | 单纯“根据源码常量生成边界输入”与 `KernelMutate` 存在明显重叠；真正缺口偏向**面向并发/同步/UB 的低成本定向触发输入**。 |
| **3. 有限验证预算下提高错误检测率与测试充分性** | `[论文事实]` `Measuring the Checker` (`2609.22220`) 与 `KernelMutate` (`2611.15441`) 已将变异分析引入 GPU benchmark oracle 审计。 | 离线变异审计已被占先；剩余空间在于**在线搜索过程中的验证预算动态分配策略**（何时升级到昂贵检测），且是否显著优于简单启发式有待实测验证。 |
| **4. 防止 Agent 利用评测环境获得虚假性能收益** | `[论文事实]` Sakana `robust-kbench`、`KernelBench-Verified`、`KernelQuest`（专做红队反作弊验证）已覆盖绝大多数显性攻击面。 | 属于所有实验的**必做工程底线**；作为独立研究问题，除非能构造更系统的新型攻击面或可证明隔离机制，否则创新空间偏窄。 |
| **5. 让 Agent 在优化中主动考虑未见 Shape 和工作负载** | `[论文事实]` `FastKernels` (`2605.23215`) 与 `Atrex-Bench` (`2607.14541`) 建立了 OOD 评测集；`Beyond Speedups` (`2026.12`) 与 `Auto-KForge` 聚焦 Coverage（跨 shape 鲁棒性能）；`KernelOPT` (`2609.30059`) 研究 dispatch-aware 搜索。 | 已有多个 2026 下半年工作切入该方向，**重叠风险显著高于此前预估**；必须先精读 `KernelOPT`、`KForge`/`Auto-KForge` 与 `Beyond Speedups` 原文，确认“多 shape 锚点选择 + 分派鲁棒性”是否已被解决。 |
| **6. 利用硬件性能计数器提供比时间更有效的反馈** | `[论文事实]` `CudaForge`、`KEET`、`Astra`、`KernelAgent`、`KernelEvolve`、`QiMeng-KernelAgent`、`KForge`、`AutoProfiler` (`2610.36576`) 均已深入覆盖。 | **赛道已高度拥挤**（连“学习选择测哪些计数器”都已有 `AutoProfiler`）；不建议作为主力研究方向。 |
| **7. 将形式化验证、动态测试与性能搜索结合** | `[论文事实]` `KCert` 走预证明 pass + Agent 搜索；`LARK` 与 `VeriTile` 走 Agent 构造 Lean 证明；`RESOLVE` 走测试 + 并发归约 + F*/Pulse 证明；`TensorLean` 走 PTX 离线证明。 | 思路清晰但工程与理论门槛高；关键未知数是 `TensorLean`/`VeriTile`/`Racer` 对 Agent 野生代码的真实自动化通过率，需先实测探针。 |
| **8. 判断局部 Kernel 收益能否迁移到真实推理系统** | `[论文事实]` `FastKernels` 揭露 L3 组合模式下 26/71 (37%) 胜出 kernel 失效；`SWE-Kernel-Bench` 揭露正确率 92% vs 达标 58%；`μSmith`/`EngineTailor` 尝试整引擎生成。 | 存在真实的“低成本系统上下文代理评测”需求，但受 16 GB 单卡仅能运行小模型（如 1.5B–7B）的外部有效性限制。 |

---

## 二、三类泛化对象的实验设计解耦

任何泛化实验必须先明确对象归属，避免把不同层次的结论混为一谈：

| 对比维度 | 对象 A：生成的 **Kernel 本身**泛化 | 对象 B：**Agent 优化策略**泛化 | 对象 C：**验证与评测方法**泛化 |
|---|---|---|---|
| **核心问题** | 冻结生成代码后，在未见 shape/layout/dtype 上是否仍正确且保持加速？ | 固定 Agent Harness/搜索策略，换未见算子族或新 DSL（CUDA→Triton→TileLang）能否继续高效搜出好 kernel？ | 固定验证流水线，面对未见算子、新 DSL 或未知缺陷/作弊手法时，检出率与误报率是否保持稳定？ |
| **关键变量** | Held-out OOD shape（素数、极端长宽比）、non-contiguous stride、dtype | Held-out OOD 算子族、目标 DSL 切换、固定搜索预算 | 注入的未知变异 bug、真实失败样本、红队作弊样本 |
| **强基线** | PyTorch Eager(TF32)、`torch.compile`、cuBLAS/cuDNN、带 autotune 的 Triton/CUTLASS | Best-of-N、单链 Reflexion、无反馈进化、通用 autotuner | 普通 `allclose`、`KernelBench-Verified` 协议、`KernelMutate` / `compute-sanitizer` 独立运行 |
| **核心指标** | OOD 通过率、OOD 几何平均与 P10 speedup、峰值显存比、Generalization Gap | 等预算 $\text{fast}_p$@budget、样本效率曲线 | 变异杀死率、真实 bug 召回率、误杀率、单位验证开销 |
| **2×RTX 5070 Ti 适用边界** | 可验证单架构内 Shape/Layout/Dtype 泛化；**不可**宣称跨 SM 硬件架构泛化 | 适合做跨算子与跨 DSL 策略泛化对比 | 最契合单机双卡条件，可直接构建带真值标签的受控验证基准 |

---

## 三、待验证科研假设清单（均保留为待证伪假设）

> 说明：以下 4 个假设均不预设一定成立或必然具备充分创新性；**任何一项在完成前置精读与 MVP 探针后若触碰 No-Go 条件，均应果断放弃或转向**。

### 待验证假设 1：在线搜索循环中的预算感知分层验证调度（面向并发与契约缺陷）
- **所属研究对象**：对象 C（验证与评测方法泛化）+ 对象 A
- **依赖大纲章节**：Ch02、Ch03、Ch07、Ch08、Ch10、Ch04、Ch13
- **最接近的已有工作**：`KernelMutate` (`arXiv:2611.15441`)、`Measuring the Checker` (`arXiv:2609.22220`)、`KernelBench-Verified` (`arXiv:2607.16241`)、`KernelQuest` (`arXiv:2611.38125`)、`cuFuzz` (`2026.03`)。
- **已有工作解决到了什么程度**：`[论文事实]` `KernelMutate` 已系统研究了受控故障下的验证可靠性，并**直接对比了 source-guided testing 与 independent testing 在测试成本与 witness 覆盖率之间的权衡**，指出 5-draw 常规测试会放过大量 `dtype`-only 限制和原生 FP32 失败 witness（如 548/838 CUDA 候选通过基础测试），并主张显式报告 witness domains 与 observation coverage；`KernelQuest` 已构建面向 Triton 的多检查反作弊验证器。
- **与 `KernelMutate` 的重叠核实与差异边界**：`[研究推断]` **若本假设停留在“基于源码特征生成边界输入以省测试成本”，则与 `KernelMutate` 的 source-guided testing 高度重叠，缺乏独立新意**。本假设只有在聚焦以下窄边界时才可能成立：把验证从离线审计嵌入**在线进化搜索循环**，研究**固定总时间预算下“多层级异构检测（轻量契约对拍 vs `compute-sanitizer` 并发/内存检测）的动态升级调度策略”**——即根据候选代码风险特征与当前排名，决定哪些候选值得消耗高倍减速的 `compute-sanitizer` 或多分布深检。
- **支持创新性的证据**：`[研究推断]` 在线搜索中绝大多数候选（编译错、明显算错、性能远逊当前最优）根本不值得运行 10×–50× 慢的 `compute-sanitizer`；如果静态风险评分 + 分层早停能在极小额外时间开销内拦住混入 Top-K 的真实并发/越界/契约违规 kernel，则具备清晰的系统优化价值。
- **否定创新性的反证**：① 极简单的静态规则（“只对刷新当前最优 speedup 的候选跑一次全量 `compute-sanitizer` + 多分布检验”）可能已经几乎达到帕累托最优，无需复杂调度算法；② 需精读 `KernelMutate` (`2611.15441`) 全文确认其是否已讨论并评测了在线分层触发策略。
- **可验证的研究假设**：在固定总墙钟预算下，针对在线进化搜索产生的真实 CUDA/Triton 候选池，基于候选契约风险的分层验证调度相比“每轮固定全检”与“仅终态检查”两个极端，能否在保持最终最优 kernel 正确率（以独立全量验证为真值）不下降的前提下，显著提升搜索探索的有效候选数与最终达标性能？
- **最小实验与强基线**：
  - *最小实验*：在 15–20 个算子（含 RMSNorm、Softmax、归约、GEMM、小 Attention）上收集在线搜索轨迹与真实错误/变异体库，比较不同验证预算分配策略。
  - *强基线*：① 朴素单点 `allclose`；② `KernelBench-Verified` 多分布对拍；③ **极简强启发式**（仅对每次刷新当前最优解的候选触发全量 `compute-sanitizer` + 深度对拍）；④ 复现 `KernelMutate` 核心 source-guided 思路。
- **硬件、时间与资源结构（定性）**：
  - *硬件适配*：完全适配 2×RTX 5070 Ti（不依赖大显存或集群），主要消耗 GPU0/GPU1 评测吞吐与 CPU 调度；需实测 5070 Ti 上 `compute-sanitizer` 的实际减速倍数。
  - *成本决定因素*：LLM API 调用量取决于候选搜索轨迹条数，可先用一次离线缓存的候选池做控制变量验证，大幅降低探索期 API 消耗。
- **Go/No-Go 条件**：
  - *Go*：精读 `KernelMutate` 全文确认无实质撞车，且在 MVP 中证明所提调度策略在等预算下明确优于“仅对刷新当前最优解触发全量 `compute-sanitizer`”这一极简强基线。
  - *No-Go*：若极简强基线已几乎无懈可击（漏检率与吞吐均接近上界），或与 `KernelMutate` 高度重合，则**停止将其作为研究课题**，直接作为工程组件沉淀进 Harness。
- **工程价值 vs 学术价值（分别评价）**：
  - *工程实现价值*：高；任何严肃的 Kernel Agent Harness 都需要分层验证管道与契约检查。
  - *学术研究价值*：取决于能否在“极简强基线”和 `KernelMutate` 之上证明非平凡的方法论增益（目前处于待证伪状态）。

---

### 待验证假设 2：多 Shape 覆盖与分派鲁棒性感知的推理时搜索 Harness
- **所属研究对象**：对象 A（Kernel 形状/布局泛化）+ 对象 B（Agent 搜索策略泛化）
- **依赖大纲章节**：Ch03、Ch07、Ch10、Ch04、Ch11、Ch13
- **最接近的已有工作**：`KForge` (`arXiv:2606.02963`) 及后续 `Auto-KForge`、`Beyond Speedups` (`2026.12`)、`KernelOPT` (`arXiv:2609.30059`)、`FastKernels` (`arXiv:2605.23215`)、`Atrex-Bench` (`arXiv:2607.14541`)、`ShinkaEvolve` (`ICLR 2026`)。
- **已有工作解决到了什么程度**：`[论文事实]` `FastKernels` 与 `Atrex-Bench` 建立了生产级 OOD shape 评测基准；`Beyond Speedups`（结合 `Auto-KForge` 等系统评估）已明确把 **Coverage（跨多样 shape 的鲁棒性能）** 提为与 Capability、Correctness 并列的核心评测维度；`KernelOPT` 已提出 **dispatch-aware** Agentic 搜索。
- **与 `Auto-KForge` / `Beyond Speedups` / `KernelOPT` 的重叠核实**：`[研究推断]` **该方向存在中到高度的潜在重叠**。`Beyond Speedups` 已经把多 shape Coverage 正式化为指标，`Auto-KForge` 面向多后端迭代优化，`KernelOPT` 已经把分派配置纳入搜索空间。因此，在精读这三篇全文之前，**不能假设“多 shape 进化 + 分派搜索”本身是未解空白**；需先查清它们是否解决了“如何在极少开发期锚点 shape 评测成本下，使生成 kernel 在严格留出的未知 shape 分布上避免最坏情况崩溃与性能倒退”。
- **支持创新性的证据**：`[研究推断]` 单一 tile/block 调度在跨数量级 shape（如小 batch decode vs 大 batch prefill、素数/非整除维度）上存在物理矛盾；如何在严格防泄露的 Train/Dev/Held-out Test 框架下，用极少开发锚点引导 Agent 生成边界安全且能与轻量 dispatch/autotune 协同的泛化 kernel，仍具备现实工程需求。
- **否定创新性的反证**：① 简单在 prompt 中强制要求“支持任意动态 shape、完整边界掩码，并将 tile 参数交给 `triton.autotune`”可能已经消除大部分 OOD 崩溃，从而使复杂进化目标的边际收益很小；② 精读 `KernelOPT` 与 `Auto-KForge` 后可能发现核心机制已被先行覆盖；③ 2×RTX 5070 Ti 同型号双卡无法验证跨硬件架构泛化。
- **可验证的研究假设**：在严格隔离的 Held-out OOD shape 分布上，相比“单 shape 搜索 + 通用泛化 Prompt 约束”与“Triton 原生 autotune”强基线，结合代表性开发锚点选择与最坏情况退化约束的搜索目标，能否在等评测预算下显著缩小 Train-to-OOD 的性能与正确性衰减（Generalization Gap）？
- **最小实验与强基线**：
  - *最小实验*：围绕 10–15 个 LLM 核心算子（以 RMSNorm、Softmax、LayerNorm、RoPE、GEMM、SwiGLU 为核心），严格划分开发锚点 shape 与最终冻结后盲测的 Held-out OOD shape（素数、极端长宽比、非连续 stride）。
  - *强基线*：① 单 shape 搜索 + 明确要求动态边界处理的强 Prompt；② `torch.compile` / PyTorch Eager(TF32)；③ Triton 官方 `autotune`；④ 均匀多 shape 平均适应度基线。
- **硬件、时间与资源结构（定性）**：
  - *硬件适配*：适合 2×RTX 5070 Ti（聚焦单架构内 Shape/Layout/Dtype 泛化；明确不宣称跨 SM 架构泛化）。
  - *成本决定因素*：多锚点评估会成倍增加单候选计时次数，需要在原生 Linux 锁频环境下做好批量计时加速，并控制 LLM 搜索轮数。
- **Go/No-Go 条件**：
  - *Go*：精读 `KernelOPT`、`KForge`/`Auto-KForge`、`Beyond Speedups` 后确认差异边界清晰；且在 MVP 上，“强 Prompt + Triton autotune”在 Held-out OOD 上仍存在显著崩溃或性能回退，而所提方法在等预算下带来统计学显著改善（Bootstrap CI 不跨零）。
  - *No-Go*：若强 Prompt + 常规多 shape 均值已基本解决问题，或核心方法与 `KernelOPT`/`Auto-KForge` 实质重合，则终止立项。
- **工程价值 vs 学术价值（分别评价）**：
  - *工程实现价值*：高；能直接产出在生产动态 shape 下真正可用的 kernel 与 Harness。
  - *学术研究价值*：取决于精读重叠文献后的差异化程度，以及是否能超越“把多 shape 耗时求平均”的朴素做法。

---

### 待验证假设 3：从局部 Kernel Speedup 向推理子图/端到端迁移的失真归因与低成本代理约束
- **所属研究对象**：对象 C（代理评测方法）+ 对象 A（系统级迁移）
- **依赖大纲章节**：Ch05、Ch10、Ch11、Ch12、Ch13
- **最接近的已有工作**：`FastKernels` (`arXiv:2605.23215`)、`SWE-Kernel-Bench` (`arXiv:2612.21630`)、`μSmith / EngineTailor` (`arXiv:2611.37129`)。
- **已有工作解决到了什么程度**：`[论文事实]` `FastKernels` 证明了组合模式下 26/71 (37%) L3 胜出 kernel 丧失正确性且独立微基准收益易在真实推理中蒸发；`SWE-Kernel-Bench` 展示了正确率（~92%）与生产 gold 性能达标率（~58%）的落差；`μSmith` 直接面向整引擎生成。但将候选逐个接入完整服务引擎压测的成本极高，缺少搜索内循环可用的轻量系统上下文代理评测。
- **支持创新性的证据**：`[研究推断]` 局部微基准通常在隔离、冷 L2、无显存争抢、无 CUDA Graph 约束的理想条件下测速，与真实 decode 路径（CUDA Graph 捕获要求、workspace 挤占 KV cache、相邻算子 layout 约定与热 L2 上下文）存在系统性偏差；在单算子测试中低成本加入系统上下文约束，有机会在搜索期提前淘汰“纸面快、系统慢或不可集成”的候选。
- **否定创新性的反证**：① 16 GB 单卡仅能运行 1.5B–7B 级别小模型，小模型的瓶颈结构（无 TP 通信、算子尺寸偏小、launch overhead 占比更高）与数据中心 70B+ 模型存在显著差异，外部有效性易受质疑；② 接入和魔改 vLLM/SGLang 等生产框架的工程维护成本偏高。
- **可验证的研究假设**：在单卡小模型（如 3B–7B）可控推理引擎中，局部微基准排名与端到端 decode TPOT 排名存在显著秩失真；在单算子评测中引入轻量系统上下文代理项（CUDA Graph 可捕获性检查、峰值显存/workspace 惩罚、相邻算子真实 layout 与热上下文微基准），能否显著提高局部评分与端到端实测收益的秩相关性（Spearman $\rho$）？
- **最小实验与强基线**：
  - *最小实验*：搭建一个精简可控的单卡 Transformer decode 推理基准（避免早期深陷庞大框架依赖），对 RMSNorm、RoPE、Attention、MLP 等 15–20 个候选 kernel 集合实测“孤立微基准 vs 代理评测 vs 端到端 TPOT”三组排名相关性。
  - *强基线*：孤立微基准计时排序（`KernelBench` 风格）作为对照，完整端到端压测作为真值参考。
- **硬件、时间与资源结构（定性）**：
  - *硬件适配*：2×RTX 5070 Ti（16 GB）可运行 3B–7B FP16/量化模型端到端推理，但不足以直接验证大参数量多卡 TP/PP 系统效应。
  - *成本决定因素*：主要开销在推理路径工程集成与稳定端到端计时，API 费用相对较低。
- **Go/No-Go 条件**：
  - *Go*：先做纯测量诊断——在小模型真实 decode 引擎中，实测证实孤立微基准与端到端收益确有明显秩失真或集成失效，且轻量代理项能显著拉升相关性。
  - *No-Go*：若在 16 GB 小模型尺度下，单算子耗时与端到端延迟高度单调一致（失真现象微弱），说明当前硬件规模无法支撑该假设的实证验证，果断 No-Go。
- **工程价值 vs 学术价值（分别评价）**：
  - *工程实现价值*：高；直击 AI infra 落地中“单算子优化上线无收益”的核心痛点。
  - *学术研究价值*：受限于单卡 16 GB 小模型规模，若缺乏代表性大尺度对照，需谨慎界定研究结论的适用范围。

---

### 待验证假设 4：动态搜索与形式化验证的轻量协同（终态证明门控与失败反例回传）
- **所属研究对象**：对象 C（混合验证）+ 对象 B（基于形式化诊断的修复策略）
- **依赖大纲章节**：Ch03、Ch07、Ch09（Part A & Part B）、Ch13
- **最接近的已有工作**：`TensorLean` (`2612.05654`)、`Lachesis` (`2611.04447`)、`KCert` (`2612.18795`)、`LARK` (`2611.02028`)、`Racer` (`2610.28429`)、`VeriTile` (`2612.23724`)、`RESOLVE` (`2610.05683`)。
- **已有工作解决到了什么程度**：`[论文事实]` 2026 年末已同时出现 PTX 自动证明（`TensorLean`，中位 40s）、Rocq 预证明编译 pass（`KCert`，ms 级）、Agent 协同 Lean 分段证明（`LARK`/`VeriTile`）、符号等价缺陷挖掘（`Racer`）与测试+归约+证明三段式验证（`RESOLVE`）。
- **支持创新性的证据**：`[研究推断]` 在自由源码搜索（非 `KCert` 固定 pass）中，把轻量静态/符号检查（如 `Faial` / `Racer` 思路）或 `TensorLean`/`VeriTile` 作为动态搜索终态 Top-K 的守门员，并把失败的证明子目标或反例翻译回传 Agent 做定向修复，有望结合“自由搜索高上限”与“数学级高可信度”。
- **否定创新性的反证**：① 现有形式化工具对**任意 Agent 野生代码**的自动化通过率高度不确定（例如 `TensorLean` 在复杂算子上仍依赖人工规约与 assertion hints）；② `LARK`、`VeriTile`、`RESOLVE` 等专业形式化团队已在推进 LLM+证明自动化，零 Lean/SMT 背景起步的学习曲线极陡，投入产出比不确定性最高。
- **可验证的研究假设**：对于通过常规动态测试与 `compute-sanitizer` 的 Agent 生成 Top-K kernel，引入现有形式化/符号工具（优先探针 `TensorLean` / `Faial` / `VeriTile` 中最易自动化的子集）作为终态门控，能否在不显著拉长端到端搜索总时间的前提下，捕获动态测试漏报的缺陷并利用失败诊断引导 Agent 完成自动修复？
- **最小实验与强基线**：
  - *第一步（纯工具探针，不急于造新系统）*：拉取 `TensorLean` 与 `Faial` 开源仓库，选取 10 个 Agent 生成的 RMSNorm/Softmax/小 GEMM 候选（含已知边界或并发 bug），实测无需人工手写大量 hints 时的真实自动化通过率、失败信息可读性与 CPU/内存开销。
  - *强基线*：动态多分布对拍 + `compute-sanitizer` 反馈修复。
- **硬件、时间与资源结构（定性）**：
  - *硬件适配*：形式化求解主要受 **CPU 核数与系统 RAM** 约束，GPU 仅用于前置搜索，2×RTX 5070 Ti 足够；需确认机器内存余量。
  - *成本决定因素*：最大成本不是 GPU 或 API，而是形式化工具链（Lean 4 / SMT / PTX 规约）的学习与环境调试人力时间。
- **Go/No-Go 条件**：
  - *Go*：前期工具探针阶段能稳定在未经大量人工改写 hints 的情况下，对 Agent 生成的野生 kernel 跑通检查并抓出动态测试漏报的真实问题。
  - *No-Go*：若绝大多数 Agent 生成的新 kernel 因缺乏人工循环不变量/断言提示而直接超时或卡死在规约适配层，则**坚决 No-Go**，将形式化验证保留为知识储备而非当前主攻实验方向。
- **工程价值 vs 学术价值（分别评价）**：
  - *工程实现价值*：中（当前自动化门槛仍高，偏前沿探索而非通用工程插件）。
  - *学术研究价值*：高（前提是能跨越野生代码自动化验证的 Go 门控，且与 `LARK`/`VeriTile`/`RESOLVE` 形成清晰区分）。

---

## 四、防数据泄露的单机双卡实验基础设施蓝图（已修正泄露漏洞）

> **关键方法论修正**：此前初版架构图中，将“隐藏 OOD 测试集”连入了在线 GPU 1 复测池并向 `Search` 回传分数——这会构成**隐性测试集泄露（Test-Set Leakage）**（即使 Agent 看不到具体输入，只要搜索器根据隐藏集得分做筛选/排序，搜索过程就已经在拟合隐藏测试集）。
> 下图严格切分为 **阶段 A（在线搜索与开发验证，仅用 Train / Dev Split）** 与 **阶段 B（搜索彻底结束、代码冻结后的一次性盲测评估，零信息回传）**。

```mermaid
flowchart TD
    subgraph StageA["阶段 A：在线搜索与开发验证（严禁接触 Held-out Test Set）"]
        subgraph Control["主控进程 (CPU / 原生 Linux 优先)"]
            Agent["Agent Core\nLLM API + Context Manager"]
            Search["搜索与候选池\nSQLite/Git Archive + Budget Ledger"]
            DevOracle["开发测试集生成器\nTrain Shapes + Dev 验证集（防作弊隔离，非最终盲测集）"]
        end

        subgraph GPU0["GPU 0: RTX 5070 Ti (16GB) — 快速搜索执行池"]
            W0["隔离 Subprocess Worker\n编译 + L1/L2 Train Split 快速对拍 + 初筛测速"]
        end

        subgraph GPU1["GPU 1: RTX 5070 Ti (16GB) — 开发集独立复测池"]
            W1["隔离 Subprocess Worker\n内存投毒 + 乱序复测 + Dev Split 校验\n+ 条件触发 compute-sanitizer + 锁频 L2-Flush 计时"]
        end

        Agent <--> Search
        Search -->|"分发候选"| W0
        DevOracle -->|"Train Split"| W0
        DevOracle -->|"Dev Split（独立隔离）"| W1
        W0 -->|"仅通过初筛/高潜力候选"| W1
        W1 -->|"Dev 得分与结构化诊断（仅用于搜索内排序）"| Search
    end

    Search ==>|"搜索预算耗尽，冻结最终产出 Kernel（禁止再调用 LLM 或修改）"| Freeze["冻结候选产物\nFrozen Artifacts"]

    subgraph StageB["阶段 B：一次性盲测评估（单向输出，零反馈回传）"]
        HeldOut["严格留出测试集\nHeld-out OOD Shapes / 隐藏算子 / 隐藏分布 / 红队审计"]
        FinalEval["独立盲测 Runner（GPU 1 锁频 + 交错 A/B + 全量 Sanitizer）"]
        Report["最终统计报告\n点估计 + Bootstrap CI + 配对显著性检验"]
        Freeze --> FinalEval
        HeldOut --> FinalEval
        FinalEval --> Report
    end
```

**基础设施 5 条硬红线**：
1. **严格三分数据切分（Train / Dev / Held-out Test）**：Train 用于快速过滤与 Agent 诊断反馈；Dev 在 GPU 1 上做隔离防作弊复测与模型/超参选择；**Held-out Test 仅在全部方法与超参锁定、候选代码冻结后单向执行一次**，彻底杜绝泄露与选择偏差（Winner's Curse）。
2. **原生 Linux 优先于 WSL2**：正式计时与 NCU 诊断优先在远程原生 Linux 环境下核实 `--lock-gpu-clocks` 与性能计数器权限；WSL2 仅做日常开发与轻量功能测试。
3. **强制独立子进程 + 内存投毒 + 超时熔断**：每次内核执行均使用全新子进程（`spawn`），对输出 buffer 预填随机脏值并做乱序对拍，防止 CUDA context 污染与 Ghost Buffer 作弊。
4. **统一预算账本（Budget Ledger）**：完整记录每个候选消耗的 LLM token、编译时间、验证时间、测速时间与峰值显存，保证所有对照实验严格做到 **Equal-Budget**。
5. **诚实界定硬件外推边界**：所有基于 2×RTX 5070 Ti 的实验仅主张单架构内的可靠性、搜索效率、Shape/Layout/Dtype 泛化与跨算子/跨 DSL 策略泛化，不做未经验证的跨 SM 架构外推。
