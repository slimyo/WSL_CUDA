# 第 3 章：从零设计 GPU Kernel Optimization Agent 与 Benchmark 评测方法论

> **写作位次**：第 3 篇（第一阶段收官：Agent 工程基础）
> **连续案例演进（Ch01 → Ch02 → Ch03）**：把 Ch01 的编译修复 Loop 与 Ch02 的隔离沙箱/工件库组装成**完整的端到端 GPU Kernel Optimization Agent（生成 → 编译 → 验证 → 测速 → 结构化反馈 → 修改闭环）**，并以 FP16/FP32 **RMSNorm**（对照 Softmax）完整推演一轮“从朴素实现到向量化提速”的闭环运行，同时横向剖析三代 Kernel Benchmark 的评测逻辑。
> **证据标签**：`[论文方法]`、`[作者报告]`、`[第三方复现]`、`[本项目实测]`、`[教学示例]`、`[研究推断]`、`[待核实]`。

---

## 1. 本章解决什么问题

学完 Ch01 和 Ch02 后，你已经掌握了最小 Agent Loop 与 GPU 子进程沙箱。但要真正搭起一个**可运行的、能持续产出更快且正确 kernel 的最小可行系统（MVP Kernel Agent）**，还必须回答三个架构级问题：

1. **目标语言怎么选**：让 Agent 生成 CUDA C++、Triton、CuTe DSL 还是 TileLang？不同抽象层如何影响报错率、搜索空间与最终性能天花板？
2. **核心组件怎么拼**：`Controller`、`Search Policy`、`Candidate Database`、`Compiler & Sandbox Runner`、`Oracle & Evaluator`、`Feedback Parser`、`Budget Manager` 这 7 大模块之间的数据契约如何定义，才能让后续章节（Ch07 契约、Ch08 防作弊、Ch10 计时、Ch04 进化搜索）像插件一样无缝替换而不重写主框架？
3. **评测基准怎么读**：论文里满屏的 `KernelBench`、`KernelBench-Verified`、`KernelQuest`、`Beyond Speedups`、`FastKernels`、`Atrex-Bench`、`SWE-Kernel-Bench` 各自到底在测什么？为什么同一个 Agent 在旧基准上跑出 1.43× 加速，换新基准立刻跌到 0.88×？

**本章解决的核心问题**：交付一份**模块化、可插拔的 GPU Kernel Optimization Agent 完整架构蓝图**，以及一套**三代 Kernel Benchmark 评测方法论的横向解剖框架**，使你读完后能够独立从零设计并实现自己的最小可行 Kernel Agent。

---

## 2. 前置知识与学习目标

- **前置知识**：已掌握 Ch01（Agent Loop、Context Engineering）与 Ch02（`spawn` 隔离沙箱、ACI、SQLite `ArtifactStore`）；熟悉 CUDA/Triton/CuTe DSL/PyTorch 基本用法。
- **核心学习目标（学完后可独立运用的能力）**：
  1. 能根据算子复杂度与研究目标，在 CUDA C++ / Triton / CuTe DSL / TileLang 之间做出有理有据的选型。
  2. 能独立设计并串联 Kernel Agent 的 7 大核心模块（Controller、Search Policy、Candidate DB、Runner、Oracle/Evaluator、Feedback Parser、Budget Manager）及其清晰接口。
  3. 能读懂 `ScalingIntelligence/KernelBench` 中 `src/eval.py`（`eval_kernel_against_ref`）的真实执行流，并精准识别不同 Benchmark 在基线、Oracle、计时与指标上的关键差异与盲区。
  4. **核心实战能力**：能基于 Ch01–Ch03 组装出一个端到端的最小可行 RMSNorm 优化 Agent，并知道后续每个研究问题（验证/防作弊/搜索/泛化）精确挂载在哪个模块接口上。

---

## 3. 技术背景与演进

2025 至 2026 年间，LLM 驱动的 GPU Kernel 生成系统迅速从“单次 Prompt 翻译”演进为“高度工程化的闭环系统”：

1. **单次生成与简单重试期（2025 上半年）**：以 `KernelBench`（`arXiv:2502.10517`, 2025.02）与 `TritonBench`（`arXiv:2502.14752`, 2025.02）为代表，早期评测聚焦单个算子的单轮/多轮编译-对拍循环。这一阶段很快暴露出“模型倾向于钻测试漏洞（Sakana AI CUDA Engineer, 2025.02）”与“固定 shape 过拟合”问题。
2. **多角色与结构化规划期（2025 下半年–2026）**：`[论文方法]` 系统开始把“写代码”与“诊断/规划”解耦——例如 `CudaForge`（`2511.01884`）采用 Coder + Judge 双 Agent、`QiMeng-Kernel`（`2511.20100`）提出宏思维-微编码（MTMC）、`QiMeng-KernelAgent`（`2612.18369`）进一步引入上层 `PlanDSL` 与形式化性能分析器先做确定性瓶颈分析再下沉生成代码、`KernelEvolve`（`2512.23236`）将闭环升级为带候选池和 RAG 的树搜索系统。
3. **DSL 抽象层的演进**：在 CUDA C++（上限高但极易写错同步/地址）与 Triton（易写但复杂融合算子调度受限）之间，2025–2026 年涌现出 `TileLang`（PKU & MSRA, ICLR Oral, `github.com/tile-ai/tilelang`）与 CuTe DSL，通过显式 tile 原语和调度解耦降低代码行数与并发错误率，为 Agent 提供了更高信噪比的动作空间。

---

## 4. 核心概念与底层机制

### 4.1 目标语言选型：CUDA C++ vs Triton vs CuTe DSL vs TileLang

选择不同的生成语言，本质上是在改变 Agent 的**动作空间（Action Space）大小与错误分布**：

| 目标语言 | 抽象层级 | 代码量与上下文压力 | 常见 Agent 失败模式 | 性能上限 | 科研选型建议 `[研究推断]` |
|---|---|---|---|---|---|
| **CUDA C++** | 低（线程/Warp/Block 显式编程） | 高（常需 100–300 行 + PyBind/Torch 绑定） | 越界、共享内存 bank conflict、漏 `__syncthreads()`、warp mask 错 | 最高（完全控制硬件原语） | **最适合研究可靠性验证、UB/Sanitizer 与 PTX 形式化验证**（因为 bug 种类最全） |
| **Triton** | 高（Block/Tile 级 Python DSL） | 低（30–80 行，无显式线程同步） | mask 边界错、tile 过大导致共享内存/寄存器溢出、不合理 `num_warps`/`num_stages` | 中高（标准访存/融合极强，复杂 Tensor Core 流水线略逊专家） | **最适合快速验证搜索算法、Shape 泛化与与 `triton.autotune` 协同** |
| **CuTe DSL / CUTLASS** | 中低（代数 Layout / Tensor 抽象） | 中高（模板/布局概念门槛高） | Layout 维度/stride 不匹配、海量 C++ 模板实例化报错 | 极高（逼近 Hopper/Blackwell Tensor Core 极限） | 适合专攻 GEMM/Attention 高阶优化；LLM 预训练语料相对稀疏 |
| **TileLang** | 中高（可组合显式 Tile + 调度解耦） | 极低（`[作者报告]` 相比手写 CUDA 最多可减约 90% 代码量） | 语料较新导致 API 幻觉、tile/pipeline 注解配置不当 | 极高（复杂融合注意力超越 Triton） | 极佳的**跨 DSL 策略泛化（对象 B）**测试载体 |

### 4.2 最小可行 GPU Kernel Agent 的七大核心组件

一个架构干净的 Kernel Agent 必须把职责拆清为 7 个可独立替换的组件（而非把所有逻辑搅进一个 `while` 循环）：

1. **Controller（主控循环）**：驱动 `Select Parent → Generate/Patch → Compile & Sandbox → Oracle & Evaluator → Parse Feedback → Update DB → Check Budget` 主循环，维护确定性状态转移与断点恢复。
2. **Search Policy（搜索策略）**：决定“下一轮基于哪份历史候选继续改、探索还是利用”。在 Ch03 最小版本中，它退化为简单的 `Best-So-Far` 串行策略；到 Ch04 可无缝替换为 Best-of-N、MCTS 或岛屿进化策略。
3. **Candidate Database（候选数据库）**：基于 Ch02 的 SQLite + 内容寻址工件库，记录每个候选的 `(code_hash, parent_hash, dsl, compile_ok, oracle_tier, dev_latency_ms, speedup, peak_mem_mb, ptxas_stats, error_summary)`，构成完整演化血缘树。
4. **Compiler & Sandbox Runner（编译与隔离执行器）**：复用 Ch02 的 `spawn` 独立子进程 + `CUDA_VISIBLE_DEVICES` 绑定 + 进程组超时强杀，确保候选崩溃绝不污染主控进程。
5. **Oracle & Evaluator（验证器与评测器）**：确定性门控流水线——**先过正确性闸门（Oracle），通过后才允许进入性能测量（Evaluator）**。Ch03 先接入基础对拍与初测，Ch07/Ch08/Ch10 再逐层替换为 Kernel Contract、内存投毒与锁频 L2-Flush 计时。
6. **Feedback Parser（反馈解析器）**：充当“原始机器日志 → 高信噪比 LLM 诊断”的翻译官，把 `nvcc` 报错、`ptxas -v` 寄存器/溢出、最大误差坐标、耗时对比压缩为固定 Schema JSON。
7. **Budget Manager（预算与熔断管理器）**：统一计量 `steps`、`llm_tokens`、`wall_time_sec`、`gpu_eval_count` 四维账本，执行硬性上限与重复代码/连续失败熔断。

### 4.3 不同 Kernel Benchmark 的评测机制与方法论比较（重点）

理解现有 Benchmark 怎么评测，才能避免自己的 Agent 产出“只在某基准上成立的泡沫加速”：

| Benchmark | 时间与来源 | 任务来源与规模 | 基线选择（Baseline） | 正确性 Oracle 机制 | 计时与指标体系 | 核心局限或突破 |
|---|---|---|---|---|---|---|
| **KernelBench** `[B1]` | 2025.02 (`2502.10517`) | 250 个 PyTorch 负载（L1 单算子、L2 融合、L3 架构） | PyTorch Eager & `torch.compile`（**早期默认未开 TF32**） | `eval_kernel_against_ref` 内 `num_correct_trials` 次固定 shape 随机输入 `allclose` | CUDA Event / `do_bench`；联合指标 $\text{fast}_p$ | 奠基标准，但早期存在弱基线、固定 shape、宽松容差与沙箱漏洞 |
| **TritonBench / RealisticTritonBench** `[B3]` | 2025.02 (`2502.14752`) / 2026.08 (`2608.12004`) | 精选 Triton 算子 → 扩展至真实 GitHub PR 生产环境 | PyTorch / 原始 Triton 实现 | 功能对拍 + 生产仓库测试 | 正确率与效率对比 | 贴近 Triton 生态，后者克服了合成题脱离真实仓库的问题 |
| **robust-kbench** `[B21]` | 2025 (Sakana AI) | 面向 CUDA kernel 防作弊加固任务 | PyTorch / 多后端基准 | 独立子进程 + 输出方差/范围检查（防全零/常量）+ 多初始化 | 支持 PyTorch benchmark & Triton `do_bench` 交叉验证 | 堵死同进程显存残留与执行顺序依赖漏洞 |
| **KernelBench-Verified** `[B2]` | 2026.07 (`2607.16241`) | 审计并加固 KernelBench | **开启 TF32** 的真实 PyTorch 生产基线 | 规则检查 + **四分布隐藏测试集** | 计时 + **强制追踪峰值显存开销**；geomean speedup | `[作者报告]` 揭露前沿模型 geomean 从 ~1.43× 跌至 ~0.88× |
| **KernelQuest** `[B5]` | 2026.11 (`2611.38125`) | 100 个工程师编写 Triton 任务（4 难度、21 类任务族 + 人类专家解） | 认证人类专家 Triton 实现 | 专门红队设计的多检查反作弊验证器（抓降精度、缓存与 CUDA Graph replay 作弊） | 严格反作弊后的真实达标率与加速比 | 首次系统化对 Triton Agent 评测做红队反作弊验证 |
| **Beyond Speedups** `[B23]` | 2026.12 (Nayak et al.) | 面向 Agentic Kernel 生成的多维评测框架 | 硬件理论上限（SOL）+ 生产契约 | 跨边界范围的生产契约检查 | **三维指标：Capability（SOL 占比）+ Correctness + Coverage（多 shape 覆盖）** | 打破单一 speedup 受基线强弱左右的根本缺陷 |
| **FastKernels** `[B6]` | 2026.05/10 (`2605.23215`) | 384 个生产对齐任务（47 架构，L1→L2→L3 组合层级） | vLLM / SGLang 真实生产路径 | 独立模式 + **组合模式（composed mode）** | 端到端推理收益与组合正确率 | `[作者报告]` 揭露 L3 胜出 kernel 在组合模式下 **26/71 (37%) 丧失正确性** |
| **Atrex-Bench** `[B7]` | 2026.07 (`2607.14541`) | 30 算子 × **440 种全集群真实生产 trace shape** | 生产基线 + Roofline 上限 | 多真实 shape 分布验证 | OOD 真实 trace 下的生产就绪度 | 直击固定 shape 过拟合 |
| **SWE-Kernel-Bench** `[B8]` | 2026.12 (`2612.21630`) | 160 个动态刷新的真实开源库合并 PR（vLLM/SGLang/FlashInfer 等） | 人类维护者合并的 **gold kernel** | 真实仓库集成测试 | H100 上对比 gold 性能达标率 | `[作者报告]` 顶级 Agent 正确率 ~92% 但仅 ~58% 达标 gold 性能 |

---

## 5. 数学公式、必要推导与复杂度分析

### 5.1 联合评测指标 $\text{fast}_p$（源自 KernelBench `[B1]`）

单看“编译通过率”或“仅统计通过任务的平均加速比”都会产生严重误导（例如某 Agent 只做对了 1 个极简单算子并提速 5×，其余 99 个全错）。`KernelBench` 定义了阈值 $p \ge 0$ 下的联合指标：
$$\text{fast}_p = \frac{1}{M} \sum_{i=1}^{M} \mathbb{I}\!\left(\text{correct}_i = 1 \;\land\; \frac{T_{\text{base}, i}}{T_{\text{cand}, i}} > p\right)$$
- $M$：评测集总任务数；
- $\text{correct}_i \in \{0, 1\}$：第 $i$ 个任务是否通过全部正确性闸门；
- $T_{\text{base}, i} / T_{\text{cand}, i}$：相对基线的加速比（$p = 1.0$ 即“正确且快于基线”的任务占比；$p = 0$ 退化为纯正确率）。

**成立条件与失效警告**：$\text{fast}_p$ 对基线选择极其敏感——若 $T_{\text{base}, i}$ 是未开 TF32 的慢基线，$\text{fast}_{1.0}$ 会被整体虚抬；此外，$\text{fast}_p$ 是硬阶跃函数，无法区分“1.01×”与“3.0×”，因此必须配合**几何平均加速比（Geomean Speedup）**与 **Capability（相对 SOL 占比）**联合报告（Ch10 深入推导）。

### 5.2 端到端单轮闭环耗时与 GPU/LLM 瓶颈分析

单次迭代闭环（Iteration）的端到端墙钟时间为：
$$T_{\text{iter}} = t_{\text{LLM}} + t_{\text{compile}} + \mathbb{I}_{\text{comp}} \cdot t_{\text{oracle}} + \mathbb{I}_{\text{corr}} \cdot t_{\text{perf}}$$
- $\mathbb{I}_{\text{comp}}, \mathbb{I}_{\text{corr}} \in \{0, 1\}$ 分别为编译通过与正确性通过指示器——这体现了**短路门控（Short-Circuit Gating）**：编译不过就不跑 Oracle，Oracle 不过绝不跑耗时测速，大幅节省 GPU 时间。
- **单机 2 × RTX 5070 Ti 瓶颈推演**（`[教学示例]`）：设 $t_{\text{LLM}} = 8\,\text{s}$，$t_{\text{compile}} = 3\,\text{s}$，$t_{\text{oracle}} = 1.5\,\text{s}$，$t_{\text{perf}} = 2\,\text{s}$。在串行单链中 $T_{\text{iter}} \approx 14.5\,\text{s}$，其中 LLM API 等待占 $55\%$，两张 GPU 利用率甚至不到 $25\%$。因此到 Ch04 引入异步并行探索（同时向 LLM 发起 2–4 个独立生成请求，交错喂给 2 张 GPU）即可把端到端吞吐提升数倍。

---

## 6. 系统架构、数据流与伪代码

### 6.1 七大模块端到端架构图

```mermaid
flowchart TD
    Ctrl["Controller\n主控循环与断点恢复"]
    SP["Search Policy\n选择父节点 / 生成变异策略"]
    DB[("Candidate DB\nSQLite + ArtifactStore")]
    LLM["LLM API\n受控 Context + Tool Schema"]
    Run["Compiler & Sandbox Runner\n独立 spawn 子进程 + GPU 绑定"]
    Eval["Oracle & Evaluator\n短路门控：正确性 -> 测速"]
    FP["Feedback Parser\n结构化错误 + ptxas + 性能摘要"]
    BM["Budget Manager\nsteps / tokens / time / 熔断"]

    Ctrl <--> BM
    Ctrl --> SP
    DB --> SP
    SP -->|"父节点代码 + 历史经验"| LLM
    LLM -->|"patch / 生成代码"| Run
    Run -->|"编译产物"| Eval
    Eval -->|"原始日志 / 误差 / 耗时"| FP
    FP -->|"结构化诊断 JSON"| DB
    FP -->|"压缩反馈"| Ctrl
```

### 6.2 端到端最小可行 Kernel Agent 核心接口（`[教学示例]`，承接 Ch01–Ch02，未实机运行）

```python
from dataclasses import dataclass
from typing import Any, Protocol

@dataclass
class CandidateRecord:
    code_hash: str
    parent_hash: str | None
    code: str
    compile_ok: bool = False
    correct_ok: bool = False
    latency_ms: float | None = None
    speedup: float | None = None
    peak_mem_mb: float | None = None
    feedback_json: dict[str, Any] | None = None

class SearchPolicy(Protocol):
    def select_parent(self, db: list[CandidateRecord]) -> CandidateRecord: ...

class Evaluator(Protocol):
    """确定性短路门控：编译 -> Oracle 对拍 -> 性能测速（每步均在独立子进程完成）"""
    def evaluate(self, code: str, gpu_id: int) -> CandidateRecord: ...

class MinimalKernelAgent:
    """Ch03 端到端最小可行 Kernel Optimization Agent 骨架"""
    def __init__(self, policy: SearchPolicy, evaluator: Evaluator,
                 llm_client: Any, budget: Any, db: Any, gpu_id: int = 0):
        self.policy = policy
        self.evaluator = evaluator
        self.llm = llm_client
        self.budget = budget
        self.db = db
        self.gpu_id = gpu_id

    def optimize(self, seed_code: str, spec_prompt: str) -> CandidateRecord | None:
        # Step 0: 先用确定性 Evaluator 评估种子实现，建立起点记录
        seed_rec = self.evaluator.evaluate(seed_code, gpu_id=self.gpu_id)
        self.db.insert(seed_rec)

        while self.budget.allow_next_step():
            parent = self.policy.select_parent(self.db.all_records())
            # Context Engineering: 仅注入规格 + 父节点代码 + 压缩后的结构化反馈 + 历史摘要
            messages = self.build_opt_context(spec_prompt, parent, self.db.recent_summaries(k=4))
            resp = self.llm.generate_patch(messages)
            self.budget.charge_llm(resp.usage_tokens)

            ok_patch, new_code, patch_msg = apply_safe_patch(parent.code, resp.old_block, resp.new_block)
            if not ok_patch:
                self.db.log_patch_error(parent.code_hash, patch_msg)
                continue

            # 内容寻址去重：避免重复评估已尝试过的代码
            code_hash = hash_code(new_code)
            if self.db.exists(code_hash):
                self.budget.record_duplicate(code_hash)
                continue

            # 确定性隔离评估（Ch02 子进程 + Ch07 Oracle + Ch10 测速）
            rec = self.evaluator.evaluate(new_code, gpu_id=self.gpu_id)
            rec.parent_hash = parent.code_hash
            self.db.insert(rec)
            self.budget.charge_eval(rec)

            if self.budget.should_stop_early(self.db.best_record()):
                break

        return self.db.best_record()
```

---

## 7. 代表论文与真实开源源码分析

### 7.1 `ScalingIntelligence/KernelBench`：`src/eval.py` 真实评测逻辑解剖
- **官方仓库**：`https://github.com/ScalingIntelligence/KernelBench`（commit SHA `[待核实]`）
- **核实源码路径与入口函数**：`src/eval.py` 中的 `eval_kernel_against_ref(...) -> KernelExecResult`。
- **实际函数签名**（核实自公开仓库）：
  ```python
  def eval_kernel_against_ref(
      original_model_src: str,
      custom_model_src: str,
      seed_num: int = 42,
      num_correct_trials: int = 1,
      num_perf_trials: int = 10,
      measure_performance: bool = False,
      timing_method: Literal['cuda_event', 'do_bench', 'do_bench_impl', 'host_time'] = 'cuda_event',
      verbose: bool = False,
      build_dir: os.PathLike = None,
      device: torch.device = torch.cuda.current_device(),
  ) -> KernelExecResult
  ```
- **内部五步调用链**：
  1. 动态加载参考源码 `original_model_src` 与候选源码 `custom_model_src`，触发 PyTorch CUDA extension / Triton 编译并捕获编译异常；
  2. 以 `seed_num` 固定随机数种子，调用任务模块中的 `get_init_inputs()` 和 `get_inputs()` 生成一致输入张量；
  3. 跑 `num_correct_trials` 轮 `torch.allclose` 对拍检查；
  4. 若正确且 `measure_performance=True`，按 `timing_method` 跑 `num_perf_trials` 轮测速并统计 `mean/min/max/std`；
  5. 汇总返回 `KernelExecResult`（编译状态、正确性布尔值、耗时统计与元数据）。
- **设计动机与已知局限**：接口高度清晰、易于接入各类 Agent；但早期默认 `num_correct_trials=1`（后社区常调高至 5）、单一固定 shape `get_inputs()`、同进程调用风险以及未默认强制 TF32 基线，正是后来 `KernelBench-Verified`（`2607.16241`）重点修补的对象。

### 7.2 `QiMeng-KernelAgent`（`arXiv:2612.18369`, 2026.12）
- `[论文方法]` 指出传统端到端代码 Agent 直接在源码空间试错会消耗大量 token 且缺乏结构指引，因此把 Agent 拆成两层闭环：上层用 **PlanDSL**（显式描述并行划分、数据流与流水线结构）+ **形式化性能分析器**先做确定性瓶颈建模，下层再将优化后的计划翻译为 CUDA/Triton 代码。
- `[研究推断]` 这对 Ch03 架构设计的重要启发是：**Feedback Parser 不应只报结果，还可以把“结构化优化计划”显式纳入状态空间**，减少无效代码重写。

---

## 8. 具体案例推演：RMSNorm 完整优化闭环（`[教学示例]`）

承接 Ch01–Ch02 已经能安全编译运行的 `rmsnorm_fp16_kernel`（v1，标量逐元素读取 `x[row * D + col]`，测试 shape 为 `[4096, 4096]` FP16）。同时以 **Softmax** 对照说明通用性。

1. **Seed 评估（v1）**：
   - `Evaluator` 在 GPU 0 独立子进程跑完：编译通过（26 regs, 0 spills），基础对拍通过（`max_abs_err = 4.2e-4`），假设测得相对 PyTorch Eager 基线加速比 `0.85×`（比 Eager 还慢，因为逐元素 FP16 标量加载未合并成宽向量访存，DRAM 带宽利用率低）。
   - `Candidate DB` 记为 `rec_v1`，`Feedback Parser` 生成结构化摘要：`{"speedup": 0.85, "hint": "Memory-bound operator; scalar half loads limit bandwidth; consider vectorized half2/float4 loads and ensuring D % 8 == 0 fast path with scalar tail."}`。
2. **迭代 1（Agent 提出向量化假设 → v2）**：
   - `Search Policy` 选 `rec_v1` 为父节点；Agent 分析 RMSNorm 需两遍读取 `x`（第一遍求平方和，第二遍乘 `inv_rms * w`），提议将主循环改为 `float4`（单次加载 8 个 `half`，128-bit 对齐事务）并把读取值缓存在寄存器/局部数组中减少第二遍全局内存读取（或做向量化写回）。
   - 经 `apply_safe_patch` 生成 v2 → 沙箱执行编译通过，但在测试 `D = 4096` 通过的同时，我们在边界用例 `D = 4100`（不满足 8 字节/16 字节对齐或非 8 倍数）上触发错误（由 Oracle 拦截，`correct_ok = False`）。
   - **短路门控生效**：`Evaluator` 立刻跳过测速阶段，把失败 shape `D = 4100` 与误差摘要回传 `Feedback Parser`。
3. **迭代 2（Agent 补齐标量尾处理 → v3）**：
   - Agent 根据反馈补上“对齐主循环（`float4`）+ 非对齐/剩余尾部标量循环”，再次入沙箱 → 编译通过、基础与边界对拍全通过、假设测速升至 `1.45×`（`[教学示例]` 估算演示，非实测数据）→ `Candidate DB` 更新最优解为 `rec_v3`。
4. **横向对照（Softmax 算子）**：换成在线 Softmax（3-pass 朴素版 → 2-pass Online Softmax 融合 max 与 sum 归约）时，上述 7 大模块与 `MinimalKernelAgent` 代码**一行都不用改**，只需替换任务目录里的参考 PyTorch 规格与测试输入即可复用整套闭环。

---

## 9. 失败条件、适用边界与常见误区

1. **误区 1：评测器（Evaluator）没有短路门控，对错误代码也跑性能测速**
   - *后果*：不仅浪费大量 GPU 时间，更糟糕的是错误/空跑 kernel 往往测出极低耗时，一旦排序逻辑疏忽就会污染历史最优记录。
2. **误区 2：拿未开 TF32 的 PyTorch Eager 当唯一基线**
   - *后果*：如 `KernelBench-Verified` `[B2]` 实证，忽略 Tensor Core / `torch.compile` 强基线会导致得出虚高的 `fast_1.0`，论文和面试都经不起追问。
3. **误区 3：把 `Search Policy`、`Oracle`、`Evaluator` 硬编码耦合在一个大函数里**
   - *后果*：后续想对比“随机对拍 vs 分层验证”或“Best-of-N vs 进化搜索”时，根本无法做干净的单一变量消融实验。
4. **误区 4：忽略编译构建目录隔离（`build_dir` 竞争）**
   - *后果*：双卡并行调用 PyTorch `load_inline` 时，如果共享同一个默认扩展缓存目录，两个子进程会互相抢锁甚至加载到对方编出来的旧 `.so` 文件。每个 `code_hash` 必须独享 `build_dir = artifacts/<code_hash>/build`。

---

## 10. 与 Agent Kernel 研究方向的联系

Ch03 是整本书的**架构枢纽**，后续所有核心研究章节都精准对应 Ch03 里的某一个可插拔模块：
- 升级 **Oracle** 模块 → **Ch07（Kernel Contract、容差、Sanitizer、变异测试）** 与 **Ch09（形式化验证）**；
- 加固 **Runner + Evaluator** 边界 → **Ch08（防 Reward Hacking）** 与 **Ch10（可信计时与统计）**；
- 升级 **Search Policy + Candidate DB** → **Ch04（树搜索、程序进化与 Autotune 协同）**；
- 升级 **Feedback Parser** → **Ch05（NCU/Roofline/AutoProfiler 诊断）**；
- 升级 **Eval Split 与多维指标** → **Ch11（三类泛化与防泄露实验设计）**。

---

## 11. Takeaways

- **目标语言决定动作空间**：CUDA C++ 适合可靠性与底层 UB/PTX 研究；Triton/TileLang 适合高效搜索与形状泛化研究。
- **7 大模块严格解耦**：Controller、Search Policy、Candidate DB、Sandbox Runner、Oracle & Evaluator、Feedback Parser、Budget Manager 各自独立接口，是后续做干净消融的前提。
- **短路门控铁律**：编译不过不进 Oracle，Oracle 不过绝不测速。
- **读 Benchmark 必看四件事**：基线是否够强（TF32/`torch.compile`/专家库）、Oracle 能否防作弊、shape 是否覆盖真实生产分布、是否报告峰值显存与多维指标（Capability / Correctness / Coverage）。

---

## 12. 面试问题、参考答案与进一步追问

### Q1：如果让你从零设计一个 GPU Kernel Optimization Agent，你会拆成哪几个核心模块，模块间最关键的边界是什么？
- **参考答案**：拆成 7 个模块：Controller、Search Policy、Candidate DB、Isolated Sandbox Runner、Oracle & Evaluator、Feedback Parser、Budget Manager。最关键的两条边界：① **控制流边界**：验证与测速必须锁死在确定性 Evaluator 里，绝不交给 LLM 自由编排；② **进程边界**：主控进程不碰 CUDA，每个候选在独立 `spawn` 子进程与独立 `build_dir` 中编译运行。
- **进一步追问**：为什么 `KernelBench` 原始版本容易被刷高分，后来 `KernelBench-Verified` 和 `Beyond Speedups` 做了哪些关键改进？→ *思路*：原始版本存在默认关闭 TF32 弱基线、固定 shape、窄随机分布、不查峰值显存与沙箱漏洞；后续版本升级为 TF32 强基线 + 四分布隐藏测试 + 峰值显存追踪，并引入 Capability（SOL 占比）、Correctness（生产契约）、Coverage（多 shape 覆盖）三维评价。

### Q2：给 Agent 选目标语言时，CUDA C++、Triton 和 TileLang 应该怎么选？
- **参考答案**：取决于研究或业务目标。若做底层可靠性验证、并发竞态/UB 检测或极限硬件特性（如精细 warp specialization / PTX 证明），选 CUDA C++；若追求开发迭代速度、与 `autotune` 协同优化访存/融合算子，选 Triton；若面向复杂融合注意力（如 MLA/FlashAttention 变体）且希望兼顾显式 tile 调度与精简代码量，TileLang 是极佳选择，但需注意其预训练语料相对较新。
- **进一步追问**：同一个 Agent 策略在 CUDA 上有效，换到 TileLang 为什么可能失效？→ *思路*：涉及“策略泛化（对象 B）”问题——预训练知识稀疏导致 API 幻觉增多，需要补充语义记忆（RAG 文档片段）与专用编译报错解析器。

---

## 13. 思考题及参考分析（无需实机运行）

### 思考题 1：为 `KernelBench`、`FastKernels`、`SWE-Kernel-Bench` 选型
假设你刚提出一种新的推理时进化搜索策略，硬件只有 2 × RTX 5070 Ti（2 × 16 GB）。你想快速验证该策略的有效性，同时不希望被审稿人质疑“只刷了过时的孤立玩具基准”。你会如何组合利用上述三个基准设计分阶段评测？
- **参考分析**：① **开发与快速消融期**：采用 `KernelBench-Verified` 协议下的 L1/L2 子集（开启 TF32 基线、四分布检验、峰值显存追踪），单个算子显存占用小、16 GB 完全够用，便于做高重复次数的等预算消融；② **真实性与生产对齐验证期**：从 `FastKernels` 与 `SWE-Kernel-Bench` 中筛选适配 16 GB 显存的真实算子与层级任务（如 RMSNorm、RoPE、Softmax、中小尺寸 Attention/GEMM），验证改进是否依然成立，并在论文中诚实注明因 16 GB 显存排除的超大模型任务清单。

### 思考题 2：设计 `Feedback Parser` 的信息密度上限
如果一个候选 RMSNorm 在 5 个测试 shape 中有 3 个失败，且每次失败都有 1600 万个浮点元素输出。你应该把什么信息放进 `feedback_json` 返回给 LLM？
- **参考分析**：绝不能打印完整张量。应提取 5 项高密度诊断：① 失败的精确 shape、dtype、stride；② 最大绝对误差 `max_abs_err`、最大相对误差 `max_rel_err` 及是否含 `NaN`/`Inf`；③ **首个超差元素的多维坐标 `(row, col)`**（例如若总是出现在 `col >= D - 7`，直接指向向量化尾部处理 bug；若总是出现在 `row > 0`，指向 `blockIdx.x` 偏移算错）；④ 参考值 vs 实际值对比；⑤ 是否触碰了输入只读修改或显存越界。

---

## 14. 原始参考文献

### 核心必读（精选 3 篇）
1. **KernelBench**: Anne Ouyang et al., *KernelBench: Can LLMs Write Efficient GPU Kernels?*, ICML 2025 (`arXiv:2502.10517`, 2025.02); 开源仓库 [github.com/ScalingIntelligence/KernelBench](https://github.com/ScalingIntelligence/KernelBench)（核心文件 `src/eval.py` 中的 `eval_kernel_against_ref`）。`[B1]`
2. **KernelBench-Verified**: Meta / FAIR / Stanford, *KernelBench-Verified: Do LLM-Generated Kernels Actually Beat PyTorch?*, 2026.07 (`arXiv:2607.16241`). `[B2]`
3. **Beyond Speedups**: Nayak et al., *Beyond Speedups: Capability, Correctness, and Coverage in Agentic Kernel Generation*, 2026.12（精确 arXiv ID `[待核实]`）. `[B23]`

### 扩展阅读
4. **TileLang**: Lei Wang et al., *TileLang: A Composable Tiled Programming Model for AI Systems*, ICLR Oral (`github.com/tile-ai/tilelang`, 2025.04). `[B11]`
5. **FastKernels**: Gabriele Oliaro et al., *FastKernels: Benchmarking GPU Kernel Generation in Production*, 2026.05/10 (`arXiv:2605.23215`). `[B6]`
6. **KernelQuest**: Turing Frontier Research Lab, *Red-Teaming the Reward: A Verifier and Benchmark for Triton Kernel Optimization Agents*, NeurIPS 2026 Workshop (`arXiv:2611.38125`, 2026.11). `[B5]`
7. **SWE-Kernel-Bench**: *SWE-KERNEL-BENCH: A Live Benchmark for GPU Kernel Generation*, 2026.12 (`arXiv:2612.21630`). `[B8]`
8. **QiMeng-KernelAgent**: CAS / ISCAS, *QiMeng-KernelAgent: Closing the Feedback–Action Loop for High-Performance Kernel Generation*, 2026.12 (`arXiv:2612.18369`). `[B18]`
