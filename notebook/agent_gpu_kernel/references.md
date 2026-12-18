# 参考文献、一手信源汇总与检索日志（修订版）

本文件汇总已核实的一手论文、开源仓库与官方文档，并附完整检索波次日志与待核实清单，支持中断恢复。

---

## 1. 一手文献与资源索引

### A. Agent 基础、Harness、进化搜索与 RLVR

| 编号 | 标题 | 作者 / 机构 | 时间 | 来源 / 标识 | 核实状态 |
|---|---|---|---|---|---|
| [A1] | ReAct: Synergizing Reasoning and Acting in Language Models | Yao et al. | 2022.10 / ICLR 2023 | `arXiv:2210.03629` | 已核实一手出处 |
| [A2] | Reflexion: Language Agents with Verbal Reinforcement Learning | Shinn et al. | 2023.03 / NeurIPS 2023 | `arXiv:2303.11366` | 已核实一手出处 |
| [A3] | Building Effective Agents / Effective Context Engineering / Harnesses for Long-Running Agents | Anthropic | 2024.12 – 2025 | anthropic.com 官方指南 | 已核实官方文档 |
| [A4] | SWE-agent & `mini-swe-agent` | Yang et al. (Princeton) | NeurIPS 2024 – 2026 | `github.com/SWE-agent/SWE-agent` (`sweagent/agent/agents.py`); `github.com/SWE-agent/mini-swe-agent` (`src/minisweagent/agents/default.py`) | 已核实源码路径与关键函数；精确 commit SHA 待本地 clone 核实 |
| [A5] | OpenHands | All Hands AI / 社区 | 2024 – 2026 | openhands.dev / GitHub | 已核实官方项目 |
| [A6] | Mathematical discoveries from program search with large language models (FunSearch) | Romera-Paredes et al. (DeepMind) | *Nature* 2024 | *Nature* 2024 | 已核实一手出处 |
| [A7] | AlphaEvolve: A coding agent for scientific and algorithmic discovery | Novikov et al. (DeepMind) | 2025.05 – 06 | DeepMind Whitepaper / arXiv | 已核实一手出处 |
| [A8] | ShinkaEvolve: Towards Open-Ended And Sample-Efficient Program Evolution | Lange et al. (Sakana AI) | 2025.09 / ICLR 2026 | arXiv / ICLR 2026 | 已核实一手出处（精确 arXiv ID 待补录） |
| [A9] | DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning | DeepSeek-AI | 2025.01 | `arXiv:2501.12948` | 已核实一手出处 |
| [A10] | Murphy & TCPO (Multi-turn GRPO / Turn-Level Credit Assignment) | arXiv 2025–2026 | 2025 末 – 2026 | arXiv | 摘要已检索，精确 arXiv ID 待核实 |

### B. GPU Kernel 基准、生成系统与推理系统延伸

| 编号 | 标题 | 作者 / 机构 | 时间 | 来源 / 标识 | 核实状态 |
|---|---|---|---|---|---|
| [B1] | KernelBench: Can LLMs Write Efficient GPU Kernels? | Ouyang et al. (Stanford/Princeton) | 2025.02 / ICML 2025 | `arXiv:2502.10517` | 已核实一手出处 |
| [B2] | KernelBench-Verified: Do LLM-Generated Kernels Actually Beat PyTorch? | Meta / FAIR / Stanford | 2026.07 | `arXiv:2607.16241` | 已核实一手出处 |
| [B3] | TritonBench / RealisticTritonBench | Li et al. / — | 2025.02 / 2026.08 | `arXiv:2502.14752` / `arXiv:2608.12004` | 已核实 arXiv ID |
| [B4] | MultiKernelBench | — | 2025.07 | `arXiv:2507.17773` | 已核实 arXiv ID |
| [B5] | KernelQuest: Red-Teaming the Reward: A Verifier and Benchmark for Triton Kernel Optimization Agents | Turing Frontier Research Lab | 2026.11 / NeurIPS 2026 Wkshp | `arXiv:2611.38125` | 已核实一手出处 |
| [B6] | FastKernels: Benchmarking GPU Kernel Generation in Production | Oliaro et al. (Snowflake/CMU/UCSD) | 2026.05 (v2 2026.10) | `arXiv:2605.23215` | 已核实一手出处（37% = 26/71 L3 composed failure） |
| [B7] | Are LLM-Generated GPU Kernels Production-Ready? (Atrex-Bench) | Lingyun Yang et al. (Alibaba) | 2026.07 | `arXiv:2607.14541` | 已核实一手出处 |
| [B8] | SWE-KERNEL-BENCH: A Live Benchmark for GPU Kernel Generation | — | 2026.12 | `arXiv:2612.21630` | 已核实 arXiv ID |
| [B9] | CUDA-L1: Improving CUDA Optimization via Contrastive RL | Li et al. | 2025.07 | `arXiv:2507.14111` | 已核实一手出处 |
| [B10] | Kevin: Multi-Turn RL for Generating CUDA Kernels (Kevin-32B) | Stanford & Cognition AI | 2025.07 | `arXiv:2507.11948` | 已核实一手出处 |
| [B11] | TileLang: A Composable Tiled Programming Model for AI Systems | Wang et al. (PKU & MSRA) | 2025.04 / ICLR Oral | arXiv / `github.com/tile-ai/tilelang` | 已核实一手出处 |
| [B12] | Astra (Multi-agent CUDA optimization for SGLang) | — | 2025.09 | `arXiv:2509.07506` | 已核实 arXiv ID |
| [B13] | CudaForge: An Agent Framework with Hardware Feedback for CUDA Kernel Optimization | Zhang et al. | 2025.11 | `arXiv:2511.01884` | 已核实一手出处 |
| [B14] | KEET: Explaining Performance of GPU Kernels Using LLM Agents | Joshua H. Davis et al. | 2026.05 | `arXiv:2605.04467` | 已核实一手出处 |
| [B15] | KernelEvolve: Scaling Agentic Kernel Coding for Heterogeneous AI Accelerators at Meta | Meta | 2025.12 | `arXiv:2512.23236` | 已核实一手出处 |
| [B16] | KernelAgent | Cheng et al. (Meta / PyTorch) | 2026 初 | pytorch.org / arXiv | 已核实官方来源，精确 ID 待补录 |
| [B17] | QiMeng-Kernel | Zhu et al. (CAS) | 2025.11 | `arXiv:2511.20100` | 已核实一手出处 |
| [B18] | QiMeng-KernelAgent | CAS / ISCAS | 2026.12 | `arXiv:2612.18369` | 已核实一手出处 |
| [B19] | KernelOPT: Dispatch-Aware Agentic Search for GPU Kernel Optimization | Poddar et al. | 2026.09 | `arXiv:2609.30059` | 已核实一手出处 |
| [B20] | μSmith / EngineTailor | — | 2026.11 | `arXiv:2611.37129` | 已核实 arXiv ID |
| [B21] | AI CUDA Engineer Postmortem & `robust-kbench` | Sakana AI + 社区审计 | 2025.02 | sakana.ai / `github.com/SakanaAI/robust-kbench` | 双源交叉核实 |
| [B22] | KForge (与 Auto-KForge 演进) | — | 2026.06 | `arXiv:2606.02963` | 已核实 `KForge` arXiv ID；`Auto-KForge` 源码细节待核实 |
| [B23] | Beyond Speedups: Capability, Correctness, and Coverage in Agentic Kernel Generation | Nayak et al. | 2026.12 | 预印本/研讨会（arXiv ID 待核实） | 摘要已检索，原文待核实 |
| [B24] | Less Is More: Learning What to Profile for GPU Kernel Optimization (AutoProfiler) | — | 2026.10 | `arXiv:2610.36576` | 已核实 arXiv ID |

### C. 可靠性验证、测试充分性与形式化验证

| 编号 | 标题 | 作者 / 机构 | 时间 | 来源 / 标识 | 核实状态 |
|---|---|---|---|---|---|
| [C1] | TensorLean: Formal Verification of Production GPU Kernels | Columbia & CertiK | 2026.12 | `arXiv:2612.05654` / `github.com/TensorLean/TensorLean` | 已核实一手论文与仓库 |
| [C1b] | Formalizing PTX in Lean to Prove GPU Kernel Correctness (Lachesis) | — | 2026.11 | `arXiv:2611.04447` | 已核实 arXiv ID 与独立定位（PTX 语义底座） |
| [C2] | KCert: A Verified Optimizing Compiler for GPU Kernels | Venkatesh et al. (UT Austin) | 2026.12 | `arXiv:2612.18795` | 已核实一手出处 |
| [C3] | LARK: Lean-Assisted Reasoning for LLM-Generated GPU Kernels | Zhang et al. | 2026.11 | `arXiv:2611.02028` | 已核实一手出处 |
| [C4] | Volta: Equivalence Checking of ML GPU Kernels | — | 2025.11 | `arXiv:2511.12638` | 已核实 arXiv ID |
| [C5] | Racer: Hunting GPU Kernel Bugs with Symbolic Equivalence Checking | — | 2026.10 | `arXiv:2610.28429` | 已核实一手出处 |
| [C6] | VeriTile: Machine-Checked Verification of Triton Kernels with LLM Agents | — | 2026.12 | `arXiv:2612.23724` | 已核实一手出处 |
| [C7] | RESOLVE: Language-Agnostic Validation of GPU Kernels Through Testing, Reduction, and Proof | — | 2026.10 | `arXiv:2610.05683` | 已核实一手出处 |
| [C8] | GPUVerify / Faial / Alive2（经典形式化验证） | Betts et al.; Cogumbreiro et al.; Lopes et al. | 2012–2021 | OOPSLA/TOPLAS; CAV; PLDI | 已核实经典出处 |
| [C9] | The Correctness Illusion in LLM-Generated GPU Kernels | Dipankar Sarkar (ASU) | 2026.06 (v2 2026.07) | `arXiv:2606.20128` | 已核实一手出处 |
| [C10] | Measuring the Checker: Mutation Analysis for GPU-Kernel Benchmark Oracles | Du et al. | 2026.09 | `arXiv:2609.22220` | 已核实一手出处 |
| [C11] | KernelMutate: Mutation-Guided Validation of Generated GPU Kernels | Li et al. | 2026.11 | `arXiv:2611.15441` | 已核实一手出处（已核对 source-guided vs independent） |
| [C12] | cuFuzz / GPU-Fuzz / Compute Sanitizer / QuickCheck & Mutation Testing | NVIDIA Research / 经典文献 | 2000 – 2026 | nvidia.com / arXiv / ICFP / IEEE TSE | 已核实官方与经典来源 |

### D. 性能测量与经典编译/自动调优

| 编号 | 标题 | 作者 / 机构 | 时间 | 来源 / 标识 | 核实状态 |
|---|---|---|---|---|---|
| [D1] | `triton.testing.do_bench` & NVIDIA NVML/NCU Docs | Triton / NVIDIA | 持续更新 | triton-lang.org / docs.nvidia.com | 已核实官方文档 |
| [D2] | Halide / TVM / Ansor / STOKE / Triton / PyTorch 2 | Ragan-Kelley; Chen; Zheng; Schkufza; Tillet; Ansel | 2013 – 2024 | PLDI / OSDI / ASPLOS / MAPL | 已核实经典一手出处 |

---

## 2. 检索过程日志与待核实清单

### 检索波次记录（2026-12-18）
- **Wave 1–4（首轮全景调研）**：完成 A–E 五板块核心论文、争议事件双源核实与经典奠基文献收集。
- **Wave 5（审核后定向纠偏与补查）**：
  - 分别核实 `Lachesis`（`2611.04447`）、`TensorLean`（`2612.05654`）、`KCert`（`2612.18795`）、`LARK`（`2611.02028`）、`Racer`（`2610.28429`）各自技术路线与边界；
  - 补充检索并核实 `KernelQuest`（`2611.38125`）、`VeriTile`（`2612.23724`）、`RESOLVE`（`2610.05683`）、`KForge`/`Auto-KForge`（`2606.02963`）、`Beyond Speedups`、`AutoProfiler`（`2610.36576`）；
  - 纠偏 `FastKernels` 37% 精确统计含义（26/71 L3 composed failure）；
  - 重新核实 `KernelMutate`（`2611.15441`）与候选 1、`Auto-KForge`/`Beyond Speedups` 与候选 2 的真实重叠度；
  - 核实 `SWE-agent/mini-swe-agent`（`src/minisweagent/agents/default.py`）与 `SWE-agent/SWE-agent`（`sweagent/agent/agents.py`）的真实源码路径与关键函数。

### 待核实项（下一阶段精读/本地实测时逐一消项）
1. 本地 `git clone` 核实 `mini-swe-agent`、`SWE-agent`、`KernelBench`、`robust-kbench`、`TensorLean` 的精确 release tag 与 commit SHA。
2. 精读 `KernelMutate`（`2611.15441`）、`KForge`/`Auto-KForge`（`2606.02963`）与 `Beyond Speedups` 全文，精确界定候选 1、候选 2 与现有工作的差异化边界。
3. 核实 `Lachesis`（`2611.04447`）与 `TensorLean`（`2612.05654`）在作者团队与代码库上的精确继承/独立关系。
4. 在远程原生 Linux 实测 RTX 5070 Ti（Blackwell 消费级）下 `compute-sanitizer`、`ncu` 权限与 `--lock-gpu-clocks` 行为。
