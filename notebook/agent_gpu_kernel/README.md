# Agent 生成 GPU Kernel 的可靠性验证与性能泛化：全书导航与总索引

本系列学习笔记面向 **科研选题、源码研究、工程实践与 AI Infrastructure 面试**，聚焦 NVIDIA GPU 生态（CUDA、Triton、CuTe DSL、CUTLASS、TileLang、PyTorch/TorchInductor、PTX），围绕 **2 × RTX 5070 Ti（2 × 16 GB）** 硬件现实与连续案例 **RMSNorm CUDA Kernel**（对照 Softmax/GEMM）组织全书 13 章（14 篇正文，含 Ch09-A/B）与 10 项完整辅助资料。

---

## 一、全书章节索引（按推荐学习依赖顺序）

```text
主线顺序：Ch01 → Ch02 → Ch03 → Ch07 → Ch08 → Ch10 → Ch04 → Ch11 → Ch09-A → Ch09-B → Ch05 → Ch06 → Ch12 → Ch13
```

| 阶段 | 章节 | 标题与核心交付能力 | 状态 |
|---|---|---|---|
| **阶段一：Agent 工程基础** | [Ch01](./chapters/ch01_agent_fundamentals.md) | Agent Loop、Tool Calling 与 Context Engineering（纯 Python 最小 RMSNorm 编译修复 Agent） | 已完成·终审通过 |
| | [Ch02](./chapters/ch02_agent_harness_and_sandbox.md) | 代码 Agent Harness、GPU 隔离沙箱与状态管理（`spawn` 强杀、ACI、SQLite 工件库） | 已完成·终审通过 |
| | [Ch03](./chapters/ch03_gpu_kernel_agent_design.md) | 从零设计 GPU Kernel Optimization Agent 与三代 Benchmark 方法论比较 | 已完成·终审通过 |
| **阶段二：可信验证与性能评估** | [Ch07](./chapters/ch07_correctness_verification.md) | 【正确性验证专章】Kernel Contract、浮点容差推导、`compute-sanitizer` 盲区与变异测试 | 已完成·终审通过 |
| | [Ch08](./chapters/ch08_reward_hacking_and_defense.md) | 【作弊与奖励黑客专章】Sakana/KernelBench/KernelQuest 复盘与独立验证器纵深防御 | 已完成·终审通过 |
| | [Ch10](./chapters/ch10_performance_measurement.md) | 【性能测量专章】L2 Flush、交错 A/B、几何平均与 Bootstrap CI 统计检验 | 已完成·终审通过 |
| **阶段三：搜索与泛化** | [Ch04](./chapters/ch04_search_and_evolution.md) | 推理时搜索、MCTS/UCT、岛屿程序进化与 Autotuning 协同 | 已完成·终审通过 |
| | [Ch11](./chapters/ch11_generalization_and_ood.md) | 【泛化专章】三类泛化对象解耦、防数据泄露单向防火墙与 Winner's Curse 校正 | 已完成·终审通过 |
| **阶段四：进阶研究方法** | [Ch09-A](./chapters/ch09a_formal_verification_foundations.md) | 【形式化验证上篇】零基础入门：Hoare 逻辑、循环不变量、SMT、Lean 4 与 TCB | 已完成·终审通过 |
| | [Ch09-B](./chapters/ch09b_gpu_kernel_formal_verification_tensorlean.md) | 【形式化验证下篇】TensorLean 深度分析与 9 大 GPU 形式化验证系统路线辨析 | 已完成·终审通过 |
| | [Ch05](./chapters/ch05_hardware_feedback_and_roofline.md) | 硬件性能反馈、Roofline SOL 建模、`AutoProfiler` 与低开销诊断 | 已完成·终审通过 |
| | [Ch06](./chapters/ch06_rl_rlvr_and_post_training.md) | 强化学习、PPO/GRPO/RLVR 推导、多轮 Credit Assignment 与 2×16 GB 训练边界 | 已完成·终审通过 |
| **阶段五：系统与科研实践** | [Ch12](./chapters/ch12_system_level_inference_opt.md) | 从单 Kernel 到推理系统优化：融合、组合失效与 `μSmith / EngineTailor` | 已完成·终审通过 |
| | [Ch13](./chapters/ch13_research_methodology_and_mvp.md) | 四项待验证科研假设重评估与 2 × RTX 5070 Ti 两周最小验证计划 | 已完成·终审通过 |

---

## 二、十大辅助与规划资料索引

1. **全书导航与章节索引**：本文件 [README.md](./README.md)
2. **知识地图与文献综述**：[01_knowledge_map.md](./01_knowledge_map.md) ｜ [02_literature_review.md](./02_literature_review.md) ｜ [03_learning_outline.md](./03_learning_outline.md)
3. **Agent Kernel 核心术语表**：[appendix/glossary.md](./appendix/glossary.md)
4. **重要数学公式与指标速查表**：[appendix/formulas_and_metrics.md](./appendix/formulas_and_metrics.md)
5. **核心论文阅读清单与参考文献库**：[references.md](./references.md)
6. **开源项目及关键源码索引**：[appendix/opensource_code_index.md](./appendix/opensource_code_index.md)
7. **面试问题汇总（按章节索引）**：[appendix/interview_index.md](./appendix/interview_index.md)
8. **三条学习与实践路线（两周快速 / 完整系统 / 科研实践）**：[05_reading_roadmap.md](./05_reading_roadmap.md)
9. **待验证科研假设与防泄露基建蓝图**：[04_research_opportunities.md](./04_research_opportunities.md)
10. **进度追踪、逐章审核记录与仍待核实清单**：[PROGRESS.md](./PROGRESS.md) ｜ [REVIEW_LOG.md](./REVIEW_LOG.md) ｜ [UNVERIFIED.md](./UNVERIFIED.md)
