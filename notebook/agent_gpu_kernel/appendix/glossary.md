# Agent GPU Kernel 核心术语表（Glossary）

| 英文术语 | 中文释义 | 核心定义与本系列定位 | 首次详解章节 |
|---|---|---|---|
| **Agent Loop** | 代理主循环 | `组装上下文 → LLM 推理 → 解析 tool_calls → 本地执行 → 观测回填 → 预算检查` 的受控 `while` 循环 | Ch01 |
| **Workflow** | 确定性工作流 | 由外部代码硬编码控制流与分支的流水线；在 Kernel 系统中负责编译、验证、计时等不可妥协环节 | Ch01 |
| **Tool Calling** | 工具调用 | LLM 按 JSON Schema 输出结构化调用请求，由宿主程序在本地/沙箱执行后按 `tool_call_id` 回填观测的协议 | Ch01 |
| **Context Engineering** | 上下文工程 | 把有限上下文窗口当 RAM 管理：工具日志降噪、当前文件替换、周期性压缩（Compaction）与按需检索（JIT） | Ch01 |
| **Agent Harness** | 代理底座/操作系统层 | 包裹 LLM 的工程基础设施（ACI、隔离沙箱、状态机、预算账本、事件日志） | Ch02 |
| **ACI** | 代理-计算机接口 | Agent-Computer Interface（源自 SWE-agent），专为 LLM 定制的高信噪比、防越权工具接口 | Ch02 |
| **CUDA Sticky Error** | CUDA 粘滞错误 | 如 `cudaErrorIllegalAddress` 一旦触发便永久污染所在进程的 CUDA Primary Context，必须靠独立 `spawn` 子进程隔离 | Ch02 |
| **Short-Circuit Gating** | 短路门控 | 编译不过不跑 Oracle，Oracle 不过绝不跑性能测速的确定性评测顺序 | Ch03 |
| **$\text{fast}_p$** | 联合加速达标率 | 通过正确性且相对基线加速超过 $p$ 倍的任务占比（源自 KernelBench） | Ch03 / Ch10 |
| **Kernel Contract** | 算子契约 | 显式规定输入合法域、数值容差、状态与显存副作用、并发与终止保证的完整规格 | Ch07 |
| **Mutation Score** | 变异杀死率 | 注入非等价代码故障（mutants）后被 Oracle 成功拦截的比例，用于量化测试集本身充分性 | Ch07 |
| **Ghost Buffer** | 幽灵缓冲（显存残留作弊） | 候选代码跳过计算，读取同进程参考实现残留在显存分配器中的历史结果（Sakana 2025 典型案例） | Ch08 |
| **Memory Poisoning** | 内存投毒 | 执行候选前向输出 buffer 预填随机脏值或 `NaN`，拦截跳过写入或复用旧显存的作弊与 bug | Ch08 |
| **L2 Cache Flush** | L2 缓存清空 | 计时前流式写入超大缓冲（如 Triton `256 MB zero_()`）逐出 L2 旧数据以测冷缓存带宽 | Ch10 |
| **Interleaved A/B** | 交错配对测量 | 随机序交替运行基线与候选（`Base / Cand`）以抵消温度、功耗与 Boost 频率慢漂移 | Ch10 |
| **Equal-Budget** | 等预算对照 | 对齐总 LLM Token/费用或总 GPU 评估预算的公平消融实验原则 | Ch04 / Ch10 / Ch13 |
| **UCT / UCB1** | 树搜索置信上界 | 在 MCTS 中以“历史收益均值 + Hoeffding 不确定性奖励”平衡探索与利用 | Ch04 |
| **Novelty Rejection** | 新颖性拒绝采样 | 在送入昂贵 GPU 评测前过滤与种群高度雷同的代码变异（源自 ShinkaEvolve），仅用于性能变异 | Ch04 |
| **Winner's Curse** | 赢家诅咒（选择偏差） | 在 $N$ 个带噪声测速候选中取最大值导致的系统性正向高估（按 $\sigma\sqrt{2\ln N}$ 增长） | Ch11 |
| **Generalization Gap** | 泛化差距 | 开发集与严格留出 OOD 测试集之间的对数加速比落差 $\ln(G_{\text{dev}}/G_{\text{ood}})$ | Ch11 |
| **Hoare Triple / Loop Invariant** | 霍尔三元组 / 循环不变量 | $\{P\}\ C\ \{Q\}$ 与在循环前后恒成立的归纳性质，用于一次证明任意长度循环正确性 | Ch09-A |
| **SMT Solver** | 可满足性模理论求解器 | 如 Z3/CVC5，用反证法检验 $P \land \neg Q$ 是否存在反例（`UNSAT`=证真，`SAT`=反例，`UNKNOWN`=未决） | Ch09-A |
| **TCB** | 可信计算基 | Trusted Computing Base，形式化证明未去验证、但结论依赖其正确性的最小底层组件集合（如 `ptxas`→SASS） | Ch09-A / Ch09-B |
| **SOL / Capability** | 理论光速上限 / 达成率 | Speed-of-Light 理论最小耗时 $T_{\text{SOL}}$ 与实测耗时之比 $T_{\text{SOL}}/T_{\text{meas}}$ | Ch05 / Ch10 |
| **RLVR / GRPO** | 可验证奖励 RL / 组相对策略优化 | 用程序确定性验证代替神经奖励模型；GRPO 用组内相对奖励归一化省去 Critic 网络 | Ch06 |
| **Credit Assignment** | 信用分配 | 多轮 Agent RL 中分辨哪一轮动作真正导致成功或失败的核心难题 | Ch06 |
