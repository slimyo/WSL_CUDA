# 第 1 章：LLM Agent 的底层原理——Loop、Tool Calling 与 Context Engineering

> **写作位次**：第 1 篇（对应主线顺序 `Ch01 → Ch02 → Ch03 → Ch07 → ...`）
> **贯穿案例**：FP16 输入 / FP32 累加的 **RMSNorm CUDA Kernel** 编译失败 → Agent 接收 `nvcc` 报错反馈 → 诊断并修复通过编译的完整过程。
> **来源标签约定**：`[论文方法]`、`[作者报告]`、`[第三方复现]`、`[本项目实测]`、`[教学示例]`、`[研究推断]`、`[待核实]`（已与全书统一）。

---

## 1. 本章解决什么问题

当你具备 CUDA、Triton 或 CuTe 编程经验，第一次尝试让 LLM 自动编写和优化 GPU Kernel 时，往往会踩进两个极端误区：
1. **把它当成单次聊天**：把需求一股脑贴进 Prompt，模型吐出一段带语法错误或未定义变量的 CUDA 代码，任务就结束了——模型根本不知道 `nvcc` 报了什么错、寄存器有没有溢出。
2. **盲目套用重型 Agent 框架**：引入层层封装的多 Agent 编排库，结果报错堆栈埋在十几层抽象里，既看不清每次请求到底发了哪些 token、也不知道为什么 Agent 会在第 6 轮开始反复输出同样的错误补丁。

**本章解决的核心问题**：撕开 Agent 框架的黑盒，讲透 **LLM、Workflow、Agent 的边界**，剖析 **Agent Loop、Tool Calling、ReAct/Planning/Reflection/Memory 与 Context Engineering 的底层运行机制**，并展示如何**不依赖任何复杂 Agent 框架**，用纯 Python 写出一个可控、带预算熔断、面向 GPU Kernel 编译排错的最小 Agent。

---

## 2. 前置知识与学习目标

- **前置知识**：熟悉 Python 基础、HTTP/JSON 基本概念，以及 CUDA C++ 编译流程（如 `nvcc`、`ptxas -v`、warp shuffle 与 shared memory）。**不假设**已学过 LLM Agent 框架、强化学习或形式化验证。
- **核心学习目标（学完后可独立运用的能力）**：
  1. 面对一个具体 GPU 工程需求，能准确拆分“哪些步骤必须写死为确定性 Workflow，哪些步骤才交给自主 Agent”。
  2. 能画出 Tool Calling 的完整请求/响应 JSON 数据流，并清楚“LLM 本身从不执行任何代码”。
  3. 能定量估算多轮循环的上下文 token 增长，并设计针对编译器日志的上下文裁剪与压缩策略。
  4. **核心实战能力**：能不依赖任何第三方 Agent 编排框架，仅用标准 Python + 模型 API，独立写出一个带工具注册、状态追踪、预算控制与终止条件的最小 GPU Kernel 编译-修复 Agent。

---

## 3. 技术背景与演进

LLM 从“文本补全器”演进为“能操作编译器和 GPU 环境的自主代码 Agent”，经历了四个关键拐点：

1. **单次生成与纯文本推理（2022 前后）**：早期的 Prompting 和 Chain-of-Thought（CoT）都在纯文本空间内做开环推理——模型一旦在中间一步记错某个 CUDA 内置函数签名（例如漏掉 `__shfl_down_sync` 的活跃线程掩码），后续推理就会基于错误前提一路跑偏，因为没有任何外部现实世界信号把它拉回来。
2. **推理与行动交织（ReAct, 2022–2023）**：`[论文事实]` Yao 等人提出 ReAct（ICLR 2023，`arXiv:2210.03629`），把文本推理（Thought）与外部环境交互（Action → Observation）交织在同一条生成轨迹中，首次让模型具备了“看反馈、改计划”的闭环能力。紧接着，Shinn 等人提出 Reflexion（NeurIPS 2023，`arXiv:2303.11366`），在“不更新模型权重”的前提下引入跨轮语言反思与情景记忆，成为无训练迭代改代码的直接原型。
3. **原生 Tool Calling 与代码 Agent 专用接口（2023–2024）**：早期靠正则表达式从自由文本里抠 `Action: ...` 极其脆弱；主流大模型随后在后训练阶段原生支持结构化 **Tool Calling（Function Calling）**，以符合 JSON Schema 的结构输出工具名与参数。2024 年 `SWE-agent`（NeurIPS 2024）进一步证明，为代码任务设计干净的 **Agent-Computer Interface（ACI）** 往往比堆砌复杂提示词收益更大。
4. **从 Prompt Engineering 走向 Context Engineering 与极简 Harness（2024 末–2026）**：`[作者报告]` Anthropic 在 *Building Effective Agents*（2024.12）与 *Effective Context Engineering for AI Agents*（2025）中确立了现代共识——模型相当于 **CPU**，有限的上下文窗口相当于 **RAM**，外围执行环境与状态机（**Harness**）相当于 **操作系统**。工业界和开源界（如 `mini-swe-agent`）迅速从臃肿的多层框架回归到**极简核心 Loop + 高信噪比上下文工程 + 强隔离外部工具**。

---

## 4. 核心概念与底层机制

### 4.1 LLM、Workflow 与 Agent 的区别与联系

三者不是替代关系，而是**自主权逐步升高、确定性逐步降低**的谱系（`[作者报告]` Anthropic, 2024.12）：

| 维度 | 普通 LLM 调用 | Workflow（确定性工作流） | Agent（自主代理） |
|---|---|---|---|
| **控制流归属** | 无循环，单次 `prompt → response` | 由外部 Python/C++ 代码**硬编码**控制步骤与分支 | 由 LLM 根据每一步的环境观测**动态决定**下一步调什么工具、改哪段代码、何时停止 |
| **执行特征** | 开环，无环境反馈 | 确定性编排（如：编译 → 对拍 → 计时三步固定顺序） | 闭环，多轮试错（如：报错就查头文件、溢出就调块大小、通过就停） |
| **可预测性与成本** | 最高可预测性，最低成本 | 高可预测性，易于防作弊和审计 | 较低可预测性，步数和 token 消耗浮动，可能陷入循环 |
| **在 GPU Kernel 任务中的最佳定位** | 单次代码解释、生成初始草稿 | **编译隔离、Kernel Contract 验证、内存投毒、L2 Flush 计时** | **报错归因、定位瓶颈、生成补丁、决定搜索方向** |

`[研究推断]` **对 GPU Kernel 优化而言，最致命的架构错误是把评测放进 Agent 的自由控制流里**（例如让 Agent 自己写测试脚本并自己决定怎么计时）。正确的工程形态是：**外层/评测侧为严格确定性 Workflow，内层改写决策侧为受控 Agent Loop**。

### 4.2 Agent Loop 的底层执行机制

剥离掉所有商业框架的营销名词后，任何单 Agent 系统的最底层都是一个带状态机和退出条件的 `while` 循环：

1. **组装输入上下文**：将固定系统指令（System Prompt）、工具定义清单（Tools Schema）以及当前消息历史（`messages`）打包发送给 LLM API。
2. **模型推理决策**：LLM 在一次前向推理中输出两部分内容（之一或全部）：
   - 文本内容（推理过程、诊断分析，或最终答复）；
   - 一个或多个结构化工具调用请求（`tool_calls`）。
3. **停止判定（无工具调用或显式完成）**：若模型未发起 `tool_calls`（或调用了专用的 `finish` 工具），且满足外部验收条件，循环终止。
4. **本地 Harness 执行工具**：**外部 Python 宿主程序**解析 `tool_calls` 中的函数名和 JSON 参数，在本地或沙箱中真实运行该函数（如调用 `nvcc` 编译），拿到返回结果。
5. **观测回填与上下文维护**：宿主程序把执行结果格式化为 `tool` 角色消息（通过 `tool_call_id` 与刚才的调用一一绑定），经降噪/压缩后追加进 `messages`，并更新步数、token 与时间预算计数器。
6. **预算/熔断检查**：若未超预算且未触发连续失败熔断，回到第 1 步开始下一轮。

> **关键认知**：LLM 是一个无状态的纯函数 $y = f_\theta(\text{messages})$。它本身**没有持久内存，也不能执行任何本地命令**；所有“记忆感”都来自宿主程序把历史 `messages` 再次传回去，所有“行动力”都来自宿主程序替它执行工具再把结果喂回去。

### 4.3 Tool Calling 的实际数据流

初学者最常困惑的是“大模型怎么能调用我本机的 `nvcc`？”。实际底层完全是结构化文本与 JSON 协议的往返：

1. **声明阶段（Host → LLM）**：宿主程序在 API 请求的 `tools` 字段中，用 JSON Schema 声明可用工具的名称、自然语言描述、参数名、类型与必填项。例如声明 `compile_cuda(source_path, arch)`。模型服务后端会把这份 Schema 注入模型能看到的特殊格式提示词中。
2. **请求调用阶段（LLM → Host）**：模型看到用户需要修复 CUDA 编译错误后，不输出普通聊天结束语，而是生成一段受格式约束的结构化输出（API 层面解析为 `finish_reason: "tool_calls"`）：
   ```json
   {
     "role": "assistant",
     "content": "我先尝试编译 rmsnorm.cu，查看 nvcc 的具体报错行号。",
     "tool_calls": [
       {
         "id": "call_001",
         "type": "function",
         "function": {
           "name": "compile_cuda",
           "arguments": "{\"source_path\": \"rmsnorm.cu\", \"arch\": \"sm_89\"}"
         }
       }
     ]
   }
   ```
   *(注：`[教学示例]`，具体架构号如 RTX 5070 Ti 对应的 Blackwell 架构 flag 需按本机 CUDA Toolkit 版本核实。)*
3. **本地执行阶段（Host 内部）**：宿主程序拿到 `call_001`，从工具注册表查到 `compile_cuda`，校验 JSON 参数类型（防范模型拼错参数名或路径穿越），在子进程里执行 `nvcc -O3 -lineinfo --ptxas-options=-v ...`，捕获 `returncode`、`stdout`、`stderr`。
4. **观测回填阶段（Host → LLM）**：宿主程序把执行结果压缩整理为 `role: "tool"` 的消息，**必须携带完全匹配的 `tool_call_id: "call_001"`**，追加到 `messages` 末尾，再发起下一次 API 请求：
   ```json
   {
     "role": "tool",
     "tool_call_id": "call_001",
     "content": "{\"ok\": false, \"exit_code\": 2, \"errors\": [\"rmsnorm.cu(14): error: identifier '__half' is undefined\", \"rmsnorm.cu(21): error: no instance of overloaded function '__shfl_down_sync' matches the argument list\"], \"ptxas\": null}"
   }
   ```

### 4.4 ReAct、Planning、Reflection 与 Memory

这四个高频词分别对应 Agent 循环中不同粒度的认知与状态机制：

- **ReAct（Reasoning + Acting）**：单步微观节奏——“先想明白为什么调用这个工具（Thought），再调用（Action），再读懂结果（Observation）”。在 GPU 排错中，先让模型在 `content` 里显式写出报错归因，再调用 `patch_file`，能显著减少盲目乱改代码的概率。
- **Planning（规划）**：中宏观任务分解。面对“把一个朴素 RMSNorm 优化到逼近显存带宽上限”这种多目标任务，先规划阶段性子目标（阶段 1 保证编译与单步数值正确 → 阶段 2 向量化访存 `float4`/`half2` → 阶段 3 warp 归约消除共享内存冗余同步），避免 Agent 在还没修好编译时就急着做激进循环展开。
- **Reflection（反思）**：失败后的显式归因机制（源自 `Reflexion` `[A2]`）。不是把报错原样塞回去让模型“再试一次”，而是要求模型总结：**“上一轮修改假设是什么？为什么失败了？哪条错误思路后续禁止重复？”**
- **Memory（记忆分层）**：对应计算机存储层级，GPU Kernel Agent 至少区分三类记忆：
  1. **短期工作记忆（Working Memory）**：当前活跃在 LLM 上下文窗口里的 `messages`（当前代码版本、最近 1–2 轮 diff 与报错）。
  2. **情景记忆（Episodic Memory）**：保存在窗口外部（本地 JSON/SQLite/Git）的历史尝试记录（哪次 patch 修复了什么错、哪些编译选项触发了寄存器溢出、历史各候选耗时）。
  3. **语义/领域知识记忆（Semantic Memory）**：相对静态的硬件与编程手册知识（目标 GPU 的共享内存上限、warp 大小、`__shfl_down_sync` 签名规范、常见 `nvcc` 报错对照表），按需检索注入，而非一次性塞满窗口。

### 4.5 Context Engineering（上下文工程）

`[作者报告]` Anthropic（2025）明确区分了 Prompt Engineering 与 **Context Engineering**：前者关注“开头那段静态指令怎么写得漂亮”，后者关注**“在整个多轮循环生命周期内，如何动态筛选、压缩、替换进入上下文窗口的每一个 token，使模型在有限注意力预算下保持最高信噪比”**。

在 GPU Kernel 场景中，上下文污染极快发生：一次模板报错（尤其涉及 CuTe / CUTLASS C++ 模板实例化失败）可能瞬间吐出 4,000+ token 的嵌套类型展开，连续试错 5 轮就会把窗口塞满垃圾，导致模型“遗忘”最初的算子契约甚至重复引入刚修好的 bug。

四个核心 Context Engineering 手段：
1. **工具输出结构化降噪（Observation Filtering）**：在工具层用正则/解析器提取前 $k$ 条核心 `error:` 行、出错行上下文 ±3 行以及 `ptxas -v` 的 `registers` / `smem` / `spills` 字段，丢弃重复的模板堆栈噪音。
2. **文件当前态替换（State Overwriting）**：不要在历史消息里同时保留 `rmsnorm.cu` 的 v1、v2、v3、v4 四个完整副本；只在上下文固定位置保留**当前最新完整代码** + 过去轮次的**精简摘要/diff**。
3. **周期性压缩（Compaction）**：当历史轮次超过阈值（如每 4 轮或上下文占用超 60%），把早期已解决的试错过程压缩成 3–5 条结构化“已验证事实与避坑清单”。
4. **按需检索（Just-in-Time Retrieval）**：不在 System Prompt 塞入整本 CUDA Programming Guide；仅当检测到特定报错关键词（如 `__shfl_down_sync` 或 `mma.sync`）时，才按需注入对应 API 签名片段。

### 4.6 状态表示、预算管理与终止条件

把 Agent 从“演示脚本”变成“可重复实验系统”，必须在代码中显式维护一个独立于 LLM 对话历史的 **`AgentState`** 对象：

- **显式状态表示**：
  - `step`：当前循环轮次；
  - `artifact_version` / `current_code`：当前最新内核源码及哈希（用于检测模型是否“原地踏步”产出与历史完全相同的代码）；
  - `last_compile_status` / `best_verified_artifact`：编译与验证状态；
  - `consecutive_failures`：连续工具调用失败或连续未改善计数；
  - `budget`：已消耗的 `prompt_tokens`、`completion_tokens`、估算 API 成本、累计墙钟时间 `elapsed_sec`。
- **四维预算管理（Budget Guard）**：
  1. **最大步数（`max_steps`）**：如编译修复阶段设 `max_steps = 8`，防止无限拉锯；
  2. **Token / 费用上限（`max_total_tokens` / `max_cost_usd`）**：单次 API 调用前检查累计成本，避免长上下文失控烧钱；
  3. **墙钟时间上限（`max_wall_time_sec`）** + **单工具超时（`tool_timeout_sec`）**：防止 `nvcc` 模板死循环编译或 GPU kernel 死锁卡死整个实验；
  4. **重复状态熔断（Stagnation Guard）**：若连续 2–3 轮编译后代码哈希完全未变、或相同报错签名连续出现 3 次，强制触发一次显式 Reflection 提示或直接终止。
- **终止条件（Exit Conditions）**：必须由**外部确定性代码验证**，不能仅听信 LLM 口头宣称“我已经修好了”：
  - `SUCCESS`：通过外部确定性工具检查（本章为 `nvcc` 零错误编译且满足基础资源检查；后续章节扩展为通过 Kernel Contract + Sanitizer + 达标测速）；
  - `BUDGET_EXHAUSTED`：触达步数、token 或墙钟上限；
  - `STAGNATED`：触发重复错误/代码无变化熔断；
  - `FATAL_ERROR`：沙箱异常或不可恢复 API 错误。

---

## 5. 必要的数学公式及推导

以下三个简洁模型直接指导 Agent Loop 的上下文压缩与预算设定（均为 `[教学示例]` / `[研究推断]`）：

### 5.1 有限视野部分可观测状态转移（POMDP 视角）

将 Agent 的单次运行建模为离散时间受控状态转移：
$$h_t = (s_0, a_1, o_1, \dots, a_t, o_t), \qquad c_t = \mathcal{C}(h_t, \mathcal{M}_{\text{ext}})$$
$$a_{t+1} \sim \pi_\theta(\cdot \mid c_t), \qquad (s_{t+1}, o_{t+1}) = \mathcal{E}(s_t, a_{t+1})$$
- $s_t$ 是真实环境状态（磁盘上的 `rmsnorm.cu`、编译产物、GPU 状态）；
- $o_t$ 是工具返回的局部观测（例如被截断后的 `nvcc` 错误摘要），Agent 无法直接观察完整底层状态，因此属于**部分可观测**；
- $\mathcal{C}(\cdot)$ 正是 **Context Engineering 压缩算子**，它从完整历史 $h_t$ 与外部记忆 $\mathcal{M}_{\text{ext}}$ 中构造出受上下文窗口上限 $L_{\max}$ 约束的活跃上下文 $c_t$（满足 $|c_t| \le L_{\max}$）；
- $\pi_\theta$ 为固定权重的 LLM 策略，$\mathcal{E}$ 为确定性外部执行环境（Harness）。

### 5.2 无上下文压缩时的二次方 Token 成本推导

设初始系统提示与任务描述长度为 $L_0$，每轮交互平均新增消息长度（模型输出 + 工具返回观测）为 $\bar{\Delta}$。
- **若不做任何上下文压缩（Naive Append）**：第 $t$ 轮（$t = 1, \dots, T$）需要发送的输入 token 数为：
  $$L_t^{\text{naive}} = L_0 + (t - 1)\bar{\Delta}$$
  跑满 $T$ 轮的**累计输入 token 总量**为等差数列求和：
  $$C_{\text{in}}^{\text{naive}}(T) = \sum_{t=1}^{T} \left(L_0 + (t-1)\bar{\Delta}\right) = T L_0 + \frac{T(T-1)}{2}\bar{\Delta} = O(T^2 \bar{\Delta})$$
- **若采用固定工作窗口压缩（Compaction）**：每轮只保留 $L_0$ + 最新完整代码 $L_{\text{code}}$ + 固定上限的压缩摘要 $L_{\text{sum}}$ + 最近 $k$ 轮精细交互（记稳态总长 $L_{\text{cap}} \ll L_0 + T\bar{\Delta}$），则累计输入 token 总量降至**线性增长**：
  $$C_{\text{in}}^{\text{compact}}(T) \le T \cdot L_{\text{cap}} = O(T L_{\text{cap}})$$

**量化直觉**（`[教学示例]`）：设 $L_0 = 1500$，每轮原始 `nvcc` 报错 + 代码占 $\bar{\Delta} = 2500$ token，跑 $T = 12$ 轮：
- 不压缩累计输入：$12 \times 1500 + \frac{12 \times 11}{2} \times 2500 = 18{,}000 + 165{,}000 = 183{,}000$ tokens（第 12 轮单次输入高达 $29{,}000$ tokens，充斥过时报错）；
- 压缩控稳态在 $L_{\text{cap}} = 4500$ tokens：12 轮累计输入不超过 $12 \times 4500 = 54{,}000$ tokens，**输入开销降幅超过 70%**，且每轮注意力集中在最新代码与未解错误上。

### 5.3 多轮修复成功率与预算边际收益模型

设第 $t$ 轮在获得前 $t-1$ 轮错误反馈后的条件修复成功率为 $p_t = P(\text{fix at } t \mid \text{failed } 1\dots t-1)$，则在预算 $T$ 步内累计成功率为：
$$P(\text{success} \le T) = 1 - \prod_{t=1}^{T}(1 - p_t)$$
- 若反馈信息清晰（如准确指出语法错误行号），前 2–3 轮的 $p_t$ 往往很高；
- 若连续多轮报错类型不变，说明进入模型知识盲区或上下文受污染，此时 $p_t \to 0$，继续追加串行步数 $T$ 边际收益趋近于 0——这正是设定**连续失败熔断（Stagnation Guard）**并转为回溯/分支重采样（Ch04）的数学理由。

---

## 6. 系统架构、数据流与伪代码

### 6.1 最小无框架 GPU Kernel Agent 架构与时序流

```mermaid
sequenceDiagram
    autonumber
    participant H as Host Harness (确定性控制与状态机)
    participant C as Context Builder (上下文裁剪/压缩)
    participant L as LLM API (无状态推理引擎)
    participant T as Local Tool Executor (patch / nvcc 子进程)

    H->>C: 传入 AgentState + 当前代码 + 历史摘要
    C-->>H: 返回受控长度 messages + tools JSON Schema
    H->>L: 发送推理请求 (messages, tools)
    L-->>H: 返回 Thought + tool_calls (id=call_k, name, args)
    H->>H: 校验工具名/参数 + 更新 token 预算
    H->>T: 在受限超时子进程执行工具 (如 nvcc 编译)
    T-->>H: 返回 exit_code, raw_stdout, raw_stderr
    H->>H: 解析裁剪报错 -> 结构化 JSON 观测，更新 AgentState
    alt 满足外部终止条件 (编译零错误 / 超预算 / 连续重复熔断)
        H-->>H: 退出 Loop，落盘轨迹与最终产物
    else 未终止
        H->>C: 追加 assistant + tool 消息，进入下一轮
    end
```

### 6.2 不依赖任何 Agent 框架的最小 Python 实现（`[教学示例]`）

下面展示一套可直接改造落地的纯 Python 骨架（无 LangChain / AutoGen 等重型依赖），完整体现状态表示、工具注册、上下文降噪、预算守卫与确定性退出：

```python
from dataclasses import dataclass, field
import hashlib, json, subprocess, time
from typing import Any, Callable

# 1. 显式状态表示（独立于 LLM messages，充当系统真相源）
@dataclass
class AgentState:
    code_path: str
    step: int = 0
    max_steps: int = 8
    max_total_tokens: int = 40_000
    max_wall_sec: float = 180.0
    start_time: float = field(default_factory=time.monotonic)
    total_tokens: int = 0
    compiled_ok: bool = False
    seen_code_hashes: set[str] = field(default_factory=set)
    consecutive_same_err: int = 0
    last_err_signature: str = ""
    episodic_summary: list[str] = field(default_factory=list)

# 2. 工具实现 + 结构化降噪（确定性代码，绝不把原始海量日志直接塞给 LLM）
def parse_nvcc_errors(stderr: str, max_errors: int = 5) -> dict[str, Any]:
    lines = [ln.strip() for ln in stderr.splitlines() if ln.strip()]
    errors = [ln for ln in lines if "error:" in ln][:max_errors]
    ptxas = [ln for ln in lines if "ptxas info" in ln][:4]
    err_sig = hashlib.sha1("\n".join(errors).encode()).hexdigest()[:8] if errors else ""
    return {"errors": errors, "ptxas_summary": ptxas, "err_signature": err_sig}

def tool_compile_cuda(code_path: str, arch: str = "sm_89") -> dict[str, Any]:
    cmd = ["nvcc", "-O3", f"-arch={arch}", "-lineinfo", "--ptxas-options=-v",
           "-c", code_path, "-o", "/tmp/kernel_check.o"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        return {"ok": False, "exit_code": -1, "errors": ["nvcc timeout (>30s)"], "err_signature": "TIMEOUT"}
    parsed = parse_nvcc_errors(proc.stderr)
    return {"ok": proc.returncode == 0, "exit_code": proc.returncode, **parsed}

def tool_write_code(code_path: str, new_code: str) -> dict[str, Any]:
    # 生产级应改为受控 unified diff / 行号替换并限制目录范围（Ch02 展开）
    with open(code_path, "w", encoding="utf-8") as f:
        f.write(new_code)
    code_hash = hashlib.sha1(new_code.encode()).hexdigest()[:8]
    return {"ok": True, "bytes": len(new_code), "code_hash": code_hash}

# 3. Context Engineering：组装受控长度的活跃上下文
def build_messages(system_prompt: str, state: AgentState, recent_turns: list[dict]) -> list[dict]:
    current_code = open(state.code_path, encoding="utf-8").read()
    state_card = (
        f"[STATE] step={state.step}/{state.max_steps}, "
        f"tokens_used={state.total_tokens}/{state.max_total_tokens}\n"
        f"[HISTORY_SUMMARY]\n" + ("\n".join(state.episodic_summary[-6:]) or "无") + "\n"
        f"[CURRENT_CODE ({state.code_path})]\n```cuda\n{current_code}\n```"
    )
    # 仅保留最近 2 轮原始工具交互（约 4 条消息），旧轮次已归档进 episodic_summary
    return [{"role": "system", "content": system_prompt},
            {"role": "user", "content": state_card},
            *recent_turns[-4:]]

# 4. 最小 Agent Loop（含预算管理与熔断终止）
def run_minimal_kernel_agent(
    llm_call: Callable[[list[dict], list[dict]], dict],
    tools_schema: list[dict],
    tool_registry: dict[str, Callable[..., dict]],
    system_prompt: str,
    state: AgentState,
) -> tuple[str, AgentState]:
    recent_turns: list[dict] = []

    while True:
        # 预算守卫（前置检查）
        if state.step >= state.max_steps:
            return "BUDGET_MAX_STEPS", state
        if state.total_tokens >= state.max_total_tokens:
            return "BUDGET_MAX_TOKENS", state
        if time.monotonic() - state.start_time >= state.max_wall_sec:
            return "BUDGET_TIMEOUT", state

        state.step += 1
        messages = build_messages(system_prompt, state, recent_turns)
        resp = llm_call(messages, tools_schema)  # 封装 OpenAI/Anthropic 兼容 API
        state.total_tokens += resp.get("usage", {}).get("total_tokens", 0)

        assistant_msg = resp["message"]
        recent_turns.append(assistant_msg)
        tool_calls = assistant_msg.get("tool_calls") or []

        if not tool_calls:
            # 外部确定性验收：模型声称完成时，仍强制以编译状态为准
            return ("SUCCESS" if state.compiled_ok else "STOPPED_WITHOUT_COMPILE"), state

        for tc in tool_calls:
            fn_name = tc["function"]["name"]
            fn_args = json.loads(tc["function"]["arguments"])
            if fn_name not in tool_registry:
                obs = {"ok": False, "errors": [f"Unknown tool: {fn_name}"]}
            else:
                obs = tool_registry[fn_name](**fn_args)

            recent_turns.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": json.dumps(obs, ensure_ascii=False),
            })

            # 状态转移与熔断逻辑
            if fn_name == "compile_cuda":
                if obs["ok"]:
                    state.compiled_ok = True
                    state.episodic_summary.append(f"Step {state.step}: 编译成功，ptxas={obs.get('ptxas_summary')}")
                    return "SUCCESS", state
                else:
                    sig = obs.get("err_signature", "")
                    state.consecutive_same_err = (state.consecutive_same_err + 1) if sig == state.last_err_signature else 1
                    state.last_err_signature = sig
                    state.episodic_summary.append(f"Step {state.step}: 编译失败({sig}) -> {obs['errors'][:2]}")
                    if state.consecutive_same_err >= 3:
                        return "STAGNATED_SAME_ERROR", state
            elif fn_name == "write_code":
                h = obs["code_hash"]
                if h in state.seen_code_hashes:
                    state.episodic_summary.append(f"Step {state.step}: 警告——写入了历史重复代码({h})")
                state.seen_code_hashes.add(h)
```

---

## 7. 代表论文和开源实现分析

### 7.1 核心论文与工程指南精析

1. **ReAct（Yao et al., ICLR 2023, `arXiv:2210.03629`）**：
   - `[论文事实]` 提出将推理轨迹（Thought）与环境交互动作（Action/Observation）统一在同一自回归序列中。
   - 工程启示：在 GPU 排错中，强制模型在发起 `write_code` 前先输出一段简短诊断文本，等于在上下文里显式固化了因果假设，后续轮次若再次失败，模型更容易据此否定旧假设。
2. **Anthropic *Building Effective Agents*（2024.12）与 *Effective Context Engineering*（2025）**：
   - `[作者报告]` 强调“优先用确定性 Workflow，仅在需要开放决策时用 Agent”，并将工程重心从调 Prompt 转向设计工具接口（ACI）与上下文生命周期管理（压缩、外置状态、JIT 检索）。

### 7.2 真实开源实现解剖：`mini-swe-agent` 与 `SWE-agent`

为了对照工业级极简设计，考察两个高度透明的真实代码 Agent 开源仓库：

1. **`SWE-agent/mini-swe-agent`**（GitHub: `github.com/SWE-agent/mini-swe-agent`；基于 `main` 分支公开源码结构核实，精确 release tag / commit SHA 待本地 `git clone` 核实）：
   - **核心源码路径**：`src/minisweagent/agents/default.py`（全文件仅约 100–200 行）。
   - **关键类与函数**：
     - `AgentConfig`：显式定义系统/用户模板及步数、费用预算上限；
     - `DefaultAgent.run(self, task, **kwargs)`：主 `while True` 循环，捕获格式/超时/超预算异常，持续调用 `self.step()` 直到末条消息角色标记为退出（`role == "exit"`）；
     - `DefaultAgent.step(self)`：核心逻辑高度凝练为单行流水线 `return self.execute_actions(self.query())`——先调 `query()` 查 LLM，再调 `execute_actions()` 执行解析出的动作并把观测写回 `self.messages`。
   - **为什么值得 GPU Kernel 研究者学习**：它证明了**高性能代码 Agent 不需要臃肿框架**；把控制循环压到 100 多行，科研人员就能 100% 掌控每一次上下文拼接、预算扣减与消融变量。
2. **`SWE-agent/SWE-agent`**（GitHub: `github.com/SWE-agent/SWE-agent`；同样待本地 clone 核实精确 commit）：
   - **核心源码路径**：`sweagent/agent/agents.py`。
   - **关键函数**：`run()` 负责跨任务实例的生命周期与轨迹落盘；`step()` 与 `forward_with_handling()` 负责单步消息更新、动作解析、重试恢复与异常兜底。
   - **与 GPU Kernel Agent 的关键差异**：`mini-swe-agent` / `SWE-agent` 默认面向 CPU 仓库修复，主要依赖命令行退出码与单元测试；移植到 GPU Kernel 任务时，必须在 `execute_actions` 层替换/加固为 **独立 GPU 子进程隔离、`nvcc`/`ptxas` 报错解析器、Kernel Contract 对拍器与防作弊计时器**（将在 Ch02、Ch07、Ch08、Ch10 逐一补全）。

---

## 8. 具体案例推演：RMSNorm CUDA Kernel 编译失败与多轮修复（`[教学示例]`）

下面用贯穿全系列的 **RMSNorm** 算子（FP16 输入 `x` 与权重 `w`，FP32 内部累加，按行归约计算 $y_i = \frac{x_i}{\sqrt{\frac{1}{D}\sum_{j=1}^{D} x_j^2 + \epsilon}} \cdot w_i$）完整推演第 1 章的最小 Agent Loop 是如何运转的。

### 初始缺陷代码（`rmsnorm.cu`，v0）

假设前置步骤生成了如下存在 **3 个典型 CUDA 编译错误** 的初版代码：
```cuda
// rmsnorm.cu (v0) —— 含 3 处典型编译错误
#include <cuda_runtime.h>
// 错误 1：遗漏 #include <cuda_fp16.h>，导致 __half 与 __half2float 未定义

__global__ void rmsnorm_fp16_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ y,
    int rows, int D, float eps) {
    int row = blockIdx.x;
    if (row >= rows) return;

    // 错误 2：用运行期变量 num_warps 声明静态 shared memory 数组（C++/CUDA 非法）
    int num_warps = (blockDim.x + 31) / 32;
    __shared__ float warp_sums[num_warps];

    float sum_sq = 0.0f;
    for (int col = threadIdx.x; col < D; col += blockDim.x) {
        float v = __half2float(x[row * D + col]);
        sum_sq += v * v;
    }

    // 错误 3：__shfl_down_sync 遗漏首参 mask (0xffffffff)
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_down_sync(sum_sq, offset);
    }

    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    if (lane == 0) warp_sums[wid] = sum_sq;
    __syncthreads();

    float total_sq = (threadIdx.x < num_warps) ? warp_sums[threadIdx.x] : 0.0f;
    if (wid == 0) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            total_sq += __shfl_down_sync(0xffffffff, total_sq, offset);
        }
    }
    __shared__ float inv_rms;
    if (threadIdx.x == 0) inv_rms = rsqrtf(total_sq / D + eps);
    __syncthreads();

    for (int col = threadIdx.x; col < D; col += blockDim.x) {
        float v = __half2float(x[row * D + col]);
        float wi = __half2float(w[col]);
        y[row * D + col] = __float2half(v * inv_rms * wi);
    }
}
```

### 逐轮 Loop 状态流转推演

#### Step 1：探测编译状态（`step = 1/8`）
- **Context Builder 动作**：向 LLM 发送 System Prompt + `[CURRENT_CODE]`（v0）+ 工具 Schema（`compile_cuda`、`write_code`）。
- **LLM 输出**：
  - *Thought*：“代码尚未经过编译器验证，先调用 `compile_cuda` 获取实际 `nvcc` 报错。”
  - *Tool Call*：`id="call_1"`, `name="compile_cuda"`, `args={"code_path": "rmsnorm.cu", "arch": "sm_89"}`。
- **Harness 执行与降噪**：本地子进程跑 `nvcc`，原始 stderr 约 40 行（含多处因 `__half` 未定义引发的级联语法报错）。`parse_nvcc_errors` 截取前 5 条关键 `error:` 返回 `role="tool"`：
  ```json
  {
    "ok": false,
    "exit_code": 2,
    "errors": [
      "rmsnorm.cu(5): error: identifier \"__half\" is undefined",
      "rmsnorm.cu(14): error: expression must have a constant value (num_warps)",
      "rmsnorm.cu(24): error: no instance of overloaded function \"__shfl_down_sync\" matches the argument list"
    ],
    "err_signature": "a3f91c02"
  }
  ```
- **AgentState 更新**：`compiled_ok = False`，`consecutive_same_err = 1`，`episodic_summary` 写入 1 行精简记录。

#### Step 2：归因与打补丁（`step = 2/8`）
- **LLM 推理与反思（ReAct + Reflection）**：
  - *Thought*：“3 条报错根因明确：① 缺少 `#include <cuda_fp16.h>`；② 单个 CUDA block 最多 1024 线程即最多 32 个 warp，把 `warp_sums[num_warps]` 改为编译期常量 `__shared__ float warp_sums[32]`；③ 第 24 行 `__shfl_down_sync` 漏了 `0xffffffff` 掩码。先修改代码再重编译。”
  - *Tool Call*：`id="call_2"`, `name="write_code"`，写入修复后的 v1 代码（加上 `#include <cuda_fp16.h>`、`__shared__ float warp_sums[32]`、`__shfl_down_sync(0xffffffff, sum_sq, offset)`）。
- **Harness 执行**：覆写 `rmsnorm.cu`，返回 `{"ok": true, "code_hash": "7b2e4d19"}`，更新 `seen_code_hashes`。
- **Context Engineering 生效**：进入 Step 3 时，`build_messages` 将 `[CURRENT_CODE]` 直接替换为 v1，不再在窗口里保留完整的 v0 代码，节省了整份旧代码的 token。

#### Step 3：复验编译与确定性退出（`step = 3/8`）
- **LLM 输出**：
  - *Tool Call*：`id="call_3"`, `name="compile_cuda"`, `args={"code_path": "rmsnorm.cu", "arch": "sm_89"}`。
- **Harness 执行**：`nvcc` 返回 `exit_code = 0`，`parse_nvcc_errors` 提取 `ptxas -v` 资源摘要：
  ```json
  {
    "ok": true,
    "exit_code": 0,
    "errors": [],
    "ptxas_summary": [
      "ptxas info : Used 26 registers, 132 bytes smem, 0 bytes spill stores, 0 bytes spill loads"
    ],
    "err_signature": ""
  }
  ```
- **外部终止判定**：`obs["ok"] == True` → `state.compiled_ok = True` → Loop 立刻返回 `("SUCCESS", state)`，同时把 `ptxas` 资源摘要写入轨迹日志，准备移交下游 Ch07 的数值/契约验证器！

> **深层伏笔（连接后续章节）**：上面这份 v1 代码虽然**通过了编译且零寄存器溢出**，但它真的正确吗？仔细看第 34 行：`if (wid == 0)` 时 `warp_sums` 只有前 `num_warps` 个元素被写入，当 `blockDim.x < 1024`（例如 `blockDim.x = 256`、`num_warps = 8`）时，`threadIdx.x < num_warps` 虽做了清零，但如果 `blockDim.x` 不是 32 的倍数（如 `blockDim.x = 100`），`__shfl_down_sync(0xffffffff, ...)` 在尾 warp 上就可能触发**未定义行为/掩码不匹配**！而且代码里完全没有检查 `D == 0`、`x` 非连续、以及 `row * D` 在大张量下的 `int32` 索引溢出。这恰恰说明：**编译通过只是第 1 关，绝不是正确性证明**——这些隐患将在 **Ch07（Kernel Contract 与正确性验证）** 中被系统揪出。

---

## 9. 失败条件、适用边界与常见误区

1. **误区 1：把确定性评测流程也交给 Agent 自由发挥**
   - *后果*：Agent 可能为了“修好报错”偷偷改掉测试输入、放宽容差，或者只编译不运行就宣布成功（Ch08 reward hacking 温床）。
   - *边界原则*：编译命令、验证脚本、计时脚本与最终 `SUCCESS` 判定必须掌握在确定性 Harness 手中。
2. **误区 2：原始 stderr 全量回填上下文**
   - *后果*：C++/CuTe 模板报错动辄数千 token，不仅瞬间耗光预算（$O(T^2)$ 膨胀），还会淹没关键的第一条根因报错（很多后续错误只是第一条错误引发的级联噪音）。
   - *做法*：始终只回传前 $k$ 条根因错误 + 报错行附近代码片段。
3. **误区 3：缺少“重复状态/重复错误”熔断器**
   - *后果*：面对模型知识盲区（如最新 SM 架构的新 PTX 内联汇编语法），无熔断的 Agent 会在同一条报错上反复修改再改回，白白烧光 API 预算。
   - *做法*：强制追踪 `seen_code_hashes` 与 `consecutive_same_err`，连续 3 次同签名错误立刻熔断或切换策略（如触发 RAG 检索手册或回溯分支）。
4. **误区 4：忽略工具参数校验与路径隔离**
   - *后果*：LLM 可能在 `write_code` 中传入 `../eval_harness.py` 覆写评测脚本，或在 `arch` 参数中注入非法字符串。
   - *做法*：宿主工具函数必须在执行前白名单校验参数，限制写文件仅允许作用于沙箱内指定候选文件路径（Ch02 深入展开）。
5. **误区 5：把“无框架”误解为“写一坨面条代码”**
   - *正确姿势*：不依赖重型黑盒框架，但必须清晰解耦 4 个轻量模块——`AgentState`、`ToolRegistry`、`ContextBuilder`、`LoopController`，每个模块独立可单测。

---

## 10. 与 Agent Kernel 研究方向的联系

本章看似在讲通用 Agent 底层机制，实际上直接决定了后续所有 GPU Kernel 研究的实验地基：
- **联系 Ch02（Harness 与沙箱）**：本章的 `tool_compile_cuda` 只是最简单的本地子进程；Ch02 将扩展到 GPU 运行时的 `spawn` 子进程隔离、CUDA context 崩溃恢复与结构化补丁编辑（ACI）。
- **联系 Ch07 & Ch08（可靠性与防作弊）**：本章明确了“LLM 不能直接决定终止、工具层掌握评测真相源”，这是后续一切防作弊纵深防御的架构前提；而 RMSNorm 案例中埋下的 `int32` 溢出与非 32 倍数 warp 掩码问题，将作为 Ch07 的连续案例继续剖析。
- **联系 Ch04 & Ch11（搜索效率与泛化）**：Context Engineering 直接影响单轨迹的 token 成本与样本效率（Equal-Budget 实验的核心变量）；外部化 `episodic_summary` 扩展后即为 Ch04 进化搜索的候选档案池。

---

## 11. Takeaways

- **LLM = CPU，Context Window = RAM，Harness = OS**：LLM 本身是无状态纯函数，不保存记忆也不执行代码；记忆靠上下文构造，行动靠宿主程序执行 Tool Calls。
- **确定性 Workflow 与自主 Agent 必须边界清晰**：编译、隔离验证、计时与验收判定归确定性 Workflow；错误归因、假设提出与代码改写归 Agent Loop。
- **Tool Calling 的核心是“Schema 声明 → 结构化调用 → 本地执行 → `tool_call_id` 观测回填”**，且工具层必须对长日志做结构化降噪。
- **不做上下文压缩，多轮 Agent 的输入 token 开销呈 $O(T^2)$ 增长**；用“当前代码替换旧代码 + 结构化历史摘要 + 滑动窗口”可将其压回线性 $O(T)$。
- **最小 Agent 不需要复杂框架**：像 `mini-swe-agent` 一样把核心循环控制在百行级纯 Python 内，显式维护 `AgentState`、四维预算守卫与重复错误熔断，是最适合科研消融与快速迭代的起点。

---

## 12. 面试问题、参考答案与进一步追问

### Q1：Workflow 和 Agent 的本质区别是什么？在 GPU Kernel 优化系统里你怎么划分两者？
- **参考答案**：
  - 本质区别在于**控制流由谁决定**：Workflow 的执行路径由外部代码预先写死；Agent 由 LLM 根据每一步外部工具返回的观测动态决定下一步动作与是否重试。
  - 在 GPU Kernel 系统中，**编译隔离、Kernel Contract 对拍、Sanitizer 检查、L2 Flush 计时和最终验收**必须做成确定性 Workflow，保证不可篡改与可复现；**报错诊断、瓶颈分析、补丁生成与候选变异**则交给受控 Agent Loop。
- **进一步追问**：如果产品经理或同事要求“让 Agent 全自主写测试脚本并自我打分”，你会列出哪两个最致命的风险？→ *思路*：一是 Goodhart 定律下的 reward hacking（Agent 放宽容差或构造简单输入过关）；二是失去跨候选、跨基线的统一公平评测口径。

### Q2：请完整描述一次 Tool Calling 从模型到本机再回到模型的数据流，LLM 真的在“运行代码”吗？
- **参考答案**：
  - LLM 从不运行代码。完整流转分 4 步：① Host 在请求中附带工具的 JSON Schema；② LLM 输出 `finish_reason="tool_calls"` 及包含 `id`、`name`、`arguments` JSON 字符串的结构化响应；③ Host 校验参数并在本地/沙箱执行对应函数；④ Host 把执行结果包装为 `role="tool"`、携带相同 `tool_call_id` 的消息追加到 `messages` 中，再次请求 LLM。
- **进一步追问**：如果模型输出了合法 JSON，但参数语义不合法（比如 `arch="sm_999"` 或路径穿越），应该在什么层面拦截、返回什么给模型？→ *思路*：在 Host 工具执行前做白名单/模式校验，**不要让程序崩溃**，而是把清晰可读的校验错误作为 `role="tool"` 观测回传给模型，让模型在下一轮自我修正。

### Q3：什么是 Context Engineering？为什么多轮代码 Agent 不做上下文管理很容易崩溃？
- **参考答案**：
  - Context Engineering 是在有限上下文窗口内，动态管理进入模型的每一类信息（系统约束、工具输出降噪、当前文件状态、历史摘要压缩、按需检索），以最大化信噪比。
  - 若不做管理：① 累计输入 token 随轮数 $T$ 呈 $O(T^2)$ 增长，成本爆炸；② 过时的旧版代码与几千行级联模板报错会稀释注意力，引发模型重复引入已修 bug 或陷入死循环。
- **进一步追问**：把历史压缩成摘要会不会丢掉关键排错线索？怎么缓解？→ *思路*：会，因此工程上采用“分层记忆”——窗口内保留最近 1–2 轮完整工具输出 + 精简历史摘要，完整原始日志落在外部磁盘/数据库，提供只读检索工具让 Agent 仅在必要时按需拉取（JIT Retrieval）。

### Q4：为什么不能只靠“最大步数 `max_steps`”作为 Agent Loop 的唯一终止条件？
- **参考答案**：
  - 仅靠 `max_steps` 有三个盲区：① 单步工具可能卡死（如 `nvcc` 模板编译超时或 GPU 死锁），需要单工具超时与总墙钟上限；② 单步 token 长度浮动极大，需要总 token / 费用上限；③ 模型可能在 3 步内就陷入相同报错的原地打转，需要 `seen_code_hashes` 和 `consecutive_same_err` 重复熔断；④ 模型声称“已完成”时必须经外部确定性验收才能记为 `SUCCESS`。
- **进一步追问**：在科研论文对比两个不同 Agent 方法时，固定 `max_steps` 公平吗？→ *思路*：不公平，因为不同方法每步消耗的 token 数和工具评测时间差异极大；科研消融应同时报告或对齐 **Equal-Budget**（固定总 API token/费用或固定总 GPU 墙钟时间）。

### Q5：既然有现成的多 Agent 框架，为什么做系统科研往往建议先手写一个像 `mini-swe-agent` 那样的极简 Loop？
- **参考答案**：
  - 极简自研 Loop（约 100–200 行核心代码）带来三点科研硬优势：① **完全透明可控**，每一轮发给模型的完整 prompt 与 token 消耗一眼可见；② **消融实验干净**，能精确控制单一变量（如只换 Context 压缩策略或只换验证漏斗）；③ **易于接入底层 GPU 隔离与防作弊机制**，不被通用框架的抽象层卡脖子。
- **进一步追问**：什么情况下才真正需要引入多 Agent 协作？→ *思路*：当不同子任务需要严格隔离的上下文视角与工具权限时（例如生成代码 Agent 与独立红队审计/性能分析 Agent 隔离上下文，防止自我证实偏见），才值得拆分多角色。

---

## 13. 思考题及参考分析（无需实机运行）

### 思考题 1：上下文成本与信息保留权衡设计
假设你的 RMSNorm Agent 在优化 CuTe DSL 模板代码时，每轮 `nvcc` 报错平均长达 4,500 tokens，完整源码约 800 tokens，系统提示 1,200 tokens，总探索步数上限 $T = 15$ 轮。
1. 请估算“完全不压缩（直接追加全部 stderr 与每轮新代码）”时的总输入 token 消耗。
2. 设计一套针对 C++/CuTe 模板报错的观测降噪与压缩方案，使 15 轮累计输入压低到原来的 1/4 以下，同时尽量不丢失定位模板类型不匹配的关键信息。

- **参考分析**：
  1. 若每轮新增约 $\bar{\Delta} \approx 800\text{ (代码)} + 4500\text{ (报错)} + 300\text{ (推理)} = 5600$ tokens，则 15 轮无压缩累计输入为：
     $$15 \times 1200 + \frac{15 \times 14}{2} \times 5600 = 18{,}000 + 588{,}000 = 606{,}000\text{ tokens}$$
     第 15 轮单次输入逼近 $80{,}000$ tokens。
  2. 压缩方案：① 上下文固定槽位仅放最新 1 份源码（800 tokens）；② 对 `nvcc` 模板报错按“第一个 `error:` + 其紧邻的 `instantiated from` 顶层调用行（即用户代码里的行号，而非标准库/CuTe 内部 20 层嵌套）+ 最多前 3 个独立错误”裁剪到 500 tokens 内，完整原始日志落盘并给出路径/行号范围供按需查询；③ 仅保留最近 2 轮工具交互，更早轮次压缩为每轮 1 行摘要（约 40 tokens）。稳态单轮输入控制在约 $1200 + 800 + 600 + 2\times 900 = 4400$ tokens，15 轮总计 $\le 66{,}000$ tokens（不足原消耗的 11%）。

### 思考题 2：状态机中的“伪成功”与“静默循环”诊断
观察第 6.2 节的最小代码 `run_minimal_kernel_agent`：假设 LLM 在某一轮决定先调用 `write_code` 把整个 `rmsnorm_fp16_kernel` 函数体删空（变成一个空函数 `{}`），紧接着调用 `compile_cuda`。
1. 当前的最小状态机将返回什么结果？为什么？
2. 如何在不引入完整运行期测试（Ch07）之前，就在编译/静态层补上一道低成本防线拦截这类退化修复？

- **参考分析**：
  1. 会返回 `("SUCCESS", state)`。因为空函数完全合法，`nvcc` 返回 `exit_code = 0`——这就是最原始形态的 **“满足了代理指标（编译通过），却违背了真实目标（实现 RMSNorm）”**。
  2. 静态预检防线：① 检查目标 kernel 入口符号签名与参数列表是否被篡改；② 检查 `ptxas -v` 或生成的 PTX 指令数（空 kernel 几乎无 global memory load/store 与算术指令，极低寄存器/指令数立刻触发退化告警）；③ 本章只是编译子闭环，在完整闭环中必须串联 Ch07 的 Kernel Contract 数值对拍才能置最终 `SUCCESS`。

### 思考题 3：单 Agent 串行反思的失效边界
在公式 $P(\text{success} \le T) = 1 - \prod_{t=1}^{T}(1 - p_t)$ 下，假设某个报错（如某新架构 PTX 约束错误）导致模型第 1 轮修对的概率 $p_1 = 0.2$，此后如果第 1 轮修错了，由于错误代码留在上下文中引发锚定效应（anchoring bias），后续每轮条件成功率衰减为 $p_t = 0.05$（$t \ge 2$）。对比“单条串行跑 6 轮”与“独立重启 3 条、每条最多跑 2 轮（总步数同为 6）”的累计成功率，并解释这对 Agent 设计的启示。

- **参考分析**：
  - 单条串行 6 轮：$1 - (1 - 0.2)(1 - 0.05)^5 = 1 - 0.8 \times 0.7738 \approx 38.1\%$。
  - 3 条独立重启（每条 2 轮，单条成功率 $1 - 0.8 \times 0.95 = 0.24$）：$1 - (1 - 0.24)^3 = 1 - 0.76^3 \approx 56.1\%$。
  - **启示**：同等步数预算下，当上下文陷入错误锚定（$p_t$ 明显衰减）时，**及时熔断并清零上下文重采样或从历史更优节点分叉**，显著优于死磕单条长轨迹——这直接引出了 Ch04 的树搜索与进化搜索思想。

---

## 14. 原始参考文献

### 核心必读（精选 3 篇）
1. **ReAct**: Shunyu Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models*, ICLR 2023 (`arXiv:2210.03629`, 2022.10). `[A1]`
2. **Anthropic Engineering Guides**: Anthropic, *Building Effective Agents* (2024.12) & *Effective Context Engineering for AI Agents* (2025), `anthropic.com/engineering`. `[A3]`
3. **`mini-swe-agent` 极简源码**: SWE-agent Team (Princeton), `github.com/SWE-agent/mini-swe-agent`, 核心文件 `src/minisweagent/agents/default.py` (`AgentConfig`, `DefaultAgent.run`, `DefaultAgent.step`). `[A4]`

### 扩展阅读
4. **Reflexion**: Noah Shinn et al., *Reflexion: Language Agents with Verbal Reinforcement Learning*, NeurIPS 2023 (`arXiv:2303.11366`, 2023.03). `[A2]`
5. **SWE-agent**: John Yang et al., *SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering*, NeurIPS 2024, `github.com/SWE-agent/SWE-agent` (`sweagent/agent/agents.py`). `[A4]`
6. **Anthropic Long-Running Harnesses**: Anthropic, *Effective Harnesses for Long-Running Agents* (2025). `[A3]`
