# CUDA Graph：capture 的限制、常见报错与调试思路

## 0. 问题与定义

`capture` 限制与调试思路解决的是“为什么一段在 `eager` 模式下跑得很好的代码，一开启 `stream capture` 就报错或产生静默错算，以及如何系统性地定位和改造”的问题，它把零散的报错现象统一归因到静态录制根源，并给出可落地的排查闭环。

$$\text{可被安全 capture} \iff \text{操作序列、设备指针、算子拓扑完全独立于本次运行时的 CPU 同步与 GPU 计算结果}$$

- 收益来源：提前识别“显性报错”与“静默错误”两类风险，避免把隐蔽的数值 bug 带到线上。
- 核心代价：需要将部分依赖 CPU-GPU 交互的动态写法改造成无同步、静态 shape、GPU 侧状态推进的写法，或将不可捕获段拆出 `graph`。
- **最容易误解的一点：违反 `capture` 约束并不总是立刻报错；最危险的是能成功录进去、但在 `replay` 时反复读旧地址或复用固定随机数的“静默错误”。**

## 1. 心智模型

沿用**“录制与回放”**比喻，把约束理解为录音棚铁律：

| 比喻元素 | 对应技术对象 |
|---|---|
| 录音棚禁止按下暂停听回放再决定下一句 | 禁止 `capture` 期间 CPU-GPU 同步与读取 GPU 标量做 `if` 分支 |
| 禁止录制中途临时换录音棚或借用棚外未登记乐器 | 禁止在 default `stream` 录制、禁止不兼容动态分配与未 join 的悬空 `stream` |
| 录音棚必须提前试音 | 必须在 `capture` 前完成 `warmup` |
| 录进去的假音效每次播放都一模一样 | 写死在 CPU 侧的固定 RNG seed/offset 或固定标量（静默错误） |

拆成 3 个动作：
- **显性拦截（`capture` 阶段报错，CPU 驱动检查）**：如果录制期间出现非法同步、default `stream`、未闭合多 `stream` 或不兼容全局分配，驱动就立刻把 `capture` 置为失效并报错；否则成功生成 `graph`。
- **静默潜伏（`capture` 成功但 `replay` 出错，运行期逻辑缺陷）**：如果录制期间把动态标量、CPU 侧随机数种子或临时张量地址写死进了 `graph`，录制不会报错，但后续 `replay` 会持续产出错误结果；否则数值与 `eager` 一致。
- **二分排查与改造（CPU 工程调试流程）**：如果整模型 `capture` 失败或数值漂移，就先确保 `eager` 正确，再用二分法缩小区间定位到单个问题算子，最后选择“静态化改造”或“拆出 `graph`”。

> 棚内禁同步，分支不看数；报错尚可查，静默最难防。

## 2. 机制与原理

### 开销从哪来

在 `eager` 模式下，框架允许开发者随意穿插 `.item()` 把 GPU 标量拉回 CPU 做 `if` 判断、调用 `nonzero()` 生成不定长张量、或让算子内部随用随分配临时显存。这些动态写法在调试期很方便，但每一次隐式同步都会打断 GPU 流水线，更会彻底破坏 `graph` 的可录制性。

### 为什么有效（省了什么，没省什么）

把所有看似零碎的报错与坑统一归类为**显性失败**和**静默失败**两张清单，再配合“先 `eager` 基准 → 静态化去同步 → 二分定位 → 双轮不同输入数值对齐”的标准化排查流程：
- **省了什么**：省去了靠猜报错信息和盲目试错的调试时间，把定位范围从整个模型快速收敛到单个算子。
- **没省什么**：物理上无法把真正依赖运行时 GPU 数值的 CPU 动态控制流硬塞进单张静态 `graph`，这类逻辑必须改写或拆出。

### 约束从哪来

所有限制全部追溯到同一根源——`capture` 阶段 GPU **并不执行**计算，且录制下来的是**固定操作序列 + 固定参数**：
1. **为何禁同步（`cudaDeviceSynchronize` / `streamSync` / `.item()` / D2H 阻塞拷贝）**：录制时 `kernel` 根本没在 GPU 上跑，CPU 等待一个从未发射的 `kernel` 完成在逻辑上死锁且无意义，驱动直接报错。
2. **为何禁依赖 GPU 结果的 CPU 分支**：CPU 读不到尚未算出的 GPU 值；即便强行绕过（例如用 `warmup` 残留值走了某个分支），也只会把那一条分支死录进 `graph`，后续输入走另一条分支时产生静默错算。
3. **为何禁 `default/legacy stream`**：传统默认 `stream` 对其它阻塞 `stream` 带有隐式全局同步语义，破坏明确 DAG 依赖追踪，驱动直接拒绝。
4. **为何禁动态输出 shape 算子（如 `nonzero` / `unique`）**：输出元素个数取决于 GPU 计算内容，无法在 `capture` 前确定输出 buffer 大小与后续 `kernel` 的 grid 维度（且内部常隐含 D2H 同步读取长度）。
5. **为何 RNG 与状态容易静默出错**：若随机数种子或计数器由 CPU 每次生成并按值传入 `kernel`，`capture` 会把当时的数值永久冻住，导致每次 `replay` 生成完全相同的随机数。
6. **多 GPU 集合通信（如 NCCL）与 capture mode**：多线程下若某线程正在 `capture`，其他线程调用全局 CUDA API 可能被全局严格模式误拦；CUDA 提供 `global` / `thread_local` / `relaxed` 等 capture mode 控制拦截范围（具体模式语义与 NCCL 版本兼容要求待核实）。

## 3. 流程伪代码

伪代码：表达逻辑，不对应真实 API 签名

### 第 1 步：eager 基准与去同步检查

```text
function step1_verify_eager_baseline(model, sample_in_1, sample_in_2):
    // 要求：先保证 eager 模式下逻辑与数值完全正确
    ref_out_1 → run_eager(model, sample_in_1)
    ref_out_2 → run_eager(model, sample_in_2)
    return ref_out_1, ref_out_2
```

### 第 2 步：二分法定位 capture 失败算子

```text
function step2_bisect_capture_failure(ops, lo, hi, capture_stream):
    // 要求：capture_stream 为非默认 stream，且 ops[lo..hi] 已做过 warmup
    if lo == hi:
        return ops[lo] // 定位到导致 capture 报错的最小算子

    mid → (lo + hi) // 2
    if try_capture_range(ops, lo, mid, capture_stream) == "ERROR":
        return step2_bisect_capture_failure(ops, lo, mid, capture_stream)
    else:
        return step2_bisect_capture_failure(ops, mid + 1, hi, capture_stream)
```

### 第 3 步：双轮不同输入 replay 拦截静默错误

```text
function step3_verify_no_silent_bug(graph_exec, static_in, static_out,
                                    sample_in_1, sample_in_2, ref_out_1, ref_out_2, run_stream):
    // 要求：sample_in_1 与 sample_in_2 数值明显不同，确保能暴露“读旧地址”或“固定常量”bug
    copy_in_place(static_in, sample_in_1, run_stream)
    graph_launch(graph_exec, run_stream)
    stream_sync(run_stream)
    assert all_close(static_out, ref_out_1)

    copy_in_place(static_in, sample_in_2, run_stream)
    graph_launch(graph_exec, run_stream)
    stream_sync(run_stream)
    assert all_close(static_out, ref_out_2) // 若此处仍等于 ref_out_1，说明存在静默地址/状态冻结 bug
```

| 场景 | 做法 |
|---|---|
| 报错提示 `operation not permitted when stream is capturing` | 检查是否混入了 `.item()`、`.cpu()`、`stream_sync`、默认 `stream` 或未 `warmup` 的懒初始化 |
| 报错提示存在未汇合的捕获分支 | 检查多 `stream` fork 后是否漏掉向主 `stream` `eventRecord` + `streamWaitEvent` |
| `capture` 成功，但 `replay` 输出永远不变 | 检查是否替换了 `static_in` 指针而非原地 `copy_`，或是否把动态标量写死了 |
| `replay` 随机采样/dropout 每次产出相同序列 | 检查 RNG 状态是否由 CPU 传固定值，改为 GPU 侧状态推进 |
| 多线程服务中无关线程的 CUDA 调用在 `capture` 时报错 | 检查是否使用了过严的全局 capture mode，按需评估 `thread_local` 模式（待核实） |

## 4. 推演例子

### 例 1（可行性判断：给一段混合前向，拆分能进与不能进 graph 的部分）

假设：某推理前向依次包含 4 段操作：
- A：固定 shape 的 RMSNorm + QKV Linear。
- B：读取 `if logits.max().item() > threshold: return early`。
- C：调用 `idx = mask.nonzero()` 过滤活跃 token 再做后续计算。
- D：PagedAttention（依赖每步变化的 `seq_lens` 数组，但无内部 CPU 同步）。

逐段推演：
- 动作 A（检查静态性）：shape、指针、拓扑均固定 → **可直接进 `graph`**。
- 动作 B（检查同步与控制流）：`.item()` 触发 D2H 阻塞同步且 CPU 分支依赖 GPU 计算结果 → 违反第 2 节约束根源 → **禁止进 `graph`**，必须拆出到 `graph` 外，或改写成无提前退出的定长计算。
- 动作 C（检查输出 shape）：`nonzero()` 输出长度取决于运行时非零元素个数且内部常含同步 → 无法静态分配后续 buffer → **禁止进 `graph`**，需改写成定长 mask 乘法或拆出 `graph`。
- 动作 D（检查元数据传递）：若 `seq_lens` 放入 GPU 静态 metadata buffer 并按第 5 篇方式间接读取 → **可改造进 `graph`**（若不想处理复杂动态分支，也可作为 `piecewise graph` 拆分点留在 `graph` 外）。

**结论**：只有 A 可直接录制，D 经 metadata 间接化后可录制，B 和 C 必须改写或拆出 `graph`。

### 例 2（静默错误推演：RNG 状态冻结）

假设：采样 `kernel` 签名接收 CPU 标量 `(seed, offset)`。第 1 次录制时 CPU 传入 `(seed=42, offset=0)` 并生成 `graphExec`。

- 第 1 次 `replay`：`kernel` 使用 `(42, 0)` 生成随机序列 $R_1$。
- 第 2 次 `replay`：由于 `(42, 0)` 被冻结在 `graphExec` 参数中，`kernel` 再次使用 `(42, 0)` 生成随机序列 $R_2 = R_1$。
- 第 3 次 `replay`：继续产出 $R_3 = R_1$，全程零报错，但线上采样多样性彻底失效（静默错误）。
- 改造验证：将 `offset` 存入固定 GPU 静态地址，由 `kernel` 每次执行自增（或采用框架内置的 graph-safe GPU RNG generator，细节待核实）→ 3 次 `replay` 分别读到 `offset = 0, 1, 2` → 产出互不相同的随机序列。

**结论**：涉及随机数的算子进入 `graph` 前，必须确认 RNG 状态推进发生在 GPU 侧而非 CPU 侧按值传参。

### 例 3（多 stream 遗漏 event join 的报错与闭合自查）

假设：主 `stream` S1 开启 `capture`，先执行 K1 → 记录 `event` E1 → 辅助 `stream` S2 等待 E1 后执行 K2 → S1 并行执行 K3 → 若在未等待 S2 的情况下直接执行 `end_capture(S1)`。

- 失败推演：当前被捕获的 `stream` 集合为 `{S1, S2}`，S2 的尾节点 K2 没有出边指向 S1 → DAG 未在主 `stream` 闭合 → `end_capture(S1)` 显性报错。
- 修复动作：在 S2 跑完 K2 后补充 `eventRecord(E2, S2)`，并在 S1 调用 `end_capture(S1)` 前补充 `streamWaitEvent(S1, E2)`。

**结论**：任何被 `event` 拉入 `capture` 的辅助 `stream`，都必须在结束录制前把控制依赖通过 `event` 交回主 `stream`。

反向自查：按 DAG 拓扑闭合条件复核修复后的边集合。节点集合 `{K1, K2, K3}`，有向边为 `K1 → K2`（经 E1）、`K1 → K3`（S1 顺序）、`K2 → S1 结束点`（经 E2）、`K3 → S1 结束点`（S1 顺序）。检查是否还存在出度为 0 且不在主 `stream` S1 终点的节点：无。所有分支均已汇合回 S1，满足闭合前置条件 ✓。

## 5. 约束与边界条件

按“情况 → 行为 → 后果或应对”总结（全部溯源至 §2 的“录制不执行 + 参数与拓扑冻结”）：

- **静态地址**：`replay` 前替换输入指针 → `graphExec` 仍读旧地址 → **静默出错**；必须原地 `copy_` 并用第 3 步双轮不同输入测试拦截。
- **静态 shape**：`nonzero`/`unique`/变长切片 → 录制期无法确定输出维度且常含隐式同步 → **显性报错**（或录进错误静态尺寸导致越界）；改为定长 mask 算子或拆出 `graph`。
- **禁止的操作**：
  - `cudaDeviceSynchronize` / `streamSync` / `.item()` / 同步 D2H 拷贝 → **显性报错**（`capture` 失败）；全部移出 `capture` 区间。
  - 依赖 GPU 结果的 Python/C++ `if`/`for` → 若触发同步则**显性报错**，若误读残留值则把单一路径写死导致**静默出错**；改为无分支算子或拆出 `graph`。
  - 默认（legacy）`stream` 上开启 `capture` → **显性报错**；改用显式创建的非默认 `stream`。
  - 不兼容的同步显存分配（如原始 `cudaMalloc`）→ **显性报错**；提前预分配或接入 `memory pool`（异步 allocator 支持视 CUDA 版本，待核实）。
- **随机数与状态**：CPU 侧传固定 RNG seed/offset 或外部全局计数器 → **静默出错**（每次 `replay` 输出相同随机数）；改用 GPU 侧推进的 RNG 状态。
- **多 stream / 多 GPU**：
  - 辅助 `stream` fork 后未 join → **显性报错**；补齐 `event` 汇合。
  - 多卡 NCCL 集合通信 → 需所有 rank 协同且满足特定 NCCL/CUDA 版本与 capture mode 要求（具体版本限制与报错形态待核实），否则可能报错或死锁。
- **退化情况**：若模型被过多不可捕获算子切得支离破碎（每段只剩 1–2 个 `kernel`），强行拆成大量碎 `graph` 反而得不偿失，应退回 `eager`。
- **显存代价**：为了消除 `nonzero` 等动态算子而改写成定长全量 mask 计算，会带来一定的额外显存与无效计算开销，需权衡。

## 6. 工程技巧

1. **永远用“两组不同输入连续 `replay` 两次”做正确性验收**：只测一组输入无法发现“地址写死读旧值”或“标量冻结”的静默 bug；第 2 组不同输入立刻能把静默错误照出来。
2. **用 `torch.cuda.set_sync_debug_mode` 等同步检测手段（具体 API 名称与版本支持待核实）在 `eager` 阶段先扫一遍**：在开 `capture` 前就先揪出藏在第三方库里的隐式 `.item()` 或 D2H 同步，比在 `capture` 报错栈里大海捞针快得多。
3. **利用 graph 导出可视化（如 DOT 图导出功能，具体 API 待核实）核对录制结果**：检查录出来的 `node` 数量与预期算子数是否一致，确认没有把多余的初始化操作录进去，也没有漏掉关键分支。
4. **把后处理/采样/日志打印留在 `graph` 外**：这些操作往往自带同步、动态控制流或极少 `kernel` 数，放在 `graph` 外既规避大量限制，又几乎不损失加速比。

## 7. 在推理框架中的应用

- **在模型前向与采样/调度之间划清边界** → 只对纯计算密集且结构规整的 Transformer 主干（或其中的静态分段）开启 `capture`，把含 `.item()`、停止词判断、请求调度、日志统计的逻辑全部留在 `graph` 外部 → 代价是每步仍保留极少量 `graph` 外的 CPU 逻辑，但换来了高稳定性与可调试性。
- **提供 `enforce_eager` 一键关闭开关（如 vLLM 等框架常见设计，具体参数名待核实）** → 线上或开发期遇到疑难报错或数值精度异常时，先关 `graph` 确认是否与 `capture` 有关 → 代价是关闭期间失去 `decode` 加速，但极大缩短排障时间。

## 8. 面试要点

### Q1：`stream capture` 期间有哪些典型禁止操作？为什么被禁止？
- 禁止 CPU-GPU 同步（`streamSync`、`.item()`、阻塞 D2H 拷贝）：因为 `capture` 期间 `kernel` 并未在 GPU 实际执行，CPU 同步在逻辑上无意义且会死锁。
- 禁止依赖 GPU 计算结果的 CPU 控制流（`if`/`while`）和动态 shape 算子（`nonzero`）：拓扑与维度无法在录制期确定。
- 禁止在 default `stream` 上录制、禁止多 `stream` fork 后不 join：会破坏明确闭合的 DAG 依赖追踪。
- 禁止不兼容的同步显存分配（如普通 `cudaMalloc`）：无法纳入 `graph` 生命周期管理。

### Q2：违反 `capture` 约束时，哪些会直接报错，哪些会静默出错？
- **显性报错**：`capture` 期间的同步调用、default `stream`、未汇合的辅助 `stream`、不兼容动态分配。
- **静默出错（更危险）**：`replay` 前替换输入张量指针而非原地拷贝；CPU 侧传固定 RNG seed 导致每次随机数相同；依赖 `warmup` 残留值走死某一条分支。

### Q3：如果线上开启 CUDA Graph 后发现输出不对，你怎么一步步排查？
- 第 1 步：关闭 `graph` 跑 `eager` 确认基准正确（排除模型本身 bug）。
- 第 2 步：用两组不同输入连续 `replay` 两次，检查第 2 次输出是否卡在旧结果，并用 `data_ptr()` 断言静态 buffer 地址未变。
- 第 3 步：检查 pad 槽位 metadata 是否污染有效请求或 KV cache，以及 RNG/标量参数是否被冻结。
- 第 4 步：若 `capture` 直接报错，按模块二分缩小录制区间，定位到具体触发同步或非法分配的算子。

### Q4：遇到 `nonzero()` 或依赖 GPU 值的提前退出，如何改造以适配 CUDA Graph？
- 对 `nonzero()`：改写成定长张量 + mask 屏蔽无效位置的无分支写法，或把该算子拆出 `graph`。
- 对提前退出/停止词判断：放到单步 `graph` `replay` 之后的调度层执行，不要塞进 Transformer 主干 `capture` 内部。

### Q5：多 GPU 场景下（如 Tensor Parallelism），NCCL 通信能被 `capture` 吗？要注意什么？
- 在满足对应 CUDA 与 NCCL 版本前提下，AllReduce 等通信算子可以被 `capture` 进 `graph`（具体版本要求与实现细节待核实）。
- 关键注意点：所有参与通信的 rank 必须先完成 `warmup` 初始化通信通道，且录制顺序与 `bucket` 必须严格一致，避免不同 rank 分支不一致导致死锁。

### 追问方向
- **追问 1**：为什么有时在 PyTorch 里单独跑模型 `capture` 没问题，放到多线程推理服务里就偶发报错？→ 回答思路：默认全局 capture mode 下，其它线程并发发起的 CUDA 调用可能被拦截报错，需关注 capture mode（如 `thread_local`）与线程同步隔离（细节待核实）。
- **追问 2**：如果一个自定义算子内部用了 `cudaMalloc` 申请临时 workspace，怎么让它兼容 `capture`？→ 回答思路：把 workspace 改为外部预分配传入静态 buffer，或改用框架托管的 `memory pool` / 支持 `capture` 的异步分配机制。
- **追问 3**：`capture` 失败后，原 `stream` 还能继续正常用吗？→ 回答思路：报错后 `capture` 状态失效，需正确结束/清理失效捕获上下文后再恢复正常使用，避免残留错误状态污染后续调用（具体错误恢复行为待核实）。
