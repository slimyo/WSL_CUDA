# CUDA Graph：为什么需要 CUDA Graph——launch 开销模型与收益边界

## 0. 问题与定义

CUDA Graph 解决的是“大量短小 `kernel` 连续执行时 CPU 侧逐个提交 `launch` 开销压垮端到端延迟”的问题，它是一种将一段固定 GPU 操作序列及其依赖关系提前录制成静态 DAG（`graph`）、再以单次提交批量下发执行（`replay`）的机制。

$$T_{eager} \approx \max\!\left(N \cdot t_{launch},\ \sum_{i=1}^{N} t_{kernel,i}\right) \quad\text{vs}\quad T_{graph} \approx t_{graph\_launch} + \sum_{i=1}^{N} t_{kernel,i}$$

- 收益来源：将 $N$ 次 CPU 侧 `kernel` `launch` 合并为 1 次 `graphLaunch`，消除 CPU 提交跟不上 GPU 执行导致的空闲间隙（bubble）。
- 核心代价：引入静态地址、静态 shape、静态拓扑约束，并增加准备期 `capture`/`instantiate` 耗时与常驻显存开销。
- **最容易误解的一点：CUDA Graph 省的是 CPU 侧逐个提交 `kernel` 的 `launch` 开销，而不是 GPU 上单个 `kernel` 本身的执行时间。**

## 1. 心智模型

用**“录制与回放”**理解 `eager` 与 `graph` 的差异：

| 比喻元素 | 对应技术对象 |
|---|---|
| 逐首点歌 | `eager` 模式下 CPU 逐个提交 `kernel` |
| 录好的磁带 | `graph`（记录好顺序与依赖的操作序列） |
| 按下播放键 | `graphLaunch` / `replay`（单次提交整段序列） |
| 音响放歌耗时 | GPU 执行 $\sum t_{kernel,i}$ 的真实耗时 |

将对比拆成 2 个动作：
- **逐个提交（`eager` `launch`，CPU 提交 → GPU 异步执行）**：如果单次 CPU `launch` 耗时 $t_{launch}$ 小于 GPU 执行耗时 $t_{kernel}$，CPU 就能跑在 GPU 前面，把提交开销隐藏在 GPU 计算里；否则 CPU 提交来不及喂饱队列，GPU 每跑完一个 `kernel` 就得空等下一个。
- **批量回放（`graphLaunch`，CPU 单次提交 → GPU 连续执行）**：如果整段操作的顺序、shape、地址都固定，就把 $N$ 个操作打包成 1 次 `graphLaunch` 交给 GPU 连续跑完；否则无法直接复用同一张 `graph`，必须切分或退回 `eager`。

> 录一次，放多次；省的是点歌时间，不是唱歌时间。

## 2. 机制与原理

### 开销从哪来

在 `eager` 模式下，Python/C++ 框架每发起一次算子调用，CPU 侧都要经过框架调度、参数打包、CUDA Runtime/Driver 校验、向 GPU 命令队列写入提交包等步骤，单次开销在数 $\mu\text{s}$ 到十余 $\mu\text{s}$ 量级（估算，非实测）。当模型层数深、算子未完全融合且处于 LLM `decode` 阶段（每次只算极少 token）时，单个 `kernel` 的 GPU 执行时间往往只有几 $\mu\text{s}$。此时 CPU 提交速度慢于 GPU 消费速度，GPU 命令队列反复见底，形成大量空闲间隙，端到端变成 CPU-bound。

### 为什么有效（省了什么，没省什么）

CUDA Graph 把一串 `kernel`（以及 `memcpy`/`memset` 等）及其依赖提前构造成静态 DAG（`node` 表示操作，`edge` 表示依赖），并在 `instantiate` 时生成可执行实例 `graphExec`，让驱动提前完成拓扑检查、参数结构固化与调度准备。运行期 CPU 只需调用一次 `graphLaunch`，GPU 侧即可沿着预定义 `edge` 连续拉起后续 `node`。
- **省了什么**：省去了 $N-1$ 次 CPU 侧框架调度与驱动 `launch` 开销，大幅压缩 GPU 队列空闲间隙。
- **没省什么**：不改变单个 `kernel` 的 FLOPs、显存访存量或 SM 并行度，因此 GPU 纯计算耗时 $\sum t_{kernel,i}$ 基本不变；若原本就是 GPU-bound，端到端几乎无提速。

### 约束从哪来

驱动之所以能在 `replay` 前把整段提交工作提前做好，根本原因在于它假定录制下来的是**固定的操作序列 + 固定的参数**。只要运行期出现不同的显存指针、不同的张量 shape、或者依赖 GPU 计算结果的 CPU 分支判断，预先固化的 `node` 参数与 `edge` 拓扑就不再成立。因此静态地址、静态 shape、禁止动态控制流与同步，全部源自这同一个根源。

## 3. 流程伪代码

伪代码：表达逻辑，不对应真实 API 签名

### 第 1 步：收益可行性判定（CPU-bound vs GPU-bound）

```text
function should_use_graph(N, t_launch_est, sum_t_kernel_est, t_graph_launch_est):
    // 要求：N、t_launch_est、sum_t_kernel_est 为同一负载下的合理估算值
    cpu_submit_time → N * t_launch_est
    eager_time → max(cpu_submit_time, sum_t_kernel_est)
    graph_time → t_graph_launch_est + sum_t_kernel_est

    if cpu_submit_time <= sum_t_kernel_est:
        // GPU-bound：CPU 提交已被 GPU 执行隐藏
        return False
    if graph_time < eager_time:
        return True
    else:
        return False
```

### 第 2 步：eager 模式与 graph 模式提交路径对比

```text
function run_step_eager(ops, input_tensor):
    // 要求：无静态地址与静态 shape 约束
    x → input_tensor
    for op in ops:                   // 循环 N 次，CPU 逐次 launch
        x → cpu_launch_kernel(op, x) // 每次承担 t_launch
    return x

function run_step_graph(graph_exec, static_in, static_out, new_input):
    // 要求：new_input 的 shape 与 static_in 完全一致
    // 要求：graph_exec 已完成 capture 与 instantiate，且地址未失效
    copy_in_place(dst=static_in, src=new_input) // 原地写入固定地址
    graph_launch(graph_exec)                    // 单次提交，承担 t_graph_launch
    return static_out
```

| 场景 | 做法 |
|---|---|
| $N$ 大、单 `kernel` 极短（如小 batch `decode`） | 优先上 `graph`，收益最显著 |
| 单 `kernel` 很长（如大序列 `prefill`、大矩阵 GEMM） | 保持 `eager`，`graph` 几乎无加速 |
| `kernel` 数 $N=1$ 或极少 | 保持 `eager`，`t_graph_launch` 与单次 `t_launch` 接近 |
| 每步 shape 频繁变化且无复用 | 先评估分桶代价，或直接退回 `eager` |

## 4. 推演例子

### 例 1（估算 launch 开销占比：7B 级模型小 batch decode）

假设（估算，非实测）：32 层 Transformer，每层 10 个 `kernel`（$N = 32 \times 10 = 320$）；小 batch `decode` 下平均单 `kernel` GPU 执行时间 $\bar{t}_{kernel} = 6\,\mu\text{s}$；CPU 单次 `launch` 耗时 $t_{launch} = 10\,\mu\text{s}$；单次 `graphLaunch` 耗时 $t_{graph\_launch} = 15\,\mu\text{s}$。

- 计算 GPU 纯执行时间：320 个 `kernel` 串联 → $\sum t_{kernel} = 320 \times 6 = 1920\,\mu\text{s} = 1.92\,\text{ms}$。
- 计算 `eager` CPU 总提交时间：第 2 步 `run_step_eager` 需提交 320 次 → $N \cdot t_{launch} = 320 \times 10 = 3200\,\mu\text{s} = 3.20\,\text{ms}$。
- 判定瓶颈类型：$3.20\,\text{ms} > 1.92\,\text{ms}$ → 属于 CPU-bound，$T_{eager} \approx 3.20\,\text{ms}$，GPU 空闲占比约 $(3.20 - 1.92) / 3.20 = 40.0\%$。
- 计算 `graph` 模式耗时：第 2 步 `run_step_graph` 仅 1 次提交 → $T_{graph} \approx 15 + 1920 = 1935\,\mu\text{s} \approx 1.94\,\text{ms}$。
- 计算加速比与降幅：$3200 / 1935 \approx 1.65\times$，端到端耗时降低 $(3200 - 1935) / 3200 \approx 39.5\%$。

**结论**：小 batch `decode` 下 CPU 提交占比高，使用 `graph` 可将单步延迟从约 $3.20\,\text{ms}$ 压低至约 $1.94\,\text{ms}$（约 $1.65\times$ 提速，估算，非实测）。

反向自查：用临界单 `kernel` 耗时核对。CPU 与 GPU 打平的临界点是 $\bar{t}_{kernel} = t_{launch} = 10\,\mu\text{s}$；当前 $\bar{t}_{kernel} = 6\,\mu\text{s}$，理论上消除 CPU-bound 最多可省 $(10 - 6)/10 = 40.0\%$，再扣除 `graphLaunch` 占比 $15 / 3200 \approx 0.47\%$，净降幅应为 $40.0\% - 0.47\% = 39.53\%$，与前面算出的 $39.5\%$ 一致 ✓。

### 例 2（收益退化边界：长序列 prefill）

假设（估算，非实测）：同一 32 层模型，$N = 320$ 个 `kernel`；输入长序列 `prefill`，平均单 `kernel` 执行时间升至 $\bar{t}_{kernel} = 150\,\mu\text{s}$；$t_{launch} = 10\,\mu\text{s}$、$t_{graph\_launch} = 15\,\mu\text{s}$ 不变。

- 计算 GPU 纯执行时间：$320 \times 150 = 48000\,\mu\text{s} = 48.0\,\text{ms}$。
- 计算 CPU 总提交时间：$320 \times 10 = 3200\,\mu\text{s} = 3.20\,\text{ms}$。
- 比较两者：$3.20\,\text{ms} \ll 48.0\,\text{ms}$ → 属于 GPU-bound，除首个 `kernel` 的 $10\,\mu\text{s}$ 外，其余 CPU 提交完全被 GPU 计算掩盖。
- 对比端到端耗时：$T_{eager} \approx 48.01\,\text{ms}$，$T_{graph} \approx 48.015\,\text{ms}$，收益接近 0。

**结论**：长序列 `prefill` 下 GPU 计算远大于 CPU 提交开销，强上 `graph` 几乎没有延迟收益，反而白付动态 shape 分桶与显存代价。

### 例 3（算子融合与 CUDA Graph 的协同）

假设（估算，非实测）：在例 1 基础上引入算子融合，每层 `kernel` 数从 10 降到 5 → $N' = 160$；因中间访存减少，GPU 纯执行总时间从 $1920\,\mu\text{s}$ 降至 $1440\,\mu\text{s}$（平均每 `kernel` $9\,\mu\text{s}$）；$t_{launch} = 10\,\mu\text{s}$、$t_{graph\_launch} = 15\,\mu\text{s}$ 不变。

- 仅做算子融合（`eager`）：CPU 提交时间为 $160 \times 10 = 1600\,\mu\text{s}$，仍略大于 GPU 时间 $1440\,\mu\text{s}$ → $T_{eager}' \approx 1600\,\mu\text{s}$。
- 算子融合 + `graph`：$T_{graph}' \approx 15 + 1440 = 1455\,\mu\text{s}$。
- 对比收益：在融合基础上叠加 `graph` 仍可再省 $(1600 - 1455) / 1600 \approx 9.1\%$；两者叠加较例 1 原始 `eager`（$3200\,\mu\text{s}$）总共提速 $3200 / 1455 \approx 2.20\times$。

**结论**：算子融合缩减 GPU 执行时间与 $N$，CUDA Graph 消除剩余 CPU 提交间隙；二者解决不同瓶颈，可以叠加。

## 5. 约束与边界条件

以下约束均源于 §2 所述的“录制固定操作序列 + 固定参数”：

- **静态地址**：`run_step_graph` 要求新输入原地拷入 `static_in` → 若直接替换张量指针而非原地写入 → `graph` 仍读旧地址，导致静默算错结果。
- **静态 shape**：`run_step_graph` 要求输入 shape 与录制时完全一致 → 若实际 batch size 变化 → 必须按 `bucket` 选对应 `graphExec` 并做 `padding`，否则维度不匹配。
- **禁止的操作**：录制阶段不能存在依赖 GPU 结果的 CPU 分支或阻塞同步 → 违反时通常在 `capture` 阶段报错（部分隐蔽状态如固定 RNG 偏移则表现为静默错误，详见第 6 篇）。
- **退化情况**：
  - 单个 `graph` 内仅有 1 个 `kernel` → `t_graph_launch` 与单次 `t_launch` 同量级，无加速。
  - `kernel` 执行极长（GPU-bound，如大 batch 或长 `prefill`）→ 提交开销早已被掩盖，无加速。
  - 仅执行一次（$K = 1$）→ `capture + instantiate` 成本远大于单次省下的 `launch` 时间，整体变慢。
- **显存代价**：维护静态 buffer 与每份 `graph` 的内部显存会挤占可用显存（如 LLM 的 KV cache 空间），收益微弱时不应强行启用。

## 6. 工程技巧

1. **先看 timeline 再决定是否上 graph**：在 Nsight Systems 等工具里观察 GPU timeline，如果看到大量短小 `kernel` 之间存在明显空白间隙、同时 CPU 线程被 `cudaLaunchKernel` 或 Python dispatch 占满，才是 `graph` 的目标场景。
2. **区分 Python dispatch 开销与 CUDA runtime launch 开销**：在 PyTorch 中，一次算子调用不仅包含 C++ CUDA launch，还包含 Python 解释器与 dispatcher 开销；`graph` 在 `replay` 时把两者一并绕过，因此 PyTorch 场景的收益往往比纯 C++ 更明显。
3. **与 `torch.compile` 的关系**：`torch.compile` 侧重算子融合（减少 $N$ 并降低访存），CUDA Graph 侧重消除剩余 `launch` 开销；`reduce-overhead` 等模式会将二者结合（具体模式细节待核实）。

## 7. 在推理框架中的应用

- **优先在 `decode` 阶段启用 `graph`，`prefill` 默认关闭或拆分** → `decode` 每步每请求只算 1 个 token，属于典型的小算子 CPU-bound；`prefill` 为 GPU-bound 且序列长度变化剧烈 → 代价是引擎需要维护两套执行路径并在 `prefill`/`decode` 间切换。
- **对超大 batch 自动回退 `eager`** → 当 batch 很大时，单 `kernel` 执行时间上升至超过 $t_{launch}$，已转为 GPU-bound → 代价是超出最大 `bucket` 时收益平滑过渡，无需为大 batch 浪费显存与冷启动时间。

## 8. 面试要点

### Q1：CUDA Graph 为什么能加速？省的是什么，没省什么？
- 省的是 CPU 侧逐个提交 `kernel` 的框架调度与驱动 `launch` 开销。
- 消除 CPU 提交慢于 GPU 执行造成的命令队列空闲间隙（bubble）。
- 不省单个 `kernel` 的 GPU 计算与访存时间。
- 仅在 CPU-bound（$N \cdot t_{launch} > \sum t_{kernel}$）场景有效。

### Q2：为什么 LLM 推理中 `decode` 适合用 `graph`，而 `prefill` 通常不适合？
- `decode` 每步只处理少量 token，单 `kernel` 耗时短（数 $\mu\text{s}$ 量级，估算），层数多导致 $N$ 大，高度 CPU-bound。
- `prefill` 处理完整 prompt，计算密集、单 `kernel` 耗时远大于 $t_{launch}$，属于 GPU-bound，CPU 提交开销已被异步掩盖。
- `prefill` 的序列长度变化范围大，静态 shape 分桶成本高。

### Q3：你如何判断一个推理场景值不值得上 CUDA Graph？
- 先看负载特征：估 $N \cdot t_{launch}$ 与 $\sum t_{kernel}$ 的相对大小，判断是否 CPU-bound。
- 再看复用次数 $K$：能否覆盖准备期 `capture + instantiate` 成本。
- 再看静态化代价：shape 变化是否可控（能否用少量 `bucket` 覆盖）、显存是否能容忍静态 buffer 与 `memory pool` 占用。
- 最后用 profiler 验证 GPU timeline 上是否存在明显 `launch` 间隙。

### Q4：算子融合已经减少了很多 `kernel`，还有必要用 CUDA Graph 吗？
- 二者目标不同：算子融合减少 GPU 访存与 `kernel` 数量 $N$，CUDA Graph 消除剩余 `kernel` 的 CPU 提交开销。
- 融合之后若单 `kernel` 仍短、$N' \cdot t_{launch}$ 仍大于或接近融合后 GPU 总时间，叠加 `graph` 依然有收益。
- 实际上融合降低了 GPU 耗时，有时反而让系统更容易暴露 CPU 提交瓶颈。

### Q5：CUDA Graph 有哪些退化情况？
- GPU-bound 场景（大 batch、长 `prefill`、重计算算子）：提交开销已隐藏，几乎无收益。
- `kernel` 数量极少（如 $N=1$）：`graphLaunch` 与单次 `launch` 开销相当。
- 低复用场景（每次 shape 都不同、$K$ 极小）：准备开销无法摊销，端到端反而变慢。

### 追问方向
- **追问 1**：如果 GPU timeline 没空隙，但 CPU 占用率依然很高，上 `graph` 有意义吗？→ 回答思路：虽然单次推理延迟可能不变，但降低 CPU 占用可释放算力给调度、分词或并行数据预处理，提升系统整体吞吐。
- **追问 2**：为什么 PyTorch 里用 CUDA Graph 的提速常常比纯 C++ CUDA 程序更明显？→ 回答思路：PyTorch `eager` 每次算子调用还叠加了 Python 解释器与 ATen dispatcher 开销，单次 $t_{launch}$ 更大，`graph` `replay` 时将整段框架开销一并跳过。
- **追问 3**：如果把整个模型放进一张 `graph`，启动要等很久怎么办？→ 回答思路：通过限制最大 `bucket`、减少分桶密度，或采用 `piecewise graph` 拆分动态部分来权衡冷启动与运行期收益（详见第 4、7 篇）。
