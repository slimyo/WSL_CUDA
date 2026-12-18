# CUDA Graph：Stream capture 与 replay 的完整流程

## 0. 问题与定义

`stream capture` 与 `replay` 解决的是“如何在不手动逐个构造 DAG 节点的前提下，把现有基于 `stream` 的 GPU 代码转换为可反复低开销执行的 `graphExec`”的问题，它是一套“先拦截录制、再实例化固化、最后反复回放”的完整生命周期机制。

$$\text{warmup} \longrightarrow \text{stream capture} \longrightarrow \text{graph (DAG)} \longrightarrow \text{instantiate} \longrightarrow \text{graphExec} \xrightarrow{\text{replay } K \text{ 次}} \text{输出}$$

$$T_{amortized} = \frac{T_{capture} + T_{inst}}{K} + T_{replay}$$

- 收益来源：把昂贵的依赖分析与驱动准备工作前移到只做一次的 `capture` 与 `instantiate` 中，运行期每次 `replay` 只付极低提交成本。
- 核心代价：引入首次准备开销（$T_{capture} + T_{inst}$），需要足够多的复用次数 $K$ 才能摊销回本。
- **最容易误解的一点：`stream capture` 阶段并不会真正执行 `kernel` 计算，它只是拦截提交并记录操作拓扑；真正把数据算出来发生在 `replay` 阶段。**

## 1. 心智模型

沿用**“录制与回放”**比喻，把生命周期拆清：

| 比喻元素 | 对应技术对象 |
|---|---|
| 试音调设备 | `warmup`（触发懒初始化与 workspace 分配） |
| 录制母带 | `stream capture`（`beginCapture` → 前向调用 → `endCapture`） |
| 录好的母带 | `graph`（包含 `node` 与 `edge` 的 DAG 模板，可检查或修改） |
| 压制可播放碟片 | `instantiate`（把 `graph` 编译固化为 `graphExec`） |
| 按下播放键 | `replay` / `graphLaunch`（提交 `graphExec` 到 `stream` 执行） |

拆成 3 个核心动作：
- **录制（`stream capture`，CPU 拦截记录，GPU 不执行）**：如果在非默认 `stream` 上已做完 `warmup` 且全程无禁止操作，就把提交的 `kernel`/`memcpy` 和 `event` 依赖记成 `graph`；否则录制报错中止。
- **实例化（`instantiate`，CPU 驱动准备，较重）**：如果 `graph` 拓扑合法且资源齐备，就生成可直接执行的 `graphExec`；否则返回错误。这一步应只做一次并缓存复用。
- **回放（`replay`，CPU 单次 `graphLaunch` → GPU 按 DAG 执行）**：如果新数据已原地写入静态输入 buffer 且 `graphExec` 有效，就按下播放键在 GPU 上跑完所有 `node`；否则结果错误或报错。

> 先试音，再录带，压碟一次，反复播放。

## 2. 机制与原理

### 开销从哪来

如果每次提交都临时解析依赖、构造驱动命令包、校验参数合法性，CPU 就要在每次前向中重复做完全相同的准备工作。同时，首次运行框架算子时还会发生 CUDA context 初始化、cuBLAS/cuDNN handle 创建、workspace 分配、算子启发式搜索等一次性开销。

### 为什么有效（省了什么，没省什么）

`stream capture` 利用了原有 `stream` 与 `event` 的表达能力：当某个非默认 `stream` 进入 capture 模式后，所有提交到该 `stream` 的操作（以及通过 `event` 从该 `stream` fork 出去的其它 `stream`）不会被发往 GPU，而是由驱动记录为 DAG：
- **`node` 类型**：常见包括 `kernel` node、`memcpy` node、`memset` node、host 回调 node、子 `graph` node、`conditional node` 等（具体支持集合因 CUDA 版本而异，待核实）。
- **`edge` 依赖**：同一 `stream` 内的先后调用自动连成顺序 `edge`；跨 `stream` 的 `eventRecord` + `streamWaitEvent` 转为跨分支 `edge`。
- **`graph` vs `graphExec`**：`graph` 是可编辑、可查询的拓扑模板，不能直接执行；`graphExec` 是经过 `instantiate` 校验、参数固化与驱动预处理的可执行快照，专供低开销 `replay`。

`replay` 省去了反复构建 `graph` 与逐个提交的 CPU 开销；没省的是 `capture + instantiate` 的一次性准备成本，以及 GPU 上各 `node` 的实际计算时间。

### 约束从哪来

因为 `capture` 期间 `kernel` 根本没有在 GPU 上运行，所有输出 buffer 里此时没有新计算出的结果；同时 `graphExec` 把 `node` 参数与 `edge` 拓扑完全冻结。因此：
- 不能在 `capture` 期间做 CPU-GPU 同步或读取未算出的 GPU 结果做分支；
- 不能在 `default/legacy stream` 上录制（因默认 `stream` 存在隐式全局同步语义，详见第 6 篇）；
- 必须在 `capture` 前完成 `warmup`，把所有一次性的懒初始化和动态 workspace 分配提前消化掉。

## 3. 流程伪代码

伪代码：表达逻辑，不对应真实 API 签名

### 第 1 步：准备与 warmup

```text
function prepare_and_warmup(model, shape, capture_stream):
    // 要求：capture_stream 为非默认 stream（non-default stream）
    static_in  → allocate_static_buffer(shape)
    static_out → allocate_static_buffer(out_shape)

    // 在 capture 前运行数轮 eager，触发 cuBLAS/cuDNN 懒初始化与 workspace 稳定
    for i in range(warmup_iters):
        run_forward_on_stream(model, static_in, static_out, capture_stream)
    stream_sync(capture_stream) // 要求：warmup 同步必须在 begin_capture 之前完成
    return static_in, static_out
```

### 第 2 步：capture

```text
function capture_graph(model, static_in, static_out, capture_stream):
    // 要求：capture 期间无 CPU-GPU 同步、无依赖 GPU 结果的分支、无不兼容动态分配
    // 要求：任何 fork 出去的辅助 stream 必须在 end_capture 前通过 event join 回 capture_stream
    begin_capture(capture_stream)
    run_forward_on_stream(model, static_in, static_out, capture_stream)
    graph → end_capture(capture_stream) // 返回 DAG 模板（此时 kernel 尚未在 GPU 执行）
    return graph
```

### 第 3 步：instantiate

```text
function build_executable(graph):
    // 要求：graph 为合法闭合的 DAG
    // 说明：此步可能较重，应当只做一次并在后续复用 graph_exec
    graph_exec → instantiate(graph)
    return graph_exec
```

### 第 4 步：replay

```text
function replay_step(graph_exec, static_in, static_out, new_input, run_stream):
    // 要求：new_input 的 shape/dtype 与 static_in 一致
    // 要求：必须原地拷贝到 static_in，不能替换指针
    copy_in_place(dst=static_in, src=new_input, stream=run_stream)
    graph_launch(graph_exec, stream=run_stream)
    return static_out
```

### 第 5 步：生命周期结束与复用判定

```text
function cleanup(graph, graph_exec):
    // 要求：所有已提交的 replay 均已在 GPU 执行完毕
    stream_sync(run_stream)
    destroy(graph_exec)
    destroy(graph)
```

| 场景 | 做法 |
|---|---|
| 使用默认 `stream`（stream 0）录制 | 禁止；必须显式创建非默认 `stream` |
| 忘记做 `warmup` 直接 `capture` | 易触发懒初始化同步报错；先跑 2–3 轮 `warmup` 并同步 |
| 前向内部用到多条 `stream` | 通过 `event` 从主 `stream` fork，并在 `end_capture` 前用 `event` join 回主 `stream` |
| 每次前向都重新 `instantiate` | 性能倒退；必须缓存 `graphExec` 供高频 `replay` |
| 需要把新输出交给异步下游 | 先将 `static_out` 拷贝走，或等下游读完再发起下一次 `replay` |

## 4. 推演例子

### 例 1（摊销回本估算：capture + instantiate 需要 replay 多少次才划算）

假设（估算，非实测）：单次 `capture` 耗时 $T_{capture} = 5\,\text{ms}$，单次 `instantiate` 耗时 $T_{inst} = 15\,\text{ms}$（总准备成本 $20\,\text{ms}$）；单步 `eager` 耗时 $3.20\,\text{ms}$，单步 `replay` 耗时 $1.94\,\text{ms}$，每步净省 $\Delta T = 1.26\,\text{ms}$。

- 计算最小回本次数：准备成本除以单步节省 → $K_{min} = \lceil (5 + 15) / 1.26 \rceil = \lceil 15.87 \rceil = 16$ 次。
- 计算中长会话摊销效果：假设一次请求连续 `decode` $K = 200$ 步 → $T_{amortized} = 20 / 200 + 1.94 = 0.10 + 1.94 = 2.04\,\text{ms/step}$。
- 对比 `eager`：每步净省 $3.20 - 2.04 = 1.16\,\text{ms}$，总会话耗时从 $640\,\text{ms}$ 降至 $408\,\text{ms}$。

**结论**：在该假设下，复用次数 $K \ge 16$ 时即可覆盖准备成本；在线服务将准备放在启动阶段，运行期 `replay` 达数万次时，准备开销摊销趋近于 0（估算，非实测）。

反向自查：直接算临界点两侧总耗时。$K = 15$ 时，`eager` 为 $15 \times 3.20 = 48.00\,\text{ms}$，`graph` 为 $20 + 15 \times 1.94 = 49.10\,\text{ms}$（未回本）；$K = 16$ 时，`eager` 为 $16 \times 3.20 = 51.20\,\text{ms}$，`graph` 为 $20 + 16 \times 1.94 = 51.04\,\text{ms} < 51.20\,\text{ms}$（恰好回本），临界点 $K = 16$ 成立 ✓。

### 例 2（多 stream fork/join 录制与 DAG 闭合判定）

假设：主 `stream` S1 进入第 2 步 `capture`，执行顺序为：S1 跑 K1 → S1 记录 `event` E1 → 辅助 `stream` S2 等待 E1 后跑 K2 → S1 同时跑 K3 → 后续合并节点 K4 在 S1 上运行。

- 情况 A（缺少 join）：S1 跑完 K3 后直接跑 K4 并调用 `end_capture(S1)`，S2 跑完 K2 后没有向 S1 交回 `event` → S2 成为悬空未汇合分支 → `end_capture` 报错（`stream` 上存在未汇合的捕获分支）。
- 情况 B（正确 fork/join）：S2 跑完 K2 后记录 `event` E2 → S1 在跑 K4 前调用 `streamWaitEvent(S1, E2)` → 驱动记录出菱形 DAG：`K1 → K2`、`K1 → K3`、`{K2, K3} → K4` → 调用 `end_capture(S1)` 成功。

**结论**：多 `stream` 参与 `capture` 时，所有通过 `event` 分叉出去的辅助 `stream`，都必须在 `end_capture` 之前通过 `event` 重新汇合回主 `stream`。

### 例 3（缺少 warmup 导致 capture 失败的因果推演）

假设：模型首次前向包含一个矩阵乘（cuBLAS GEMM），跳过第 1 步 `warmup` 直接执行第 2 步 `capture`。

- 动作 1（首次调用 GEMM）：cuBLAS 发现尚未初始化上下文与临时 workspace → 尝试在内部申请全局内存并查询设备属性或同步。
- 动作 2（驱动拦截校验）：当前 `stream` 正处于 `capture` 状态 → 拦截到不被允许的隐式同步或全局分配 → `capture` 状态被置为失效并报错。
- 动作 3（补做 `warmup`）：在第 1 步先跑 2–3 轮 `eager` 并 `stream_sync` → cuBLAS handle、workspace 与算子选择均在 `capture` 前稳定 → 再进入第 2 步 `capture` 时仅记录纯 `kernel` `node` → 录制成功。

**结论**：`warmup` 不是为了“预热 GPU 频率”，而是为了把所有一次性的懒初始化、workspace 分配和算子缓存提前消化在 `capture` 之前。

## 5. 约束与边界条件

以下约束均源于 §2 的“录制静态拓扑 + 录制期不实际执行”：

- **静态地址**：第 4 步 `replay` 必须将数据原地拷入 `static_in` → 替换输入指针会导致 `graphExec` 继续读取录制时的旧地址（静默错误）。
- **静态 shape**：第 1 步分配的 `static_in`/`static_out` 决定录制时的全部维度 → shape 改变必须重新匹配其他 `graphExec`。
- **禁止的操作**：
  - 在 default/legacy `stream` 上调用 `begin_capture` → 报错。
  - `capture` 期间调用 `stream_sync` / `device_sync` 或 host 侧等待 GPU 数据 → 报错。
  - 辅助 `stream` fork 后未 join 回主 `stream` 就结束 `capture` → 报错。
- **随机数与状态**：若 RNG 状态在 CPU 侧生成固定种子并按值传入 `kernel`，`replay` 会反复产出完全一致的随机数（静默逻辑异常），需把 RNG 状态放在 GPU 侧由算子推进（详见第 6 篇）。
- **多 stream / 多 GPU**：多 `stream` 需严格遵守 fork/join 闭合；多 GPU 集合通信（如 NCCL）在特定捕获模式下可被捕获，但对同步与初始化顺序有额外要求（具体版本行为待核实）。
- **退化情况**：若 `replay` 次数 $K$ 很小（如 $K < K_{min}$），$T_{capture} + T_{inst}$ 无法摊销，整体比 `eager` 更慢；若每次 `replay` 前都重新 `instantiate`，同样负优化。
- **显存代价**：`graphExec` 与静态 I/O buffer 在销毁前持续占用显存，且 `static_out` 在下一次 `replay` 时会被覆盖。

## 6. 工程技巧

1. **warmup 跑在同一条非默认 `stream` 上**：PyTorch 等框架中不同 `stream` 的缓存池状态与算子上下文可能分离，把 `warmup` 和 `capture` 放在同一条非默认 `stream` 上，并在中间做一次同步，能避免大量隐蔽报错。
2. **先 `eager` 跑通，再加 `capture`**：调试新模型时先用 `eager` 验证数值正确，再开启 `capture`；录制完成后用两组不同输入连续 `replay` 两次，检查输出是否随输入变化且与 `eager` 一致。
3. **保护 `static_out` 不被下一次 `replay` 踩掉**：如果调用方采用流水线异步消费输出，必须在下一次 `graphLaunch` 前把 `static_out` 拷贝到独立 buffer 或使用双缓冲（double buffering）。

## 7. 在推理框架中的应用

- **启动期集中完成 `warmup → capture → instantiate`，服务期只做 `replay`** → 把几十毫秒到数秒的准备成本彻底移出在线请求路径 → 代价是服务冷启动变慢，开发调试时往往需要开关跳过 `capture`。
- **PyTorch 提供 `torch.cuda.CUDAGraph` 封装 `capture`/`replay` 生命周期** → 屏蔽底层 `graph` 与 `graphExec` 的显式管理，自动衔接 PyTorch caching allocator 的 `memory pool`（具体内部实现细节待核实） → 代价是开发者仍需手动遵守非默认 `stream`、`warmup` 和静态 buffer 原地拷贝约定。

## 8. 面试要点

### Q1：CUDA Graph 的完整生命周期包含哪几步？各自发生在 CPU 还是 GPU？
- `warmup`（CPU 提交 + GPU 执行）：消化懒初始化与 workspace 分配。
- `stream capture`（CPU 拦截记录，GPU 不执行）：把操作序列与依赖录成 `graph`（DAG）。
- `instantiate`（CPU 驱动预处理，较重）：把 `graph` 校验并固化为 `graphExec`。
- `replay` / `graphLaunch`（CPU 单次提交 → GPU 按 DAG 连续执行）：低开销反复运行。

### Q2：`graph` 和 `graphExec` 有什么区别？为什么要分两步？
- `graph` 是逻辑模板（可查看、增删修改 `node` 和 `edge`），不能直接启动。
- `graphExec` 是可执行实例（驱动已完成拓扑校验、参数打包与资源绑定），专用于高频 `replay`。
- 分离模板与可执行快照，使驱动能把昂贵的编译与校验开销只做一次，换取极轻量的 `replay`。

### Q3：为什么 `capture` 之前一定要做 `warmup`？
- 首次运行算子可能触发 CUDA/cuBLAS/cuDNN 懒初始化、workspace 分配、算子选择或内部同步。
- 这些行为在 `capture` 期间不被允许，会导致录制报错或把初始化操作错误录进 `graph`。
- `warmup` 后缓存与内存池趋于稳定，`capture` 才能只录到纯粹的前向计算。

### Q4：多 `stream` 代码能被 `stream capture` 捕获吗？有什么要求？
- 可以，驱动会沿着 `eventRecord` 与 `streamWaitEvent` 追踪跨 `stream` 依赖并自动扩展捕获范围。
- 关键要求：所有从主 `stream` fork 出去的辅助 `stream`，必须在 `end_capture` 之前通过 `event` 重新 join 回主 `stream`，形成闭合 DAG，否则报错。

### Q5：为什么不能在 default `stream` 上做 `capture`？
- 传统 default（legacy）`stream` 具有隐式全局同步语义，会与其它 `stream` 产生隐式阻塞依赖，破坏 `capture` 对明确依赖边的追踪。
- 因此必须显式创建非默认 `stream` 进行 `warmup` 与 `capture`。

### 追问方向
- **追问 1**：如果在 `capture` 后立刻打印 `static_out` 的值，会看到什么？→ 回答思路：会看到 `warmup` 残留值或未初始化数据，因为 `capture` 本身不执行 GPU 计算，必须至少 `replay` 一次并同步后才能读到新结果。
- **追问 2**：`replay` 时一定要在当初 `capture` 的同一条 `stream` 上启动吗？→ 回答思路：不需要，`graphExec` 可以提交到任意非冲突的 `stream` 上执行，但要注意与外部数据拷贝和 `memory pool` 的同步顺序（具体边界细节待核实）。
- **追问 3**：如果除了 `stream capture`，还有别的构建 `graph` 的方式吗？→ 回答思路：有显式 API 逐个添加 `node` 和 `edge` 的方式，控制更精细，但对深度学习框架改造成本高，因此推理框架主流都用 `stream capture`。
