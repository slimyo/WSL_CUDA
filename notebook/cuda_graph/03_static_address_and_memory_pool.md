# CUDA Graph：静态地址、memory pool 与显存管理

## 0. 问题与定义

静态地址与 `memory pool` 解决的是“`graphExec` 冻结了所有 `kernel` 指针后，如何在高频 `replay` 中安全更新输入输出数据，同时避免多份 `graph` 各自霸占大量中间显存”的问题，它是一套“外部 I/O 走固定地址原地覆写、内部临时张量由专用 `memory pool` 托管并按条件共享”的显存管理机制。

$$M_{total} = M_{weights} + M_{kv\_cache} + M_{io\_static} + M_{pool}$$

$$M_{pool,\text{独立}} = \sum_{j=1}^{G} M_{act,j} \quad\text{vs}\quad M_{pool,\text{共享（串行）}} \approx \max_{1 \le j \le G} M_{act,j}$$

- 收益来源：通过共享 `memory pool`，数十份不同 batch size 的 `graph` 无需叠加占用中间激活显存，峰值显存从“求和”降为“取最大值”。
- 核心代价：失去动态张量指针替换的自由，且共享同一个 `memory pool` 的多份 `graph` 不能并发执行，否则会互相踩踏中间显存。
- **最容易误解的一点：`graph` 录制写死的是显存虚拟地址指针，而不是 Python/C++ 里的张量变量名；给输入变量重新赋值一个新张量不会改变 `graph` 读取的地址，必须原地拷贝到原地址。**

## 1. 心智模型

沿用**“录制与回放”**比喻，把显存地址映射到储物空间：

| 比喻元素 | 对应技术对象 |
|---|---|
| 磁带上写死的抽屉编号 | `kernel` 参数中被冻结的设备指针（虚拟地址） |
| 固定编号的原料抽屉 | `static_in`（静态输入 buffer） |
| 固定编号的成品抽屉 | `static_out`（静态输出 buffer） |
| 磁带专属临时储物柜 | `memory pool`（托管 `graph` 内部临时激活与 workspace） |
| 多卷磁带分时共用储物柜 | 多份串行 `replay` 的 `graph` 共享同一个 `memory pool` |

拆成 3 个动作：
- **绑定储物柜（`capture` 接入 `memory pool`，CPU 分配器管理）**：如果 `capture` 在指定 `memory pool` 上下文内运行，所有录制期间分配的临时张量就从该 pool 切分并在 `graph` 存活期间保活；否则外部普通分配器可能在 `capture` 结束后把这块地址回收给别的张量，导致后续 `replay` 踩内存。
- **原地换料（`copy_in_place`，CPU 提交 → GPU 拷贝）**：如果把新输入数据原地写进 `static_in` 对应的旧地址，随后 `replay` 就能算对新数据；否则（若新建张量替换引用）`graphExec` 仍读旧抽屉里的陈旧数据。
- **串行共享（共享 `memory pool`，CPU 调度控制）**：如果共享同一 pool 的多份 `graphExec` 保证按顺序串行执行，就可以安全复用同一块峰值显存；否则并发执行会导致中间激活互相覆写。

> 地址写死必须原地写；串行共享显存池，峰值不叠加。

## 2. 机制与原理

### 开销从哪来

在 `eager` 模式下，深度学习框架（如 PyTorch）通过 caching allocator 动态申请和回收每一层产生的临时激活张量；算子跑完、引用归零后，这块显存立刻被归还池中给后续算子或其它模块复用。但在多 `bucket` CUDA Graph 场景下，如果为 10–30 个不同 batch size 各自保留一份互不共享的私有中间显存，总激活显存会成倍膨胀，直接挤占 LLM 推理最宝贵的 KV cache 空间。

### 为什么有效（省了什么，没省什么）

把 `graph` 用到的显存按生命周期拆成两类：
1. **外部静态 I/O buffer（`static_in` / `static_out` / 静态 metadata buffer）**：生命周期跨越多次 `replay`，地址在 `capture` 前分配并固定，运行期通过原地拷贝（`copy_`）刷新内容。
2. **内部临时张量（中间激活、临时 workspace）**：只在一次 `replay` 内部短暂存活。框架为 `capture` 分配专用 `memory pool` 后，该 pool 会把分配给 `graph` 内部的地址锁定，禁止普通 `eager` 路径借走，从而保证每次 `replay` 访问的地址始终有效。同时，当多份 `graph` 绑定到同一个 `memory pool` handle 且**串行执行**时，分配器知道同一时刻只有一份 `graph` 在用这些临时块，因此不同 `graph` 的内部临时张量可以复用同一段物理显存地址空间。

- **省了什么**：省去了多份 `graph` 独立保留临时激活造成的线性显存膨胀，且运行期 `replay` 零次调用显存分配器。
- **没省什么**：最大 `bucket` 的单份峰值临时显存、权重显存、静态 I/O buffer 以及 `graphExec` 自身元数据依然必须常驻。

### 约束从哪来

一切约束都源自“录制冻结了设备指针”：
- `graph` 里第 $k$ 个 `kernel` 读的地址就是录制时传给它的固定指针，因此不能在 `replay` 前用“创建新张量并替换引用”的方式喂输入；
- 录制期间产生的临时张量地址同样被写死，因此这些地址在 `graphExec` 销毁前绝不能被普通 `eager` 代码回收挪用；
- 多份 `graph` 共享同一 `memory pool` 时，它们的临时地址区间高度重叠，因此必须严格串行执行。

## 3. 流程伪代码

伪代码：表达逻辑，不对应真实 API 签名

### 第 1 步：创建共享 memory pool 与最大尺寸静态 buffer

```text
function init_graph_memory(buckets, max_shape):
    // 要求：buckets 按从大到小排序（降序捕获有利于大块复用、减少碎片，具体收益视分配器实现，待核实）
    shared_pool → create_memory_pool()
    static_in   → allocate_static_buffer(max_shape)
    static_out  → allocate_static_buffer(max_out_shape)
    return shared_pool, static_in, static_out
```

### 第 2 步：在共享 memory pool 下依次 capture 多份 graph

```text
function capture_all_buckets(model, buckets_desc, shared_pool, static_in, static_out, capture_stream):
    // 要求：同一时刻只在一个 capture 上下文内操作 shared_pool
    // 要求：warmup 已在 capture 前完成
    graph_table → {}
    for B in buckets_desc:
        in_view  → slice_view(static_in,  0..B) // 视图共享 static_in 首地址，不重新分配
        out_view → slice_view(static_out, 0..B)

        with use_memory_pool(shared_pool):
            begin_capture(capture_stream)
            run_forward_on_stream(model, in_view, out_view, capture_stream)
            g → end_capture(capture_stream)
            graph_table[B] → instantiate(g)
    return graph_table
```

### 第 3 步：串行 replay（原地写入 + 切片读出）

```text
function replay_with_pool(graph_table, B, new_input, static_in, static_out, run_stream):
    // 要求：共享 shared_pool 的所有 graphExec 必须在同一 stream 串行执行，或通过 event 严格排他
    // 要求：new_input 形状为 B，且必须原地写入 static_in，禁止指针替换
    in_view → slice_view(static_in, 0..B)
    copy_in_place(dst=in_view, src=new_input, stream=run_stream)

    graph_launch(graph_table[B], stream=run_stream)

    out_view → slice_view(static_out, 0..B)
    return clone_if_async_consumer(out_view, stream=run_stream)
```

| 场景 | 做法 |
|---|---|
| `replay` 前写了 `static_in = new_tensor` | 错误（静默读旧值）；改为 `copy_in_place(static_in, new_tensor)` |
| 捕获 20 个不同 batch size 的 `graph` | 共享同一个 `memory pool`，并优先按 batch size 降序 `capture` |
| 需要在两条 `stream` 并发跑两份 `graph` | 不可共享同一 `memory pool`；为并发分支各自创建独立 `memory pool` |
| 需要释放 `memory pool` 占用的显存 | 必须先确保所有相关 `graphExec` 均已执行完毕并销毁，再释放 pool 引用 |

## 4. 推演例子

### 例 1（显存估算：独立 memory pool vs 共享 memory pool）

假设（估算，非实测）：为 8 个 `bucket` batch size $B \in \{1, 2, 4, 8, 16, 32, 48, 64\}$ 分别 `capture` 8 份 `graphExec`；每份 `graph` 的内部临时激活峰值显存近似与 $B$ 成正比：$M_{act}(B) = 8 \times B\,\text{MB}$；运行期这 8 份 `graph` 在同一条 `stream` 上串行调用。

- 计算独立 pool 方案（每份 `graph` 各建一个 pool）：
  - 累加所有 `bucket` 的 batch size：$1 + 2 + 4 + 8 + 16 + 32 + 48 + 64 = 175$。
  - 计算总临时显存：$M_{pool,\text{独立}} = 8 \times 175 = 1400\,\text{MB} \approx 1.37\,\text{GB}$。
- 计算共享 pool 方案（按第 2 步共用 `shared_pool` 且降序 `capture`）：
  - 串行复用下峰值由最大 `bucket` $B=64$ 决定 → $M_{pool,\text{共享}} \approx 8 \times 64 = 512\,\text{MB} = 0.50\,\text{GB}$（未计少量对齐碎片与 metadata）。
- 计算节省量：$1400 - 512 = 888\,\text{MB}$，显存占用下降 $888 / 1400 \approx 63.4\%$。

**结论**：在多 `bucket` 串行推理场景下，共享同一个 `memory pool` 可将临时激活显存从约 $1400\,\text{MB}$ 压低至约 $512\,\text{MB}$，节省约 $63.4\%$（估算，非实测），把宝贵显存留给 KV cache。

反向自查：按单份最大值占比核对。共享方案与独立方案的显存比值为 $64 / 175 \approx 36.57\%$，因此理论节省比例为 $1 - 36.57\% = 63.43\%$，与前面算出的 $63.4\%$ 吻合 ✓。

### 例 2（静默数据错乱推演：替换指针 vs 原地拷贝）

假设：`static_in` 在第 1 步分配于设备虚拟地址 `0xA000`，第 2 步 `capture` 时填入测试值 `[1, 1]`，生成 `graphExec`（其首层 `kernel` 参数已写死输入指针 `0xA000`）。

- 错误路径（替换变量引用）：第 3 步运行期收到新请求 `new_input`（位于地址 `0xB000`，值为 `[5, 9]`），代码误写 `static_in = new_input` → 仅改变了宿主变量指向 `0xB000`，`0xA000` 里仍是 `[1, 1]` → 调用 `graph_launch` → `kernel` 仍从 `0xA000` 读取 `[1, 1]` → **不报错，但静默输出旧结果**。
- 正确路径（原地写入）：调用第 3 步 `copy_in_place(dst=0xA000, src=0xB000)` → `0xA000` 内容更新为 `[5, 9]` → 调用 `graph_launch` → `kernel` 从 `0xA000` 读到 `[5, 9]` → 输出正确。

**结论**：排查 `replay` 输出不随输入变化的 bug 时，首要检查是否发生了张量重新赋值（指针切换）而非原地拷贝。

### 例 3（并发 replay 共享 memory pool 冲突推演）

假设：`graphExec_16` 与 `graphExec_32` 共享 `shared_pool`（首块临时激活区为 `0xC000..0xCFFF`）。调用方为了提高并发，把 `graphExec_16` 提交到 `stream_1`，同时把 `graphExec_32` 提交到 `stream_2`，两条 `stream` 之间无 `event` 同步。

- 动作 1：`stream_1` 启动 `graphExec_16`，第 1 层输出写入 `0xC000`。
- 动作 2：几乎同时，`stream_2` 启动 `graphExec_32`，其第 1 层输出也写入 `0xC000`。
- 动作 3：`graphExec_16` 第 2 层从 `0xC000` 读取激活 → 读到被 `graphExec_32` 覆写的混合脏数据 → 静默数值损坏。

**结论**：共享同一个 `memory pool` 的前提是各 `graphExec` 在时间上互斥（串行执行）；若需要多 `stream` 并发 `replay`，必须为并发路径分配独立 `memory pool`。

## 5. 约束与边界条件

以下约束均源于 §2 的“冻结设备虚拟地址指针”：

- **静态地址**：输入/输出与 metadata 必须走固定地址并原地更新；`slice_view` 必须保证不触发底层内存重分配与拷贝，否则指针变化导致静默错算。
- **静态 shape**：共用最大 `static_in` 切片时，需保证每个 `bucket` 的切片视图首地址与步长（stride）在 `capture` 与 `replay` 时完全一致。
- **禁止的操作**：
  - 在 `capture` 期间调用不兼容 `memory pool` 的原始同步分配/释放（如普通 `cudaMalloc`/`cudaFree`）→ 报错（异步 stream-ordered allocator 如 `cudaMallocAsync` 在新版本 CUDA 中有特定支持，具体版本行为待核实）。
  - 在 `graphExec` 仍存活时强制清空或释放其绑定的 `memory pool` → 后续 `replay` 触发非法内存访问（illegal memory access）或静默踩内存。
- **多 stream / 多 GPU**：共享 `memory pool` 的多份 `graph` 严禁在无同步的多 `stream` 上并发执行 → 静默数据竞争。
- **退化情况**：若只 `capture` 1 份 `graph`，共享 pool 与独立 pool 显存占用无差异；若静态 I/O buffer 本身极小，显存主要集中在中间激活 pool 与权重。
- **显存代价**：`memory pool` 中被 `graph` 锁定的显存块在 `graphExec` 销毁前无法归还给普通 `eager` 路径或 KV cache 分配器，即使空闲时也持续占用显存。

## 6. 工程技巧

1. **按 batch size 降序 `capture`**：在共享 `memory pool` 时，先录制最大 `bucket` 再依次录制小 `bucket`，通常能让分配器一次性切出大块内存供后续小 `bucket` 直接复用，减少内存碎片（具体收益与框架分配器策略有关，待核实）。
2. **用 `data_ptr()` 断言验证静态地址**：调试时在 `capture` 前与每次 `replay` 前打印或断言 `static_in.data_ptr()` 与 `static_out.data_ptr()` 是否完全一致，能瞬间定位“误替换指针”的静默 bug。
3. **预留 KV cache 前先做完 graph 显存预算**：在推理引擎启动阶段，往往先统计模型权重与 CUDA Graph `memory pool` 占用，再把剩余显存分配给 KV cache，避免启动后 OOM。

## 7. 在推理框架中的应用

- **多 `bucket` 共享单一 `graph_pool_handle`（PyTorch / vLLM / SGLang 通用思路）** → 将几十个 batch size 的临时激活显存从线性叠加压缩为单份最大值 → 代价是所有共享该 pool 的 `graph` 必须串行 `replay`，且启动期需统一管理 pool 生命周期（具体框架实现细节待核实）。
- **静态输入/输出与 metadata buffer 预分配最大 `bucket` 尺寸并按视图切片** → 不同 `bucket` 复用同一段 I/O buffer，减少静态 I/O 冗余 → 代价是切片视图必须保持连续布局与固定首地址。

## 8. 面试要点

### Q1：为什么 CUDA Graph 要求静态地址？如果 `replay` 前换了新张量指针会怎样？
- `capture` 时 `kernel` 参数里的显存虚拟地址指针已经被冻结写入 `graphExec`。
- 运行期直接替换张量变量不会修改 `graphExec` 里写死的地址。
- 后果是程序不会报错，但 `replay` 仍读取旧地址里的陈旧数据，产生极难排查的静默错误。
- 正确做法是用 `copy_` 等原地拷贝操作把新数据写入静态 buffer。

### Q2：多个不同 batch size 的 `graph` 如何管理显存？为什么要共享 `memory pool`？
- `graph` 内部临时激活张量的地址也被写死，不能在 `capture` 后被普通分配器回收挪用，因此由专用 `memory pool` 托管保活。
- 若每份 `graph` 用独立 pool，显存占用是各 `bucket` 峰值之和，会严重挤占 KV cache。
- 若多份 `graph` 串行执行，可以让它们共享同一个 `memory pool`，使总临时显存降为所有 `bucket` 中的最大值。

### Q3：共享 `memory pool` 有什么前提条件？违反会怎样？
- 核心前提：共享同一 pool 的多份 `graphExec` 在 GPU 上必须串行执行，不能并发重叠。
- 原因：它们的内部临时张量映射到同一段地址空间。
- 违反后果：多 `stream` 并发 `replay` 时互相覆写中间激活，造成静默数值损坏。

### Q4：为什么很多框架在共享 `memory pool` 时偏好按 batch size 从大到小 `capture`？
- 最大 `bucket` 申请的显存块最大，先分配大块后，后续小 `bucket` 的临时张量更容易直接从已有大块中切分复用。
- 反之从小到大录制，可能产生较多难以合并的小碎片块，略微推高 pool 峰值（具体程度取决于底层 allocator 策略，待核实）。

### Q5：`graph` 锁定的 `memory pool` 显存什么时候能释放？
- 只要绑定到该 pool 的任意一份 `graphExec` 还存活，其引用的地址块就不能归还给普通 `eager` 路径。
- 必须先等待所有 `replay` 完成，销毁所有关联的 `graphExec` 并释放相关引用后，pool 显存才能真正回收。

### 追问方向
- **追问 1**：`cudaMallocAsync`（stream-ordered memory allocator）能不能在 `capture` 期间使用？→ 回答思路：新版 CUDA 支持在 `capture` 中录入内存分配/释放 `node`，由驱动在 `graph` 内管理临时显存生命周期，但具体兼容性与框架集成方式依赖 CUDA 与框架版本（待核实）。
- **追问 2**：如果一次推理的输出张量要传给异步后处理，为什么直接返回 `static_out` 有风险？→ 回答思路：下一次 `replay` 会立刻覆写 `static_out` 的地址，若异步后处理尚未读完就会发生读写竞争，必须 `clone` 或做双缓冲。
- **追问 3**：KV cache 动辄几十 GB，也会放进 CUDA Graph 的 `memory pool` 吗？→ 回答思路：不会；KV cache 是在 `capture` 之前全局预分配好的长期静态大显存池，`graph` 里的 attention `kernel` 只是按固定基地址加动态页表（block table）去索引它。
