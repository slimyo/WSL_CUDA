# CUDA Graph：推理框架中的设计——decode、piecewise 与启动开销

## 0. 问题与定义

推理框架中的 CUDA Graph 工程设计解决的是“如何把底层的静态 `graph` 机制融入支持 continuous batching、PagedAttention、chunked prefill 与多卡并行的现代 LLM 推理引擎（如 vLLM、SGLang、PyTorch 生态）”的问题，核心是在**线上 `decode` 延迟收益**、**动态算子兼容性**与**冷启动/显存开销**之间取得平衡。

$$\text{框架总权衡：}\quad \underbrace{\text{decode 低延迟（省 CPU launch）}}_{\text{收益}} \longleftrightarrow \underbrace{\text{冷启动耗时} + \text{pool 显存} + \text{padding 浪费} + \text{piecewise 拆分开销}}_{\text{代价}}$$

- 收益来源：将 Transformer 主干中占比最高的大量短小静态算子打包进 `graph` 或 `piecewise sub-graph`，显著压低 `decode` TPOT（每输出 token 延迟）。
- 核心代价：引入服务冷启动录制耗时、常驻 `memory pool` 显存，以及区分 `prefill` / `decode` / 混合批次的调度复杂度。
- **最容易误解的一点：现代推理框架并不强求把整个前向硬塞进一张 `full graph`；当 attention 或某些算子高度动态时，采用 `piecewise graph` 把动态部分拆在 `graph` 外、把静态部分打包进多个 `sub-graph`，往往是兼顾灵活性与加速比的更优解。**

## 1. 心智模型

沿用**“录制与回放”**比喻，把整个 LLM 前向想象成一场演唱会：

| 比喻元素 | 对应技术对象 |
|---|---|
| 整场一镜到底录成一卷大磁带 | `full graph`（整模型前向放进单份 `graphExec`） |
| 固定伴奏乐段录成多段磁带 | `piecewise sub-graph`（RMSNorm、QKV/O/MLP 线性层、激活等静态算子） |
| 现场即兴互动段（不录带，现场演） | `graph` 外的 `eager` 动态算子（如高度动态的 attention 或 MoE 路由，视框架而定） |
| 演出前提前试音录完所有尺码带子 | 服务启动期的 `warmup` 与多 `bucket` 预录制（冷启动开销） |
| 排练模式跳过录带直接清唱 | 框架的 `enforce_eager` 调试开关 |

拆成 3 个动作：
- **启动期预录（框架初始化，CPU + GPU）**：如果未开启 `enforce_eager`，就在模型加载与 KV cache 预算阶段按 `bucket` 列表降序完成 `warmup + capture + instantiate`；否则跳过录制直接进入服务。
- **运行期路由（每个调度 step，CPU 决策）**：如果当前批次满足 `graph` 条件（如纯 `decode` 或支持 `piecewise` 的混合批次且总 token 数 $\le B_{max}$），就命中 `bucket` 执行 `replay`；否则回退 `eager` 路径。
- **分段交替执行（`piecewise` 模式，CPU 提交 → GPU 执行）**：在每层中先 `replay` 静态 `sub-graph`（如 norm + QKV 投影），再以 `eager` 执行动态 attention，再 `replay` 下一段静态 `sub-graph`（如 O 投影 + MLP）。

> 静算子录带，动算子拆开；启动多等几秒，线上每步更快。

## 2. 机制与原理

### 开销从哪来

现代 LLM 推理引擎同时面临三股压力：
1. **单步极度碎片化**：32–80 层 Transformer 每层包含 Norm、QKV、RoPE、Attention、O-Proj、MLP、Residual、AllReduce 等大量算子，全模型动辄数百个 `kernel`，在 `decode` 阶段高度 CPU-bound。
2. **高度动态的调度特征**：continuous batching 导致每步活跃请求数变化；chunked prefill 把 `prefill` token 和 `decode` token 混在同一个批次里；不同 attention backend（如变长 FlashAttention / PagedAttention）可能包含难以静态化的动态逻辑或辅助参数。
3. **启动与显存硬约束**：录制几十个 `bucket` 会拉长冷启动时间，且每多占 1 GB `memory pool` 显存，就意味着少 1 GB 可用于 KV cache 的并发容量。

### 为什么有效（省了什么，没省什么）

- **为何 `decode` 优先、`prefill` 默认不走 `full graph`**：`decode` 单步每请求仅算 1 token，算子极短且为 CPU-bound，用 `graph` 收益最大；纯 `prefill` 计算量大、单 `kernel` 耗时远大于 $t_{launch}$，属于 GPU-bound，且序列长度跨度极大。
- **`piecewise graph` 的拆分原理**：把模型计算图按指定拆分点（最典型的是 attention 算子）切成若干静态片段。除了 attention 之外，Transformer 里 80%–90% 的算子（Linear、RMSNorm、SiLU、Residual 等）对所有 token 完全同构，只依赖“总 token 数”这一个维度。把这些静态段各自录成 `sub-graph`，动态 attention 留在 `eager` 路径，就能同时支持 chunked prefill 混合批次，又消除了绝大部分 `launch` 开销。
- **省了什么**：`full graph` 省去 $N-1$ 次 `launch`；`piecewise graph` 在保留动态 attention 灵活性的前提下，依然省去绝大部分静态算子的 `launch`（见例 1 推演）。
- **没省什么**：`piecewise` 在拆分点之间仍保留少量 CPU 提交开销（每层 1 次 eager attention + 1 次 `sub-graph` launch）；冷启动 `capture` 耗时与最大 `bucket` 显存占用仍需承担。

### 约束从哪来

源于 §2 的“固定操作序列 + 固定参数”：越追求 `full graph`，对 attention backend、元数据间接化、多卡 NCCL 同步的静态化要求就越苛刻；一旦某个新算子或混合批次特性打破了静态假设，`full graph` 就会整体失效，因此框架通过“按阶段分流（`decode` vs `prefill`）+ `piecewise` 拆分 + 超大 batch 回退 `eager`”来把静态约束隔离在可控范围内。

## 3. 流程伪代码

伪代码：表达逻辑，不对应真实 API 签名

### 第 1 步：推理引擎启动期预录（含开关与显存协同）

```text
function engine_startup(model, config, buckets, capture_stream):
    // 要求：先加载模型权重，再评估剩余显存，避免 OOM
    if config.enforce_eager == True:
        return None // 调试期或显存极紧时跳过 capture

    shared_pool → create_memory_pool()
    static_bufs → allocate_max_static_buffers(max_tokens=buckets[-1])
    warmup_model(model, static_bufs, capture_stream)

    graph_runners → {}
    for T in reverse(buckets):
        // 要求：共享 shared_pool 降序录制，且所有 rank（如 TP）按相同顺序录制
        if config.mode == "FULL_GRAPH":
            graph_runners[T] → capture_full_model(model, T, shared_pool, static_bufs, capture_stream)
        else: // "PIECEWISE"
            graph_runners[T] → capture_piecewise_subgraphs(model, T, shared_pool, static_bufs, capture_stream)

    allocate_kv_cache_with_remaining_memory()
    return graph_runners
```

### 第 2 步：服务期按批次类型执行（piecewise 模式示意）

```text
function engine_step_piecewise(graph_runners, buckets, batch_tokens, attn_meta, static_bufs, run_stream):
    T_real → len(batch_tokens)

    // 超出最大 bucket 或处于纯大 prefill 且无收益时，回退 eager
    if T_real > buckets[-1]:
        return run_eager_full_model(batch_tokens, attn_meta, run_stream)

    T_bucket → smallest_ge(buckets, T_real)
    runner   → graph_runners[T_bucket]

    // 要求：pad 槽位写入安全占位输入，静态地址原地覆写
    copy_and_safe_pad(dst=static_bufs.hidden, src=batch_tokens, T_real=T_real, T_bucket=T_bucket, stream=run_stream)

    // 交替执行：静态 sub-graph（replay） + 动态 attention（eager）
    for layer_idx in range(num_layers):
        graph_launch(runner.pre_attn_subgraph[layer_idx], stream=run_stream)
        run_eager_attention(static_bufs.qkv, attn_meta, T_real, stream=run_stream) // 可支持混合批次变长
        graph_launch(runner.post_attn_subgraph[layer_idx], stream=run_stream)

    return slice_view(static_bufs.logits, 0..T_real)
```

| 场景 | 做法 |
|---|---|
| 纯 `decode` 且 attention 支持静态 metadata buffer | 可用 `full graph`，CPU 提交降至 1 次 |
| 开启 chunked prefill（混合批次）或复杂动态 attention | 采用 `piecewise graph`，拆出 attention，静态层按总 token 数分桶 |
| 批次总 token 数超过 `max_capture_size` | 自动回退 `eager`，避免为 GPU-bound 大批次浪费冷启动与显存 |
| 开发调试模型精度、排查 OOM 或追求极速冷启动 | 开启 `enforce_eager` 关闭 `capture` |

## 4. 推演例子

### 例 1（收益与灵活性对比：eager vs full graph vs piecewise graph）

假设（估算，非实测）：32 层 Transformer，每层 8 个 `kernel`（1 个动态 attention + 7 个静态算子），全模型共 $N = 32 \times 8 = 256$ 个 `kernel`；CPU 单次 `launch` $t_{launch} = 10\,\mu\text{s}$，单次 `graphLaunch` $t_{graph\_launch} = 15\,\mu\text{s}$。比较三种模式下纯 CPU 提交开销：

- **方案 A（`eager`）**：提交 $256$ 次 → CPU 提交总耗时 $256 \times 10 = 2560\,\mu\text{s} = 2.56\,\text{ms}$。
- **方案 B（`full graph`）**：整模型合并为 1 次 `graphLaunch` → CPU 提交总耗时 $1 \times 15 = 15\,\mu\text{s}$ → 提交次数减少 $(256 - 1)/256 \approx 99.6\%$，CPU 提交耗时降幅 $2545 / 2560 \approx 99.4\%$。
- **方案 C（`piecewise graph`，按每层 attention 拆分）**：简化计为每层 1 次 eager attention（$10\,\mu\text{s}$）+ 1 次合并该层前后静态算子的 `sub-graph` launch（$15\,\mu\text{s}$），32 层共 $64$ 次提交 → CPU 提交总耗时 $32 \times 10 + 32 \times 15 = 320 + 480 = 800\,\mu\text{s} = 0.80\,\text{ms}$ → 相比 `eager` 省下 $1.76\,\text{ms}$，CPU 提交耗时降幅 $1.76 / 2.56 = 68.75\%$。

**结论**：`full graph` 消除接近 $100\%$ 的提交开销但静态要求最严；`piecewise graph` 把动态 attention 解放出来，同时仍能砍掉约 $68.75\%$ 的 CPU 提交耗时（估算，非实测）。

反向自查：按单层视角重算方案 C 的 CPU 提交降幅。单层 `eager` 提交为 $8 \times 10 = 80\,\mu\text{s}$；单层 `piecewise` 提交为 $10 + 15 = 25\,\mu\text{s}$；单层降幅 $(80 - 25) / 80 = 55 / 80 = 68.75\%$，与 32 层总降幅 $68.75\%$ 完全吻合 ✓。

### 例 2（chunked prefill 混合批次按总 token 数一维分桶推演）

假设：某调度步的混合批次包含 1 个 64-token 的 `prefill` chunk 和 12 个各 1-token 的 `decode` 请求；引擎采用 `piecewise graph`，静态 `bucket` 列表为 `{1, 2, 4, 8, 16, 32, 48, 64, 80, 96, 128}`。

- 计算总 token 数：$T_{total} = 64 + 12 = 76$。
- 匹配静态 `sub-graph` `bucket`：第 2 步查找 $\ge 76$ 的最小 `bucket` → 命中 $T_{bucket} = 80$，只需 pad $80 - 76 = 4$ 个 dummy token（空槽占比仅 $4 / 80 = 5.0\%$）。
- 执行 attention：在 `piecewise` 拆分点切回 `eager` attention，仅对前 $T_{real} = 76$ 个有效 token 按各自的因果掩码与 KV cache 页表执行，零 `padding` 副作用。

**结论**：`piecewise graph` + 按“总 token 数”一维分桶，让混合批次中的全部非 attention 算子都能复用同一套小规模 `bucket`，避免了 `(prefill_len, decode_batch)` 的二维组合爆炸。

### 例 3（冷启动耗时与 KV cache 显存预算推演）

假设（估算，非实测）：单卡 $80\,\text{GB}$ 显存，模型权重占 $14\,\text{GB}$，框架与 runtime 预留 $3.5\,\text{GB}$；为 30 个 `bucket`（$B_{max} = 256$）录制 `graph`，单份 `bucket` 录制耗时 $0.15\,\text{s}$，共享 `memory pool` + 静态 buffer 在 $B_{max} = 256$ 下占 $2.5\,\text{GB}$。

- 计算冷启动增量：$30 \times 0.15 = 4.5\,\text{s}$。
- 计算剩余 KV cache 显存：$80 - 14 - 3.5 - 2.5 = 60.0\,\text{GB}$（相比不开 `graph` 的 $62.5\,\text{GB}$ 减少 $4.0\%$）。
- 决策对比：开发期频繁改代码重启，多等 $4.5\,\text{s}$（若叠加编译则更久）体验差，适合开 `enforce_eager`；线上长驻推理服务用 $4.5\,\text{s}$ 冷启动和 $4\%$ 的 KV 显存换取持续 `decode` 低延迟，性价比极高。

**结论**：冷启动时间与 `memory pool` 显存是上线前必须量化的两笔账，通过控制 `bucket` 数量和 $B_{max}$ 可将其控制在可接受比例内（估算，非实测）。

## 5. 约束与边界条件

以下约束均源于 §2 的“静态录制与动态推理调度的张力”：

- **静态地址**：`piecewise` 模式下，相邻 `sub-graph` 之间传递数据的中间张量（如 `static_bufs.qkv`）同样必须保持固定地址，否则上一段 `sub-graph` 写出的地址与下一段读入的地址脱节（静默错误）。
- **静态 shape**：每个 `bucket` 的总 token 上限固定；超限批次必须回退 `eager`，不能强行截断。
- **禁止的操作**：
  - 多卡 Tensor Parallelism 下，若不同 rank 因条件判断不一致导致走入不同 `bucket` 或一方回退 `eager` 一方走 `graph` → 集合通信（NCCL AllReduce）失配死锁。
  - 在 KV cache 分配之后才临时扩增超大 `bucket` 的 `memory pool` → 容易触发 OOM。
- **多 stream / 多 GPU**：TP 多卡需保证所有 rank 按相同顺序 `warmup` 和 `capture` 同一组 `bucket`；PP（Pipeline Parallelism）与 EP（Expert Parallelism，MoE 路由高度动态）引入额外的静态化挑战（具体框架实现演进较快，细节待核实）。
- **退化情况**：
  - 若 `piecewise` 拆分过细（每 1–2 个算子就拆一段），`sub-graph` 数量过多，每次 `graphLaunch` 的固定开销叠加后可能抵消收益。
  - 若模型极小或批次极大（已 GPU-bound），开启 `graph` 仅增加冷启动时间而无吞吐提升。
- **显存代价**：`memory pool` 与静态 I/O buffer 直接从 KV cache 预算中扣除；在显存极其吃紧（高并发长上下文）的场景，需适当调低 `max_capture_size` 甚至关闭 `graph`。

## 6. 工程技巧

1. **启动日志里重点关注两项指标**：一是 CUDA Graph 录制总耗时，二是录制前后的显存占用增量（直接决定剩余 KV cache 块数）。
2. **线上调优先调 `max_capture_size` 再调 `bucket` 密度**：先把 `max_capture_size` 设在 GPU-bound 拐点附近，避免给极大 batch 买单；再根据线上真实流量分布微调中小 batch 区域的 `bucket` 密度。
3. **排障优先二分开关**：遇到推理服务报错或精度异常，先开 `enforce_eager`；若关闭后恢复正常，即可迅速锁定问题出在 `capture`/静态 buffer/pad metadata 路径上。

## 7. 在推理框架中的应用

- **vLLM：`piecewise CUDA Graph`（配合 `torch.compile` 拆分点将 attention 拆出，对非 attention 静态段按总 token 数分桶录制，具体版本默认行为待核实）** → 兼容 chunked prefill 混合批次与多种 attention backend，同时消除大部分 CPU `launch` 开销 → 代价是保留了每层拆分点的少量提交开销与编译/录制冷启动时间。
- **SGLang：`decode` 阶段多 `bucket` 共享 `memory pool` + 静态 metadata buffer（具体实现细节随版本演进，待核实）** → 在纯 `decode` 场景追求极致低 CPU 开销，尽量把整段前向打包进 `full graph` → 代价是对 attention 算子和 metadata 静态化要求更高。
- **PyTorch：`torch.compile(mode="reduce-overhead")`（底层集成 CUDAGraph Trees 等自动捕获与复用机制，细节待核实）** → 自动把融合后的算子图交给 CUDA Graph 管理，降低用户手写 `capture`/`static buffer` 门槛 → 代价是遇到 graph break 或动态 shape 时容易触发重编译或回退，调试链路更深。

## 8. 面试要点

### Q1：为什么现代 LLM 推理框架（如 vLLM）要引入 `piecewise CUDA Graph`，而不是只用 `full graph`？
- `full graph` 要求整个前向完全静态，面对 chunked prefill 混合批次或复杂变长 attention backend 时适配难度大、容易因动态维度组合爆炸。
- `piecewise graph` 按 attention 等动态算子拆分，把占 80%–90% 数量且只依赖“总 token 数”的静态算子打包进 `sub-graph`，把动态 attention 留在 `eager`。
- 代价是每层多出少量拆分点提交开销，但换来了高兼容性与一维分桶的简洁性。

### Q2：推理框架启动阶段开启 CUDA Graph 会带来哪些代价？怎么控制？
- 代价一：冷启动变慢（需逐个 `bucket` 做 `warmup + capture + instantiate`）。
- 代价二：常驻显存增加（`memory pool` + 静态 I/O buffer），直接挤占 KV cache 空间。
- 控制手段：多 `bucket` 共享同一个 `memory pool`；小密大疏减少 `bucket` 总数；合理设置 `max_capture_size` 上限；提供 `enforce_eager` 开关供开发调试或显存受限场景关闭。

### Q3：chunked prefill 把 `prefill` 和 `decode` 混在一个批次里，CUDA Graph 还能用吗？
- 可以，核心思路是 `piecewise graph` + 按“总 token 数”一维分桶。
- Linear、Norm、MLP 对所有 token 同构，只需按总 token 数命中 `bucket` 跑 `sub-graph`。
- 差异只在 attention 阶段，拆出到 `eager` 或专用变长 attention 处理，避免二维分桶爆炸。

### Q4：多卡 Tensor Parallelism（TP）下使用 CUDA Graph，框架需要保证什么？
- 所有 rank 必须提前完成 NCCL 通信通道的 `warmup` 初始化。
- 所有 rank 必须按完全一致的 `bucket` 列表与顺序完成 `capture`。
- 运行期每个 step 所有 rank 必须对“是否走 `graph` 以及选哪个 `bucket`”达成严格一致，否则集合通信会死锁。

### Q5：如果线上显存非常紧张、KV cache 不够用，调优 CUDA Graph 时你会怎么做？
- 确认多 `bucket` 是否已共享同一个 `memory pool`（避免独立 pool 线性膨胀）。
- 调低 `max_capture_size`（大 batch 本身已偏 GPU-bound，砍掉最大几档 `bucket` 能显著降低共享 pool 的峰值显存上限）。
- 极端情况下开启 `enforce_eager` 把全部显存让给 KV cache，并在压测中对比吞吐与尾延迟。

### 追问方向
- **追问 1**：MoE（Mixture of Experts）模型的 token 路由高度动态，怎么和 CUDA Graph 配合？→ 回答思路：各专家分到的 token 数动态变化，常见思路是采用定长 padding/capacity 静态化、grouped GEMM 配合 GPU 侧元数据间接读取，或用 `piecewise` 把动态路由/通信拆出（具体实现视框架而定，待核实）。
- **追问 2**：`torch.compile` 和推理框架手写 CUDA Graph 捕捉有什么区别与联系？→ 回答思路：`torch.compile` 先做图捕捉与算子融合减少 `kernel` 数，再可叠加 CUDA Graph；推理框架手写/定制 `piecewise` 则能更精细地结合 PagedAttention、continuous batching 与 KV cache 生命周期做显存与分桶控制。
- **追问 3**：在 PD 分离（Prefill-Decode Disaggregation）架构中，CUDA Graph 的策略有什么不同？→ 回答思路：Decode 节点负载纯粹且稳定，非常适合开启激进的 `full graph` 或高覆盖 `decode` 分桶；Prefill 节点以长序列计算密集为主，通常关闭 `graph` 或仅对极短请求考虑，从而把显存和冷启动成本精准花在刀刃上。
