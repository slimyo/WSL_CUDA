# CUDA Graph：动态 shape——batch size 分桶与 padding

## 0. 问题与定义

batch size 分桶（bucketing）与 `padding` 解决的是“在线请求并发数动态变化，但单份 `graphExec` 只能执行固定 shape”的矛盾，它是一种在启动期针对少量预设 batch size（`bucket`）分别录制 `graphExec`、运行期将实际请求向上补齐（`padding`）到最近 `bucket` 执行并丢弃冗余槽位的工程机制。

$$\eta_{pad} = \frac{B_{real}}{B_{bucket}}, \qquad \text{浪费率} = 1 - \eta_{pad} = \frac{B_{bucket} - B_{real}}{B_{bucket}}$$

- 收益来源：用有限数量（通常十余到数十份）的 `graphExec` 覆盖连续变化的 batch size 区间，在在线动态并发下依然享受 `graph` 的低 `launch` 延迟。
- 核心代价：增加冷启动期多份 `graph` 的 `capture` 耗时，并在运行期引入 `padding` 槽位的额外计算/访存浪费与输出裁剪逻辑。
- **最容易误解的一点：`padding` 消除的只是 shape 变化对 `graph` 的破坏，被 pad 进去的 dummy token 仍然会在 GPU 上真实参与矩阵乘等计算，不能无节制地把 `bucket` 间距拉得过大。**

## 1. 心智模型

沿用**“录制与回放”**比喻，加入尺码概念：

| 比喻元素 | 对应技术对象 |
|---|---|
| S / M / L / XL 固定尺码磁带 | 预设 `bucket` 列表对应的多份 `graphExec` |
| 实际到场人数 | 运行期真实 batch size $B_{real}$ |
| 向上挑最近的尺码 | `find_bucket(B_real)`（找到满足 $B_{bucket} \ge B_{real}$ 的最小 `bucket`） |
| 空白占位人偶 | `padding`（填充到 $B_{bucket}$ 的 dummy token 槽位） |
| 播放完把空白人偶结果扔掉 | 输出切片裁剪（只保留前 $B_{real}$ 条有效结果） |

拆成 3 个动作：
- **查桶（`find_bucket`，CPU 查表）**：如果 $B_{real} \le B_{max}$，就选出满足 $B_{bucket} \ge B_{real}$ 的最小预设 `bucket`；否则超出捕获上限，直接回退到 `eager` 模式执行。
- **补齐与原地写入（`pad + copy_in_place`，CPU 提交 → GPU 拷贝/清零）**：如果 $B_{real} < B_{bucket}$，就把真实数据写入前 $B_{real}$ 槽位，并对剩余 $B_{bucket} - B_{real}$ 个 pad 槽位写入安全占位值（防止越界或污染状态）；否则直接整块写入。
- **回放与裁剪（`replay + slice`，CPU 提交 → GPU 计算 → CPU/GPU 切片）**：运行 `graphExec[B_bucket]` 后，只取 `static_out[0 : B_real]` 返回给调用方。

> 尺码提前录，来客向上凑；空位填安全，算完切有效。

## 2. 机制与原理

### 开销从哪来

真实线上推理服务中，由于请求到达与结束（continuous batching）时刻随机，每个 `decode` step 的活跃 batch size $B_{real}$ 都在实时波动。如果为 $[1, 256]$ 里的每一个整数都单独录制一张 `graph`，不仅启动期需要做 256 次 `capture + instantiate`（耗时数秒甚至数十秒，估算），还会带来可观的元数据与框架管理开销。

### 为什么有效（省了什么，没省什么）

把连续的 batch size 空间离散化为少量 `bucket`（常见策略：**小 batch 密、大 batch 疏**，例如 1、2、4、8、16、32、48、64……）：
- 小 batch 区域（如 $B=1 \sim 8$）对 `padding` 相对浪费最敏感（$B=1$ pad 到 $8$ 浪费 $87.5\%$），同时也是最容易 CPU-bound 的区域，因此需要密集布点。
- 大 batch 区域（如 $B=32 \sim 64$）单步间隔 16 时最坏空槽占比仍较低，且逐步趋向 GPU-bound，因此可以放宽步长，超出 $B_{max}$ 后直接回退 `eager`。
- **省了什么**：把需要录制的 `graph` 数量从几百份压缩到一二十份，大幅降低冷启动耗时与管理成本。
- **没省什么**：pad 出来的 dummy token 仍会被线性层、RMSNorm 等算子真实计算；同时必须额外处理 metadata（如 attention 的 slot mapping / seq_lens），避免 pad 槽位写出非法 KV cache 地址或产生 NaN。

### 约束从哪来

源于 §2 的“固定操作序列 + 固定参数”：改变 batch size 会同时改变 `kernel` 的 grid/block 发射维度、内部循环边界以及中间激活张量的显存大小。因此单份 `graphExec` 无法自适应不同 shape，必须通过“多份 `bucket` + `padding`”在离散点上近似动态 shape。

## 3. 流程伪代码

伪代码：表达逻辑，不对应真实 API 签名

### 第 1 步：启动期按 bucket 列表批量 capture

```text
function capture_buckets(model, buckets, shared_pool, static_in, static_meta, static_out, capture_stream):
    // 要求：buckets 为严格递增列表，如 [1, 2, 4, 8, 16, 32, 48, 64]
    // 要求：按降序遍历 capture 以优化 shared_pool 复用；warmup 已先完成
    graph_table → {}
    for B in reverse(buckets):
        in_v   → slice_view(static_in,   0..B)
        meta_v → slice_view(static_meta, 0..B)
        out_v  → slice_view(static_out,  0..B)
        with use_memory_pool(shared_pool):
            begin_capture(capture_stream)
            run_forward_on_stream(model, in_v, meta_v, out_v, capture_stream)
            g → end_capture(capture_stream)
            graph_table[B] → instantiate(g)
    return graph_table
```

### 第 2 步：运行期查桶、pad 安全值、replay 与裁剪

```text
function forward_with_bucketing(model, graph_table, buckets, real_in, real_meta,
                                static_in, static_meta, static_out, run_stream):
    B_real → len(real_in)
    B_max  → buckets[-1]

    // 分支 1：超出最大 bucket，回退 eager（此时通常已偏 GPU-bound）
    if B_real > B_max:
        return run_forward_eager(model, real_in, real_meta, run_stream)

    // 分支 2：命中 bucket
    // 要求：pad 槽位的 metadata 必须填安全值（如有效长度 0 或专用 dummy slot），禁止越界写 KV cache
    B_bucket → smallest_ge(buckets, B_real)
    copy_in_place(dst=slice_view(static_in,   0..B_real), src=real_in,   stream=run_stream)
    copy_in_place(dst=slice_view(static_meta, 0..B_real), src=real_meta, stream=run_stream)

    if B_real < B_bucket:
        fill_safe_pad_input(slice_view(static_in,   B_real..B_bucket), stream=run_stream)
        fill_safe_pad_meta( slice_view(static_meta, B_real..B_bucket), stream=run_stream)

    graph_launch(graph_table[B_bucket], stream=run_stream)
    return slice_view(static_out, 0..B_real)
```

| 场景 | 做法 |
|---|---|
| $B_{real}$ 恰好等于某个 `bucket` | 零 `padding`，直接原地拷贝并 `replay` |
| $B_{real} < B_{bucket}$ | 填充安全 dummy 输入与安全 metadata（防止写入真实 KV cache），算完只取前 $B_{real}$ 行 |
| $B_{real} > B_{max}$ | 直接回退 `eager` 模式，不强行录制超大 batch |
| 多个维度同时动态变化（如 batch 与 seq_len） | 避免二维笛卡尔积爆炸；将变长维度通过 metadata 间接化或拆出 `graph`，只对 1 维分桶 |

## 4. 推演例子

### 例 1（分桶设计与 padding 浪费计算）

假设（估算，非实测）：线上 `decode` 流量 $B_{real} \in [1, 64]$，典型分布为：$B=1$ 占 $20\%$、$B=3$ 占 $30\%$、$B=10$ 占 $30\%$、$B=40$ 占 $20\%$。对比 3 种分桶方案的 `graph` 数量与加权平均 `padding` 浪费率：

- **方案 A（全覆盖 $1, 2, \dots, 64$）**：
  - `graph` 数量：64 份；加权平均浪费率：$0\%$；代价是冷启动需要录制 64 次。
- **方案 B（等差大步长 $\{8, 16, 24, 32, 40, 48, 56, 64\}$，共 8 份）**：
  - $B=1 \to 8$：浪费 $(8-1)/8 = 87.5\%$；$B=3 \to 8$：浪费 $(8-3)/8 = 62.5\%$；$B=10 \to 16$：浪费 $(16-10)/16 = 37.5\%$；$B=40 \to 40$：浪费 $0\%$。
  - 加权平均浪费率：$0.2 \times 87.5\% + 0.3 \times 62.5\% + 0.3 \times 37.5\% + 0.2 \times 0\% = 17.5\% + 18.75\% + 11.25\% + 0\% = 47.5\%$。
- **方案 C（小密大疏 $\{1, 2, 4, 8, 16, 32, 48, 64\}$，同样 8 份）**：
  - $B=1 \to 1$：浪费 $0\%$；$B=3 \to 4$：浪费 $(4-3)/4 = 25.0\%$；$B=10 \to 16$：浪费 $(16-10)/16 = 37.5\%$；$B=40 \to 48$：浪费 $(48-40)/48 \approx 16.67\%$。
  - 加权平均浪费率：$0.2 \times 0\% + 0.3 \times 25.0\% + 0.3 \times 37.5\% + 0.2 \times 16.67\% = 0\% + 7.5\% + 11.25\% + 3.33\% = 22.08\%$。

**结论**：同样只录 8 份 `graph`，“小 batch 密、大 batch 疏”的方案 C 把加权平均 `padding` 浪费从 $47.5\%$ 降到 $22.08\%$（降幅超过一半，估算，非实测）。

反向自查：用各区间的最坏空槽占比上界交叉验证。方案 B 在 $B=1 \to 8$ 时最坏浪费高达 $7/8 = 87.5\%$；方案 C 各段最坏浪费分别为 $(2,4]$ 段 $25.0\%$、$(4,8]$ 段 $37.5\%$、$(8,16]$ 段 $43.75\%$、$(16,32]$ 段 $46.88\%$、$(32,48]$ 段 $31.25\%$、$(48,64]$ 段 $23.44\%$，全区间最坏上界仅为 $46.88\%$。方案 C 的加权平均浪费 $22.08\%$ 严格低于最坏上界 $46.88\%$，且大幅优于方案 B 的 $47.5\%$ ✓。

### 例 2（小 batch memory-bound 下 padding 的真实延迟代价）

假设（估算，非实测）：7B FP16 模型权重约 $14\,\text{GB}$，GPU 有效显存带宽 $2000\,\text{GB/s}$。当前 $B_{real} = 3$，向上 pad 到 $B_{bucket} = 4$（名义浪费率 $25\%$）。

- 计算权重访存主导耗时：`decode` 单步读取全部权重 → $14 / 2000 = 7.0\,\text{ms}$。
- 估算 1 个 dummy token 的增量耗时：小 batch 下线性层处于带宽受限区（读取同一份 $14\,\text{GB}$ 权重顺带多算 1 行激活），额外激活与安全 pad 读写增量极小（估算约 $0.05\,\text{ms}$ 量级，非实测）。
- 对比收益与代价：第 1 篇已推演，使用 `graph` 省下的 CPU `launch` 开销在 $1\,\text{ms}$ 量级，远大于 $0.05\,\text{ms}$ 的 `padding` 增量。

**结论**：在小 batch memory-bound 区间，虽然名义 `padding` 浪费率有 $25\%$，但对端到端延迟的实际影响微乎其微，远小于省下的 `launch` 收益；只有当 batch 大到进入 compute-bound 后，`padding` 才会线性拉高计算耗时。

### 例 3（多维动态 shape 组合爆炸推演）

假设：若直接对二维 `(batch_size, seq_len)` 做静态分桶，`batch_size` 取 10 档、`seq_len` 取 20 档。

- 二维笛卡尔积数量：$10 \times 20 = 200$ 份 `graph`。
- 若把变长 `seq_len` 放到 GPU 侧 `seq_lens` metadata 数组里（由 PagedAttention `kernel` 读取），或通过 `piecewise graph` 把动态 attention 拆出，则仅需对 1 维 `batch_size`（或总 token 数）分桶 → 只需 10 份 `graph`。
- 数量缩减：$(200 - 10) / 200 = 95\%$。

**结论**：工程上绝不对多个动态维度做笛卡尔积分桶，而是只保留 1 个核心分桶维度（batch size 或总 token 数），把其他动态维度通过 metadata 间接化或拆分出 `graph`。

## 5. 约束与边界条件

以下约束均源于 §2 的“单份 `graphExec` 形状固定”：

- **静态地址**：不同 `bucket` 复用最大静态 buffer 时，必须用视图切片保证首地址不变；第 2 步 `copy_in_place` 仅覆写有效前段，不可重新分配。
- **静态 shape**：`B_real > B_max` 时不能硬塞进最大 `bucket`，必须回退 `eager`（或拆分多批）。
- **禁止的操作（pad 槽位安全陷阱）**：
  - 忘记清理 pad 槽位的 `slot_mapping` / `block_table` 等 metadata → pad token 可能把垃圾值写进真实请求的 KV cache 或越界触发 illegal memory access（**静默污染或崩溃**）。
  - pad 输入留有未初始化的 NaN/Inf → 即使输出被切片丢弃，若存在跨 batch 的归一化或统计算子（如 BatchNorm，LLM 推理中较少但需警惕）也会污染有效样本（静默错误）。
- **退化情况**：
  - `bucket` 间距过粗 → 大 batch 进入 compute-bound 后，高 `padding` 浪费会吃掉甚至反超 `graph` 省下的 `launch` 收益。
  - `bucket` 过密且 `B_max` 设得过大 → 冷启动 `capture` 耗时飙升且 `memory pool` 峰值显存暴涨，而超大 batch 本身已是 GPU-bound，上 `graph` 收益极低。
- **显存代价**：虽然多份 `bucket` 共享 `memory pool`（见第 3 篇），但 `B_max` 越大，共享 pool 的峰值显存上限 $\max M_{act}(B)$ 与静态 I/O buffer 尺寸也越高。

## 6. 工程技巧

1. **根据真实线上 batch 分布定制 `bucket` 列表**：不要盲目套用默认列表；如果业务 90% 的流量集中在 $B \in [1, 16]$，就在 $[1, 16]$ 加密（如步长 1 或 2），高并发区放宽步长。
2. **给 pad 槽位设置专用“黑洞” metadata**：例如将 pad token 的 `seq_len` 设为 0 或把写入目标指向专门预留的 dummy KV slot，确保 attention 与 KV cache 写入算子对 pad 槽位零副作用。
3. **合理封顶 `max_capture_size`**：当 batch 增大到单 `kernel` 执行时间明显大于 $t_{launch}$ 后，再往上录 `graph` 几乎没有加速，直接把 `B_max` 截断在 CPU-bound 转 GPU-bound 的拐点附近最划算。

## 7. 在推理框架中的应用

- **分段密度分桶（如 vLLM / SGLang 常见思路：小 batch 步长 1–2，中等步长 8，大 batch 步长 16，并设上限如 256/512，具体默认列表随版本演进，待核实）** → 兼顾小 batch 低浪费、冷启动耗时与显存上限 → 代价是超过上限的极大 batch 需回退 `eager`。
- **chunked prefill 场景按“总 token 数”单维分桶** → 把混合批次中的 `prefill` token 与 `decode` token 展平为统一的一维 token 序列（配合 `piecewise graph` 拆出 attention），避免二维分桶爆炸 → 代价是需要在静态层与动态 attention 层之间拆分执行（详见第 7 篇）。

## 8. 面试要点

### Q1：CUDA Graph 要求静态 shape，推理框架怎么处理动态 batch size？
- 启动期按预设的 `bucket` 列表（小 batch 密、大 batch 疏）分别 `capture` 多份 `graphExec`。
- 运行期找到大于等于 $B_{real}$ 的最小 `bucket`，将输入原地拷贝并用安全 dummy 数据 `padding` 补齐。
- `replay` 后切片只取前 $B_{real}$ 个有效输出；超出最大 `bucket` 时直接回退 `eager`。

### Q2：为什么 `bucket` 设计通常是“小 batch 密、大 batch 疏”？
- 小 batch 区域最容易 CPU-bound，最需要 `graph`，且步长稍大就会导致极高的相对 `padding` 浪费（如 $B=1 \to 8$ 浪费 $87.5\%$）。
- 大 batch 区域步长放宽后相对浪费依然可控，且逐渐接近 GPU-bound。
- 这样可以用最少的 `graph` 数量换取最低的加权平均浪费与冷启动开销。

### Q3：`padding` 出来的 dummy token 会不会白算？为什么小 batch 下通常能接受？
- 会真实参与线性层、norm 等 GPU 计算，消耗算力与访存。
- 但 LLM `decode` 在小 batch 下是权重访存主导（memory-bound），读一次权重顺带多算几个 token 的额外延迟极小，远小于 `graph` 省下的 CPU `launch` 开销。
- 进入大 batch compute-bound 后 `padding` 代价才变得显著，因此大 batch 不宜过粗且应设捕获上限。

### Q4：给 pad 槽位填数据时最容易踩什么坑？
- 只 pad 了输入张量，却忘了把 attention/KV cache 相关的 metadata（如 `slot_mapping`、`seq_lens`）也填成安全值。
- 可能导致 pad 槽位把脏数据写进真实请求的 KV cache，或触发非法显存越界。
- 正确做法是将 pad 槽位导向无害的 dummy 位置或有效长度置 0。

### Q5：为什么不直接把 `batch_size` 和 `seq_len` 一起做二维分桶？
- 二维分桶会导致 `graph` 数量呈笛卡尔积爆炸（几十乘几十 = 上千份），冷启动耗时和元数据开销不可接受。
- 工程上将 `seq_len` 等变长信息放入 GPU 侧静态 metadata buffer 由 attention 算子间接读取，或用 `piecewise graph` 拆出 attention，从而把分桶压缩到 1 维。

### 追问方向
- **追问 1**：如果线上业务只有少量固定并发档位（例如离线批处理固定 $B=32$），还需要分桶吗？→ 回答思路：不需要，只针对固定 $B=32$ 录 1 份 `graph` 即可，零 `padding` 浪费、最低启动开销。
- **追问 2**：超出最大 `bucket` 回退 `eager` 时，会不会导致延迟突然抖动变慢？→ 回答思路：如果 `B_max` 设在已经接近或进入 GPU-bound 的拐点，回退 `eager` 时 CPU `launch` 开销已被 GPU 计算掩盖，延迟曲线是平滑的。
- **追问 3**：`padding` 会不会影响 KV cache 的显存占用？→ 回答思路：不会消耗有效 KV cache，只要 pad 槽位的 metadata 指向安全忽略/单个 dummy slot，就不会为 pad token 分配真实 KV block。
