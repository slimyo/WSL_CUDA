# CuTe DSL 04 · 学习手册：API 速查 + Kernel 任务卡
> 用法：先通读 §1 API 速查（写的时候当字典查），然后按 T1→T7 顺序写 kernel。
> 每张任务卡 = 任务描述 + 输入输出 + 要求 + 框架（含 TODO）+ 验收标准。
> 全程先写 **fp32** 跑通，再考虑 fp16/向量化。所有 kernel 都在一 warp/block 内解决，不碰 MMA。

**调试三板斧**（写不出来时按顺序用）：
1. `cute.printf("tid=%d val=%f", tid, v)` 打印中间值（fp32 用 `%f`，int 用 `%d`）；
2. 先用**最小规模**（如 1 个 block、n=64）跑，肉眼对数据；
3. 遇到 API 报错，`dir(cute.arch)` / `help(cute.arch.shuffle_sync)` 查你版本的签名。
---
## 1. API 速查表
### 1.1 线程/块索引与同步
| API | 用法 | 说明 |
|---|---|---|
| `cute.arch.thread_idx()` | `tid, _, _ = cute.arch.thread_idx()` | block 内线程 id |
| `cute.arch.block_idx()` | `bidx, _, _ = cute.arch.block_idx()` | grid 内 block id |
| `cute.arch.block_dim()` | `bdim, _, _ = cute.arch.block_dim()` | block 尺寸 |
| `cute.arch.lane_idx()` | `lane = cute.arch.lane_idx()` | warp 内 lane（0~31），等价 `tid % 32` |
| `cute.arch.sync_threads()` | `cute.arch.sync_threads()` | `__syncthreads()` |
| `cute.arch.elect_one_sync()` | `if cute.arch.elect_one_sync(): ...` | warp 内选 1 个线程执行 |
### 1.2 数据切分（02 篇核心，本篇每题都用）
| API | 用法 | 说明 |
|---|---|---|
| `cute.local_tile(t, tile_shape, coord)` | `t_tile = cute.local_tile(t, (256,), (bidx,))` | 取第 bidx 个 tile（block 视角） |
| `cute.local_partition(t, layout, idx)` | `t_pt = cute.local_partition(t_tile, cute.make_layout((32,)), tid)` | 分给本线程（thread 视角） |
| `cute.make_layout(shape, stride=...)` | `cute.make_layout((32,), stride=(1,))` | 构造分区器 |
| `cute.size(v)` | `for i in cutlass.range(cute.size(v)):` | 每线程元素数（编译期常量） |
> ⚠️ 02 篇的教训直接适用：**ceil 除法**（除不尽时尾部线程的槽位越界）、**索引回绕**（线程数 > 分区器大小会重复映射）。本篇所有任务都设计成整除，但你要能说清为什么。
### 1.3 warp 内归约与 shuffle（本篇新内容，重点）
| API | 用法 | 说明 |
|---|---|---|
| `cute.arch.warp_redux_sync(v, kind=...)` | `s = cute.arch.warp_redux_sum(v)` 或 `s = cute.arch.warp_redux_sync(v, kind="add")` | 全 warp 归约，**32 线程都拿到同一结果**。kind：`"add"` / `"fmax"` / `"fmin"`（浮点）、`"max"` / `"min"`（整数）、`"and"/"or"/"xor"` |
| `cute.arch.shuffle_sync(v, src_lane)` | `x0 = cute.arch.shuffle_sync(v, 0)` | 取 lane `src_lane` 的值（广播） |
| `cute.arch.shuffle_sync_xor(v, mask)` | `v += cute.arch.shuffle_sync_xor(v, 16)` | butterfly：与自己 xor `mask` 距离的 lane 交换 |
| `cute.arch.shuffle_sync_down(v, delta)` | `v2 = cute.arch.shuffle_sync_down(v, 1)` | 取 `lane+delta` 的值（扫描用） |
**手写 butterfly 归约**（redux 的内部原理，面试常问，建议 T4 里亲手写一遍）：
```python
# 全 warp 求和，不用 warp_redux_sync：
# 思路：5 轮，每轮与距离 16/8/4/2/1 的 lane 交换并累加，最后全 warp 都有总和
offset = 16
while offset > 0:                      # DSL 内 while 循环可用
    v = v + cute.arch.shuffle_sync_xor(v, offset)
    offset = offset // 2
# 此刻 v 在 32 个 lane 上都等于全 warp 总和
```
> ⚠️ 不同 DSL 版本的 shuffle 签名略有差异（有的多 `mask_and_clamp` 参数）。以你环境 `help()` 输出为准；`warp_redux_sync` 若不认 `kind=` 关键字，查是否有 `warp_redux_sum` / `warp_redux_max` 这类具名变体。
### 1.4 数学函数
| API | 说明 |
|---|---|
| `cute.math.exp(x)` / `cute.math.exp2(x)` | 指数（exp2 更快，softmax 优化常用） |
| `cute.math.sqrt(x)` / `cute.math.rsqrt(x)` | 开方 / 逆开方（rmsnorm 用 rsqrt） |
| `cute.math.tanh(x)` / `cute.math.log(x)` | 常见激活与函数 |
| `cute.math.min(a, b)` / `cute.math.max(a, b)` | 逐元素最值（若签名不匹配，退化为 `if a > b` 比较） |
| `x * cutlass.Float32(1.0) / s` | 标量参与运算前注意类型（host 传进来的标量已声明 `cutlass.Float32`） |
> ⚠️ `cute.exp` **不存在**，都在 `cute.math` 命名空间下。
### 1.5 host 侧
| API | 说明 |
|---|---|
| `from_dlpack(t).mark_layout_dynamic()` | torch tensor → cute tensor |
| `cute.ceil_div(n, block)` | grid 大小计算 |
| `kernel(...).launch(grid=(g,), block=(b,1,1), stream=stream)` | 启动 |
| `cute.compile(f, *args, stream=stream)` | 显式编译（返回可复用的 compiled 对象） |
> ⚠️ jit 函数的**标量参数必须带类型注解**：`def f(x: cute.Tensor, n: cutlass.Int32, alpha: cutlass.Float32)`，否则编译报错。这是最常见的第一坑。
---
## 2. 任务卡
### T1 · elementwise add：`out = a*x + b*y`（热身，30 min）
**描述**：一维 fp32，grid-stride 不要求，一 block 管 256 元素、32 线程。
**接口**：
```python
@cute.kernel
def axpby_kernel(x: cute.Tensor, y: cute.Tensor, out: cute.Tensor,
                 n: cutlass.Int32, a: cutlass.Float32, b: cutlass.Float32):
    ...  # TODO
@cute.jit
def axpby(x: cute.Tensor, y: cute.Tensor, out: cute.Tensor,
          n: cutlass.Int32, a: cutlass.Float32, b: cutlass.Float32,
          stream: cuda.CUstream):
    bidx, _, _ = cute.arch.block_idx()
    tid,  _, _ = cute.arch.thread_idx()
    xt = cute.local_tile(x, (256,), (bidx,))     # TODO: y/out 同理
    # TODO: local_partition → 循环写 out
    # axpby_kernel(...) 不在这里启动——launch 在外层，此 jit 函数直接写循环外逻辑？
    # 不对：jit 函数负责 launch，仿照下面形式自己补全：
    # axpby_kernel(x, y, out, n, a, b).launch(grid=(cute.ceil_div(n, 256), 1, 1),
    #                                         block=(32, 1, 1), stream=stream)
```

- **验收**：`torch.testing.assert_close(out, 2.0*x - 1.5*y)`（取 a=2.0, b=-1.5），n = 4096。
- **思考题**：n = 5000 时会发生什么？（对应 02 篇 ceil/越界——先跑出 bug，再讲清楚。）

---
### T2 · silu：`out = x * sigmoid(x)`（elementwise + 数学函数）

- **描述**：一维 fp32，框架同 T1。sigmoid 自己用 `1 / (1 + exp(-x))` 写。
- **要求**：n = 8192；验证后 benchmark，2060 目标 ≥ 200 GB/s（读+写合计）。
- **验收**：对 `torch.nn.functional.silu`，atol=1e-5。

---

### T3 · warp row-sum（reduction 入门）
- **描述**：矩阵 `x[M, N]`，**每行分配一个 block（1 warp）**，行求和写入 `out[M]`。
- **框架**：
```python
@cute.kernel
def row_sum_kernel(x: cute.Tensor, out: cute.Tensor, M: cutlass.Int32, N: cutlass.Int32):
    bidx, _, _ = cute.arch.block_idx()
    tid,  _, _ = cute.arch.thread_idx()
    # TODO 1: 用 local_tile 取本行
    #   提示：local_tile 对 2D 张量传 tile_shape=(1, N), coord=(bidx, 0)，
    #        得到的 tile 仍是 2D；确认你拿到的是 1D 视角再 partition
    # TODO 2: local_partition((32,), tid)，循环本地累加 → local_sum
    # TODO 3: s = cute.arch.warp_redux_sync(local_sum, kind="add")
    # TODO 4: if tid == 0: out[bidx] = s     （32 线程都有结果，但只写一次）
```
- **要求**：M=128, N=256（保证 32 | N 整除）。先 `assert N % 32 == 0`。
- **验收**：对 `x.sum(dim=-1)`，atol=1e-3（顺序不同精度略差，正常）。
- **思考题**：TODO 4 的 `if tid == 0` 去掉会怎样？（多线程写同一地址，结果“碰巧”对但数据竞争。）

---

### T4 · 手写 butterfly shuffle 归约（理解 redux 内部）
- **描述**：同 T3，但**禁用 `warp_redux_sync`**，用 `shuffle_sync_xor` 手写 §1.3 的 5 轮 butterfly。
- **要求**：写出每轮 offset 变化（16→8→4→2→1），注释说明第 k 轮后“每个 lane 持有 2^k 个 lane 的部分和”。
- **验收**：结果与 T3 bit 级一致或 atol=1e-6。
- **加分**：再用 `shuffle_sync_down` 写一个 **warp prefix-sum**（`out[i] = x[0..i]` 之内每行的前缀和），测小规模正确即可。

---

### T5 · fused softmax（本篇重头戏）
- **描述**：`x[M, N]` 每行 softmax，1 warp 1 行，三遍法：
```
1. 行 max（本线程循环取 max → warp_redux_sync kind="fmax"）
2. 行 sum(exp(x - max))（→ kind="add"）
3. 归一化写回
```
- **框架**：参考 §1.1–1.4 全部 API，结构 = T3 的切分 + 两次 redux + 一次写回循环。
- **要求**：M=128, N=1024，fp32。
- **验收**：对 `torch.softmax(x, dim=-1)`，atol=1e-5。
- **思考题**：
- 为什么减 max？（数值下溢：`exp(889)` fp32 直接 inf）
- 三遍循环读了三遍 `row_pt`，中间结果能存寄存器少读一遍吗？（提示：`cute.make_fragment_like` / 局部变量数组——这是 flash attention online softmax 的前奏）
---

### T6 · RMSNorm（综合）
- **描述**：`out = x / sqrt(mean(x²) + eps) * weight`，每行一个 warp。
- **要点**：
1. 先求 `ss = Σ xᵢ²`（本线程累加 → redux add）；
2. `inv = cute.math.rsqrt(ss / N + eps)`，eps 作为 `cutlass.Float32` 参数传入；
3. 写回循环里逐元素乘 `weight_pt[i]`（weight 也要按同样方式 tile + partition）。
**验收**：对手写 torch 参考（或 `torch.nn.RMSNorm`），atol=1e-4。
**结构提示**：这就是 T3 + T1 的叠加，练“一行里两个 partitioned tensor 对齐遍历”。
---

### T7 · benchmark：softmax 带宽
- **描述**：测 T5 的带宽，与 PyTorch `torch.softmax` 对比。
```python
def bench(fn, iters=200):
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters * 1e3   # ms
# 带宽 = (读 N*2 + 写 N*2 + 少量) 字节 / 时间
# M=4096, N=1024, fp32:  每次约 4096*1024*4*2 = 33.5 MB
```
- **达标线**：2060 ≥ 250 GB/s、5070 Ti ≥ 600 GB/s。达不到先查三件事：
1. `cute.compile` 是否在循环外（编译不能计时）；
2. block/线程数是否合理（1 warp 管太长的行会限制并行度——M=4096 时 4096 个 block 够了）；
3. 是否意外 fp64（标量没注解导致）。

---
## 3. 顺序与时间预算
| 任务 | 预计时间 | 新知识点 |
|---|---|---|
| T1 axpby | 30 min | jit 骨架、tile/partition、标量注解 |
| T2 silu | 20 min | `cute.math` |
| T3 row-sum | 40 min | `warp_redux_sync`、2D tile |
| T4 butterfly | 40 min | `shuffle_sync_xor`、归约原理 |
| T5 softmax | 1–2 h | 综合：两次 redux + 数值稳定 |
| T6 rmsnorm | 1 h | 多 tensor 对齐分区 |
| T7 bench | 30 min | 带宽分析方法 |
- **做完自测三问**（答不上回 02 篇/§1.3）：
1. `local_partition` 对 n=70、32 线程每线程分几个？哪些槽位越界？
2. `warp_redux_sync` 和 `shuffle_sync_xor` 5 轮 butterfly 各自的返回语义是什么？
3. 为什么 softmax 的减 max 不能省？
- **下一篇衔接**：T5 思考题里的“寄存器缓存中间结果”和 online softmax，正是 05 篇 flash attention 的入口。
# CuTe DSL 04 · 学习手册：API 速查 + Kernel 任务卡
> 用法：先通读 §1 API 速查（写的时候当字典查），然后按 T1→T7 顺序写 kernel。
> 每张任务卡 = 任务描述 + 输入输出 + 要求 + 框架（含 TODO）+ 验收标准。
> 全程先写 **fp32** 跑通，再考虑 fp16/向量化。所有 kernel 都在一 warp/block 内解决，不碰 MMA。

**调试三板斧**（写不出来时按顺序用）：
1. `cute.printf("tid=%d val=%f", tid, v)` 打印中间值（fp32 用 `%f`，int 用 `%d`）；
2. 先用**最小规模**（如 1 个 block、n=64）跑，肉眼对数据；
3. 遇到 API 报错，`dir(cute.arch)` / `help(cute.arch.shuffle_sync)` 查你版本的签名。
---
## 1. API 速查表
### 1.1 线程/块索引与同步
| API | 用法 | 说明 |
|---|---|---|
| `cute.arch.thread_idx()` | `tid, _, _ = cute.arch.thread_idx()` | block 内线程 id |
| `cute.arch.block_idx()` | `bidx, _, _ = cute.arch.block_idx()` | grid 内 block id |
| `cute.arch.block_dim()` | `bdim, _, _ = cute.arch.block_dim()` | block 尺寸 |
| `cute.arch.lane_idx()` | `lane = cute.arch.lane_idx()` | warp 内 lane（0~31），等价 `tid % 32` |
| `cute.arch.sync_threads()` | `cute.arch.sync_threads()` | `__syncthreads()` |
| `cute.arch.elect_one_sync()` | `if cute.arch.elect_one_sync(): ...` | warp 内选 1 个线程执行 |
### 1.2 数据切分（02 篇核心，本篇每题都用）
| API | 用法 | 说明 |
|---|---|---|
| `cute.local_tile(t, tile_shape, coord)` | `t_tile = cute.local_tile(t, (256,), (bidx,))` | 取第 bidx 个 tile（block 视角） |
| `cute.local_partition(t, layout, idx)` | `t_pt = cute.local_partition(t_tile, cute.make_layout((32,)), tid)` | 分给本线程（thread 视角） |
| `cute.make_layout(shape, stride=...)` | `cute.make_layout((32,), stride=(1,))` | 构造分区器 |
| `cute.size(v)` | `for i in cutlass.range(cute.size(v)):` | 每线程元素数（编译期常量） |
> ⚠️ 02 篇的教训直接适用：**ceil 除法**（除不尽时尾部线程的槽位越界）、**索引回绕**（线程数 > 分区器大小会重复映射）。本篇所有任务都设计成整除，但你要能说清为什么。
### 1.3 warp 内归约与 shuffle（本篇新内容，重点）
| API | 用法 | 说明 |
|---|---|---|
| `cute.arch.warp_redux_sync(v, kind=...)` | `s = cute.arch.warp_redux_sum(v)` 或 `s = cute.arch.warp_redux_sync(v, kind="add")` | 全 warp 归约，**32 线程都拿到同一结果**。kind：`"add"` / `"fmax"` / `"fmin"`（浮点）、`"max"` / `"min"`（整数）、`"and"/"or"/"xor"` |
| `cute.arch.shuffle_sync(v, src_lane)` | `x0 = cute.arch.shuffle_sync(v, 0)` | 取 lane `src_lane` 的值（广播） |
| `cute.arch.shuffle_sync_bfly(v, mask)` | `v += cute.arch.shuffle_sync_bfly(v, 16)` | butterfly：与自己 xor `mask` 距离的 lane 交换 |
| `cute.arch.shuffle_sync_down(v, delta)` | `v2 = cute.arch.shuffle_sync_down(v, 1)` | 取 `lane+delta` 的值（扫描用） |
**手写 butterfly 归约**（redux 的内部原理，面试常问，建议 T4 里亲手写一遍）：
```python
# 全 warp 求和，不用 warp_redux_sync：
# 思路：5 轮，每轮与距离 16/8/4/2/1 的 lane 交换并累加，最后全 warp 都有总和
offset = 16
while offset > 0:                      # DSL 内 while 循环可用
    v = v + cute.arch.shuffle_sync_xor(v, offset)
    offset = offset // 2
# 此刻 v 在 32 个 lane 上都等于全 warp 总和
```
> ⚠️ 不同 DSL 版本的 shuffle 签名略有差异（有的多 `mask_and_clamp` 参数）。以你环境 `help()` 输出为准；`warp_redux_sync` 若不认 `kind=` 关键字，查是否有 `warp_redux_sum` / `warp_redux_max` 这类具名变体。
### 1.4 数学函数
| API | 说明 |
|---|---|
| `cute.math.exp(x)` / `cute.math.exp2(x)` | 指数（exp2 更快，softmax 优化常用） |
| `cute.math.sqrt(x)` / `cute.math.rsqrt(x)` | 开方 / 逆开方（rmsnorm 用 rsqrt） |
| `cute.math.tanh(x)` / `cute.math.log(x)` | 常见激活与函数 |
| `cute.math.min(a, b)` / `cute.math.max(a, b)` | 逐元素最值（若签名不匹配，退化为 `if a > b` 比较） |
| `x * cutlass.Float32(1.0) / s` | 标量参与运算前注意类型（host 传进来的标量已声明 `cutlass.Float32`） |
> ⚠️ `cute.exp` **不存在**，都在 `cute.math` 命名空间下。
### 1.5 host 侧
| API | 说明 |
|---|---|
| `from_dlpack(t).mark_layout_dynamic()` | torch tensor → cute tensor |
| `cute.ceil_div(n, block)` | grid 大小计算 |
| `kernel(...).launch(grid=(g,), block=(b,1,1), stream=stream)` | 启动 |
| `cute.compile(f, *args, stream=stream)` | 显式编译（返回可复用的 compiled 对象） |
> ⚠️ jit 函数的**标量参数必须带类型注解**：`def f(x: cute.Tensor, n: cutlass.Int32, alpha: cutlass.Float32)`，否则编译报错。这是最常见的第一坑。
---
## 2. 任务卡
### T1 · elementwise add：`out = a*x + b*y`（热身，30 min）
**描述**：一维 fp32，grid-stride 不要求，一 block 管 256 元素、32 线程。
**接口**：
```python
@cute.kernel
def axpby_kernel(x: cute.Tensor, y: cute.Tensor, out: cute.Tensor,
                 n: cutlass.Int32, a: cutlass.Float32, b: cutlass.Float32):
    ...  # TODO
@cute.jit
def axpby(x: cute.Tensor, y: cute.Tensor, out: cute.Tensor,
          n: cutlass.Int32, a: cutlass.Float32, b: cutlass.Float32,
          stream: cuda.CUstream):
    bidx, _, _ = cute.arch.block_idx()
    tid,  _, _ = cute.arch.thread_idx()
    xt = cute.local_tile(x, (256,), (bidx,))     # TODO: y/out 同理
    # TODO: local_partition → 循环写 out
    # axpby_kernel(...) 不在这里启动——launch 在外层，此 jit 函数直接写循环外逻辑？
    # 不对：jit 函数负责 launch，仿照下面形式自己补全：
    # axpby_kernel(x, y, out, n, a, b).launch(grid=(cute.ceil_div(n, 256), 1, 1),
    #                                         block=(32, 1, 1), stream=stream)
```

- **验收**：`torch.testing.assert_close(out, 2.0*x - 1.5*y)`（取 a=2.0, b=-1.5），n = 4096。
- **思考题**：n = 5000 时会发生什么？（对应 02 篇 ceil/越界——先跑出 bug，再讲清楚。）

---
### T2 · silu：`out = x * sigmoid(x)`（elementwise + 数学函数）

- **描述**：一维 fp32，框架同 T1。sigmoid 自己用 `1 / (1 + exp(-x))` 写。
- **要求**：n = 8192；验证后 benchmark，2060 目标 ≥ 200 GB/s（读+写合计）。
- **验收**：对 `torch.nn.functional.silu`，atol=1e-5。

---

### T3 · warp row-sum（reduction 入门）
- **描述**：矩阵 `x[M, N]`，**每行分配一个 block（1 warp）**，行求和写入 `out[M]`。
- **框架**：
```python
@cute.kernel
def row_sum_kernel(x: cute.Tensor, out: cute.Tensor, M: cutlass.Int32, N: cutlass.Int32):
    bidx, _, _ = cute.arch.block_idx()
    tid,  _, _ = cute.arch.thread_idx()
    # TODO 1: 用 local_tile 取本行
    #   提示：local_tile 对 2D 张量传 tile_shape=(1, N), coord=(bidx, 0)，
    #        得到的 tile 仍是 2D；确认你拿到的是 1D 视角再 partition
    # TODO 2: local_partition((32,), tid)，循环本地累加 → local_sum
    # TODO 3: s = cute.arch.warp_redux_sync(local_sum, kind="add")
    # TODO 4: if tid == 0: out[bidx] = s     （32 线程都有结果，但只写一次）
```
- **要求**：M=128, N=256（保证 32 | N 整除）。先 `assert N % 32 == 0`。
- **验收**：对 `x.sum(dim=-1)`，atol=1e-3（顺序不同精度略差，正常）。
- **思考题**：TODO 4 的 `if tid == 0` 去掉会怎样？（多线程写同一地址，结果“碰巧”对但数据竞争。）

---

### T4 · 手写 butterfly shuffle 归约（理解 redux 内部）
- **描述**：同 T3，但**禁用 `warp_redux_sync`**，用 `shuffle_sync_xor` 手写 §1.3 的 5 轮 butterfly。
- **要求**：写出每轮 offset 变化（16→8→4→2→1），注释说明第 k 轮后“每个 lane 持有 2^k 个 lane 的部分和”。
- **验收**：结果与 T3 bit 级一致或 atol=1e-6。
- **加分**：再用 `shuffle_sync_down` 写一个 **warp prefix-sum**（`out[i] = x[0..i]` 之内每行的前缀和），测小规模正确即可。

---

### T5 · fused softmax（本篇重头戏）
- **描述**：`x[M, N]` 每行 softmax，1 warp 1 行，三遍法：
```
1. 行 max（本线程循环取 max → warp_redux_sync kind="fmax"）
2. 行 sum(exp(x - max))（→ kind="add"）
3. 归一化写回
```
- **框架**：参考 §1.1–1.4 全部 API，结构 = T3 的切分 + 两次 redux + 一次写回循环。
- **要求**：M=128, N=1024，fp32。
- **验收**：对 `torch.softmax(x, dim=-1)`，atol=1e-5。
- **思考题**：
- 为什么减 max？（数值下溢：`exp(889)` fp32 直接 inf）
- 三遍循环读了三遍 `row_pt`，中间结果能存寄存器少读一遍吗？（提示：`cute.make_fragment_like` / 局部变量数组——这是 flash attention online softmax 的前奏）
---

### T6 · RMSNorm（综合）
- **描述**：`out = x / sqrt(mean(x²) + eps) * weight`，每行一个 warp。
- **要点**：
1. 先求 `ss = Σ xᵢ²`（本线程累加 → redux add）；
2. `inv = cute.math.rsqrt(ss / N + eps)`，eps 作为 `cutlass.Float32` 参数传入；
3. 写回循环里逐元素乘 `weight_pt[i]`（weight 也要按同样方式 tile + partition）。
**验收**：对手写 torch 参考（或 `torch.nn.RMSNorm`），atol=1e-4。
**结构提示**：这就是 T3 + T1 的叠加，练“一行里两个 partitioned tensor 对齐遍历”。
---

### T7 · benchmark：softmax 带宽
- **描述**：测 T5 的带宽，与 PyTorch `torch.softmax` 对比。
```python
def bench(fn, iters=200):
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters * 1e3   # ms
# 带宽 = (读 N*2 + 写 N*2 + 少量) 字节 / 时间
# M=4096, N=1024, fp32:  每次约 4096*1024*4*2 = 33.5 MB
```
- **达标线**：2060 ≥ 250 GB/s、5070 Ti ≥ 600 GB/s。达不到先查三件事：
1. `cute.compile` 是否在循环外（编译不能计时）；
2. block/线程数是否合理（1 warp 管太长的行会限制并行度——M=4096 时 4096 个 block 够了）；
3. 是否意外 fp64（标量没注解导致）。

---
## 3. 顺序与时间预算
| 任务 | 预计时间 | 新知识点 |
|---|---|---|
| T1 axpby | 30 min | jit 骨架、tile/partition、标量注解 |
| T2 silu | 20 min | `cute.math` |
| T3 row-sum | 40 min | `warp_redux_sync`、2D tile |
| T4 butterfly | 40 min | `shuffle_sync_xor`、归约原理 |
| T5 softmax | 1–2 h | 综合：两次 redux + 数值稳定 |
| T6 rmsnorm | 1 h | 多 tensor 对齐分区 |
| T7 bench | 30 min | 带宽分析方法 |
- **做完自测三问**（答不上回 02 篇/§1.3）：
1. `local_partition` 对 n=70、32 线程每线程分几个？哪些槽位越界？
2. `warp_redux_sync` 和 `shuffle_sync_xor` 5 轮 butterfly 各自的返回语义是什么？
3. 为什么 softmax 的减 max 不能省？
- **下一篇衔接**：T5 思考题里的“寄存器缓存中间结果”和 online softmax，正是 05 篇 flash attention 的入口。
