# CuTe DSL 04 · 向量化 kernel 实战：elementwise / reduction / softmax

> 目标：用 CuTe 写出 elementwise、broadcast、reduction 类 kernel
> 时长：2 天 ｜ 前置：03 篇（Atom 与 MMA）
> 官方对应：Guides → Educational Notebooks

---

> **双机说明**：本篇全 host + SIMT，**本机 2060 和远程 5070 Ti 都能跑**（没有 MMA/TMA 依赖）。
> elementwise/reduction 都是 memory-bound，带宽目标换机器就换数：本机 336 GB/s、
> 5070 Ti 896 GB/s（见 §4）。

## 1. elementwise：axpby

```python
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import from_dlpack

@cute.kernel
def axpby_kernel(x: cute.Tensor, y: cute.Tensor, out: cute.Tensor, n, a, b):
    bidx, _, _ = cute.arch.block_idx()   # ← 不是 cute.program_id
    tid,  _, _ = cute.arch.thread_idx()  # ← 不是 cute.thread_id

    BLOCK = 256
    x_tile   = cute.local_tile(x,   (BLOCK,), (bidx,))
    y_tile   = cute.local_tile(y,   (BLOCK,), (bidx,))
    out_tile = cute.local_tile(out, (BLOCK,), (bidx,))

    thread_layout = cute.make_layout((32,), stride=(1,))
    x_pt   = cute.local_partition(x_tile,   thread_layout, tid)   # 直接返回本 thread 部分
    y_pt   = cute.local_partition(y_tile,   thread_layout, tid)
    out_pt = cute.local_partition(out_tile, thread_layout, tid)

    for i in range(x_pt.shape[0]):
        out_pt[i] = a * x_pt[i] + b * y_pt[i]

@cute.jit
def axpby(x, y, a, b):
    out = torch.empty_like(x)
    n = x.numel()
    x_c = from_dlpack(x).mark_layout_dynamic()
    y_c = from_dlpack(y).mark_layout_dynamic()
    o_c = from_dlpack(out).mark_layout_dynamic()
    grid = cute.ceil_div(n, 256)            # ← 不是 cute.cdiv
    axpby_kernel(x_c, y_c, o_c, n, a, b).launch(grid=(grid,), block=(32,))
    return out
```

> **说明**：本系列 04-06 的 kernel 代码是**结构示意**（SIMT 逐元素循环），重在展示
> 数据流和正确的 API 名。要向量化（LDG.128）需配 Copy Atom + TV Layout，完整可运行
> 的 elementwise 见官方 `examples/python/CuTeDSL/ampere/elementwise_apply.py`。

## 2. reduction：行级 sum

```python
@cute.kernel
def row_sum_kernel(x: cute.Tensor, out: cute.Tensor, M, N):
    bidx, _, _ = cute.arch.block_idx()  # 每行一个 program
    tid,  _, _ = cute.arch.thread_idx()

    row = x[bidx, :]            # 整行

    # 每个 thread 累加一部分
    thread_layout = cute.make_layout((32,), stride=(1,))
    row_pt = cute.local_partition(row, thread_layout, tid)

    local_sum = 0.0
    for i in range(row_pt.shape[0]):
        local_sum += row_pt[i]

    # warp reduce：把 32 个 thread 的 local_sum 归约成一个（全 warp 广播结果）
    local_sum = cute.arch.warp_redux_sync(local_sum, kind="add")

    if tid == 0:
        out[bidx] = local_sum
```

> `cute.warp_reduce_sum` 不存在。跨 thread 归约用 `cute.arch.warp_redux_sync(value, kind)`
> （`kind="add"` 求和、`"fmax"`/`"fmin"` 浮点最值，`"max"/"min"` 整数最值，还有
> `xor/or/and`）。它是同步归约，调用后 32 个 thread 都拿到同一结果。

## 3. fused softmax

```python
@cute.kernel
def softmax_kernel(x: cute.Tensor, out: cute.Tensor, M, N):
    bidx, _, _ = cute.arch.block_idx()
    tid,  _, _ = cute.arch.thread_idx()

    row = x[bidx, :]
    out_row = out[bidx, :]

    thread_layout = cute.make_layout((32,), stride=(1,))
    row_pt  = cute.local_partition(row,     thread_layout, tid)
    out_pt  = cute.local_partition(out_row, thread_layout, tid)

    # 1. max
    local_max = float('-inf')
    for i in range(row_pt.shape[0]):
        local_max = max(local_max, row_pt[i])
    local_max = cute.arch.warp_redux_sync(local_max, kind="fmax")

    # 2. sum of exp（cute.exp 不存在，正确路径是 cute.math.exp）
    local_sum = 0.0
    for i in range(row_pt.shape[0]):
        local_sum += cute.math.exp(row_pt[i] - local_max)
    local_sum = cute.arch.warp_redux_sync(local_sum, kind="add")

    # 3. normalize
    for i in range(out_pt.shape[0]):
        out_pt[i] = cute.math.exp(row_pt[i] - local_max) / local_sum
```

> 数学函数在 `cute.math` 命名空间下：`cute.math.exp`、`cute.math.sqrt`、
> `cute.math.rsqrt`、`cute.math.tanh`、`cute.math.log` 等（不是顶层的 `cute.exp`）。
> softmax 的完整 fused 写法见官方 `examples/python/CuTeDSL/ampere/flash_attention_v2.py`。

## 4. 性能验证

```python
def bench_softmax():
    M, N = 128, 4096
    x = torch.randn(M, N, device='cuda', dtype=torch.float16)

    # verify
    out = torch.empty_like(x)
    x_c = from_dlpack(x).mark_layout_dynamic()
    o_c = from_dlpack(out).mark_layout_dynamic()
    softmax_kernel(x_c, o_c, M, N).launch(grid=(M,), block=(32,))
    ref = torch.softmax(x, dim=-1)
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)

    # benchmark（用 cute.testing.benchmark 或 triton.testing.do_bench 更准）
    import time
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(100):
        softmax_kernel(x_c, o_c, M, N).launch(grid=(M,), block=(32,))
    torch.cuda.synchronize()
    ms = (time.perf_counter() - start) / 100 * 1e3
    gbps = M * N * 2 / ms * 1e-6  # 读 x + 写 out（简化）
    print(f"softmax: {ms:.3f} ms, {gbps:.1f} GB/s")
```

> 带宽参考：本机 2060 达标 ~250-300 GB/s（峰值 336）；远程 5070 Ti 达标 ~700-800 GB/s
> （峰值 896，GDDR7）。elementwise 天花板就是带宽，算力利用率再高也没用——这就是为什么
> 04 篇不碰 tensor core，全靠向量化访存（LDG.128）+ 合并访问。

## 5. 与 Triton 版本对照

| 维度 | Triton | CuTe |
|------|--------|------|
| 归约 | `tl.sum` / `tl.max` 内置 | `cute.arch.warp_redux_sync(v, kind=...)` 显式 |
| 向量化 | `tl.arange` 自动 | `local_partition` + Copy Atom 显式 |
| 代码量 | ~20 行 | ~40 行 |
| 控制力 | 弱（编译器包办） | 强（你管线程级） |

## 6. 本篇练习

1. 实现 `rmsnorm_kernel`：out = x / rms(x) * weight
2. 实现 `layernorm_kernel`：out = (x - mean) / std * weight + bias
3. 实现 `silu_kernel`：out = x * sigmoid(x)
4. 实现 `rope_kernel`：旋转位置编码
5. benchmark：对比你的 CuTe softmax 与 Triton softmax 的带宽

## 7. 本篇要点回顾

- elementwise：`local_partition` 分给 thread → 循环处理
- reduction：thread 内累加 → `cute.arch.warp_redux_sync(v, kind="add")` 跨 thread 归约
- softmax：online 算法（max → sum → normalize 三遍），数学函数走 `cute.math.*`
- CuTe 比 Triton 更显式，但控制力更强
