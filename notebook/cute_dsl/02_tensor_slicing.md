# CuTe DSL 02 · Tensor 与切片：从 Layout 走到数据

> 目标：理解 Tensor = Pointer + Layout，掌握 local_tile / local_partition 切片操作
> 时长：2 天 ｜ 前置：01 篇（Layout 代数）
> 官方对应：DSL Programming Model → JIT Argument: Layouts → Struct-like JIT Arguments

---

## 1. Tensor = Pointer + Layout：CuTe 的张量定义

**CuTe 的 Tensor 不是 PyTorch 的 Tensor**——它是一个**视图**（view），
不拥有数据，只描述"如何从一块内存中读取数据"。

```python
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import from_dlpack

# PyTorch tensor
pytorch_tensor = torch.randn(4, 8, device='cuda', dtype=torch.float16)

# CuTe Tensor = 指针 + Layout（真正的做法：from_dlpack 包装 PyTorch tensor）
tensor = from_dlpack(pytorch_tensor)             # 继承 torch 的 shape/stride
# 默认是"静态" tensor：shape/stride 编译期固定。要按运行期形状 JIT：
tensor_dyn = from_dlpack(pytorch_tensor).mark_layout_dynamic()

# 同一块内存，换个 Layout 就是换个"逻辑视角"
tensor_cm = from_dlpack(pytorch_tensor.transpose(0, 1)).mark_layout_dynamic()
# 或显式：cute.make_tensor(ptr, cute.make_layout((4, 8), stride=(1, 4)))
```

> **API 纠偏**：真实 DSL 里，host 侧用 `from_dlpack(t)` 把 torch tensor 转成
> `cute.Tensor`，再作为参数传给 `@cute.jit` 函数；**不在 kernel 内部**用
> `data_ptr()` 裸指针 + `make_tensor` 现造（那是旧版/伪代码写法）。`make_layout`
> 的 `stride` 也是 keyword-only 参数。

**关键洞察**：同一块内存，不同的 Layout → 不同的"逻辑视角"。
这就是为什么 CuTe 把 Layout 独立出来——**Layout 是视角，Tensor 是视角 + 数据源**。

## 2. 切片操作：local_tile 和 local_partition

真实 kernel 中，你不会一次处理整个 Tensor——你会**切出 tile**，
让每个 thread block / warp / thread 处理自己那部分。CuTe 提供两个核心切片操作：

### 2.1 local_tile：切出"块级 tile"

```python
# 场景：4096x4096 矩阵，每个 thread block 处理 128x128 的 tile

# 真实签名：local_tile(input, tiler, coord, proj=None)
#   coord 里写 None 表示"该 mode 不切，整条保留"；写整数表示"取第几个 tile"
A = from_dlpack(a).mark_layout_dynamic()          # (M, N) 行优先
bidx, bidy, _ = cute.arch.block_idx()

# 沿 M 切成 128 的块、N 切成 128 的块，取 (bidx, bidy) 那一个 tile：
A_tile = cute.local_tile(A, (128, 128), (bidx, bidy))   # 128x128 子 Tensor

# 只切 M、保留整条 N（GEMM 里取 A 的一行 tile 常用）：
A_row_tile = cute.local_tile(A, (128,), (bidx,))        # 128 x N
```

**等价写法（`zipped_divide` + 切片）**——官方 GEMM 示例更常用这个：

```python
tiled = cute.zipped_divide(A, (128, 128))   # shape ((128,128), (M/128, N/128))
#  外层 = tile 的 shape，内层 = tile 的坐标（个数）
tile  = tiled[(None, None), (bidx, bidy)]   # 保留 tile shape，取第 (bidx,bidy) 个 tile
```

> 注意 `zipped_divide` 返回的**外层是 tile 形状、内层是 tile 坐标**（和直觉相反），
> 所以切片时外层写 `None`、内层写坐标。`local_tile` 帮你把这层包装好了，直接给
> `coord` 就行。

> **API 纠偏**：`local_tile` **不是**"返回一堆 tile 再 `[i][j]` 索引"，它一次就
> 返回**单个** tile（coord 参数决定取哪个）。要"整个 tile 集合"用 `zipped_divide`。

**与 Triton 对照：**
```python
# Triton
pid_m = tl.program_id(0)
rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
tile = tl.load(ptr + rm[:, None] * stride_m + ...)

# CuTe
bidx, bidy, _ = cute.arch.block_idx()
tile = cute.local_tile(A, (BM, BN), (bidx, bidy))
```
**CuTe 的优势**：`local_tile` 返回的仍是带 Layout 的 Tensor，可以继续组合、切片——
Triton 的 `rm` 是具体偏移，不能再抽象运算。

### 2.2 local_partition：切出"线程级 tile"

```python
# 场景：一个 warp (32 threads) 处理 128x128 的 tile
#       每个 thread 负责一部分元素

tile_tensor = ...  # 128x128 子 Tensor
tid, _, _ = cute.arch.thread_idx()

# 真实签名：local_partition(target, tiler, index, proj=1)
#   index 是 thread 编号（必须传），返回"这个 thread 看到的部分"（不是集合！）
thread_layout = cute.make_layout((32,), stride=(1,))  # 32 threads 线性排列

my_part = cute.local_partition(tile_tensor, thread_layout, tid)
# my_part 就是当前 thread 负责的子 Tensor，无需再 [tid] 索引
```

**典型用法**：
```python
@cute.kernel
def my_kernel(...):
    tid, _, _ = cute.arch.thread_idx()       # 当前 thread 在 block 中的编号
    bidx, bidy, _ = cute.arch.block_idx()

    my_tile = cute.local_tile(global, (BM, BN), (bidx, bidy))   # block 级 tile

    per_thread = cute.local_partition(my_tile, thread_layout, tid)
    # per_thread 就是这个 thread 负责的部分，直接逐元素处理
    for i in range(per_thread.shape[0]):
        per_thread[i] = per_thread[i] * 2.0
```

## 3. 实战：向量加法的 CuTe 写法（结构示意）

```python
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import from_dlpack

@cute.kernel
def add_kernel(x: cute.Tensor, y: cute.Tensor, out: cute.Tensor, n):
    # 全局 Tensor 由 host 传入（from_dlpack），kernel 里不再 make_tensor
    bidx, _, _ = cute.arch.block_idx()
    tid,  _, _ = cute.arch.thread_idx()

    BLOCK = 256
    # block 级 tile：沿 1D 切成 BLOCK 大小的块，取第 bidx 个
    x_tile   = cute.local_tile(x,   (BLOCK,), (bidx,))
    y_tile   = cute.local_tile(y,   (BLOCK,), (bidx,))
    out_tile = cute.local_tile(out, (BLOCK,), (bidx,))

    # thread 级 tile：把这个 block 的 BLOCK 个元素分给 32 个 thread
    thread_layout = cute.make_layout((32,), stride=(1,))
    x_pt   = cute.local_partition(x_tile,   thread_layout, tid)
    y_pt   = cute.local_partition(y_tile,   thread_layout, tid)
    out_pt = cute.local_partition(out_tile, thread_layout, tid)

    # 每个 thread 处理 BLOCK/32 = 8 个元素
    for i in range(x_pt.shape[0]):
        out_pt[i] = x_pt[i] + y_pt[i]

@cute.jit
def add(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor):
    n = x.numel()
    x_c = from_dlpack(x).mark_layout_dynamic()
    y_c = from_dlpack(y).mark_layout_dynamic()
    o_c = from_dlpack(out).mark_layout_dynamic()
    grid = cute.ceil_div(n, 256)
    add_kernel(x_c, y_c, o_c, n).launch(grid=(grid,), block=(32,))
```

> **API 纠偏清单**：`cute.program_id`/`cute.thread_id` 不存在，用
> `cute.arch.block_idx()`/`cute.arch.thread_idx()`（都返回 `(x, y, z)` 三元组）；
> `cute.cdiv` 用 `cute.ceil_div(a, b)`；启动方式是 `kernel(args).launch(grid=..., block=...)`
> 而不是 `kernel[grid](...)`；`local_tile`/`local_partition` 直接返回单个 tile。
> 上面的 for 循环写法是**示意**（SIMT 逐元素）——要向量化（LDG.128）需配 Copy Atom
> 和 TV Layout，见 04 篇与官方示例 `examples/python/CuTeDSL/ampere/elementwise_apply.py`。

**与 Triton 版本对比：**
```python
# Triton（01 篇）
@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)
```

**差异分析：**
- Triton：`tl.arange` 生成偏移 → `tl.load` 向量化读取 → 编译器映射到线程
- CuTe：`local_tile` 切 block → `local_partition` 切 thread → 显式循环处理
- **Triton 更简洁**（编译器包办线程映射）；**CuTe 更显式**（你控制线程级行为）

## 4. 边界处理：坐标 tensor + 谓词（不是 mask，也不是重切 Layout）

当 `n` 不是 `BLOCK` 的整数倍时，最后一个 tile 会越界。CuTe 的做法：
**用一个"坐标 tensor"算出每个元素在全局里的逻辑坐标，再与形状比较生成谓词**。

```python
# 官方 elementwise 示例的真实做法（节选）：
idC  = cute.make_identity_tensor(shape)      # 每个元素存自己的全局逻辑坐标
cC   = cute.zipped_divide(idC, tiler=tiler)  # 按 tile 切分，得到坐标 tensor
frgPred = cute.make_rmem_tensor(thrCrd.shape, cutlass.Boolean)
for i in cute.size(frgPred):
    frgPred[i] = cute.elem_less(thrCrd[i], shape)   # 坐标 < 形状 → 在界内
```

**与 Triton 的 mask 对照：**
```python
# Triton
mask = offs < n
x = tl.load(x_ptr + offs, mask=mask, other=0.0)

# CuTe：没有 "mask" 参数。两种等价思路：
#  (1) 谓词：坐标 tensor 逐元素和 shape 比大小，得到 bool fragment
#  (2) 切分：local_tile/zipped_divide 的 coord 用 None 保留越界 mode，
#      越界部分"根本不存在"，只在写回前做谓词保护
```

> **API 纠偏**：02 篇原稿写的"`local_tile(tile, (actual_size,))` 重切一次"是伪代码，
> 真实 API 里 `local_tile` 的 tiler 是**编译期** tile（不能传运行期的 `actual_size`）。
> 运行期边界只能用坐标+谓词（上面的 `make_identity_tensor` + `elem_less`）处理。

## 5. 多维 Tensor 切片：矩阵分块

```python
# 场景：MxN 矩阵，每个 block 处理 BM x BN 的 tile

@cute.kernel
def matmul_kernel(A: cute.Tensor, B: cute.Tensor, C: cute.Tensor):
    bidx, bidy, _ = cute.arch.block_idx()

    BM, BN = 128, 128
    # local_tile 的 coord 里 None = 保留整条 mode
    A_tile = cute.local_tile(A, (BM, cute.ceil_div(A.shape[1], 1)), (bidx, None))  # BM x K
    B_tile = cute.local_tile(B, (cute.ceil_div(B.shape[0], 1), BN), (None, bidy))  # K x BN
    C_tile = cute.local_tile(C, (BM, BN), (bidx, bidy))                            # BM x BN

    # ... 后续 matmul 逻辑
```

> 更地道的写法是用 `zipped_divide` 一次性切成 tile 集合再取坐标：
> `A_tiles = cute.zipped_divide(A, (BM, K))`，然后 `A_tiles[(bidx, 0), :]`。
> `local_tile` 适合"直接取一个 tile"，`zipped_divide` 适合"需要反复切片"的场景。

## 6. 本篇练习

1. **基础 Tensor 创建**：从 PyTorch tensor 创建 CuTe Tensor，
   分别用 row-major 和 column-major Layout，打印它们的 shape 和 stride。

2. **local_tile 练习**：给定 1024 元素的 1D Tensor，BLOCK=128，
   用 `local_tile` 切出所有 tile，打印每个 tile 的起始偏移。

3. **local_partition 练习**：给定 128 元素的 tile，32 threads，
   用 `local_partition` 切分，打印每个 thread 负责的元素索引。

4. **边界处理**：实现带边界处理的 `add_kernel`，测试 `n=1000`（不是 256 的倍数）。

5. **2D 切片**：实现 `copy_2d` kernel，把 `MxN` 矩阵从 row-major 复制为 column-major。
   要求用 `local_tile` 切分，每个 block 处理 `BM x BN` 的 tile。

6. **思考题**：`local_tile` 和 `local_partition` 的本质区别是什么？
   （提示：一个切"块级"，一个切"线程级"——但用 Layout 代数的观点，它们都是 composition）

## 7. 本篇要点回顾（面试快答）

- **Tensor = Pointer + Layout**：CuTe 的 Tensor 是视图，不拥有数据（host 用 `from_dlpack` 包装）
- **local_tile(input, tiler, coord)**：用 tiler 切全局 Tensor，coord 指定取哪个 tile（`None` 保留该 mode）
- **local_partition(target, tiler, index)**：用 thread Layout 切 tile，index 指定 thread，直接返回该 thread 的部分
- **边界处理**：坐标 tensor（`make_identity_tensor`）+ 谓词（`elem_less`），不是 mask，也不是运行期重切 Layout
- **与 Triton 的差异**：Triton 用 `tl.arange` + mask；CuTe 用 Layout 切片
  ——前者更简洁，后者更显式、更灵活

**下一篇预告**：03 篇讲 Atom（Copy_Atom / Compute_Atom）——
硬件原语的抽象，以及 sm_120 (Blackwell GeForce) 的 mma.sync 指令如何用 CuTe 表达。
