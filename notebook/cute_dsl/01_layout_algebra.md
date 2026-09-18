# CuTe DSL 01 · Layout 代数：整个 CuTe 的灵魂

> 目标：彻底理解 Layout = (Shape, Stride)，会手算 composition/concatenation
> 时长：2-3 天 ｜ 前置：03 章（GPU 内存模型）、triton 01 篇（对照 tile 思维）
> 官方对应：DSL Programming Model → Introduction → JIT Argument: Layouts

---

## 1. Layout 是什么：一个"逻辑坐标 → 物理偏移"的函数

CuTe 的一切从 Layout 开始。**Layout 不是一个数据结构，是一个函数**：
给定逻辑坐标 `(i, j, k, ...)`，返回在内存中的偏移量。

```python
import cutlass.cute as cute   # 官方包是 cutlass，cute 是它的子模块

# 最简单的 Layout：1D 连续
layout = cute.make_layout((128,), stride=(1,))
# layout(0) = 0, layout(1) = 1, ..., layout(127) = 127

# 2D 行优先（row-major）
layout_rm = cute.make_layout((4, 8), stride=(8, 1))   # 行跨 8，列跨 1
# layout_rm(i, j) = i*8 + j*1

# 2D 列优先（column-major）
layout_cm = cute.make_layout((4, 8), stride=(1, 4))   # 行跨 1，列跨 4
```

> **两个易错点**：① `make_layout` 的 `stride` 是 keyword-only 参数，不能按位置传
> （`make_layout((4,8),(8,1))` 会直接 TypeError）；② CuTe **没有** `make_stride`
> 这个 API——stride 直接写整数或 tuple 即可（`make_shape` 存在，但一般也用不到）。

**与 PyTorch 对照：**
```
PyTorch:  tensor.shape = (4, 8), tensor.stride() = (8, 1)
CuTe:     Layout = (Shape(4, 8), Stride(8, 1))
```
**关键差异**：PyTorch 的 shape/stride 是 tensor 的属性；CuTe 把 Layout
抽成独立的一等公民——可以脱离 tensor 单独运算、组合、推导。

## 2. 为什么 Layout 要独立：三个核心操作

Layout 代数的威力来自三个封闭操作（Layout 套 Layout 还是 Layout）：

### 2.1 Composition（复合）

```python
# 场景：你有一个"大 Layout"（全局矩阵），想用一个"小 Layout"
# （一个 thread 负责的 tile）去索引它
# 结果 = 小 Layout 的每个坐标经过大 Layout 再映射一次

logical = cute.make_layout((4, 8), stride=(8, 1))   # 4x8 row-major
tile    = cute.make_layout((2, 4), stride=(8, 1))   # 2x4 子块，行跨 8、列跨 1

composed = cute.composition(logical, tile)
# composed = (2, 4) : (8, 1)，即原矩阵左上角 2x4 子块
# 覆盖物理偏移 {0,1,2,3, 8,9,10,11}，与 logical 在该子块上一致
```

> **composition 的坑（colexicographic 求值）**：`composition(A, B)` 把 B 的每个
> 坐标按**列主序（mode 0 最快）**压成一个 1D 下标再喂给 A。所以若把上面的 tile
> 换成列优先式 `(2, 4) : (4, 1)`，结果是 `(2, 4) : (1, 8)`，覆盖 `{0,1,8,9,16,17,24,25}`
> ——那是"左 4x2 子块"的转置视角，**不是**左上角 2x4 子块。切 tile 时 stride 必须
> 和全局 layout 的对应 stride 一致，否则得到的是转置/重排后的视图。

**面试快问**：composition 的物理意义是什么？
→ **"用一个 tile 的形状去切另一个全局排布"**——所有 tiled algorithm
的数学本质。CuTe 把它变成了一行代码。

### 2.2 Concatenation（拼接）

```python
# 把两个 Layout 的模式"并排"成一个更高维的 Layout
# 典型用途：把 thread 编号的 Layout + thread 内的寄存器 Layout
#          拼成整个 warp 看到的矩阵 Layout

thread_layout = cute.make_layout((32,), stride=(1,))   # 32 个 thread 线性编号
value_layout  = cute.make_layout((2,),  stride=(32,))  # 每 thread 2 个值，跨 thread 32

tv = cute.append(thread_layout, value_layout)
# Shape: (32, 2), Stride: (1, 32) —— "先 thread 后 value" 的经典 TV Layout
```

> **API 说明**：CuTe 里"把两个 Layout 的模式并排"的操作用 `cute.append`（追加在末尾）
> 或 `cute.prepend`（插在最前）。C++ 里对应 `cute::append/prepend`；`concatenate`
> 只作用于整数/tuple，DSL 的 `cute` 命名空间里**没有** `concatenation` 这个函数。
> 注意选择 stride 时不要让两个 mode 的偏移重叠——例如上面若把 value 的 stride 也写成 1，
> 两个 thread 会写到同一偏移，Layout 就退化了（非一一映射）。

### 2.3 Complement（补）

```python
# 给定一个 Layout L 和"目标形状" C，求 L' 使得
# concat(L, L') 覆盖 C 的每一个元素恰好一次
# 用途：已知 thread 内的 Layout，求"thread 之间"的 Layout

# 例：warp 32 threads 负责 8x16 矩阵
#     已知每个 thread 持有 (2, 2) 个元素
#     complement 给出 thread 在 warp 中如何分布
```

## 3. Layout 等价：CuTe 最深刻的概念

**两个 Layout 等价 ⟺ 把它们各自按 colexicographic（列主序）压成 1D 后，
对同一个下标返回同一个物理偏移。**

```python
# 等价的例子：两者对 1D 下标 0,1,2,3 都返回 0,1,2,3
L1 = cute.make_layout((4,),      stride=(1,))   # 物理偏移 {0, 1, 2, 3}
L2 = cute.make_layout((2, 2),    stride=(1, 2)) # (i,j)-> i + 2j，colex 后也是 {0,1,2,3}

# 反例：覆盖同一组偏移，但不是等价（注意 stride 顺序！）
L3 = cute.make_layout((2, 2),    stride=(2, 1)) # colex: 0→0, 1→2, 2→1, 3→3
# L3 压成 1D 后是 {0, 2, 1, 3}，≠ {0, 1, 2, 3}，所以 L3 ≢ L1
```

> **关键细节**：等价不是"覆盖同一组偏移"（L3 也覆盖 {0,1,2,3}），而是"作为
> 函数（含顺序）相等"。CuTe 判断函数相等用的是 colexicographic 顺序——mode 0
> 变化最快。这就是为什么 `(2,2):(1,2)` 等价于 `(4):(1)`，而 `(2,2):(2,1)` 不等价。

**为什么等价重要：**
- 编译器优化 Layout 时，可以替换为等价的更规整形式（`coalesce` 就是干这个）
- 判断两个 tile 是否"覆盖同一组数据"（且顺序一致）
- **swizzle 的本质**：把有 bank conflict 的 Layout 替换为等价的无冲突 Layout

## 4. 实战：用 Layout 描述 Tensor Core 的寄存器排布

sm_120 (Blackwell GeForce) 和 SM80 (Ampere) 共用的 fp16 **mma.sync** 指令，
一个 warp (32 threads) 执行一次 16x8x16 的矩阵乘（m16n8k16）。
**32 个 thread 各自持有 A/B/C 的一部分**——这部分的排布就是用 Layout 描述的：

```python
# A 矩阵 fragment：每个 thread 持有 8 个 fp16（16x16=256 元素 / 32 thread）
# Layout 描述"thread 编号 → 它持有的 A 元素在全局 A 中的位置"
thread_in_warp = cute.make_layout((4, 8), stride=(8, 1))        # 32 threads 排成 4x8
value_per_thread_A = cute.make_layout((2, 2, 2), stride=(1, 2, 4))  # 每 thread 8 个值

# 整个 warp 看到的 A 矩阵 Layout = 上面两个的"组合"
# （具体组合方式见 03 篇 Atom 与 MMA）
```

> 上面的 thread/value 排布是**示意**——真实的 mma.sync m16n8k16 寄存器分布定义在
> C++ 头文件 `include/cute/arch/mma_sm80.hpp` 里（sm_120 复用它），是一个更复杂的
> Layout。这里的关键是：**那张要死记的"寄存器分布图"，本质只是一个 Layout 表达式。**

**这一刻你会感受到 Layout 代数的威力**：原本要背的"mma.sync 寄存器
分布图"，变成了一个 Layout 表达式。换架构（SM90 wgmma / SM100 tcgen05）？
换一下 Shape 就行，代码结构不变。

## 5. 与 Triton 的对照（加深理解）

| 概念 | Triton | CuTe |
|------|--------|------|
| tile 的形状 | `BLOCK_M, BLOCK_N`（constexpr 整数） | `make_layout((BM, BN), stride=...)`（Python int 进 shape/stride） |
| tile 内元素偏移 | `rm[:, None]*stride_m + rn[None, :]*stride_n` | `make_layout(shape, stride=...)` |
| "谁负责哪块" | `tl.program_id` + `tl.arange` | Layout composition / 切分 |
| 边界处理 | `mask = offs < N` | 坐标 tensor + 谓词（或 `local_tile` 用 `None` 保留越界 mode） |

> 注意：C++ 里写 `Shape<_128>`/`Int<128>`（如 `Int[_128]{}`）是模板语法；
> DSL 里直接用 Python `int`/`tuple` 即可，编译器在 JIT 时把它们固化成编译期常量。

**核心差异**：Triton 用 numpy 式广播表达偏移；CuTe 把偏移抽象成 Layout
对象，可以独立运算。**Triton 更直觉，CuTe 更代数化**——
后者在复杂 GEMM 分块时优势明显（多个 tile 嵌套时表达式不会爆炸）。

## 6. 本篇练习

1. **手算 Layout**：给定 `L = make_layout((4, 8), stride=(8, 1))`，
   计算 `L(2, 5)`、`L(3, 7)`，画出整个 4x8 矩阵的物理偏移矩阵。

2. **Composition 手算**：
   ```
   logical = make_layout((8, 8), stride=(8, 1))   # 8x8 row-major
   tile    = make_layout((2, 4), stride=(4, 1))   # 2x4 tile（列优先式 stride）
   ```
   计算 `composition(logical, tile)` 的 Shape 和 Stride，写出它覆盖的物理偏移集合。
   （提示：结果不是"左上角 2x4 子块"——注意 colexicographic 求值。再算
   `tile = make_layout((2, 4), stride=(8, 1))` 作对照。）

3. **等价性验证**：验证 `make_layout((4,), stride=(1,))` 和
   `make_layout((2, 2), stride=(1, 2))` 等价（colex 后都是 {0,1,2,3}），
   而 `make_layout((2, 2), stride=(2, 1))` 虽覆盖同一集合却**不等价**。

4. **代码练习**：用 CuTe 写一个 2D copy kernel，把 `(M, N)` 矩阵的
   row-major 版本复制为 column-major 版本。要求用 Layout 描述源和目的，
   用 `local_tile` 切分。

5. **思考题**：为什么 swizzle（`cute.make_swizzle(...)` 构造 Swizzle，再
   `cute.composition(swizzle, layout)` 复合）能消除 bank conflict？用 Layout
   等价的观点解释。

## 7. 本篇要点回顾（面试快答）

- **Layout = (Shape, Stride)** 是"逻辑坐标 → 物理偏移"的函数，是 CuTe 的一等公民
- **三个封闭操作**：composition（tile 切全局）、append/prepend（模式拼接）、
  complement（求"thread 间"排布）——Layout 套 Layout 还是 Layout
- **Layout 等价**：覆盖同一组物理偏移的两个 Layout 可互换——swizzle 优化的数学基础
- **与 Triton 的差异**：Triton 用广播表达式，CuTe 用 Layout 对象——
  后者在多层 tile 嵌套时表达力更强
- **Tensor Core 视角**：寄存器分布就是 Layout，换架构只换 Shape

**下一篇预告**：02 篇讲 Tensor = Pointer + Layout，以及 `local_tile` /
`local_partition` 两个最常用切片操作——从 Layout 走到真正的数据。
