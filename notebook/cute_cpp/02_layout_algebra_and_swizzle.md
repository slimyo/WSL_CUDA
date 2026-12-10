---
title: "CuTe C++ 02 · Layout 代数进阶（Divide / Product）与 Swizzle 无冲突布局"
tags:
  - cute
  - cute-cpp
  - cutlass
  - sm120
  - layout-algebra
  - swizzle
cutlass_version: "v4.9.0"
status: "verified"
sources:
  - "media/docs/cpp/cute/02_layout_algebra.md"
  - "examples/cute/tutorial/sgemm_sm80.cu"
  - "include/cute/layout.hpp"
  - "include/cute/swizzle.hpp"
  - "include/cute/layout_composed.hpp"
  - "include/cute/swizzle_layout.hpp"
  - "include/cute/atom/copy_traits_sm90_tma_swizzle.hpp"
  - "README.md"
---

# CuTe C++ 02 · Layout 代数进阶（Divide / Product）与 Swizzle 无冲突布局

> **一句话导读**：在 [[notebook/cute_cpp/01_static_integers_and_layout|第 1 章]] 编译期类型系统之上，把 `coalesce` / `composition` / `complement` 推进到 C++ 精确签名，补齐构造工业级线程网格与多级流水共享内存必需的 **四种 `Divide`、`blocked_product` vs `raked_product`、`tile_to_shape` 与 `Swizzle<B,M,S>`**。本章全部示例与练习均为纯 Host 运算，100% 达到 **[本地 Host 验证]** 等级。配套源码位于 `src/cute_cpp/ch2/`。

---

## 1. 本章目标

1. 掌握 `coalesce`（含 `Step` 按模态合并）、`composition`（严格区分 **1D 反字典序函数复合** 与 **`make_tile` 按模态复合**）与 `complement` 的 C++ 签名和动静态退化边界。
2. 掌握四种切分原语 `logical_divide`、`zipped_divide`、`tiled_divide`、`flat_divide` 的输出括号结构与模态重组规律。
3. 补齐 DSL 笔记未深入的 **Product 家族**：看懂 `blocked_product`（块内连续）与 `raked_product`（线程间交错穿插，`TiledCopy` 的底层数学机制）的 2D 偏移表差异，掌握 `tile_to_shape` 将原子布局平铺到任意目标形状的用法。
4. 掌握 `Swizzle<B, M, S>` 的三个位域参数物理含义及 `ComposedLayout` 类型特性，推导 FP16 共享内存 Bank 映射公式，并严格按**不同硬件访问模式**（`ldmatrix` 8 行同列读取 vs `cp.async` 同行 128-bit 向量写入）检验 Bank Conflict。
5. **贯穿 GEMM 拼图（第 2 块）**：复刻官方 `sgemm_sm80.cu` 的 `Swizzle<3, 3, 3>` 原子，配合 `tile_to_shape` 构造全书 `128×128×64` TN GEMM 的 3 级流水（`bP = _3{}`）共享内存布局 `sA_layout` 与 `sB_layout`。

---

## 2. 前置知识

本章直接复用以下既有笔记中的核心直觉，不重复基础铺垫：

- **1D 函数等价与 `composition` / `complement` 直觉**：见 [[notebook/cute_dsl/01_layout_algebra#2.1 Composition（复合）|CuTe DSL 01 §2.1 Composition]]、[[notebook/cute_dsl/01_layout_algebra#2.3 Complement（补）|§2.3 Complement]] 与 [[notebook/cute_dsl/01_layout_algebra#3. Layout 等价：CuTe 最深刻的概念|§3 Layout 等价]]。
- **32-Bank × 4-Byte 共享内存物理模型**：见 [[notebook/bank_conflict_learning|Shared Memory Bank Conflict 学习笔记 §1–§2]]（`bank_id = (byte_address / 4) % 32`）。
- **第 1 章避坑复盘**：留意 [[notebook/cute_cpp/01_static_integers_and_layout#10.3 与预期差异（供后续章节避坑）|第 1 章 §10.3 与预期差异]] 中指出的静态 `_1` 零步长折叠（`stride.hpp:316-320`）——本章 `tile_to_shape` 输出的 `((_8,_8),_1):((_1,_64),_0)` 与 `(_1,_3):(_0,_8192)` 中出现的 `_0` 步长正是同一机制的产物。

在 DSL 阶段，你已经做过 `complement` / `append` 的 Host 演练，并在 FlashAttention 实验中记录了 DSL 侧 `Swizzle` 的对齐与挂载约束：

> [!note] 我的实验
> - `notebook/cute_dsl/layout.ipynb`（Cell `79c77654` 实跑输出）：
>   ```text
>   (4):(1)
>   8:4
>   (4,8):(1,4)
>   ```
> - `notebook/cute_dsl/flash_opt.html:673-674`（已实测 · 规则 `#D` / `#E`）：
>   - `#D 对齐`：`ldmatrix/cp.async 访问的 smem 必须 byte_alignment=16`
>   - `#E 挂载点`：`swizzle 只在 allocate 传入；转置视图用裸 identity layout 再造，组合进 layout 会 MLIRError`

过渡到 CuTe C++ 后，由于没有运行期 `SmemAllocator` 与 MLIR lowering 限制，`Swizzle<B, M, S>{}` 直接作为函数对象与任意 `Layout` 做 `composition(Swizzle<B,M,S>{}, layout)`，产出编译期零开销的 `ComposedLayout` 对象。

---

## 3. 核心概念

### 3.1 `coalesce`、`composition`（1D vs 按模态）与 `complement`

#### 1. `coalesce`：不改变 1D 函数语义的模态化简（[本地 Host 验证]）

`coalesce(layout)`（`include/cute/layout.hpp:867-874`、`media/docs/cpp/cute/02_layout_algebra.md:13-51`）把布局先展平（`depth <= 1`），再从右向左按四条规则合并相邻模态 `s0:d0 ++ s1:d1`：
1. 忽略**静态长度 `_1`** 的模态（`s0:d0 ++ _1:d1 => s0:d0`，`_1:d0 ++ s1:d1 => s1:d1`）；
2. 若后一模态步长恰好等于前一模态的 `shape * stride`（`d1 == s0 * d0`）且动静态属性兼容，则合并为 `(s0 * s1) : d0`；
3. 否则保持 `(s0, s1) : (d0, d1)`。

若希望**保留顶层秩**（例如保持二维矩阵形状，只化简每个顶层模态内部），使用 2 参数按模态重载 `coalesce(layout, Step<_1, _1>{})`（`layout.hpp:880-890`、`02_layout_algebra.md:52-74`）：`Step` 中的整数值本身不参与计算，仅作为“递归终止叶子标记”告诉 CuTe 在哪一层调用 1D `coalesce`。
- *实测对照*（`ch02_algebra_and_smem_swizzle.cu:69-77`）：对 `raw = (_2, (_1, _6)) : (_1, (_6, _2))`，`coalesce(raw)` 输出 `_12:_1`（`depth=0`），而 `coalesce(raw, Step<_1, _1>{})` 先把 mode-1 `(_1,_6):(_6,_2)` 化简为 `_6:_2`，保留二维结构输出 `(_2, _6) : (_1, _2)`。

#### 2. `composition(A, B)`：最易踩坑的求值顺序与 `Tiler` 分派（[本地 Host 验证]）

函数复合 $R = A \circ B$ 定义为：**对 $B$ 定义域内的任意坐标 $c$，恒有 $R(c) = A(B(c))$，且 $R$ 的形状与 $B$ 兼容（`compatible(B, R)`）**（`02_layout_algebra.md:84-124`、`include/cute/layout.hpp:1136-1161`）。

从 DSL 过渡到 C++ 时，**第一高频易错点**是分不清“`B` 是单个 `Layout`”与“`B` 是 `Tiler`（`Tile<...>` 或 `Shape<...>`）”这两种完全不同的分派语义（`02_layout_algebra.md:286-336`）：

- **分支 ①：`B` 是单个 `Layout`（1D 反字典序函数复合，`layout.hpp:1136-1141`）**
  - CuTe **无视 `A` 的二维几何行列概念**，一律把 $B(c)$ 算出的整数偏移当作 **`A` 的 1D 反字典序逻辑下标**喂给 `A`！
  - **具体数值手算**：设 `A = (_8, _8) : (_8, _1)`（`8×8` 行主序矩阵），`B = (_2, _4) : (_4, _1)`（`2×4` 行主序 Layout）。很多人直觉以为 `composition(A, B)` 会切出 `A` 左上角的 `2×4` 子矩阵——**大错特错**！
    1. 利用左分配律将 $B = (\_2:\_4,\; \_4:\_1)$ 拆成两个 1D 子模态分别与 $A$ 复合：$R = (A \circ (\_2:\_4),\; A \circ (\_4:\_1))$（`02_layout_algebra.md:130-133`）。
    2. 算第 0 模态 $A \circ (\_2:\_4)$：先从左向右把步长 $d=4$ 从 `A` 的形状 `(8, 8)` 中除掉：$(8/4, 8):(8\times 4, 1) = (2, 8):(32, 1)$；再从左保留前 $s=2$ 个元素 `% 2` $\implies$ `2 : 32`。
    3. 算第 1 模态 $A \circ (\_4:\_1)$：步长 $d=1$ 除后不变 `(8, 8):(8, 1)`；保留前 $s=4$ 个元素 `% 4` $\implies$ `4 : 8`。
    4. 拼接得 $R = (\_2, \_4) : (\_32, \_8)$！验证：$B(1, 0) = 4$，而 $A$ 的第 4 个**反字典序**元素是坐标 $(4, 0)$（第 4 行第 0 列，物理偏移 $4 \times 8 = 32$），与 $R(1, 0) = 32$ 完全吻合——它采出的 8 个元素 `{0, 32, 8, 40, 16, 48, 24, 56}` 全挤在 `A` 的第 0 列！
  - **动静态整除检查细节**：在静态类型下，`layout.hpp:1076-1078,1100-1102` 会用 `CUTE_STATIC_ASSERT_V` 编译期检查步长整除条件与形状整除条件；而在动态 `int` 下，CuTe 无法在编译期消去尺寸为 `1` 的残余模态（例如官方 `02_layout_algebra.md:260-284` 中静态复合输出 `(_5,(_2,_2)):(_16,(_80,_4))`，同数值动态复合输出 `((5,1),(2,2)):((16,4),(80,4))`）。
- **分支 ②：`B` 是 `Tiler`（`make_tile(...)` 或 `make_shape(...)` 按模态复合，`layout.hpp:1146-1161`）**
  - 当第二个参数是 `cute::tuple`（如 `make_tile(Layout<_2,_1>{}, Layout<_4,_1>{})` 或简写 `make_tile(_2{}, _4{})`）时，`composition` 按顶层模态一一配对：`(composition(layout<0>(A), get<0>(T)), composition(layout<1>(A), get<1>(T)))`。
  - 对上述 `A = (_8, _8) : (_8, _1)` 传入 `make_tile(Layout<_2,_1>{}, Layout<_4,_1>{})`，mode-0 得 `_2:_8`，mode-1 得 `_4:_1`，结果才是真正切出左上角 `2×4` 子矩阵的 `(_2, _4) : (_8, _1)`！

#### 3. `complement(A, cotarget)`：补齐未被触及的“余项轨迹”（[本地 Host 验证]）

给定单射布局 $A$ 与上界 `cotarget`（整数或 `Shape`），`complement(A, cotarget)`（`include/cute/layout.hpp:1274-1287`、`02_layout_algebra.md:338-380`）求出唯一满足**步长正且严格递增**、与 $A$ 值域不相交（除 0 原点外）的补布局 $A^*$，使拼接布局 `(A, A*)` 填满 $A$ 内部的跨步空洞并重复铺满 `size(cotarget)`。
- *手算*：`complement(Layout<_4, _2>{}, _24{})` —— `4:2` 覆盖 `{0, 2, 4, 6}`（跨度 8，中间漏掉奇数位 `+1`）：先用 `_2:_1` 填补奇偶空洞使单块紧凑覆盖 `0..7`，再用 `_3:_8` 跨 8 重复 3 次覆盖 `0..23`，实测输出 `(_2, _3) : (_1, _8)`。

---

### 3.2 四种 Divide（切分）的括号结构与模态重组（[本地 Host 验证]）

有了 `composition` 和 `complement`，1D 逻辑切分仅用一行代数式定义（`include/cute/layout.hpp:1599-1603`、`02_layout_algebra.md:391-402`）：
$$A \oslash B := A \circ (B,\; B^*), \quad \text{其中 } B^* = \text{complement}(B, \text{shape}(\text{coalesce}(A)))$$
当第二个参数传入多维 `Tiler = <TileM, TileN>` 作用于多维布局 `(M, N, L, ...)` 时，`logical_divide` 先对前两维各自切出 `(Tile, Rest)`，随后三种便捷变体仅对结果模态做括号重排（`layout.hpp:1608-1683`、`02_layout_algebra.md:445-453`）。

以三维布局 `L3 = (_8, _16, _3) : (_16, _1, _128)` 与二维分块器 `T2 = make_tile(_2{}, _4{})` 为例，本地实测 `print` 输出对比如下（**[本地 Host 验证]**，`ch02_algebra_and_smem_swizzle.cu:92-108`）：

| 函数 | 抽象模态结构（`Tiler = <TileM, TileN>`） | `L3` 实测 `print` 输出（`Shape : Stride`） | `rank` | `depth` | 典型用途 |
|---|---|---|---|---|---|
| `logical_divide(L3, T2)` | `((TileM, RestM), (TileN, RestN), L)` | `((_2,_4),(_4,_4),_3):((_16,_32),(_1,_4),_128)` | `3` | `2` | 保持原顶层轴物理含义不变（mode-0 仍是 M 轴，mode-1 仍是 N 轴） |
| **`zipped_divide(L3, T2)`** | **`((TileM, TileN), (RestM, RestN, L))`** | **`((_2,_4),(_4,_4,_3)):((_16,_1),(_32,_4,_128))`** | **`2`** | **`2`** | **最核心变体**：顶层固定聚为 `rank == 2` 的 `((块内坐标), (块间编号))`，是第 3 章 `local_tile` / `local_partition` 的直接底座 |
| `tiled_divide(L3, T2)` | `((TileM, TileN), RestM, RestN, L)` | `((_2,_4),_4,_4,_3):((_16,_1),_32,_4,_128)` | `4` | `2` | 块内保持打包为 `mode-0`，但把块间坐标 `RestM, RestN, L` 摊平到顶层方便按 `( _, m_blk, n_blk, l )` 索引（`ThrCopy::partition_S/D` 常用形态） |
| `flat_divide(L3, T2)` | `(TileM, TileN, RestM, RestN, L)` | `(_2,_4,_4,_4,_3):(_16,_1,_32,_4,_128)` | `5` | `1` | 块内与块间全部摊平为一层扁平元组 |

> **必记恒等式**（`02_layout_algebra.md:470-473`）：对 `zd = zipped_divide(A, B)`，其第 0 模态 `layout<0>(zd)` 永远等于单个块的布局 `composition(A, B)`；对张量固定第 0 模态为 `_`、在第 1 模态传入块坐标 `(blk_m, blk_n, l)`，就能直接切出该块！

---

### 3.3 Product 家族（`blocked_product` vs `raked_product`）与 `tile_to_shape`（[本地 Host 验证]）

如果说 `Divide` 是“从大布局里切小块”，那么 `Product` 就是“拿小原子 `Atom` 按排布器 `Thr/Tiler` 复制拼成大布局”。1D 逻辑乘积定义为（`include/cute/layout.hpp:1693-1697`、`02_layout_algebra.md:490-500`）：
$$A \otimes B := (A,\; A^* \circ B)$$
在二维及更高维场景下，最关键的是两个**秩敏感（rank-sensitive）**乘积——它们的底层前两步完全相同，唯一区别在最后一步 `zip` 的先后次序（`include/cute/layout.hpp:1774-1800`、`02_layout_algebra.md:545-569`）：

```cpp
// include/cute/layout.hpp:1779-1781 vs :1797-1799
auto result = logical_product(append<R>(block), append<R>(tiler));
// blocked_product: 先排 block(原子内坐标)，后排 tiler(副本编号) -> 副本内部物理连续成块
return zip(get<0>(result), get<1>(result));
// raked_product  : 先排 tiler(副本编号)，后排 block(原子内坐标) -> 多个副本像耙子一样交错穿插
return zip(get<1>(result), get<0>(result));
```

看 `ch02_algebra_and_smem_swizzle.cu:111-119` 中用行主序小块 `Atom = (_2,_2):(_2,_1)`（元素 `0..3`）与 `2×3` 线程网格 `Thr = (_2,_3):(_3,_1)`（6 个副本）实测打出的 `print_layout` 对比（**[本地 Host 验证]**）：

- **`blocked_product(Atom, Thr)` = `((_2,_2),(_2,_3)):((_2,_12),(_1,_4))`**：
  左上角 `2×2` 子块的值是 `0, 1 / 2, 3`（第 0 号副本独占一块），紧邻右侧 `2×2` 是 `4, 5 / 6, 7`（第 1 号副本独占一块）——**适合把一个 SMEM Swizzle 原子无变形地平铺成更大的 SMEM 缓冲区**。
- **`raked_product(Atom, Thr)` = `((_2,_2),(_3,_2)):((_12,_2),(_4,_1))`**：
  第 0 行从左到右依次是 `0, 4, 8, 1, 5, 9`！若 `0..3`、`4..7`、`8..11` 分别代表线程 `T0, T1, T2` 各自负责的 4 个值，在 `raked_product` 下同一时刻 `T0, T1, T2` 访问的恰好是矩阵第 0 行相邻列 `(0,0), (0,1), (0,2)`，从而实现跨线程合并访存（Coalesced Access）——这正是第 4 章 `make_tiled_copy` 排列线程与值的数学底层！

#### `tile_to_shape(block, trg_shape, ord_shape = LayoutLeft{})`

在实际写 GEMM 时，我们通常已经知道单个 SMEM Swizzle 原子是 `8×64`，也知道整个 3 级流水 SMEM 目标尺寸是 `(bM, bK, bP) = (_128, _64, _3)`。与其手除“M 维要复制 16 次、K 维复制 1 次、P 维复制 3 次”再调 `blocked_product`，不如直接调 `tile_to_shape(swizzle_atom, make_shape(bM, bK, bP))`（`include/cute/layout.hpp:1818-1839`、`include/cute/layout_composed.hpp:548-553`）：
- 它自动补齐维度、用 `ceil_div(target_shape, block_shape)` 算出重复次数 `(_16, _1, _3)`，并按 `ord_shape`（默认 `LayoutLeft`，即先沿 M 铺满 128 行、再沿 K、最后沿流水 Stage `bP` 铺 3 层）调用 `blocked_product`！
- **与 Python DSL 的跨语言差异提示**：CUTLASS `v4.9.0` `README.md:128` 记录了 Python DSL extension compiler 的一处已知问题——设备端 `tile_to_shape` 在遇到 `shape == 1` 时可能误将动态 stride 折叠为 `0`；而在 CuTe C++ 中，如第 1 章核实的 `stride.hpp:316-320` 所示，只有**编译期静态 `_1`** 才会安全地将步长置为静态 `_0`，动态 `int{1}` 绝不会被错误折叠。

---

### 3.4 `Swizzle<B, M, S>`、`ComposedLayout` 与双访问模式 Bank 严格核验

#### 1. `Swizzle<BBits, MBase, SShift>` 三个参数的精确位域含义

打开 `include/cute/swizzle.hpp:43-79`，官方注释与掩码定义为：

```text
0bxxxxxxxxxxxxxxxYYYxxxxxxxZZZxxxx
                              ^--^  MBase (M): 最低 M 位保持不变（2^M 个连续元素不被打乱）
                 ^-^       ^-^      BBits (B): 参与异或的两个位段各自的位宽（共 2^B 种置换）
                   ^---------^      SShift(S): YYY 掩码相对于 ZZZ 掩码的移位距离（要求 abs(S) >= B）
```

源码第 `66-78` 行（当常见的 `S > 0` 时）：
- `bit_msk = (1 << B) - 1`
- **`zzz_msk = bit_msk << M`** $\implies$ **低位目标区为第 `[M, M + B)` 位**；
- **`yyy_msk = bit_msk << (M + S)`** $\implies$ **高位源区为第 `[M + S, M + S + B)` 位**（注意起点是 **`M + S`**，**绝不是 `S`**！`static_assert(abs(S) >= B)` 保证了 `YYY` 与 `ZZZ` 绝不重叠）；
- `apply(offset)` 执行 `offset ^ ((offset & yyy_msk) >> S)`，即把高位的 `YYY` 右移异或到低位的 `ZZZ` 上（`:78`）。因为 `YYY` 自身未被修改，再调一次完全相同的 `Swizzle` 就会还原（对合双射 $f(f(x)) = x$）。

> **为什么 `half_t` 布局写 `Swizzle<3, 3, 3>`，而有些 TMA / 字节级资料写 `Swizzle<3, 4, 3>`？**
> 因为 `Swizzle` 作用在**它所复合的 `Layout` 输出的整数偏移单位**上！
> - 在 `sgemm_sm80.cu:358` 中，底层 `Layout` 描述的是 **`half_t`（2 Bytes）元素偏移**：为了保住 128-bit（16 Bytes = **8 个 `half_t`** = $2^3$ 个元素）连续向量不被拆散，最低不变位数为 $M = 3$；32 个 4B Bank 一行共 $128\text{ Bytes} = 64\text{ 个 } \text{half\_t} = 2^6$，要对 `8` 个 16B 向量组做全排列需 $B = 3$，高位行索引从第 $6 = M + S$ 位开始故 $S = 3$ $\implies$ **`Swizzle<3, 3, 3>`**。
> - 当第 5B 章 TMA 生成硬件描述符时，CuTe 内部会把布局按字节 `downcast<2>` 转换为 `uint8_t`（1 Byte）字节偏移，此时 16 Bytes = $2^4$ Bytes，$M$ 自动加 1 变成 **`Swizzle<3, 4, 3>`**（对应 `include/cute/atom/copy_traits_sm90_tma_swizzle.hpp:50-52,81-84` 中的 `M == 4, B == 3 => SmemSwizzleBits::B128`）！两者在物理内存上是**完全同一种 128B Swizzle**。

#### 2. `ComposedLayout` 的类型特征

调用 `composition(Swizzle<3,3,3>{}, base_layout)`（`include/cute/swizzle_layout.hpp:321-325`）返回的是 `ComposedLayout<Swizzle<3,3,3>, Int<0>, BaseLayout>`（`include/cute/layout_composed.hpp:54`）：
- 求值时计算 `swizzle(offset + layout_b(coord))`（`layout_composed.hpp:118`）；
- `shape()`、`size()`、`cosize()`、`rank()` 全部透传给 `layout_b()`（`:232-277`）；
- **没有线性步长**：`stride(composed_layout)` 被显式声明为 **`= delete`**（`:102,241`）！一旦对 Swizzled SMEM 布局调 `stride(sA)` 会直接编译报错；
- `max_common_vector` 被自动封顶在 `Int<(1 << M)>{}`（`swizzle_layout.hpp:513`），向后续 `TiledCopy` 静态保证最多按 $2^M = 8$ 个 `half_t`（128-bit）向量化。

#### 3. Bank 号计算公式 `(offset * 2 / 4) % 32` 的完整推导

在编写任何 Bank 检查代码前，先从硬件第一性原理严格推导元素偏移 `offset` 到 Bank 号的映射（假设 SMEM 起始基地址至少按 128 Bytes 对齐，元素类型为 `half_t`）：

1. **元素偏移 $\to$ 字节地址**：`layout(r, c)` 返回的是以 `half_t` 为单位的线性元素下标 `offset`（非负整数）。每个 `half_t` 占 $\text{sizeof}(\text{half\_t}) = 2\text{ Bytes}$，故相对基地址的字节偏移为：
   $$\text{byte\_addr} = \text{offset} \times 2$$
2. **字节地址 $\to$ 32-bit 字地址（4-Byte Word Index）**：NVIDIA GPU Shared Memory 包含 $32$ 个 Bank，每个 Bank 宽度固定为 $4\text{ Bytes}$（32 bits）（见 [[notebook/bank_conflict_learning|Bank Conflict 笔记 §1]]）。因此第 $\text{byte\_addr}$ 字节落在第 $\text{word\_idx}$ 个 4 字节槽位中：
   $$\text{word\_idx} = \left\lfloor \frac{\text{byte\_addr}}{4} \right\rfloor = \left\lfloor \frac{\text{offset} \times 2}{4} \right\rfloor$$
   （这也说明相邻两个 `half_t`——即偶数 `offset = 2k` 与奇数 `offset = 2k + 1`——落在同一个 4-Byte Bank 字内。）
3. **字地址 $\to$ Bank 编号 `[0, 31]`**：32 个 Bank 循环交错映射：
   $$\text{bank\_id} = \text{word\_idx} \bmod 32 = \left\lfloor \frac{\text{offset} \times 2}{4} \right\rfloor \bmod 32$$
   在 C++ 非负 `int` 运算中，`*` 与 `/` 左结合，`offset * 2 / 4` 先算 `offset * 2` 再做整除 `/ 4`，故直接写作 **`(offset * 2 / 4) % 32`**（二进制视角下等价于取 `offset` 的第 `[1, 5]` 位 `(offset >> 1) & 31`）。
4. **从单元素推广到 128-bit（16-Byte）向量事务**：一条 `ldmatrix` 或 `cp.async.cg`（16B）每个线程一次读/写连续 **8 个 `half_t`（`offset + 0 .. offset + 7`，共 16 Bytes）**，恰好覆盖 **4 个连续的 4-Byte Bank**：
   $$\text{BankGroup}(\text{base\_offset}) = \left\{ \left(\frac{(\text{base\_offset} + 2w) \times 2}{4}\right) \bmod 32 \;\middle|\; w = 0, 1, 2, 3 \right\}$$
   一个 128-Byte SMEM wavefront 由 **8 个线程 × 每线程 16 Bytes（4 个 Bank）= 32 个 Bank 访问**组成：若这 32 次访问恰好覆盖 `0..31` 各 1 次，则为 **1-way（零冲突）**；若有 $K$ 个线程落入同一组 4-Bank，则产生 **$K$-way Bank Conflict**。

#### 4. 为什么必须同时检验两种访问模式？（[本地 Host 验证]）

在 GEMM 主循环中，同一块 `8×64`（`half_t`）SMEM Tile 会经历**写入**和**读取**两种截然不同的硬件 wavefront 访问模式，**不同访问模式的结论绝不能混用**：

- **访问模式 A（S2R `ldmatrix.m8n8.x4.b16` 8 行同列块读取）**：读取一个 `8×8` 子矩阵时，8 个线程（`r = 0..7`）同时读取**同一列块 `c_vec`**（列 `8*c_vec .. 8*c_vec + 7`）在不同行上的 16B 向量。
- **访问模式 B（G2S `cp.async` 128-bit 同行 8 线程向量写入）**：如 `sgemm_sm80.cu:368-370` 中 `ThrLayout = (16, 8):(8, 1)`、`ValLayout = (1, 8)`，同一行 `r` 上的 8 个连续线程（`c_vec = 0..7`）组成一个 128B wavefront，同时写入该行的全部 64 个 `half_t`。

在 `ch02_algebra_and_smem_swizzle.cu:128-175` 中，我们对**三种候选 `8×64` 布局**同时运行模式 A 与模式 B 检测，得到了一组极具启发性的实测结果（**[本地 Host 验证]**）：

| 候选 `8×64` FP16 布局 | 元素偏移位结构（`row`, `k_tile = col/8`, `k_in = col%8`） | 模式 A（S2R `ldmatrix` 8行同列 16B 读） | 模式 B（G2S `cp.async` 同行8线程 16B 写） | 结论 |
|---|---|---|---|---|
| ① 未 Swizzle 平铺行主序 `(_8, _64) : (_64, _1)` | `(row << 6) \| (k_tile << 3) \| k_in`（bits `[3,6)` 仅为 `k_tile`） | **8-way 冲突**（跨行步长 `64×2B=128B`，8 行全撞同一组 4-Bank） | **1-way 无冲突** | S2R 严重冲突 |
| ② 未 Swizzle 分块基布局 `(_8, (_8, _8)) : (_8, (_1, _64))` | `(k_tile << 6) \| (row << 3) \| k_in`（bits `[3,6)` 仅为 `row`） | **1-way 无冲突**（8 行天然错开 16B=4 Banks！） | **8-way 冲突**（同行跨 `k_tile` 步长 `64×2B=128B`，全撞同一组 4-Bank！） | **若只测 `ldmatrix` 会误判它无冲突，实则把 8-way 冲突转嫁给了 G2S！** |
| ③ **`sgemm_sm80` 复合原子 `Swizzle<3,3,3> o (_8,(_8,_8)):(_8,(_1,_64))`** | `(k_tile << 6) \| ((row ^ k_tile) << 3) \| k_in`（bits `[3,6)` 为 **`row ^ k_tile`**） | **1-way 无冲突**（固定 `k_tile` 遍历 `row`，`row ^ k_tile` 遍历 `0..7`） | **1-way 无冲突**（固定 `row` 遍历 `k_tile`，`row ^ k_tile` 同样遍历 `0..7`） | **G2S 写与 S2R 读双侧同时零冲突！** |

---

## 4. 最小示例

完整可编译源码见 `src/cute_cpp/ch2/ch02_algebra_and_smem_swizzle.cu`（全部达到 **[本地 Host 验证]**；其中第 4 节 SMEM 构造改编自 CUTLASS `v4.9.0` `examples/cute/tutorial/sgemm_sm80.cu:350-364`）：

```cpp
// 文件：src/cute_cpp/ch2/ch02_algebra_and_smem_swizzle.cu（核心节选，完整版含双模式 Bank 检查函数）
#include <cute/tensor.hpp>
#include <cstdio>
#include <cassert>

using namespace cute;

int main() {
  // 1. Composition 易错对比：1D 反字典序复合 vs make_tile 按模态复合
  auto mat_8x8   = make_layout(make_shape(_8{}, _8{}), make_stride(_8{}, _1{}));
  auto rhs_1d    = make_layout(make_shape(_2{}, _4{}), make_stride(_4{}, _1{}));
  auto comp_1d   = composition(mat_8x8, rhs_1d);                          // (_2,_4):(_32,_8)
  auto comp_tile = composition(mat_8x8, make_tile(Layout<_2,_1>{}, Layout<_4,_1>{})); // (_2,_4):(_8,_1)

  // 2. 四种 Divide 括号结构对比
  auto L3 = make_layout(make_shape(_8{}, _16{}, _3{}), make_stride(_16{}, _1{}, _128{}));
  auto T2 = make_tile(_2{}, _4{});
  auto d_logical = logical_divide(L3, T2); // ((_2,_4),(_4,_4),_3)
  auto d_zipped  = zipped_divide(L3, T2);  // ((_2,_4),(_4,_4,_3))
  auto d_tiled   = tiled_divide(L3, T2);   // ((_2,_4),_4,_4,_3)
  auto d_flat    = flat_divide(L3, T2);    // (_2,_4,_4,_4,_3)

  // 3. 贯穿 GEMM：Swizzle<3,3,3> + tile_to_shape 构造 3 级流水 SMEM 布局
  // 改编自 CUTLASS v4.9.0 examples/cute/tutorial/sgemm_sm80.cu:350-364
  auto bM = Int<128>{};
  auto bN = Int<128>{};
  auto bK = Int< 64>{};
  auto bP = Int<  3>{};

  auto unswizzled_base = Layout<Shape <_8, Shape <_8, _8>>,
                                Stride<_8, Stride<_1, _64>>>{};
  auto swizzle_atom    = composition(Swizzle<3, 3, 3>{}, unswizzled_base);

  auto sA_layout = tile_to_shape(swizzle_atom, make_shape(bM, bK, bP));
  auto sB_layout = tile_to_shape(swizzle_atom, make_shape(bN, bK, bP));

  CUTE_STATIC_ASSERT_V(rank(sA_layout) == _3{});
  CUTE_STATIC_ASSERT_V(cosize(sA_layout) == Int<128 * 64 * 3>{}); // 24576 half_t = 49152 Bytes
  return 0;
}
```

---

## 5. 逐行解读

- **第 18–42 行 & 第 49–65 行（完整源码中的两个 Bank 检查器，[本地 Host 验证]）**：
  - `check_ldmatrix_wavefront_max_way` 显式编码模式 A 假设：对固定列块 `c_vec`，先用 `assert(int(layout(r, c_vec * 8 + j)) == base_offset + j)` 验证 8 个 `half_t`（16B）在物理偏移上严格连续且 16B 对齐（`base_offset % 8 == 0`），再累计 8 行 × 4 个 4B Bank 的命中次数。
  - `check_g2s_row_wavefront_max_way` 显式编码模式 B 假设：对固定行 `r`，遍历同行 8 个线程 `c_vec = 0..7` 写入的 8 个 16B 向量，统计 32 个 Bank 的最大冲突路数 `max_way`。
- **第 80–86 行（`comp_1d` vs `comp_tile`）**：实测打印 `comp_1d = (_2,_4):(_32,_8)`、`comp_tile = (_2,_4):(_8,_1)`，用两行代码把“传 `Layout` 走 1D 反字典序复合，传 `make_tile` 走按模态复合”钉死。
- **第 129–139 行（贯穿 GEMM 的 `sA_layout` / `sB_layout`）**：
  - `swizzle_atom` 打印为 `Sw<3,3,3> o _0 o (_8,(_8,_8)):(_8,(_1,_64))`（`ComposedLayout` 的三段打印格式 `LayoutA o Offset o LayoutB`，见 `include/cute/layout_composed.hpp:648-651`）。
  - `sA_layout` 打印为 `Sw<3,3,3> o _0 o ((_8,_16),((_8,_8),_1),(_1,_3)):((_8,_512),((_1,_64),_0),(_0,_8192))`：M 维 `8` 被复制 `16` 次到 `128`（步长 `512`），K 维 `(8,8)=64` 复制 `1` 次（静态 `_1` 步长优化为 `_0`），Stage 维复制 `3` 次（每级 Stage 跨 `128×64 = 8192` 个 `half_t` = `16 KiB`）。
  - 单张 `sA_layout` 的 `cosize` 为 `24576` 个 `half_t`（`49152` Bytes = `48 KiB`），`sA + sB` 合计 `96 KiB`——这恰好小于 `sm120`（RTX 5070 Ti）单 Block 最大可选动态共享内存上限 **`99 KiB`（`101376` Bytes）**（将在第 3 章突破默认 48 KiB 限制实机分配）！

---

## 6. 与 DSL 的对照

以下条目取自并核对更新自 [[03_dsl_cpp_mapping]] §2.1（所有 C++ 签名均在 `$CUTLASS_ROOT/include/cute/` 核实）：

| 概念 | CuTe DSL (Python) 写法 | CuTe C++ (`cute::`) 写法 | 语义差异与迁移要点 | 依据（`v4.9.0`） |
|---|---|---|---|---|
| 合并化简（1D / 按模态） | `cute.coalesce(L)` / `cute.coalesce(L, target_profile=...)` | `coalesce(L)` / `coalesce(L, Step<_1, _1>{})` | C++ 按模态合并的第 2 参数传 `IntTuple`（常用 `Step<_1,_1>{}` 标记保留顶层两模态） | `media/docs/cpp/cute/02_layout_algebra.md:25,59`；`include/cute/layout.hpp:867,880` |
| 函数复合（1D vs 按模态） | `cute.composition(A, B)`（按模态传 Python `tuple` 如 `(t0, t1)`） | 1D：`composition(A, B_layout)`；按模态：`composition(A, make_tile(t0, t1))` | **关键陷阱**：C++ 若第 2 参数传单个 `Layout`，一律把 `A` 当 1D 反字典序向量索引；按模态切块必须用 `make_tile`（或 `Shape`）包装 | `media/docs/cpp/cute/02_layout_algebra.md:123,290-336`；`include/cute/layout.hpp:1136,1146` |
| 补布局 | `cute.complement(A, cotarget)` | `complement(A, cotarget)`（另有单参 `complement(A)`） | 数学定义一致；`cotarget` 传静态整数（如 `_24{}`）或含静态因子的 `Shape` 可最大限度保留静态步长类型 | `media/docs/cpp/cute/02_layout_algebra.md:353-361`；`include/cute/layout.hpp:1274,1283` |
| 四种 Divide | `cute.logical_divide` / `zipped_divide` / `tiled_divide` / `flat_divide` | 同名函数位于 `cute::`：`zipped_divide(L, make_tile(_2{}, _4{}))` 等 | 括号结构完全一致；`zipped_divide` 恒返回 `rank == 2` 的 `((Tile...), (Rest...))` | `media/docs/cpp/cute/02_layout_algebra.md:445-453`；`include/cute/layout.hpp:1599-1683` |
| Product 与 `tile_to_shape` | `cute.logical_product` / `blocked_product` / `raked_product` / `tile_to_shape` | `blocked_product(atom, thr)`、`raked_product(atom, thr)`、`tile_to_shape(atom, trg_shape, ord)` | 注意 `v4.9.0` DSL extension compiler 已知 bug：设备端 `tile_to_shape` 在 `shape==1` 时可能误将动态 stride 折叠为 0，C++ 无此问题 | `media/docs/cpp/cute/02_layout_algebra.md:545-583`；`include/cute/layout.hpp:1774-1839`；`README.md:128` |
| Swizzle 构造与复合 | `swz = cute.make_swizzle(B, M, S)` + `SmemAllocator(..., swizzle=swz)`（或 `cute.composition`） | `Swizzle<B, M, S>{}` + `composition(Swizzle<B, M, S>{}, layout)`（掩码反推用 `make_swizzle<Y_mask, Z_mask>()`） | **API 纠正**：C++ **没有** 3 参数 `make_swizzle<B,M,S>()`（`swizzle.hpp:103` 的 `make_swizzle<Y,Z>()` 接收两个 `uint32_t` 位掩码！），直接写 `Swizzle<B, M, S>{}`；产出 `ComposedLayout` 不支持 `stride()` | `include/cute/swizzle.hpp:55,103-117`；`include/cute/swizzle_layout.hpp:321`；`include/cute/layout_composed.hpp:102` |

---

## 7. 常见坑

1. **想切 2D 子块却给 `composition(A, B)` 传了单个 2D `Layout`**：`composition(mat_8x8, Layout<Shape<_2,_4>, Stride<_4,_1>>{})` 走的是 1D 反字典序复合，结果 `(_2,_4):(_32,_8)` 采样在第 0 列！按行、列分别切分必须传 `Tiler`：`composition(mat_8x8, make_tile(_2{}, _4{}))`（或直接用 `zipped_divide` / 第 3 章的 `local_tile`）。
2. **搞混 `logical_divide` 与 `zipped_divide` 的模态下标**：`logical_divide(L, make_tile(bM, bN))` 的第 0 模态是 `(TileM, RestM)`（整条 M 轴），第 1 模态是 `(TileN, RestN)`；只有 **`zipped_divide`** 才把所有块内维度聚到第 0 模态 `(TileM, TileN)`、把所有块编号聚到第 1 模态 `(RestM, RestN, ...)`。
3. **误记 `Swizzle<B, M, S>` 的高位区间为 `[S, S+B)`，或混用元素级 `<3,3,3>` 与字节级 `<3,4,3>`**：
   - `S > 0` 时，低位目标区是 `[M, M+B)`，高位源区是 **`[M+S, M+S+B)`**（`include/cute/swizzle.hpp:67-68`）。若写成 `[S, S+B)`，在 `Swizzle<3,3,3>` 下两个区间都会变成 `[3, 6)`，自己异或自己恒为 0！
   - `Swizzle` 复合在 `half_t`（2B）布局上写 `Swizzle<3,3,3>`（$2^3 \times 2\text{B} = 16\text{B}$），复合在 `float`（4B）布局上写 `Swizzle<3,2,3>`（$2^2 \times 4\text{B} = 16\text{B}$），换算到字节地址 / TMA 描述符内部才是 `Swizzle<3,4,3>`（$2^4 \times 1\text{B} = 16\text{B}$）。
4. **对 Swizzled 布局调用 `stride(sA_layout)`**：`ComposedLayout` 显式删除了 `stride()`（`include/cute/layout_composed.hpp:102,241`），因为异或地址映射不是仿射线性函数。需要查询总跨度分配共享内存数组时，应调用 `cosize(sA_layout)`（或编译期常量 `cosize_v<decltype(sA_layout)>`）。
5. **只检查单一访问模式就宣布“SMEM 无 Bank Conflict”**：如 §3.4 表所示，未 Swizzle 的 `(_8, (_8, _8)) : (_8, (_1, _64))` 在 `ldmatrix` 8 行同列读取下是完美的 `1-way`，但在 `cp.async` 同行 8 线程写入下却是 **8-way 冲突**！验证 SMEM 布局必须同时覆盖写入侧（G2S）与读取侧（S2R）的实际硬件 wavefront。

---

## 8. 练习（附答案）

配套完整可运行源码见 `src/cute_cpp/ch2/ch02_exercises.cu`（全部达到 **[本地 Host 验证]**）。

### 练习 1：`blocked_product` vs `raked_product` 可视化（[本地 Host 验证]）

- **题目**：对默认列主序 `Atom = Layout<Shape<_2, _2>>{}` 与 `Thr = Layout<Shape<_2, _4>>{}` 分别调用 `blocked_product(Atom, Thr)` 与 `raked_product(Atom, Thr)` 并执行 `print_layout`，一句话解释为何 SIMT 跨线程合并搬运需要后者。
- **参考答案与实测输出**（见 `src/cute_cpp/ch2/ch02_exercises.cu:14-26`）：
  ```text
  1) blocked_product(Atom, Thr):
  ((_2,_2),(_2,_4)):((_1,_4),(_2,_8))
         0    1    2    3    4    5    6    7 
      +----+----+----+----+----+----+----+----+
   0  |  0 |  2 |  8 | 10 | 16 | 18 | 24 | 26 |
   1  |  1 |  3 |  9 | 11 | 17 | 19 | 25 | 27 |
   2  |  4 |  6 | 12 | 14 | 20 | 22 | 28 | 30 |
   3  |  5 |  7 | 13 | 15 | 21 | 23 | 29 | 31 |

  2) raked_product(Atom, Thr):
  ((_2,_2),(_4,_2)):((_4,_1),(_8,_2))
         0    1    2    3    4    5    6    7 
      +----+----+----+----+----+----+----+----+
   0  |  0 |  8 | 16 | 24 |  2 | 10 | 18 | 26 |
   1  |  4 | 12 | 20 | 28 |  6 | 14 | 22 | 30 |
   2  |  1 |  9 | 17 | 25 |  3 | 11 | 19 | 27 |
   3  |  5 | 13 | 21 | 29 |  7 | 15 | 23 | 31 |
  ```
  - **一句话解释**：`Thr` 共 8 个线程（编号 `T0..T7` 分别对应偏移段 `0..3, 4..7, ..., 28..31`）；`blocked_product` 让单个线程抱团独占局部 `2×2` 小块（同一拍 `T0` 读 `(0,0)`、`T1` 读 `(2,0)`、`T2` 读 `(0,2)`，地址分散），而 `raked_product` 把线程维排在内层，使同一拍连续线程 `T0, T1` 紧贴在相邻行、`T0, T2, T4, T6` 紧贴在相邻列，从而让同一指令周期内 Warp 各线程发射的访存落入连续内存扇区完成硬件合并（Coalescing）。

### 练习 2：复刻 `sgemm_sm80` 的 Swizzled SMEM 原子并检验 8 行同列 Bank 号（[本地 Host 验证]）

- **题目**：在 Host 端构造 `composition(Swizzle<3,3,3>{}, Layout<Shape<_8, Shape<_8,_8>>, Stride<_8, Stride<_1,_64>>>{})`，根据 §3.4 推导的公式 `bank = (offset * 2 / 4) % 32` 编写循环，验证任意固定列 `col ∈ [0, 64)` 下前 8 行（`row = 0..7`）的 Bank 号是否两两不冲突，并打出 8 个 16B 向量首列（`col = 0, 8, ..., 56`）的起始 Bank 分布表。
- **参考答案与实测输出**（见 `src/cute_cpp/ch2/ch02_exercises.cu:29-67`）：
  ```cpp
  auto swizzle_atom = composition(Swizzle<3, 3, 3>{},
                                  Layout<Shape <_8, Shape <_8, _8>>,
                                         Stride<_8, Stride<_1, _64>>>{});
  for (int col = 0; col < 64; ++col) {
    bool seen_bank[32] = {false};
    for (int row = 0; row < 8; ++row) {
      int offset = int(swizzle_atom(row, col));
      int bank   = (offset * 2 / 4) % 32; // 推导见 §3.4：FP16=2B, Bank宽=4B
      assert(!seen_bank[bank]);
      seen_bank[bank] = true;
    }
  }
  ```
  实测输出（全部 64 列 0 冲突；8 个 16B 向量首列的起始 Bank 构成完美的 $8\times 8$ XOR 拉丁方阵，每行、每列均恰好遍历 `{0, 4, 8, 12, 16, 20, 24, 28}` 八组互不重叠的 4-Bank）：
  ```text
  全部 64 列 (col = 0..63) 跨 8 行同列单元素 Bank 检查通过：0 冲突！

  各 16B 向量首列 (col = 0, 8, ..., 56) 的起始 Bank 号 ((offset * 2 / 4) % 32)：
  row \ col | c= 0 | c= 8 | c=16 | c=24 | c=32 | c=40 | c=48 | c=56 |
  ----------+------+------+------+------+------+------+------+------+
    row=0   |   0  |   4  |   8  |  12  |  16  |  20  |  24  |  28  |
    row=1   |   4  |   0  |  12  |   8  |  20  |  16  |  28  |  24  |
    row=2   |   8  |  12  |   0  |   4  |  24  |  28  |  16  |  20  |
    row=3   |  12  |   8  |   4  |   0  |  28  |  24  |  20  |  16  |
    row=4   |  16  |  20  |  24  |  28  |   0  |   4  |   8  |  12  |
    row=5   |  20  |  16  |  28  |  24  |   4  |   0  |  12  |   8  |
    row=6   |  24  |  28  |  16  |  20  |   8  |  12  |   0  |   4  |
    row=7   |  28  |  24  |  20  |  16  |  12  |   8  |   4  |   0  |
  ```

---

## 9. 与原笔记差异

本轮未修改 `notebook/cutlass_cute/` 与 `notebook/cute_dsl/` 下的任何现有文件。核对发现的 4 处差异与官方依据如下：

| 位置 | 原笔记说法 | 本章说法 | CUTLASS `v4.9.0` 官方依据 |
|---|---|---|---|
| `notebook/cutlass_cute/01_layout_and_tensor_cpp.md:43` | 对照表 DSL 列写为 `cute.make_layout(cute.make_shape(4,8), cute.make_stride(8,1))` | Python CuTe DSL **没有** `cute.make_stride` 函数，且 `stride` 是 keyword-only 参数：`cute.make_layout((4, 8), stride=(8, 1))`（与你自己在 `notebook/cute_dsl/01_layout_algebra.md:29-31` 的总结一致）。 | `python/CuTeDSL/cutlass/cute/core.py:3911-3962` |
| `notebook/cutlass_cute/01_layout_and_tensor_cpp.md:55-58` | `A = (8,8):(8,1); B = (2,4):(4,1); C = composition(A, B); // → 从 8×8 里按 2×4 块取左上角` | `B` 为单个 `Layout` 时走 **1D 反字典序复合**，实测 `C = (2, 4) : (32, 8)`，取出的是 `A` **第 0 列**上的 `{0, 32, 8, 40, 16, 48, 24, 56}`，**不是**左上角 `2×4` 子块；取左上角 `2×4` 需用 `make_tile` 按模态复合或令 `B` 步长为 `(8, 1)`。 | `media/docs/cpp/cute/02_layout_algebra.md:120-143,286-336`；`include/cute/layout.hpp:1136-1161`；本章 `ch02_algebra_and_smem_swizzle` 实测输出 |
| `notebook/cutlass_cute/01_layout_and_tensor_cpp.md:81` | `// Swizzle<B,M,S>：取第 M..M+B 位与第 S..S+B 位做 xor` | 当 `S > 0` 时，源码 `yyy_msk = bit_msk << (M + S)`，`zzz_msk = bit_msk << M`，实际是将**第 `[M+S, M+S+B)` 位**右移 `S` 位后异或到**第 `[M, M+B)` 位**（例如 `Swizzle<3,3,3>` 是第 `[6, 9)` 位异或第 `[3, 6)` 位，而非 `[3, 6)` 异或 `[3, 6)`）。 | `include/cute/swizzle.hpp:43-53,66-79` |
| `notebook/cute_dsl/01_layout_algebra.md:124,197` | `swizzle 的本质：把有 bank conflict 的 Layout 替换为等价的无冲突 Layout` | 需区分“**函数等价**”与“**值域双射置换**”：按同篇第 `117` 行定义，两个 Layout 等价要求对同一坐标返回同一偏移（$L_1(i) = L_2(i)$）；而 `Swizzle` 改变了行内不同列块的物理偏移（$L_{\text{swz}}(r, c) \neq L(r, c)$），与原布局**并不函数等价**，而是值域 `[0, cosize)` 上的双射置换。计算结果之所以不变，是因为 G2S 写入与 S2R 读取**共同通过同一个 `sA(m, k)` 映射寻址**。 | `include/cute/swizzle.hpp:76-79`；`include/cute/layout_composed.hpp:118` |

---

## 10. 验证记录

### 10.1 构建与运行命令（[本地 Host 验证]）

- **环境**：WSL2 Linux `6.6.87.2-microsoft-standard-WSL2`｜CUDA `13.2.51`（`/usr/local/cuda-13.2/bin/nvcc`）｜GCC `11.4.0`｜CMake `3.22.1`｜`$CUTLASS_ROOT = /home/hz/code/cpp/third_party/cutlass`（`v4.9.0`）。
- **构建与执行命令**：
  ```bash
  cmake -S /home/hz/code/cpp/src/cute_cpp/ch2 -B /home/hz/code/cpp/build/cute_cpp_ch2_sm120a
  cmake --build /home/hz/code/cpp/build/cute_cpp_ch2_sm120a --verbose
  /home/hz/code/cpp/build/cute_cpp_ch2_sm120a/ch02_algebra_and_smem_swizzle
  /home/hz/code/cpp/build/cute_cpp_ch2_sm120a/ch02_exercises
  ```
  `--verbose` 实测展开编译标志为 `-I/home/hz/code/cpp/third_party/cutlass/include -O3 -arch=sm_120a --expt-relaxed-constexpr -lineinfo -std=c++17`，两目标零警告编译通过，退出码均为 `0`。

### 10.2 本地 Host 实测关键输出（[本地 Host 验证]）

`ch02_algebra_and_smem_swizzle` 实测输出（完整输出亦收录于 `verify_logs/`）：
```text
=== 1. Coalesce、Composition (1D vs By-Mode) 与 Complement ===
raw         = (_2,(_1,_6)):(_1,(_6,_2))
coal_1d     = _12:_1
coal_bymode = (_2,_6):(_1,_2)
comp_1d   (1D colex)  = (_2,_4):(_32,_8) -> 覆盖第 0 列元素 {0,32,8,40,...}
comp_tile (make_tile) = (_2,_4):(_8,_1) -> 覆盖左上角 2x4 子块 {0..3, 8..11}
complement(4:2, _24)  = (_2,_3):(_1,_8)

=== 2. 四种 Divide 括号结构对比 (Layout=(_8,_16,_3):(_16,_1,_128), Tiler=<_2,_4>) ===
logical_divide : ((_2,_4),(_4,_4),_3):((_16,_32),(_1,_4),_128) | rank=3, depth=2
zipped_divide  : ((_2,_4),(_4,_4,_3)):((_16,_1),(_32,_4,_128)) | rank=2, depth=2
tiled_divide   : ((_2,_4),_4,_4,_3):((_16,_1),_32,_4,_128) | rank=4, depth=2
flat_divide    : (_2,_4,_4,_4,_3):(_16,_1,_32,_4,_128) | rank=5, depth=1

=== 4. 贯穿 GEMM：Swizzle<3,3,3> + tile_to_shape 构造 3D 流水 SMEM 布局 ===
swizzle_atom = Sw<3,3,3> o _0 o (_8,(_8,_8)):(_8,(_1,_64))
sA_layout    = Sw<3,3,3> o _0 o ((_8,_16),((_8,_8),_1),(_1,_3)):((_8,_512),((_1,_64),_0),(_0,_8192)) | rank=3, size=24576, cosize=24576 (FP16 bytes=49152)
sB_layout    = Sw<3,3,3> o _0 o ((_8,_16),((_8,_8),_1),(_1,_3)):((_8,_512),((_1,_64),_0),(_0,_8192))

=== 5. Swizzle<3,3,3> 双访问模式 Bank Conflict 严格核验 (FP16=2B, 32 Banks x 4B) ===
布局 1 [未 Swizzle 平铺 (_8,_64):(_64,_1)]        -> 模式A(ldmatrix 8行同列)=8-way | 模式B(cp.async 同行8向量)=1-way
布局 2 [未 Swizzle 基布局 (_8,(_8,_8)):(_8,(_1,_64))] -> 模式A(ldmatrix 8行同列)=1-way | 模式B(cp.async 同行8向量)=8-way
布局 3 [Swizzle<3,3,3> 复合原子]                   -> 模式A(ldmatrix 8行同列)=1-way | 模式B(cp.async 同行8向量)=1-way
```
（第 3 节与 `ch02_exercises` 的完整 `print_layout` 表格与 8×8 Bank 矩阵见正文 §3.3 与 §8。）

### 10.3 与预期差异（供后续章节避坑）

1. **C++ `make_swizzle` 模板参数并非 `<B, M, S>`**：规划期 `03_dsl_cpp_mapping.md` 曾误注“`Swizzle<B,M,S>{}`（或 `make_swizzle<B,M,S>()`）”；核查 `include/cute/swizzle.hpp:103-117` 确认 C++ `make_swizzle<Y, Z>()` 接收的是两个 `uint32_t` 位掩码（如 `make_swizzle<0b11000000, 0b00000110>()`），用于从掩码反推 `Swizzle<B,M,S>`。按 `(B, M, S)` 构造必须直接实例化结构体 `Swizzle<B, M, S>{}`（已同步修正 `03_dsl_cpp_mapping.md`）。
2. **`sgemm_sm80.cu` 的未 Swizzle 基布局 `(_8,(_8,_8)):(_8,(_1,_64))` 本身对 `ldmatrix` 就是 1-way**：最初容易想当然地以为 `Swizzle<3,3,3>` 是为了把 `(_8,(_8,_8)):(_8,(_1,_64))` 上的 `ldmatrix` 从 8-way 变成 1-way；实测拆解位域后发现，该分块基布局因 `row` 步长为 `8`（16B = 4 Banks），在 `ldmatrix` 读取侧本就无冲突，但在 G2S 同行 8 向量写入侧有 8-way 冲突——加 `Swizzle<3,3,3>` 的真正作用是让 bits `[3,6)` 变为 `row ^ k_tile`，使**写入侧与读取侧同时达到 1-way**。

### 10.4 目标机 `c220` 回归验证记录（[c220 已验证]）

- 本章所有代码示例与练习均为纯 Host 代数与内存映射核验，在本地（CUDA `13.2.51`）与目标机 `c220`（`RTX 5070 Ti`, CUDA `12.8.61`，日志 `verify_logs/20261209_c220.log`）上均按 `-arch=sm_120a` 编译并运行通过（`exit_code=0`，输出逐字一致）。

---

## 11. 来源

1. **CUTLASS `v4.9.0` 官方文档（优先级 ①）**：
   - `media/docs/cpp/cute/02_layout_algebra.md:13-76`（`coalesce` 与按模态 `coalesce`）、`:77-337`（`composition` 1D 算法、整除条件与按模态 `Tiler`）、`:338-380`（`complement`）、`:381-481`（四种 `Divide` 结构与 `layout<0>(zd) == composition`）、`:482-583`（`logical/blocked/raked/zipped/tiled/flat_product`）
   - `README.md:128`（Python DSL extension compiler `tile_to_shape` 在 `shape == 1` 时的动态 stride 折叠已知问题披露）
2. **CUTLASS `v4.9.0` 官方示例（优先级 ②）**：
   - `examples/cute/tutorial/sgemm_sm80.cu:350-374`（`Swizzle<3,3,3>` + `(_8,(_8,_8)):(_8,(_1,_64))` 构造 `swizzle_atom`、`tile_to_shape(swizzle_atom, make_shape(bM,bK,bP))` 及配套 128-bit `cp.async` `ThrLayout`/`ValLayout`）
3. **CUTLASS `v4.9.0` 头文件源码（优先级 ③，核对真实签名）**：
   - `include/cute/layout.hpp:864-911`（`coalesce`）、`:1033-1161`（`composition` 及静态整除断言）、`:1223-1287`（`complement`）、`:1599-1683`（四种 `Divide`）、`:1693-1839`（四种 `Product`、`blocked_product`、`raked_product`、`tile_to_shape`）
   - `include/cute/swizzle.hpp:42-117,463-487`（`Swizzle<BBits, MBase, SShift>` 位掩码与 `apply`、`make_swizzle<Y,Z>()`、`Sw<B,M,S>` 打印格式）
   - `include/cute/layout_composed.hpp:53-122,208-277,363-389,526-578,648-658`（`ComposedLayout`、`stride() = delete`、`tile_to_shape` 转发、`Sw o Offset o Layout` 打印格式）
   - `include/cute/swizzle_layout.hpp:169-175,310-325,509-514`（`composition(Swizzle, Layout)`、`max_common_vector` `1 << M` 上界）
   - `include/cute/atom/copy_traits_sm90_tma_swizzle.hpp:45-85`（TMA 字节级 `M == 4, B == 3 => B128` 与 `SWIZZLE_BASE_16B` 映射）
