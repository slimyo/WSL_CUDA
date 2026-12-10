---
title: "CuTe C++ 01 · 编译期整数、IntTuple 与 Layout 类型系统（含 print 调试）"
tags:
  - cute
  - cute-cpp
  - cutlass
  - sm120
  - layout
cutlass_version: "v4.9.0"
status: "verified"
sources:
  - "media/docs/cpp/cute/00_quickstart.md"
  - "media/docs/cpp/cute/01_layout.md"
  - "media/docs/cpp/cute/0x_gemm_tutorial.md"
  - "media/docs/cpp/blackwell_functionality.md"
  - "include/cute/numeric/integral_constant.hpp"
  - "include/cute/int_tuple.hpp"
  - "include/cute/stride.hpp"
  - "include/cute/layout.hpp"
  - "include/cute/config.hpp"
  - "include/cute/arch/config.hpp"
  - "include/cutlass/arch/config.h"
  - "include/cute/util/debug.hpp"
  - "include/cute/util/print.hpp"
  - "include/cute/util/print_tensor.hpp"
  - "include/cute/util/print_latex.hpp"
---

# CuTe C++ 01 · 编译期整数、`IntTuple` 与 `Layout` 类型系统（含 `print` 调试）

> **一句话导读**：把已掌握的 CuTe DSL `Layout` 直觉迁移到 C++17 类型系统——搞清静态整数 `C<N>` / `Int<N>` / `_N` 与运行期 `int` 的混写折叠规则、`IntTuple` 层级模板访问、`make_layout` 缺省 `LayoutLeft`（列主序）行为与 `-arch=sm_120a` 编译宏机制。配套可编译源码位于 `src/cute_cpp/ch1/`（Host 示例等级：**[本地 Host 验证]**；设备核等级：**[仅编译]**，实机输出待 `c220` 回填）。

---

## 1. 本章目标

1. 建立 CuTe C++ 最小编译闭环，理解面向 RTX 5070 Ti（`sm120`）为何必须使用 **`-arch=sm_120a`** 以及 `<cute/arch/config.hpp>` 的宏触发链路。
2. 掌握编译期静态整数（`cute::C<v>`、`Int<N>{}`、`_N{}`）与运行期动态整数（`int` 等）的类型表示、空基类优化（EBO）、混合算术折叠规则及 `is_static_v` / `is_constant_v` / `CUTE_STATIC_ASSERT_V` 断言惯用法。
3. 掌握 `cute::tuple` 与 `IntTuple` 的递归定义和参数包层级查询（`get<Is...>`、`rank<Is...>`、`depth<Is...>`、`size<Is...>`、`congruent`）。
4. 掌握 `Layout<Shape, Stride>` 构造规则，纠偏 **`make_layout(shape)` 缺省 `LayoutLeft`（广义列主序）** 与 `LayoutRight` 的行为，区分 2 参数与 3 参数 `idx2crd` / `crd2idx`。
5. **贯穿 GEMM 拼图（第 1 块）**：用 CuTe 推荐的 **M-major / N-major / K-major** 统一解释 BLAS `TN`/`NT`，定义全书 `128×128×64` TN GEMM 的混合动静态全局矩阵布局 `layout_A`、`layout_B`、`layout_C` 与全静态 `cta_tiler`，并用 `print` / `print_layout` / `print_latex` / `thread0()` 调试验证。

---

## 2. 前置知识

本章**不重复推导**“为什么 `Layout` 是坐标到偏移的函数”或反字典序（colexicographic）的数学直觉，直接复用你已有的笔记与本系列规范：

- **Layout 函数语义与反字典序线性化**：见 [[notebook/cute_dsl/01_layout_algebra#1. Layout 是什么：一个"逻辑坐标 → 物理偏移"的函数|CuTe DSL 01 §1]] 与 [[notebook/cute_dsl/01_layout_algebra#3. Layout 等价：CuTe 最深刻的概念|CuTe DSL 01 §3]]。
- **DSL Trace 期打印与 `sm_120` 调试背景**：见 [[notebook/cute_dsl/08_debug_profiling#1. 调试方法|CuTe DSL 08 §1]]。
- **版本、构建基线与统一术语**：见 [[versions]]、[[glossary]]、[[conventions]]、[[03_dsl_cpp_mapping]]。

在 DSL 阶段，你在本机 RTX 2060（`sm_75`）与远程 RTX 5070 Ti（`sm_120`）上验证过以下两条实验结论，它们正是过渡到 C++ 编译模型的起点：

> [!note] 我的实验
> - `notebook/cute_dsl/layout.ipynb`（Cell `c2160d27` 实跑输出）：
>   ```text
>   Compute Capability: sm_75
>   ✗ DSL 编译失败: 'sm_75'
>   ```
> - `notebook/cute_dsl/08_debug_profiling.md:13-14`：
>   没有 `CUTE_DUMP_IR` 这个环境变量。DSL 的 kernel 是在**编译期 trace**（meta-programming）的
> - `notebook/cute_dsl/08_debug_profiling.md:61-63`：
>   远程 5070 Ti 的 ncu：比本机 WSL2 省事——Linux 原生，不需要 Windows 侧开性能计数器权限，直接 `ncu --set full python ...` 即可。注意先 `export CUTE_DSL_ARCH=sm_120`，否则 DSL 可能按错误架构编译或直接报 arch 不匹配（tcgen05 报错就来自这）。

过渡到 CuTe C++（`cute::`）后，这两个限制发生了根本变化：
1. CuTe 是**纯头文件库（header-only）**，只需支持 C++17 的主机编译器与 `nvcc`（`media/docs/cpp/cute/00_quickstart.md:9-15,39`）；不仅支持无 `sm_120` 硬件时的纯 Host `main()` 直接运行，也支持离线交叉编译 `-arch=sm_120a` 二进制。
2. C++ 没有 Python AST/MLIR Trace 阶段——DSL 里靠 Python 解释器在 trace 期算掉的常量，在 C++ 里必须靠**将数值编码进 C++ 类型**交由模板实例化与 `constexpr` 完成。

---

## 3. 核心概念

### 3.1 最小编译闭环与 `-arch=sm_120a` 宏开关链路

面向主验证环境 RTX 5070 Ti（`sm120`），全书固定编译命令为（[[versions#3.2 标准构建写法]]）：

```bash
nvcc -std=c++17 -O3 -arch=sm_120a --expt-relaxed-constexpr -lineinfo \
     -I$CUTLASS_ROOT/include ch01_minimal_gemm_layouts.cu -o ch01_minimal_gemm_layouts
```

- **为什么必须带 `a` 后缀（`sm_120a`）**：
  - 在 `include/cutlass/arch/config.h:158-163` 中，裸 `-arch=sm_120` 仅定义 `__CUDA_ARCH__ == 1200`，因此只开启 `CUTLASS_ARCH_MMA_SM120_ENABLED`；**唯有加上 `a` 后缀（`-arch=sm_120a`）**，`nvcc` 才在 `compute_120a` 设备编译趟中额外定义 `__CUDA_ARCH_FEAT_SM120_ALL`，进而开启 `CUTLASS_ARCH_MMA_SM120A_ENABLED`。
  - 在 `include/cute/arch/config.hpp:56-63` 中，`CUTE_ARCH_TMA_SM90_ENABLED`（TMA 异步搬运）、`CUTE_ARCH_DEVICE_MODIFIABLE_TMA_SM90_ENABLED` 与 `CUTE_ARCH_STSM_SM90_ENABLED`（`stmatrix` 指令）全部挂载在 `CUTLASS_ARCH_MMA_SM120A_ENABLED`（或 `SM120F_ENABLED`，需 CUDA >= 12.9，见 `:96-101`）之下。若漏写 `a`，后续章节调用 TMA 或 `stmatrix` 会在设备端落入 `CUTE_INVALID_CONTROL_PATH`（`include/cute/arch/copy_sm90_tma.hpp:54,77`）。
- **头文件包含细节**：顶层 `#include <cute/tensor.hpp>`（`include/cute/tensor.hpp:33-64`）会引入 `Layout`、`Tensor`、通用算法及 `print_tensor.hpp` / `print_latex.hpp`，但**不会传递包含 `<cute/arch/config.hpp>`**（后者由 `<cute/arch/copy_sm90.hpp>`、`<cute/arch/copy_sm90_tma.hpp>`、`<cute/arch/mma_sm120.hpp>` 等具体硬件指令头文件按需引入）。若要在纯布局测试核中直接检查 `CUTE_ARCH_*` 宏，必须显式 `#include <cute/arch/config.hpp>`。

### 3.2 编译期静态整数 vs 运行期动态整数

#### 直觉：为什么要把数字塞进“类型”里？

在 C++ 中，`constexpr int k = 1;` 一旦作为普通函数实参传给 `make_stride(ldA, k)`，形参类型就会退化为运行期 `int`——函数体内既不能对它做 `if constexpr (k == 1)` 分支裁剪，还要在每次传递 `Layout` 时占用 4 字节寄存器或 Kernel 参数空间。CuTe 的解法是：**让每一个编译期常数成为一个独立、无数据成员的空结构体类型 `cute::C<v>`**。

#### 形式化定义与源码机制

1. **两类整数的边界**（`media/docs/cpp/cute/01_layout.md:22-36`）：
   - **动态整数（Dynamic Integer）**：满足 `cute::is_std_integral<T>`（等价于标准内置整型 `int`、`size_t`、`uint16_t` 等，`include/cute/util/type_traits.hpp:162`）的普通变量，值仅在运行期可知。
   - **静态整数（Static Integer）**：核心模板 `template <auto v> struct C`（`include/cute/numeric/integral_constant.hpp:41-48`），不含任何非静态成员变量，仅定义 `static constexpr auto value = v;` 及向 `value_type` 的隐式转换运算符。因此：
     - `Int<1>` 与 `Int<64>` 是**两个完全不同的 C++ 类型**（`template <int v> using Int = C<v>;`，`:126-127`）；
     - 作为独立对象时，C++ 标准规定空类 `sizeof(Int<64>) == 1`；当放进 `cute::tuple` 或 `Layout`（私有继承自 `cute::tuple<Shape, Stride>`，`include/cute/layout.hpp:98-100`）时，触发**空基类优化（EBO）**，静态整数占用 **0 字节**存储！
   - **预定义下划线别名 `_N`**（`integral_constant.hpp:129-198`）：CuTe 仅预定义了常用子集——负数 `_m32.._m1` 部分值、`0..10`、`_12`、`_16`、`24..256` 间 8 的倍数，以及 `_384`、`_512`、`_768`、`1024..524288` 的 2 的幂。**任意非常规整数（如 `31`、`100`）没有 `_31` 别名，必须写 `Int<31>{}` 或 `C<31>{}`**。

2. **编译期与混合算术折叠规则**（附手算类型推导）：
   - **纯静态运算**：`integral_constant.hpp:216-249` 为 `C<t>` 与 `C<u>` 重载了 `+ - * / % & | ^ << >> && || == != < > <= >=`，返回类型直接是 `C<(t OP u)>`。
     - *手算*：`Int<32>{} + _64{}` $\implies$ `C<32> + C<64>` $\implies$ 返回类型 `C<96>`（即 `_96`），`print` 输出带下划线前缀 `_96` 以示静态（`include/cute/util/print.hpp:90-104`）。
   - **动静混合一般情况**：当动态整数 `int M = 128` 与非零静态整数 `Int<64>{}` 做 `M * Int<64>{}` 时，`Int<64>{}` 经 `operator value_type()`（`:46`）隐式转换为 `int(64)`，执行普通 `int * int` 乘法 $\implies$ 返回类型退化为动态 `int`（值 `8192`，`sizeof == 4`，`print` 输出无下划线的 `8192`）。
   - **动静混合吸收元特化（极易忽略的亮点）**：`integral_constant.hpp:258-344` 专门针对**零元与幺元**提供了保留静态类型的重载：
     - `C<0>{} * U`、`U * C<0>{}`、`C<0>{} / U`、`C<0>{} % U`、`U % C<1>{}`、`U % C<-1>{}`、`C<0>{} & U`、`U & C<0>{}` **一律直接返回静态 `C<0>{}`（`_0`）**，无需在运行期计算 `U`！
     - 同理，`C<false>{} && U` 返回静态 `C<false>{}`，`C<true>{} || U` 返回静态 `C<true>{}`。
     - *工程意义*：当某维静态步长为 `_0{}`（广播维）或偏移起点为 `_0{}` 时，哪怕坐标是运行期 `threadIdx.x`，`_0{} * int(threadIdx.x)` 在编译期直接坍缩为静态 `_0{}`，零指令开销。

3. **四大类型特征（Traits）与 `CUTE_STATIC_ASSERT_V`**：
   - `is_integral<T>`：匹配动态内置整型 **或** `C<v>` / `integral_constant`（甚至注册了 `cutlass::FastDivmod`，`:77-88`）。
   - `is_std_integral<T>`：仅匹配动态内置整型（`type_traits.hpp:162`）。
   - `is_static<T>` / `is_static_v<T>`：检测 `is_empty<remove_cvref_t<T>>::value`（`:91-102`）——不仅能测单个整数，还能直接测整个 `Shape`、`Stride` 或 `Layout` 是否不含任何动态成员！
   - `is_constant<N, T>` / `is_constant_v<N, T>`：检测 `T` **既是静态整数且编译期值恰好等于 `N`**（`:105-120`；若 `T` 为动态 `int`，恒为 `false`）。
   - `CUTE_STATIC_ASSERT_V(expr, ...)`：定义于 `include/cute/config.hpp:156`，展开为 `static_assert(decltype(expr)::value, ...)`。因为两个静态整数比较（如 `rank(x) == _2{}`）返回的是**对象** `C<true>{}`，在编译期求值上下文外（例如依赖非 constexpr 形参 `x` 的函数体内），不能直接写 `static_assert(rank(x) == _2{})`（若 `x` 不是 `constexpr` 变量会报非编译期常量表达式错误），而 `CUTE_STATIC_ASSERT_V(rank(x) == _2{})` 只提取返回**类型** `decltype(...)::value`，只要结果类型是 `C<true>` 即可零开销通过编译期断言！

### 3.3 `cute::tuple` 与 `IntTuple` 层级结构

`IntTuple` 是 CuTe 的递归结构基石：**一个 `IntTuple` 要么是一个整数（静态或动态），要么是由 `IntTuple` 组成的 `cute::tuple`**（`media/docs/cpp/cute/01_layout.md:43-56`）。`Shape`、`Stride`、`Step`、`Coord` 在底层全都是 `IntTuple`（`include/cute/layout.hpp:55-58`）。

对任意 `IntTuple`（以及同样实现这套接口的 `Layout`），CuTe 提供支持 **C++ 非类型模板参数包 `<Is...>`** 的层级访问函数（`include/cute/int_tuple.hpp:51-279`、`01_layout.md:58-68,105-125`）：

| 操作 | 单个整数（如 `_8{}` 或 `8`） | 平铺元组 `(4, _8)` | 嵌套元组 `(_2, (_2, _4))` | 头文件依据 |
|---|---|---|---|---|
| `rank(x)` | `_1`（注意单整数秩为 1！） | `_2` | `_2`（顶层只有 2 个模态） | `int_tuple.hpp:73-89` |
| `rank<1>(x)` | 编译失败（越界） | `_1` | `_2`（子模态 `(_2,_4)` 的秩） | `int_tuple.hpp:85` |
| `depth(x)` | `_0` | `_1` | `_2`（最大括号嵌套层数） | `int_tuple.hpp:193-209` |
| `size(x)` | `_8` / `8` | `32`（动态 `int`） | `_16`（所有叶子元素乘积） | `int_tuple.hpp:264-276` |
| `get<1, 0>(x)` | 编译失败（单整数仅支持 `get<0>`） | 编译失败 | `_2`（等价于 `get<0>(get<1>(x))`） | `int_tuple.hpp:51-67` |

- **同构性 `congruent(a, b)`**（`include/cute/int_tuple.hpp:441-452`、`01_layout.md:177-180`）：判断两个 `IntTuple` 的括号层级轮廓（profile）是否完全一致（静态返回 `true_type` / `false_type`）。每个合法 `Layout` 的 `Shape` 与 `Stride` 必须满足 `congruent(shape, stride)`。

### 3.4 `Layout` 构造、`LayoutLeft` 缺省规则与坐标映射手算

#### 1. `Layout` 的存储与构造方式

`Layout<Shape, Stride>` 私有继承自 `cute::tuple<Shape, Stride>`，其第二个模板参数默认为 `Stride = LayoutLeft::Apply<Shape>`（`include/cute/layout.hpp:98-100`）。由于构造函数模板实参推导（CTAD）在动静混合参数下的限制，工程中统一使用 `make_shape`、`make_stride`、`make_coord` 与 `make_layout` 工厂函数（`01_layout.md:152-157`、`layout.hpp:62-85,332-369`）：

- **缺省步长陷阱（必考必防）**：
  - `make_layout(shape)` 在省略第二个参数时，直接调用 `make_layout(shape, compact_major<LayoutLeft>(shape))`（`layout.hpp:345-349`）——即**默认永远是 `LayoutLeft`（广义列主序，从左到右做排他前缀积，最左维步长为 `_1`）**，**绝不是 C/PyTorch 默认的行主序**！
  - 若需要行主序（平铺形状下最右维步长为 `_1`），必须显式传 `make_layout(shape, LayoutRight{})`（`:366-369`）或手写 `make_stride(...)`。
- **两个源自 `stride.hpp` 的精确细节**：
  1. **层级形状下 `LayoutRight` 忽略括号直接右向左前缀积**（`01_layout.md:159`、`include/cute/stride.hpp:298-348`）：例如 `shape = (2, (2, 4))`，`LayoutLeft` 给出 `(_1, (2, 4))`，而 `LayoutRight` 从最右叶子 `4` 向左累乘给出 `(8, (4, _1))`。
  2. **静态长度 `_1` 模态的零步长优化（[本地 Host 验证]）**（`include/cute/stride.hpp:316-320`）：`detail::compact` 遇到编译期常量 `Shape == Int<1>`（`_1`）时，走 `if constexpr (is_constant<1, Shape>::value)` 分支，将该模态步长直接设为 **`Int<0>{}`（`_0`）** 而非当前前缀积 `current`（源码注释：`"If current is dynamic, this could save a reg"`）；而运行期 `int{1}` 不满足 `is_constant<1, Shape>`，仍取 `current`。在 `src/cute_cpp/ch1/ch01_minimal_gemm_layouts.cu:71-74` 中的 5 行实测印证了这一点：
     ```cpp
     // [本地 Host 验证] 源自 src/cute_cpp/ch1/ch01_minimal_gemm_layouts.cu:71-74
     auto l_unit_left  = make_layout(make_shape(_1{}, 4), LayoutLeft{});
     auto l_unit_right = make_layout(make_shape(_1{}, 4), LayoutRight{});
     print("make_layout((_1,4), LayoutLeft)  stride = "); print(stride(l_unit_left));  print("\n");
     print("make_layout((_1,4), LayoutRight) stride = "); print(stride(l_unit_right)); print("\n");
     // 实测输出：
     // make_layout((_1,4), LayoutLeft)  stride = (_0,_1)
     // make_layout((_1,4), LayoutRight) stride = (_0,_1)
     ```
     对照 `stride.hpp:316-320` 逐步追踪：
     - `LayoutLeft`（从左向右，`current` 初值 `_1`）：mode-0 形状为 `_1` $\implies$ 命中特化得步长 `_0`，`current` 保持 `_1`；mode-1 形状为动态 `4` $\implies$ 得步长 `_1`，最终步长为纯静态 `(_0, _1)`。
     - `LayoutRight`（从右向左，`current` 初值 `_1`）：先算 mode-1（动态 `4`）得步长 `_1`，并把 `current` 更新为**动态 `int(4)`**；再算 mode-0（静态 `_1`）时，若无该特化则步长会变成动态 `int(4)`，但因 `_1` 仅有唯一坐标 `0`、步长乘 `0` 永不生效，`stride.hpp:317` 直接返回静态 `_0`，使整个 `LayoutRight` 的步长元组也消除了动态 `int` 成员，保持纯静态 `(_0, _1)`！

#### 2. `size` vs `cosize` 与反字典序映射手算

对任意布局 $L = S : D$：
- **定义域大小 `size(L)`**：等于 `size(shape(L))`，即逻辑坐标总数（`layout.hpp:607-610`）。
- **余定义域跨度 `cosize(L)`**：源码通过 `coshape(L)` 计算 `inner_product(shape - 1, abs(stride)) + 1`（`layout.hpp:649-667`）。当所有步长非负时，它恒等于最后一个逻辑元素的偏移加 1，即 $L(\text{size}(L) - 1) + 1$（`01_layout.md:103`），代表底层至少需要分配多少个连续物理槽位才不会越界（例如第 3 章分配 SMEM 数组长度 `cosize_v<SmemLayout>`）。

**具体数值手算对比**：取形状 $S = (\_4, \_8)$，对比 `l_default`（`LayoutLeft`）与 `l_right`（`LayoutRight`）：
- `l_default = (_4, _8) : (_1, _4)`：
  - 二维求值：`l_default(2, 3) = 2 * 1 + 3 * 4 = 14`。
  - 一维线性下标求值 `l_default(5)`：**无论 `Stride` 是行主序还是列主序，一维逻辑下标 $i$ 永远按反字典序（mode-0 变化最快）分解为自然坐标**（`01_layout.md:381,399`、`stride.hpp:76-95`）！
    对 $S = (4, 8)$，$i = 5 \implies c_0 = 5 \bmod 4 = 1,\; c_1 = \lfloor 5 / 4 \rfloor \bmod 8 = 1 \implies \text{crd} = (1, 1)$。
    再与步长 `(_1, _4)` 做内积：$1 \times 1 + 1 \times 4 = 5$。
- `l_right = (_4, _8) : (_8, _1)`：
  - 二维求值：`l_right(2, 3) = 2 * 8 + 3 * 1 = 19`。
  - 一维线性下标求值 `l_right(5)`：逻辑下标 `5` 同样先按反字典序分解为逻辑坐标 `(1, 1)`，再与步长 `(_8, _1)` 做内积：$1 \times 8 + 1 \times 1 = 9$（注意不是 `5`！）。

- **严禁混淆 `idx2crd` 的两个重载**（`include/cute/stride.hpp:182-247`）：
  - **2 参数 `idx2crd(idx, shape)`**（`:225-247`）：将 **1D 反字典序逻辑序号** `idx` 拆解为自然坐标（与 2 参数 `crd2idx(coord, shape)` 互逆，`01_layout.md:401`）。
  - **3 参数 `idx2crd(offset, shape, stride)`**（`:182-216`）：按各模态 `(offset / d) % s` 将 **1D 物理内存偏移**反解回逻辑坐标（**仅对无重叠紧凑布局有效**，源码 `:179` 显式警告 `NOTE: This only works for compact shape+stride layouts`）。

#### 3. M-major / N-major / K-major 与贯穿全书的 TN GEMM 布局

在 GEMM $C_{M\times N} = A_{M\times K} \times B_{N\times K}^T + C_{M\times N}$ 中，CuTe 固定把规约维 `K` 放在 `A` 和 `B` 的第 1 模态（mode-1），统一约定逻辑形状为 **`A: (M, K)`、`B: (N, K)`、`C: (M, N)`**，并用“**哪个逻辑模态的步长为 `1`（内存连续）就叫哪个模态主序**”取代易混淆的行/列主序（`media/docs/cpp/cute/0x_gemm_tutorial.md:80-115`）：

| BLAS 记号 | `A` 主序 | CuTe `A` 布局 `(M,K)` | C/C++ `M×K` 视角 | `B` 主序 | CuTe `B` 布局 `(N,K)` | C/C++ `K×N` 视角 |
|---|---|---|---|---|---|---|
| **`NT`** | M-major | `(M, K) : (_1, ldA)` | `M×K` 列主序 | N-major | `(N, K) : (_1, ldB)` | `K×N` 行主序 |
| **`TN`** | **K-major** | `(M, K) : (ldA, _1)` | **`M×K` 行主序** | **K-major** | `(N, K) : (ldB, _1)` | **`K×N` 列主序** |
| **`NN`** | M-major | `(M, K) : (_1, ldA)` | `M×K` 列主序 | K-major | `(N, K) : (ldB, _1)` | `K×N` 列主序 |
| **`TT`** | K-major | `(M, K) : (ldA, _1)` | `M×K` 行主序 | N-major | `(N, K) : (_1, ldB)` | `K×N` 行主序 |

> **为什么全书贯穿示例选 `TN`（双 K-major）**：在 `sm120` 上，不仅 FP16 `SM80_16x8x16_F32F16F16F32_TN` 的 PTX 指令是 `.row.col`（即 A 行主序、B 列主序 = 双 K-major，`include/cute/arch/mma_sm80.hpp:173`），而且 `sm120` 原生窄精度/块缩放 Tensor Core 指令**硬件上仅支持 TN（K-major）布局**（`media/docs/cpp/blackwell_functionality.md:676`：`"Only TN layout is supported. Matrix A is row major and matrix B is column major."`）。同时，把连续维步长写成静态 `_1{}`（`make_stride(K, _1{})`），能让后续章节的 `TiledCopy` 在编译期静态证明 K 维连续，从而安全生成 128-bit 向量化指令。

### 3.5 打印与可视化调试工具链

CuTe 的所有打印函数都是 **`CUTE_HOST_DEVICE` 运行期函数**（不同于 DSL trace 期的 Python `print`）：

1. **`print(x)`**（`include/cute/util/print.hpp:66-205`）：支持几乎所有 CuTe 对象（静态整数打印为 `_64`，动态整数打印为 `64`，布局打印为 `Shape:Stride`），同时兼容 `printf` 格式化字符串。
2. **`print_layout(layout)`**（注意定义在 `include/cute/util/print_tensor.hpp:49`，**不在 `print.hpp` 中**，需 `#include <cute/tensor.hpp>`）：将任意 **`rank == 2`** 的布局（源码 `:51` 有 `CUTE_STATIC_ASSERT_V(rank(layout) == Int<2>{})`）打印为带行列边框的 2D ASCII 物理偏移表。即使某个顶层模态内部是嵌套元组（如练习 2 的 `(_2, (_2, _4))`），只要顶层 `rank == 2` 就能直接可视化！
3. **`print_latex(x)`**（`include/cute/util/print_latex.hpp:86`）：对 `rank <= 2` 的 `Layout`（以及后续章节的 `TiledCopy` / `TiledMMA`）输出可直接喂给 `pdflatex` 的独立 TikZ 代码。
4. **`print_type<T>()` / `print_type(x)`**（`include/cute/util/debug.hpp:101-111`）：故意触发 `static_assert(sizeof...(T) < 0)`，强迫 `nvcc` 在报错信息里把推导出的完整 C++ 类型打印出来。
5. **设备端线程过滤与性能红线**（`media/docs/cpp/cute/00_quickstart.md:87-110`、`include/cute/util/debug.hpp:121-162`）：
   - `thread0()` 仅在全局 `(tid == 0 && bid == 0)` 时返回 `true`（在 Host 端调用恒返回 `true`，`:128,139`）；`cute::thread(tid, bid)` 可定点过滤第 `bid` 个线程块的第 `tid` 号线性线程（`cute::thread(tid)` 默认 `bid = 0`）。
   - **官方性能警告（`00_quickstart.md:88-93`）**：设备端 `print` 开销极大；**哪怕把 `print` 放在运行期永远不会进入的 `if` 分支里，只要代码留在 Kernel 内，就可能干扰编译器优化并生成更慢的设备代码**。因此设备端 `print` 调完必须彻底删除或用 `#if 0` 编译期裁掉。

---

## 4. 最小示例

完整可独立编译源码见 `src/cute_cpp/ch1/ch01_minimal_gemm_layouts.cu`（参考自 CUTLASS `v4.9.0` `media/docs/cpp/cute/00_quickstart.md`、`01_layout.md` 与 `0x_gemm_tutorial.md:80-127`；其中 `run_host_demo()` 为 **[本地 Host 验证]**，`inspect_gemm_layouts_kernel` 为 **[仅编译]**）：

```cpp
// 文件：src/cute_cpp/ch1/ch01_minimal_gemm_layouts.cu
#include <cute/tensor.hpp>
#include <cute/arch/config.hpp> // 定义 CUTE_ARCH_TMA_SM90_ENABLED / CUTE_ARCH_STSM_SM90_ENABLED 等架构宏
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>

using namespace cute;

template <class LayoutA, class LayoutB>
__global__ void inspect_gemm_layouts_kernel(LayoutA layout_A, LayoutB layout_B) {
  if (thread0()) {
#if defined(CUTE_ARCH_TMA_SM90_ENABLED)
    constexpr int kTmaEnabled = 1;
#else
    constexpr int kTmaEnabled = 0;
#endif
#if defined(CUTE_ARCH_STSM_SM90_ENABLED)
    constexpr int kStsmEnabled = 1;
#else
    constexpr int kStsmEnabled = 0;
#endif
#if defined(__CUDA_ARCH__)
    constexpr int kCudaArch = __CUDA_ARCH__;
#else
    constexpr int kCudaArch = 0;
#endif
    printf("[Device thread0] __CUDA_ARCH__=%d, TMA_SM90_ENABLED=%d, STSM_SM90_ENABLED=%d\n",
           kCudaArch, kTmaEnabled, kStsmEnabled);
    print("[Device thread0] layout_A = "); print(layout_A); print("\n");
    print("[Device thread0] layout_B = "); print(layout_B); print("\n");
  }
}

void run_host_demo() {
  printf("=== 1. 静态整数 (C<N>/Int<N>/_N) 与动态整数混写算术 ===\n");
  int M = 128;         // 运行期动态整数 (std::is_integral)
  auto bK = Int<64>{}; // 编译期静态整数 (等价于 C<64>{} 或 _64{})

  auto sum_static  = Int<32>{} + _64{}; // _96: 静态 + 静态 -> 静态
  auto prod_mixed  = M * bK;            // int: 动态 * 非零静态 -> 动态
  auto zero_folded = _0{} * M;          // _0 : 静态 0 * 动态 -> 仍折叠为静态 C<0>!

  static_assert(is_static_v<decltype(sum_static)>, "静态整数相加结果必为静态类型");
  static_assert(is_constant_v<96, decltype(sum_static)>, "值必为编译期常量 96");
  static_assert(!is_static_v<decltype(prod_mixed)>, "动态乘非零静态退化为动态整数");
  static_assert(is_constant_v<0, decltype(zero_folded)>, "C<0> 乘任意动态整数特化折叠为 C<0>");

  print("sum_static  = "); print(sum_static);  print(" (sizeof=%zu)\n", sizeof(sum_static));
  print("prod_mixed  = "); print(prod_mixed);  print(" (sizeof=%zu)\n", sizeof(prod_mixed));
  print("zero_folded = "); print(zero_folded); print(" (sizeof=%zu)\n", sizeof(zero_folded));

  printf("\n=== 2. make_layout 缺省 LayoutLeft (列主序) vs LayoutRight (行主序) ===\n");
  auto l_default = make_layout(make_shape(_4{}, _8{}));               // 缺省 LayoutLeft -> (_4,_8):(_1,_4)
  auto l_right   = make_layout(make_shape(_4{}, _8{}), LayoutRight{}); // 显式 LayoutRight -> (_4,_8):(_8,_1)

  CUTE_STATIC_ASSERT_V(congruent(shape(l_default), stride(l_default)));
  print("l_default (LayoutLeft)  = "); print(l_default);
  printf(" -> l_default(2,3)=%d, l_default(5)=%d\n", int(l_default(2, 3)), int(l_default(5)));
  print("l_right   (LayoutRight) = "); print(l_right);
  printf(" -> l_right(2,3)=%d,   l_right(5)=%d\n", int(l_right(2, 3)), int(l_right(5)));

  printf("\nprint_layout(l_right) [4x8 行主序 2D 偏移表]:\n");
  print_layout(l_right);

  auto l_unit_left  = make_layout(make_shape(_1{}, 4), LayoutLeft{});
  auto l_unit_right = make_layout(make_shape(_1{}, 4), LayoutRight{});
  print("\nmake_layout((_1,4), LayoutLeft)  stride = "); print(stride(l_unit_left));  print("\n");
  print("make_layout((_1,4), LayoutRight) stride = "); print(stride(l_unit_right)); print("\n");

  printf("\n=== 3. 贯穿全书的 TN (K-major) GEMM 全局与 CTA 布局定义 ===\n");
  int N = 256, K = 512;
  auto layout_A = make_layout(make_shape(M, K), make_stride(K, _1{})); // (M,K):(K,_1) K-major
  auto layout_B = make_layout(make_shape(N, K), make_stride(K, _1{})); // (N,K):(K,_1) K-major
  auto layout_C = make_layout(make_shape(M, N), make_stride(N, _1{})); // (M,N):(N,_1) N-major

  auto cta_tiler = make_shape(_128{}, _128{}, _64{});
  CUTE_STATIC_ASSERT_V(rank(cta_tiler) == _3{});
  static_assert(is_static_v<decltype(cta_tiler)>, "CTA Tiler 必须纯静态");
  static_assert(is_constant_v<1, decltype(stride<1>(layout_A))>, "A 的 K 维步长必须在编译期恒为 1");

  print("layout_A  = "); print(layout_A);
  printf(" | rank=%d, depth=%d, size=%d, cosize=%d\n",
         int(rank(layout_A)), int(depth(layout_A)), int(size(layout_A)), int(cosize(layout_A)));
  print("layout_B  = "); print(layout_B);  print("\n");
  print("layout_C  = "); print(layout_C);  print("\n");
  print("cta_tiler = "); print(cta_tiler); print("\n");

  printf("\n=== 4. print_latex 最小示例 (2x3 LayoutRight -> TikZ) ===\n");
  auto l_tiny = make_layout(make_shape(_2{}, _3{}), LayoutRight{});
  print_latex(l_tiny);
}
```

---

## 5. 逐行解读

- **第 6–7 行**：`#include <cute/tensor.hpp>` 拉齐所有核心 `Layout` 与打印工具；显式加上 `#include <cute/arch/config.hpp>` 后，设备编译趟才能看到 `CUTE_ARCH_TMA_SM90_ENABLED` 与 `CUTE_ARCH_STSM_SM90_ENABLED`。
- **第 14–37 行（设备端模板核函数与 `__CUDA_ARCH__` 保护）**：
  - `LayoutA` 的真实推导类型是 `Layout<tuple<int, int>, tuple<int, C<1>>>`。用 `cuobjdump --dump-ptx` 检查编译产物可见，该形参在 PTX `.param` 区仅占 **12 字节**（`M`、`K`、`ldA` 三个 4 字节 `int`），静态步长 `C<1>` 因 EBO 占用 **0 字节**。
  - 第 27 行必须用 `#if defined(__CUDA_ARCH__)` 包裹 `__CUDA_ARCH__`：因为 `nvcc` 的 Host 前端也会解析 `__global__` 函数模板体，而 Host 编译趟未定义 `__CUDA_ARCH__`，裸写会直接报 `identifier "__CUDA_ARCH__" is undefined`。
- **第 44–55 行（算术类型折叠）**：`sum_static` 是空类 `C<96>`（独立对象 `sizeof == 1`，打印 `_96`）；`prod_mixed` 退化为 `int`（`sizeof == 4`，打印 `8192`）；`zero_folded` 命中 `operator*(C<0>, U)` 特化（`integral_constant.hpp:258-264`），保持空类 `C<0>`（打印 `_0`）。
- **第 58–74 行（`LayoutLeft` vs `LayoutRight` 与 `_1` 零步长优化，[本地 Host 验证]）**：`l_default` 输出 `(_4,_8):(_1,_4)`，`l_right` 输出 `(_4,_8):(_8,_1)`；`print_layout(l_right)` 直接在终端画出 4 行 8 列偏移表；`l_unit_left` 与 `l_unit_right` 的步长均输出静态 `(_0,_1)`。
- **第 76–95 行（贯穿全书的 GEMM 布局，[本地 Host 验证]）**：`layout_A` 打印为 `(128,512):(512,_1)`——运行期动态维度 `128, 512` 无下划线，编译期静态步长 `_1` 带下划线；第 88 行 `is_constant_v<1, decltype(stride<1>(layout_A))>` 在编译期锁死 K 维连续性契约。
- **第 124–133 行（`main` 中的 Kernel 启动错误检查，[c220 已验证]）**：`kernel<<<...>>>(...)` 紧跟 `cudaGetLastError()` 再调 `cudaDeviceSynchronize()`——若在非 `sm_120a` 设备上误跑纯 `sm_120a` 二进制，启动阶段就会立即报错 `cudaErrorNoKernelImageForDevice`，若只查 `cudaDeviceSynchronize()` 可能漏捕未入队的启动错误（注：`<cute/util/debug.hpp>:93` 亦内置了 `CUTE_CHECK_LAST()` 宏做双重检查）。

---

## 6. 与 DSL 的对照

以下条目取自并细化自 [[03_dsl_cpp_mapping]] 第 1 节与 §2.1（均经 CUTLASS `v4.9.0` 核实）：

| 概念 | CuTe DSL (Python) 写法 | CuTe C++ (`cute::`) 写法 | 语义差异与迁移要点 | 依据（`v4.9.0`） |
|---|---|---|---|---|
| 命名空间与头文件 | `import cutlass; import cutlass.cute as cute` | `#include <cute/tensor.hpp>` + `using namespace cute;` | `<cute/tensor.hpp>` 不含 `<cute/arch/config.hpp>`；查架构特性宏需显式引入后者 | `include/cute/tensor.hpp:33-64`；`include/cute/arch/config.hpp:33` |
| 编译期静态整数 | Python `int`（trace 期固化）或 `cutlass.Constexpr[int]` | `Int<N>{}` / `C<N>{}` / 预定义 `_1{}`, `_64{}`, `_128{}` | C++ 不同 `N` 是不同空结构体类型（EBO 零字节存储）；`_N` 仅预定义常用子集，任意常数用 `Int<N>{}` | `media/docs/cpp/cute/01_layout.md:26`；`include/cute/numeric/integral_constant.hpp:41,126-198` |
| 运行期动态整数 | `n: cutlass.Int32` 或 `.mark_layout_dynamic()` | `int`, `int64_t`, `size_t` 等标准内置整型 | C++ 无需包装类，`is_std_integral<T>` 均为动态整数 | `media/docs/cpp/cute/01_layout.md:24,32` |
| 静态性检查 | `cute.is_static(x)`（trace 期返回 Python `bool`） | `is_static_v<T>` / `is_constant_v<N, T>` / `CUTE_STATIC_ASSERT_V(...)` | C++ 通过类型是否为空类（`is_empty`）在编译期判定 | `include/cute/numeric/integral_constant.hpp:91-120`；`include/cute/config.hpp:156` |
| 构造 Shape / Stride / Coord | 直接写 Python `tuple` `(4, 8)`（**DSL 无 `make_stride`**，见 [[notebook/cute_dsl/01_layout_algebra|DSL 01:30]]） | `make_shape(4, _8{})`、`make_stride(_8{}, _1{})`、`make_coord(i, j)`（纯静态可写 `Shape<_4,_8>{}`） | C++ 必须用 `make_shape` / `make_stride` / `make_coord` 构造 `IntTuple` | `media/docs/cpp/cute/01_layout.md:132-158`；`include/cute/layout.hpp:62-85` |
| 构造 Layout | `cute.make_layout((4, 8), stride=(8, 1))`（`stride` 为 keyword-only） | `make_layout(make_shape(4, 8), make_stride(8, 1))` 或传 `LayoutLeft{}` / `LayoutRight{}` | C++ 按**第 2 位置参数**传 `stride`；两边省略 `stride` 时**默认均为 `LayoutLeft`（列主序 `(1, 4)`）** | `media/docs/cpp/cute/01_layout.md:136-160`；`include/cute/layout.hpp:335-369` |
| 层级元信息查询 | `cute.size(L)`, `cute.cosize(L)`, `cute.rank(L)`, `cute.depth(L)`, `L.shape` | `size<Is...>(L)`, `cosize(L)`, `rank<Is...>(L)`, `depth<Is...>(L)`, `shape<Is...>(L)`, `get<Is...>(L)` | C++ 子模态索引用尖括号非类型模板参数包 `<Is...>`，静态模态下返回静态整数类型 | `media/docs/cpp/cute/01_layout.md:89-125`；`include/cute/layout.hpp:496-667` |
| 打印与可视化 | Trace 期 Python `print(L)`；设备运行期 `cute.printf(...)` | `print(x)`、`print_layout(L)`（仅限 `rank==2`）、`print_latex(L)`（`rank<=2` TikZ） | C++ 打印全是运行期函数；设备端须加 `if (thread0())` 且**调完必删**，否则拖慢生成代码 | `media/docs/cpp/cute/00_quickstart.md:83-120`；`include/cute/util/print_tensor.hpp:49-51` |

---

## 7. 常见坑

1. **省略 `Stride` 误以为默认行主序**：`make_layout(make_shape(_4{}, _8{}))` 生成的是 `LayoutLeft` 列主序 `(_4,_8):(_1,_4)`（`include/cute/layout.hpp:345-349`）。只要你的数据在内存中按 C/PyTorch 行主序排布，就必须显式写 `LayoutRight{}` 或 `make_stride(ld, _1{})`。
2. **随手写未预定义的 `_31{}` / `_100{}` 导致编译报错**：`integral_constant.hpp:129-198` 只定义了有限的常用 `_N` 别名。遇到 `31`、`100` 等任意编译期常数，统一写 `Int<31>{}`。
3. **混淆 2 参数与 3 参数 `idx2crd`**：把 1D 反字典序逻辑序号 `idx` 转成多维坐标用 **2 参数 `idx2crd(idx, shape)`**（`stride.hpp:228`）；若误传 3 参数 `idx2crd(idx, shape, stride)`（`:185`），CuTe 会把第 1 个参数当作**物理内存偏移量**去反除 `stride`，在非列主序或非紧凑布局下得到完全不同的坐标！
4. **对非 `constexpr` 布局变量直接写 `static_assert(rank(L) == _2{})`**：当 `L` 包含动态 `int`（如 `layout_A`）时，`L` 本身不是 `constexpr` 对象，直接放进 `static_assert(...)` 会触发“表达式包含非编译期变量 `L`”错误；改用 **`CUTE_STATIC_ASSERT_V(rank(L) == _2{})`**（`include/cute/config.hpp:156`），只对返回类型 `decltype(...)` 求 `::value`，即可顺利断言动静混合对象的静态属性。
5. **在非 `rank == 2` 布局上调 `print_layout`**：`print_layout` 首行硬编码了 `CUTE_STATIC_ASSERT_V(rank(layout) == Int<2>{})`（`print_tensor.hpp:51`）。1D 或 3D 布局请改用 `print(layout)`，或先将多模态折叠成 2 个顶层模态再打印。
6. **`-arch=sm_120a` 与显式 `-gencode` 在 `nvcc` 下的展开差异（[本地 Host 验证]）**：在 CUDA `13.2.51` 下用 `cuobjdump --list-elf` / `--list-ptx` 与 `nvcc --dryrun` 实测可见（完整命令与输出见 §10.2）：
   - 传 **`-arch=sm_120a`** 时，`nvcc` 实际执行**两次** `cicc` 设备编译趟（一趟 `-arch compute_120`，仅定义 `-D__CUDA_ARCH__=1200`；一趟 `-arch compute_120a`，额外定义 `-D__CUDA_ARCH_FEAT_SM120_ALL -D__CUDA_ARCH_SPECIFIC__=1200 -D__CUDA_ARCH_FAMILY_SPECIFIC__=1200`），最终向 fatbin 嵌入 **1 份 `sm_120a.cubin` + 1 份 `sm_120.ptx` + 1 份 `sm_120a.ptx`**。
   - 传 **`-gencode arch=compute_120a,code=sm_120a`** 时，`nvcc` 仅执行**一次** `-arch compute_120a` 的 `cicc` 设备编译趟，且 fatbin 中**仅嵌入 1 份 `sm_120a.cubin`（无任何 PTX）**。
   - *工程防坑*：① 绝不可漏写 `a` 退化为裸 `-arch=sm_120`（否则不会生成 `sm_120a.cubin`，`TMA/STSM` 宏关闭）；② 若使用 `-arch=sm_120a`，不要在设备代码中写无条件 `#ifndef CUTE_ARCH_TMA_SM90_ENABLED #error`——否则会在 `-arch=sm_120a` 自动附带的那趟 `-arch compute_120` 预处理中触发报错（若想单趟编译且强制 `#error`，需改用 `-gencode arch=compute_120a,code=sm_120a`）。

---

## 8. 练习（附答案）

配套完整可运行代码见 `src/cute_cpp/ch1/ch01_exercises.cu`。

### 练习 1：动静混合类型检查与缺省 `LayoutLeft` 对比（[本地 Host 验证]）

- **题目**：在纯 Host 函数中设 `int M = 4;`，构造 `l_explicit = make_layout(make_shape(M, Int<64>{}), make_stride(Int<64>{}, Int<1>{}))` 与省略步长的 `l_default = make_layout(make_shape(M, Int<64>{}))`。用 `static_assert` 验证两者的 `shape` 与 `stride` 各模态的 `is_static_v` 属性，并解释 `print` 输出差异。
- **参考答案与解析**（见 `src/cute_cpp/ch1/ch01_exercises.cu:14-33`）：
  ```cpp
  int M = 4;
  auto l_explicit = make_layout(make_shape(M, Int<64>{}),
                                make_stride(Int<64>{}, Int<1>{}));
  auto l_default  = make_layout(make_shape(M, Int<64>{}));

  static_assert(!is_static_v<decltype(shape<0>(l_explicit))>);
  static_assert( is_static_v<decltype(shape<1>(l_explicit))>);
  static_assert( is_static_v<decltype(stride<0>(l_explicit))>);
  static_assert( is_static_v<decltype(stride<1>(l_explicit))>);
  static_assert( is_static_v<decltype(stride<0>(l_default))>);
  static_assert(!is_static_v<decltype(stride<1>(l_default))>); // _1{} * M 退化为动态 int!
  ```
  - **输出**：`l_explicit = (4,_64):(_64,_1)`，而 `l_default = (4,_64):(_1,4)`。
  - **原因**：`l_explicit` 的两维步长都是静态类型（带 `_`）；而 `l_default` 走缺省 `LayoutLeft` 左向右前缀积，`stride<0>` 为静态 `_1`，`stride<1> = _1{} * M` 因乘上动态 `M` 退化成了运行期 `int(4)`（无 `_`），且内存排布变成了列主序！

### 练习 2：嵌套层级布局的反字典序 `idx2crd` 手算与 `print_layout` 对表（[本地 Host 验证]）

- **题目**：构造嵌套布局 `using HierLayout = Layout<Shape<_2, Shape<_2, _4>>, Stride<_4, Stride<_2, _8>>>;`，先手算 `rank`、`depth`、`size`、`cosize` 以及 `idx = 0..15` 对应的反字典序自然坐标 `idx2crd(idx, shape)` 与物理偏移，再运行程序核对 `print_layout` 输出。
- **参考答案与手算推导**（见 `src/cute_cpp/ch1/ch01_exercises.cu:36-63`）：
  1. **元信息手算**：顶层有 2 个模态 $\implies \text{rank} = 2$；mode-1 含一层嵌套元组 $\implies \text{depth} = 2$；$\text{size} = 2 \times (2 \times 4) = 16$；各叶子步长非负，最大坐标 $(1, (1, 3))$ 的偏移为 $1\times 4 + 1\times 2 + 3\times 8 = 30 \implies \text{cosize} = 30 + 1 = 31$（断言需写 `Int<31>{}`，因为 `_31` 未预定义）。
  2. **反字典序分解公式**：对自然坐标 $(c_0, (c_{1,0}, c_{1,1})) \in (2, (2, 4))$，从左向右取模除商：
     $$c_0 = \text{idx} \bmod 2,\quad c_{1,0} = \lfloor \text{idx} / 2 \rfloor \bmod 2,\quad c_{1,1} = \lfloor \text{idx} / 4 \rfloor \bmod 4$$
     物理偏移：$\text{offset} = 4 c_0 + 2 c_{1,0} + 8 c_{1,1}$。
  3. **完整对表（手算结果与 `ch01_exercises` 实测输出完全一致）**：
     - `idx=0..3`（$c_{1,1}=0$）：`(0,(0,0))->0`, `(1,(0,0))->4`, `(0,(1,0))->2`, `(1,(1,0))->6`
     - `idx=4..7`（$c_{1,1}=1$）：`(0,(0,1))->8`, `(1,(0,1))->12`, `(0,(1,1))->10`, `(1,(1,1))->14`
     - `idx=8..11`（$c_{1,1}=2$）：`(0,(0,2))->16`, `(1,(0,2))->20`, `(0,(1,2))->18`, `(1,(1,2))->22`
     - `idx=12..15`（$c_{1,1}=3$）：`(0,(0,3))->24`, `(1,(0,3))->28`, `(0,(1,3))->26`, `(1,(1,3))->30`
     在 `print_layout` 的 `2×8` 表中，第 0 行（$c_0=0$）依次为 `0, 2, 8, 10, 16, 18, 24, 26`，第 1 行（$c_0=1$）依次为 `4, 6, 12, 14, 20, 22, 28, 30`。

### 练习 3：设备端 `<<<2, 64>>>` 下 `thread0()` 与 `cute::thread(32, 1)` 过滤行为（[c220 已验证]）

- **题目**：在 `<<<2, 64>>>` 核函数中构造 `tile_layout = make_layout(make_shape(_4{}, _8{}), LayoutRight{})`，分别用 `if (thread0())` 与 `if (cute::thread(32, 1))` 打印当前 `blockIdx.x`、`threadIdx.x` 及 `tile_layout(2, 5)`。
- **参考答案、源码依据与实机输出**（见 `src/cute_cpp/ch1/ch01_exercises.cu:65-78,91-103`）：
  - 根据 `include/cute/util/debug.hpp:121-155`，`thread0()` 等价于 `cute::thread(0, 0)`，仅在 `blockIdx.x == 0 && threadIdx.x == 0` 返回 `true`；`cute::thread(32, 1)` 仅在 `blockIdx.x == 1 && threadIdx.x == 32` 返回 `true`（`tile_layout(2, 5) = 2 × 8 + 5 × 1 = 21`）。
  - **`c220`（`RTX 5070 Ti`, `sm_120`）实跑输出（[c220 已验证]）**：
    ```text
    === 练习 3：<<<2, 64>>> 设备端线程过滤打印 ===
    [thread0()     ] blockIdx.x=0, threadIdx.x=0, layout=[thread(32, 1) ] blockIdx.x=1, threadIdx.x=32, tile_layout(2,5)=21
    (_4,_8):(_8,_1)
    ```
  - **实机现象解析（跨 CTA 并发打印交错）**：注意 `block 0` 中 `thread0()` 分三次调用了 `printf(..., "layout=")`、`print(tile_layout)`、`print("\n")`，而 `block 1` 中 `thread(32, 1)` 并发执行单次 `printf(...)`——由于不同 CTA 在不同 SM 上并发向设备 `printf` FIFO 写入，多趟 `print` 之间**不具备跨调用原子性**，`block 1` 的输出恰好插在了 `block 0` 的两次打印之间！这也直观印证了多 CTA 调试打印务必固定到**单一**线程（如仅 `if (thread0())` 或单线程单次格式化）。

---

## 9. 与原笔记差异

本轮严格遵守不覆盖旧笔记的原则，`notebook/cutlass_cute/` 原文未做任何修改。本章涉及的 4 处冲突对比与官方依据如下：

| 位置 | 原笔记说法 | 本章说法 | CUTLASS `v4.9.0` 官方依据 |
|---|---|---|---|
| `notebook/cutlass_cute/01_layout_and_tensor_cpp.md:24-25` | `auto l3 = make_layout(make_shape(Int<4>{}, Int<8>{})); // 缺省 stride = 紧凑行优先，等价于 shape=(4,8), stride=(8,1)` | **省略 `Stride` 时缺省为 `LayoutLeft`（广义列主序）**，实测与源码结果均为 `(_4,_8):(_1,_4)`；需要行主序必须显式传 `LayoutRight{}` 或 `make_stride(_8{}, _1{})`。 | `media/docs/cpp/cute/01_layout.md:159-173`；`include/cute/layout.hpp:98,345-349` |
| `notebook/cutlass_cute/02_tiled_copy_and_mma.md:98-99,167` | `TN = A 列主序、B 行主序（BLAS 传统记法，指 K 维在内存里连续）` | 在 CuTe `A:(M,K)`、`B:(N,K)` 约定下，`TN` 代表 **A 与 B 均为 K-major**，即 `A = (M,K):(ldA,1)`（`M×K` **行主序**）、`B = (N,K):(ldB,1)`（`K×N` **列主序**），对应 PTX `.row.col`。 | `media/docs/cpp/cute/0x_gemm_tutorial.md:98-115`；`media/docs/cpp/blackwell_functionality.md:676`；`include/cute/arch/mma_sm80.hpp:173` |
| `notebook/cutlass_cute/00_README.md:56` | `nvcc -std=c++17 -arch=sm_120 -O3 -lineinfo ...` | 面向 RTX 5070 Ti 必须使用 **`-arch=sm_120a`**；裸 `-arch=sm_120` 不定义 `__CUDA_ARCH_FEAT_SM120_ALL`，会导致 `CUTE_ARCH_TMA_SM90_ENABLED` 与 `CUTE_ARCH_STSM_SM90_ENABLED`（`stmatrix`）被关闭。 | `include/cutlass/arch/config.h:158-163`；`include/cute/arch/config.hpp:56-63` |
| `notebook/cutlass_cute/00_README.md:30,98`、`01_layout_and_tensor_cpp.md:6` | 引用本地 `v4.5.0` 副本及文档路径 `media/docs/cute/01_layout.md` | `v4.9.0` 下 C++ CuTe 官方文档路径已迁至 **`media/docs/cpp/cute/`**，本教程统一锚定 `$CUTLASS_ROOT`（`third_party/cutlass` `v4.9.0`）。 | `third_party/cutlass/include/cutlass/version.h:37-39`；`third_party/cutlass/media/docs/cpp/cute/` |

---

## 10. 验证记录

### 10.1 构建环境与实际执行命令

- **软件版本**：CUTLASS `v4.9.0`（`$CUTLASS_ROOT = /home/hz/code/cpp/third_party/cutlass`）｜CUDA Toolkit `13.2.51`（`/usr/local/cuda-13.2/bin/nvcc`）｜GCC `11.4.0`｜CMake `3.22.1`。
- **宿主机硬件**：WSL2 Linux `6.6.87.2-microsoft-standard-WSL2`，本地检测到 GPU 为 `NVIDIA GeForce RTX 2060 (sm_75)`，Driver `595.79`。
- **CMake 构建与实际编译命令**：
  ```bash
  cmake -S /home/hz/code/cpp/src/cute_cpp/ch1 -B /home/hz/code/cpp/build/cute_cpp_ch1_sm120a
  cmake --build /home/hz/code/cpp/build/cute_cpp_ch1_sm120a --verbose
  ```
  `--verbose` 实测展开的 `nvcc` 编译命令完全包含要求的标志：
  ```text
  /usr/local/cuda-13.2/bin/nvcc -forward-unknown-to-host-compiler \
    -I/home/hz/code/cpp/third_party/cutlass/include \
    -O3 -arch=sm_120a --expt-relaxed-constexpr -lineinfo -std=c++17 \
    -x cu -c /home/hz/code/cpp/src/cute_cpp/ch1/ch01_minimal_gemm_layouts.cu ...
  ```

### 10.2 Host 端实跑与 `cuobjdump` / `nvcc --dryrun` 核验（[本地 Host 验证]）

1. 运行 `/home/hz/code/cpp/build/cute_cpp_ch1_sm120a/ch01_minimal_gemm_layouts` 实测输出（节选前 3 节，第 4 节完整输出 22 行 TikZ 代码）：
   ```text
   === 1. 静态整数 (C<N>/Int<N>/_N) 与动态整数混写算术 ===
   sum_static  = _96 (sizeof=1)
   prod_mixed  = 8192 (sizeof=4)
   zero_folded = _0 (sizeof=1)

   === 2. make_layout 缺省 LayoutLeft (列主序) vs LayoutRight (行主序) ===
   l_default (LayoutLeft)  = (_4,_8):(_1,_4) -> l_default(2,3)=14, l_default(5)=5
   l_right   (LayoutRight) = (_4,_8):(_8,_1) -> l_right(2,3)=19,   l_right(5)=9

   print_layout(l_right) [4x8 行主序 2D 偏移表]:
   (_4,_8):(_8,_1)
          0    1    2    3    4    5    6    7 
       +----+----+----+----+----+----+----+----+
    0  |  0 |  1 |  2 |  3 |  4 |  5 |  6 |  7 |
       +----+----+----+----+----+----+----+----+
    1  |  8 |  9 | 10 | 11 | 12 | 13 | 14 | 15 |
       +----+----+----+----+----+----+----+----+
    2  | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 |
       +----+----+----+----+----+----+----+----+
    3  | 24 | 25 | 26 | 27 | 28 | 29 | 30 | 31 |
       +----+----+----+----+----+----+----+----+

   make_layout((_1,4), LayoutLeft)  stride = (_0,_1)
   make_layout((_1,4), LayoutRight) stride = (_0,_1)

   === 3. 贯穿全书的 TN (K-major) GEMM 全局与 CTA 布局定义 ===
   layout_A  = (128,512):(512,_1) | rank=2, depth=1, size=65536, cosize=65536
   layout_B  = (256,512):(512,_1)
   layout_C  = (128,256):(256,_1)
   cta_tiler = (_128,_128,_64)
   ```
2. 运行 `/home/hz/code/cpp/build/cute_cpp_ch1_sm120a/ch01_exercises` 实测输出（练习 1 & 练习 2）：
   ```text
   === 练习 1：动静混合 Layout 与 is_static_v 检查 ===
   l_explicit = (4,_64):(_64,_1)
   l_default  = (4,_64):(_1,4)

   === 练习 2：嵌套层级布局 Layout<Shape<_2, (_2, _4)>, Stride<_4, (_2, _8)>> ===
   HierLayout = (_2,(_2,_4)):(_4,(_2,_8)) | rank=2, depth=2, size=16, cosize=31
   [... idx=0..15 全部与 §8 练习 2 对表逐项吻合 ...]
   (_2,(_2,_4)):(_4,(_2,_8))
          0    1    2    3    4    5    6    7 
       +----+----+----+----+----+----+----+----+
    0  |  0 |  2 |  8 | 10 | 16 | 18 | 24 | 26 |
       +----+----+----+----+----+----+----+----+
    1  |  4 |  6 | 12 | 14 | 20 | 22 | 28 | 30 |
       +----+----+----+----+----+----+----+----+
   ```
3. **`cuobjdump --list-elf` 与 `--list-ptx` 实测嵌入架构列表**：
   ```bash
   /usr/local/cuda-13.2/bin/cuobjdump --list-elf /home/hz/code/cpp/build/cute_cpp_ch1_sm120a/ch01_minimal_gemm_layouts
   /usr/local/cuda-13.2/bin/cuobjdump --list-ptx /home/hz/code/cpp/build/cute_cpp_ch1_sm120a/ch01_minimal_gemm_layouts
   /usr/local/cuda-13.2/bin/cuobjdump --list-elf /home/hz/code/cpp/build/cute_cpp_ch1_sm120a/ch01_exercises
   /usr/local/cuda-13.2/bin/cuobjdump --list-ptx /home/hz/code/cpp/build/cute_cpp_ch1_sm120a/ch01_exercises
   ```
   实测输出：
   ```text
   ELF file    1: ch01_minimal_gemm_layouts.sm_120a.cubin
   PTX file    1: ch01_minimal_gemm_layouts.sm_120.ptx
   PTX file    2: ch01_minimal_gemm_layouts.sm_120a.ptx
   ELF file    1: ch01_exercises.sm_120a.cubin
   PTX file    1: ch01_exercises.sm_120.ptx
   PTX file    2: ch01_exercises.sm_120a.ptx
   ```
4. **`nvcc --dryrun` 对比 `-arch=sm_120a` 与 `-gencode arch=compute_120a,code=sm_120a` 实测展开**：
   - 命令 A：`/usr/local/cuda-13.2/bin/nvcc -std=c++17 -O3 -arch=sm_120a --dryrun -c src/cute_cpp/ch1/ch01_minimal_gemm_layouts.cu -Ithird_party/cutlass/include`
     关键展开行（实测摘录）：
     ```text
     #$ gcc -std=c++17 -D__CUDA_ARCH__=1200 -D__CUDA_ARCH_LIST__=1200 -E ... -o "...compute_120.cpp1.ii"
     #$ "$CICC_PATH/cicc" ... -arch compute_120 ... -o "...compute_120.ptx"
     #$ ptxas -arch=compute_120 -m64 "...compute_120.ptx"
     #$ gcc -std=c++17 -D__CUDA_ARCH__=1200 -D__CUDA_ARCH_FEAT_SM120_ALL -D__CUDA_ARCH_SPECIFIC__=1200 -D__CUDA_ARCH_FAMILY_SPECIFIC__=1200 -D__CUDA_ARCH_LIST__=1200 -E ... -o "...compute_120a.cpp1.ii"
     #$ "$CICC_PATH/cicc" ... -arch compute_120a ... -o "...compute_120a.ptx"
     #$ ptxas -arch=sm_120a -m64 "...compute_120a.ptx" -o "...compute_120a.sm_120a.cubin"
     #$ fatbinary -64 ... "--image3=kind=ptx,sm=120,file=...compute_120.ptx" "--image3=kind=elf,sm=120a,file=...compute_120a.sm_120a.cubin" "--image3=kind=ptx,sm=120a,file=...compute_120a.ptx" ...
     ```
   - 命令 B：`/usr/local/cuda-13.2/bin/nvcc -std=c++17 -O3 -gencode arch=compute_120a,code=sm_120a --dryrun -c src/cute_cpp/ch1/ch01_minimal_gemm_layouts.cu -Ithird_party/cutlass/include`
     关键展开行（实测摘录）：
     ```text
     #$ gcc -std=c++17 -D__CUDA_ARCH__=1200 -D__CUDA_ARCH_FEAT_SM120_ALL -D__CUDA_ARCH_SPECIFIC__=1200 -D__CUDA_ARCH_FAMILY_SPECIFIC__=1200 -D__CUDA_ARCH_LIST__=1200 -E ... -o "...cpp1.ii"
     #$ "$CICC_PATH/cicc" ... -arch compute_120a ... -o "...ptx"
     #$ ptxas -arch=sm_120a -m64 "...ptx" -o "...cubin"
     #$ fatbinary -64 ... "--image3=kind=elf,sm=120a,file=...cubin" ...
     ```
   - 同时通过 `cuobjdump --dump-ptx ch01_minimal_gemm_layouts` 核验了生成的两份 PTX：`arch = sm_120` 段（第 4–106 行）中 `vprintf` 压栈常量为 `{1200, 0}` 与 `0`；`arch = sm_120a` 段（第 1038–1140 行）中为 `{1200, 1}` 与 `1`，且形参 `Layout<tuple<int,int>, tuple<int,C<1>>>` 的 `.param` 声明为 `12` 字节。

### 10.3 与预期差异（供后续章节避坑）

1. **`<cute/tensor.hpp>` 不传递引入 `<cute/arch/config.hpp>`**：最初预期包含 `<cute/tensor.hpp>` 即可读取 `CUTE_ARCH_TMA_SM90_ENABLED`，实测发现两者均未定义；必须显式 `#include <cute/arch/config.hpp>`（或引入具体硬件指令头文件如 `<cute/arch/copy_sm90_tma.hpp>`）。
2. **`-arch=sm_120a` 会额外跑一趟无 `_ALL` 宏的 `compute_120` PTX 趟**：不同于 `-gencode arch=compute_120a,code=sm_120a` 的单趟编译，`-arch=sm_120a` 会多跑一趟不带 `-D__CUDA_ARCH_FEAT_SM120_ALL` 的 `-arch compute_120` 预处理与 `cicc`，因此后续章节在设备代码中若需根据宏做编译期分支，不得对 `CUTE_ARCH_TMA_SM90_ENABLED` 写无条件 `#error`（除非改用 `-gencode arch=compute_120a,code=sm_120a`）。
3. **`LayoutRight` 下静态 `_1` 模态同样被折叠为步长 `_0`**：对 `(_1, 4)` 应用 `LayoutRight` 时，尽管右侧动态维度 `4` 已使前缀积变为动态 `int(4)`，`stride.hpp:316-318` 仍将左侧 `_1` 模态的步长强制置为静态 `_0`，从而避免了动态步长寄存器开销。

### 10.4 目标机 `c220`（`RTX 5070 Ti`, `sm_120`）实机验证记录（[c220 已验证]）

- **目标机基线**（日志 `verify_logs/20261209_c220.log`）：Ubuntu `22.04.5 LTS`（Kernel `6.8.0-149-generic`），`2 × NVIDIA GeForce RTX 5070 Ti`（Compute Capability `12.0`，Driver `580.196.07`），CUDA Toolkit `12.8.61`（`/usr/local/cuda/bin/nvcc`），GCC `11.4.0`。
- **构建与运行命令**：
  ```bash
  /usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_120a --expt-relaxed-constexpr -lineinfo \
    -isystem $CUTLASS_ROOT/include src/cute_cpp/ch1/ch01_minimal_gemm_layouts.cu -o ch01_minimal_gemm_layouts
  CUDA_VISIBLE_DEVICES=1 ./ch01_minimal_gemm_layouts --run-device
  CUDA_VISIBLE_DEVICES=1 ./ch01_exercises --run-device
  ```
- **设备端实跑输出（[c220 已验证]）**：
  1. `ch01_minimal_gemm_layouts --run-device`（第 5 节设备核函数部分，第 1–4 节与 Host 完全一致）：
     ```text
     === 5. Device 端 thread0() 打印与架构宏验证 ===
     [Host] Detected GPU: NVIDIA GeForce RTX 5070 Ti (sm_120)
     [Device thread0] __CUDA_ARCH__=1200, TMA_SM90_ENABLED=1, STSM_SM90_ENABLED=1
     [Device thread0] layout_A = (128,512):(512,_1)
     [Device thread0] layout_B = (256,512):(512,_1)
     ```
  2. `ch01_exercises --run-device`（练习 3 设备端部分）：
     ```text
     === 练习 3：<<<2, 64>>> 设备端线程过滤打印 ===
     [thread0()     ] blockIdx.x=0, threadIdx.x=0, layout=[thread(32, 1) ] blockIdx.x=1, threadIdx.x=32, tile_layout(2,5)=21
     (_4,_8):(_8,_1)
     ```
  全部构建与运行步骤退出码均为 `0`（`PASS`）。

---

## 11. 来源

1. **CUTLASS `v4.9.0` 官方文档（优先级 ①）**：
   - `media/docs/cpp/cute/00_quickstart.md:7-28,38-49,83-120`（C++17 Header-Only 要求、目录结构、`print`/`print_layout`/`print_tensor`/`print_latex`、`thread0()` 与设备端打印性能警告）
   - `media/docs/cpp/cute/01_layout.md:20-69,85-260,347-442`（动静态整数、`IntTuple`、`LayoutLeft` 默认构造、反字典序 `idx2crd`/`crd2idx`）
   - `media/docs/cpp/cute/0x_gemm_tutorial.md:80-127`（`A:(M,K)` / `B:(N,K)` / `C:(M,N)` 模态约定、M/N/K-major 与 BLAS `NT`/`TN` 映射表、静态 `cta_tiler`）
   - `media/docs/cpp/blackwell_functionality.md:663-680`（`sm120` 窄精度/块缩放仅支持 `TN` K-major 布局）
2. **CUTLASS `v4.9.0` 头文件源码（优先级 ③，核对真实签名）**：
   - `include/cute/numeric/integral_constant.hpp:41-48,77-120,126-198,216-344`（`C<v>`、`Int<v>`、`_N` 预定义列表、Traits、静态算术与 `C<0>` 吸收元特化）
   - `include/cute/util/type_traits.hpp:162`（`is_std_integral`）
   - `include/cute/config.hpp:153-163`（`CUTE_STATIC_V`、`CUTE_STATIC_ASSERT_V`、`CUTE_INVALID_CONTROL_PATH`）
   - `include/cute/int_tuple.hpp:51-127,193-216,264-280,441-452`（`get`、`rank`、`shape`、`depth`、`size`、`congruent`）
   - `include/cute/stride.hpp:57-247,277-405`（2/3 参 `crd2idx` 与 `idx2crd`、`LayoutLeft`/`LayoutRight`、`compact_major` 静态 `_1` 零步长优化）
   - `include/cute/layout.hpp:62-183,332-409,496-674`（`make_shape`/`make_stride`/`make_coord`、`Layout` EBO 定义、`make_layout`、`coshape`/`cosize`）
   - `include/cutlass/arch/config.h:155-174`、`include/cute/arch/config.hpp:33,56-63,96-101`（`sm_120` vs `sm_120a` 特性宏开关）
   - `include/cute/util/debug.hpp:92-162`、`include/cute/util/print.hpp:66-205`、`include/cute/util/print_tensor.hpp:46-85`、`include/cute/util/print_latex.hpp:83-120`
