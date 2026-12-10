---
title: "CuTe C++ 03 · Tensor 存储引擎、分块投影（Step）与 copy_if 边界谓词"
tags:
  - cute
  - cute-cpp
  - cutlass
  - sm120
  - tensor
  - predication
cutlass_version: "v4.9.0"
status: "verified"
sources:
  - "media/docs/cpp/cute/03_tensor.md"
  - "media/docs/cpp/cute/04_algorithms.md"
  - "media/docs/cpp/cute/0y_predication.md"
  - "media/docs/cpp/cute/0x_gemm_tutorial.md"
  - "examples/cute/tutorial/tiled_copy.cu"
  - "examples/cute/tutorial/tiled_copy_if.cu"
  - "examples/cute/tutorial/sgemm_sm80.cu"
  - "include/cute/tensor_impl.hpp"
  - "include/cute/pointer.hpp"
  - "include/cute/underscore.hpp"
  - "include/cute/container/array_aligned.hpp"
  - "include/cute/container/alignment.hpp"
  - "include/cute/algorithm/copy.hpp"
  - "include/cute/algorithm/clear.hpp"
  - "include/cute/algorithm/fill.hpp"
  - "include/cute/algorithm/axpby.hpp"
  - "include/cute/int_tuple.hpp"
  - "include/cutlass/arch/arch.h"
---

# CuTe C++ 03 · `Tensor` 存储引擎、分块投影（`Step`）与 `copy_if` 边界谓词

> **一句话导读**：把前两章构造的 `Layout` 与 `Swizzle` 绑定到真实的 GMEM / SMEM / RMEM 内存上——厘清 C++ `Tensor<Engine, Layout>` 的非拥有视图（`ViewEngine`）与拥有型寄存器数组（`ArrayEngine`）边界、无 `SmemAllocator` 下的 `SharedStorage` + `array_aligned` 对齐与动态共享内存实测探测、4 参数 `local_tile(..., Step<_1,X,_1>{})` 维度投影，以及 `make_identity_tensor` + `elem_less` + `copy_if` 非整除边界防越界搬运。配套双架构 CMake 工程位于 `src/cute_cpp/ch3/`。

---

## 1. 本章目标

1. 掌握 `Tensor<Engine, Layout>` 的两类底层存储引擎：`ViewEngine`（配合 `make_gmem_ptr` / `make_smem_ptr` 标记地址空间）与 `ArrayEngine`（内联定长寄存器数组），理解为何非静态 `Layout` 调用 `make_tensor<T>` 必然在编译期失败。
2. 掌握 C++ 共享内存标准工程范式：`SharedStorage` 结构体 + `cute::array_aligned<T, cosize_v<SmemLayout>, Alignment>`（查清默认 `16` 字节对齐的头文件来源），以及超过默认 48 KiB 时的动态共享内存探测与 `cudaFuncSetAttribute` 配置规范。
3. 掌握 C++ 张量圆括号索引 `T(i, j)`、`cute::_` 切片、`group_modes<B, E>`，以及 4 参数 `local_tile(mA, cta_tiler, cta_coord, Step<_1, X, _1>{})` 的维度投影机制。
4. 掌握 `make_identity_tensor` + `elem_less` + `cute::copy_if` 处理非整除尾块（以奇素数尺寸 `M=1003, N=509` `half_t` 矩阵为例），通过 `compute-sanitizer --tool memcheck` 正反例对比证明越界保护的必要性。
5. **贯穿 GEMM 拼图（第 3 块）**：将第 1 章的全局布局、第 2 章的 3 级流水 Swizzled SMEM 布局封装为 96 KiB `GemmSharedStorage`，打通 CTA 级 `(M, N, K)` 三矩阵投影切分与带边界保护的 GMEM ↔ SMEM 通用分块搬运。

---

## 2. 前置知识

- **`local_tile` / `local_partition` 与坐标谓词思想**：直接复用 [[notebook/cute_dsl/02_tensor_slicing#2. 切片操作：local_tile 和 local_partition|CuTe DSL 02 §2 切片操作]] 与 [[notebook/cute_dsl/02_tensor_slicing#4. 边界处理：坐标 tensor + 谓词（不是 mask，也不是重切 Layout）|CuTe DSL 02 §4 坐标张量与谓词]]，不再重复“为什么不能在运行期动态重切编译期 Tiler”的概念推导。
- **前两章已建好的 C++ 基石与避坑记录**：
  - [[notebook/cute_cpp/01_static_integers_and_layout#10.3 与预期差异（供后续章节避坑）|第 1 章 §10.3]]：Kernel 启动后必须连查 `cudaGetLastError()` 与 `cudaDeviceSynchronize()`。
  - [[notebook/cute_cpp/02_layout_algebra_and_swizzle#10.3 与预期差异（供后续章节避坑）|第 2 章 §10.3]]：Swizzled SMEM 布局属于 `ComposedLayout`，其 `stride()` 已被 `= delete`，分配 SMEM 数组容量一律用 `cosize_v<SmemLayout>`。

在 DSL 阶段，你在 FlashAttention 实测中已经验证过共享内存对齐要求以及尾块越界垃圾值（如 `NaN`）污染累加器的危害：

> [!note] 我的实验
> - `notebook/cute_dsl/flash_opt.html:673`（已实测 · 规则 `#D`）：
>   `ldmatrix/cp.async 访问的 smem 必须 byte_alignment=16`
> - `notebook/cute_dsl/flash_opt.html:792`（已实测 · §7.1 边界模式表）：
>   `cp.async 无验证过的逐行 predicate API（已实测）；V 行 NaN/Inf 位型 → P=0×NaN=NaN 污染累加器，mask 救不回——垃圾必须写 0 消灭`

这两条结论在 C++ 中分别对应本章的两个核心动作：① 用 `cute::array_aligned` 在类型层面强制 SMEM 基址对齐；② 在 `copy_if` 搬运尾块进入 SMEM 前先调 `cute::clear(tSsTile)` 将越界槽位显式清零。

---

## 3. 核心概念

### 3.1 `Tensor<Engine, Layout>`：`ViewEngine` vs `ArrayEngine`

在 CuTe C++ 中，`Tensor<Engine, Layout>` 由**存储引擎 `Engine`**（持有一个随机访问迭代器 `.begin()`）与**布局 `Layout`** 复合而成，下标求值 `tensor(c)` 本质就是 `data()[layout()(c)]`（`media/docs/cpp/cute/03_tensor.md:7-11,188-191`、`include/cute/tensor_impl.hpp:135-153`）。根据**是否拥有底层内存所有权**，`make_tensor` 自动分派为两类截然不同的 `Engine`（`tensor_impl.hpp:352-414`）：

| 维度 | 非拥有型视图 `ViewEngine<Iter>`（及 `ConstViewEngine`） | 拥有型容器 `ArrayEngine<T, N>` | 头文件与文档依据 |
|---|---|---|---|
| **构造入口** | 第 1 参数可解引用：`make_tensor(iter, layout_or_args...)` | 带显式元素类型模板参数：`make_tensor<T>(static_layout_or_args...)`（及 `make_tensor_like` / `make_fragment_like`） | `include/cute/tensor_impl.hpp:358-383,395-474` |
| **地址空间标签** | 强烈推荐用 `make_gmem_ptr(p)` / `make_smem_ptr(p)` / `make_rmem_ptr(p)` 包装裸指针，供 `copy` 编译期校验并派发硬件指令 | 内联分配在当前栈帧（Kernel 内即线程寄存器 RMEM；或放入 `SharedStorage` 结构体作为 SMEM 成员） | `include/cute/pointer.hpp:86-185`；`03_tensor.md:57-74` |
| **拷贝与析构语义** | **浅拷贝**（类似裸指针）：复制 `Tensor` 只复制指针和动态整数，修改副本直接写穿原内存 | **深拷贝**（类似 `std::array<T, N>`）：复制 `Tensor` 会逐元素拷贝整段内联数组（泛型函数传参务必用引用 `Tensor&` / `Tensor const&`！） | `media/docs/cpp/cute/03_tensor.md:77-92`；本章 `ch03_tensor_step_host.cu:25-43` **[本地 Host 验证]** |
| **对 `Layout` 的约束** | 支持任意静态、动态或动静混合 `Layout` | **`Layout` 的 `Shape` 与 `Stride` 必须 100% 纯静态（`is_static`）**，数组长度固定为 `N = cosize_v<Layout>` | `include/cute/tensor_impl.hpp:70-84,370-382` |

#### 演示：非静态 `Layout` 调用 `make_tensor<T>` 的真实编译失败（[本地 Host 验证]）

若在 `make_tensor<int>(make_shape(M, _8{}))` 中混入运行期变量 `int M = 4;`（对应 `src/cute_cpp/ch3/CMakeLists.txt:52` 的独立目标 `ch03_dynamic_owning_fail`），本地执行 `cmake --build build/cute_cpp_ch3 --target ch03_dynamic_owning_fail` 得到的真实 `nvcc` 关键报错行如下（**[本地 Host 验证]**）：

```text
/home/hz/code/cpp/third_party/cutlass/include/cute/tensor_impl.hpp(370): error: static assertion failed with "Dynamic owning tensors not supported"
        static_assert((is_static<Arg0>::value && ... && is_static<Args>::value),
        ^
          detected during:
            instantiation of "auto cute::MakeTensor<T>::operator()(const Arg0 &, const Args &...) const [with T=int, Arg0=cute::tuple<int, cute::_8>, Args=<>]" at line 401
            instantiation of "auto cute::make_tensor<T,Args...>(const Args &...) [with T=int, Args=<cute::tuple<int, cute::_8>>]" at line 51 of /home/hz/code/cpp/src/cute_cpp/ch3/ch03_tensor_step_host.cu

/home/hz/code/cpp/third_party/cutlass/include/cute/layout.hpp(673): error: name followed by "::" must be a class or namespace name
  static constexpr auto cosize_v = cosize_t<Layout>::value;
                                   ^
```

这两处报错把底层机制暴露得一清二楚：① `MakeTensor` 在第 `370` 行用 `static_assert` 主动拦截了非空类参数；② 更本质地，紧接着第 `380` 行实例化 `ArrayEngine<int, cosize_v<Layout>>` 时，由于动态布局的 `cosize_t<Layout>` 是普通 `int` 而非 `cute::C<N>`，取 `::value` 直接在 C++ 类型层面崩溃——CUDA Kernel 内绝不支持运行期变长寄存器数组分配。

---

### 3.2 `SharedStorage`、`array_aligned` 对齐来源与动态共享内存实测探测

#### 1. `cute::array_aligned` 的对齐字节数从哪来？（[本地 Host 验证]）

C++ 没有 DSL 的运行期 `SmemAllocator`。工业级 CuTe C++ 内核（如 `examples/cute/tutorial/sgemm_sm80.cu:44-52,108-112`）统一把所有共享内存缓冲区收进一个 `SharedStorage` 模板结构体中，底层依靠 `cute::array_aligned` 保证首地址对齐。

核查 `include/cute/container/array_aligned.hpp:39-40` 与 `include/cute/container/alignment.hpp:51-55`：

```cpp
// include/cute/container/alignment.hpp:51-55
#if defined(__CUDACC__)
#  define CUTE_ALIGNAS(n) __align__(n)
#else
#  define CUTE_ALIGNAS(n) alignas(n)
#endif

// include/cute/container/array_aligned.hpp:39-40
template <class T, size_t N, size_t Alignment = 16>
struct CUTE_ALIGNAS(Alignment) array_aligned : cute::array<T,N> {};
```

- **默认对齐为 `16` 字节**：当省略第 3 模板参数（写 `cute::array_aligned<half_t, cosize_v<SmemLayout>>`，或像 `sgemm_sm80.cu:50` 写 `cute::ArrayEngine<half_t, cosize_v<SmemLayout>>`，其在 `tensor_impl.hpp:73-75` 对整字节类型直接映射到 `array_aligned<T, N>`）时，对齐字节数来自默认模板实参 **`Alignment = 16`**，满足 128-bit 向量化读写、`cp.async`（16B）与 `ldmatrix` 的 16B 对齐要求。
- **何时需要显式传 `128`**：当后续第 5B 章引入 TMA（硬件张量内存加速器要求 SMEM 起始地址按 **128 Bytes** 对齐）时，不能依赖默认的 `16`，必须显式传入第 3 模板实参 `cute::array_aligned<half_t, cosize_v<SmemLayout>, 128>`（在 `ch03_tensor_step_host.cu:63-67` 中经 `static_assert(alignof(...) == 128)` 验证，**[本地 Host 验证]**）。

#### 2. 动态共享内存容量：绝不预设单 Block 上限，先探测再申请

在第 2 章中我们算出了贯穿 GEMM 的 3 级流水共享内存需求：`sA`（`48 KiB`）+ `sB`（`48 KiB`）= **`98304` Bytes（`96.0 KiB`）**。

核查 `include/cutlass/arch/arch.h:45-47,118-121`，CUTLASS 头文件针对 Blackwell 架构定义了如下编译期常量标识符：
- `cutlass::arch::sm120_smem_capacity_bytes`（第 `47` 行，`constexpr int = 101376`）
- `cutlass::arch::Sm120::kSharedMemoryCapacityBytes`（第 `120` 行，`static int const = sm120_smem_capacity_bytes`）
- （对照数据中心 Blackwell：`cutlass::arch::sm100_smem_capacity_bytes = 232448` 第 `45` 行，`sm107_smem_capacity_bytes = 334848` 第 `46` 行。）

**工程铁律：不要不经查询就把 `101376` 预设为任意 Kernel 的单 Block 动态共享内存可申请上限**，原因有三：
1. **默认门限拦截**：几乎所有现代架构的默认单 Block 共享内存上限（`cudaDevAttrMaxSharedMemoryPerBlock`）都是 **`49152` Bytes（48 KiB）**。凡动态 SMEM 超过默认上限，Host 启动前**必须**调用 `cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes)` 显式申请 Opt-in 容量（如 `sgemm_sm80.cu:412-415`），且该值必须与 `<<<grid, block, smem_bytes>>>` 的第 3 启动参数一致。
2. **驱动保留区与每 SM 总量差值**：整块 SM 的物理共享内存（`cudaDevAttrMaxSharedMemoryPerMultiprocessor`）可能会被驱动扣除每 Block 保留区（`cudaDevAttrReservedSharedMemoryPerBlock`），剩余部分才反映在 `cudaDevAttrMaxSharedMemoryPerBlockOptin` 中。
3. **内核自身静态 `__shared__` 占用扣除**：若同一个 Kernel 内还声明了静态 `__shared__` 变量（可通过 `cudaFuncGetAttributes(&fattr, kernel)` 查 `fattr.sharedSizeBytes`，例如后续 TMA 章节的静态/对齐 `mbarrier` 若放在静态区），则该 Kernel 实际可设的动态 SMEM 上限必须满足 `fattr.sharedSizeBytes + dyn_bytes <= MaxSharedMemoryPerBlockOptin`！

为此我们在 `src/cute_cpp/ch3/ch03_smem_probe.cu` 中编写了完整的运行时探测程序（查询上述 4 项 `cudaDeviceGetAttribute` + `cudaFuncGetAttributes` + 4 字节步进二分法实测 `cudaFuncSetAttribute` 与 `<<<1, 32, bytes>>>` 首尾字节真实读写）：
- **目标机 `c220`（`RTX 5070 Ti`, `sm_120`, Driver `580.196.07`, CUDA `12.8.61`）实测结果（[c220 已验证]）**：
  - `MaxSharedMemoryPerMultiprocessor = 102400 Bytes (100.00 KiB)`
  - `MaxSharedMemoryPerBlock (default) = 49152 Bytes (48.00 KiB)`
  - `ReservedSharedMemoryPerBlock (driver) = 1024 Bytes (1.00 KiB)`
  - `MaxSharedMemoryPerBlockOptin = 101376 Bytes (99.00 KiB)`
  - **关键机制水落石出**：物理 SM 总共享内存为 **`100.00 KiB`（`102400` Bytes）**，驱动每 Block 保留 **`1.00 KiB`（`1024` Bytes）**，因此静态 SMEM 为 `0` 的内核单 Block 最大可申请动态 SMEM 恰好等于 $102400 - 1024 = \mathbf{101376}$ **Bytes（`99.00 KiB`）**（与 `cutlass::arch::sm120_smem_capacity_bytes` 完全吻合）！实测 `98304` Bytes（贯穿 GEMM `96.0 KiB` 3 级流水，余留 `3072` Bytes 静态区余量）与 `101376` Bytes 均 `SetAttr=OK | Launch&RW=PASS`，而仅多加 4 字节的 `101380` Bytes 及 `102400` Bytes 立即 `SetAttr=FAIL`（完整输出见 §8 练习 2 与 §10.5）。
- **本地机器交叉对照（`[本地 sm_75 逻辑验证]，非目标机`）**：在本地 `RTX 2060 (sm_75)` 上运行 `ch03_smem_probe_sm75`，实测 `PerMultiprocessor = 65536` Bytes、`Reserved = 0` Bytes、`PerBlockOptin = 65536` Bytes，`98304` Bytes 按预期 `SetAttr=FAIL`。

---

### 3.3 索引、`_` 切片、`group_modes` 与 4 参数 `local_tile(..., Step)` 投影

#### 1. 圆括号多维访问、`_` 切片与 `group_modes<B, E>`

- **多维索引一律用圆括号 `T(i, j)`**（`media/docs/cpp/cute/03_tensor.md:21-26,179-216`）：C++17 中 `operator[]` 只接受单个参数（多维用 `[]` 必须包成 `T[make_coord(i, j)]`），因此工程代码统一写 `T(i, j)`。
- **下划线切片 `cute::_`（对应 DSL 的 `None`）**（`include/cute/underscore.hpp:40-46`、`03_tensor.md:235-275`）：在坐标中传入 `_` 会做两件事——把非 `_` 坐标产生的偏移累加进底层指针 `data()`，并只保留与 `_` 配对的模态生成降维子张量（结果的 `rank` 等于切片参数中 `_` 的个数）。例如对 3D 流水 SMEM 张量 `sA`（形状 `(_128, _64, _3)`），`sA(_, _, pipe)` 直接返回第 `pipe` 级流水缓冲区的 2D 子张量 `(_128, _64)`。
- **`group_modes<B, E>(tensor)`**（`include/cute/tensor_impl.hpp:694-713`）：将半开区间 `[B, E)` 内的模态打包进一层嵌套元组而不改变数据指针。例如 `copy.hpp:91-93` 内部正是用 `group_modes<1, R>(src)` 把任意高维 `(CPY, CPY_M, CPY_K, ...)` 统一折叠成 2D `(CPY, Rest)` 来展开拷贝循环。

#### 2. 4 参数 `local_tile` 的 `Step` 投影机制与全 CTA 手算对表（[本地 Host 验证]）

在 GEMM 中，问题空间有 $(M, N, K)$ 三个轴，CTA 分块器是三维 `cta_tiler = (bM, bN, bK)`，当前 CTA 的三维网格坐标是 `cta_coord = make_coord(blockIdx.x, blockIdx.y, _)`（M 取第 `blockIdx.x` 块，N 取第 `blockIdx.y` 块，K 维用 `_` 保留全部 `K / bK` 个块供主循环遍历）。

然而，输入输出矩阵 `mA:(M,K)`、`mB:(N,K)`、`mC:(M,N)` 各自只有 **2 个模态**！为了不必给每个矩阵手拆单独的 2D Tiler 和 2D Coord，CuTe 提供了 **4 参数投影版 `local_tile`**（`include/cute/tensor_impl.hpp:1061-1069`、`media/docs/cpp/cute/0x_gemm_tutorial.md:131-137`）：

```cpp
// include/cute/tensor_impl.hpp:1061-1069
template <class Tensor, class Tiler, class Coord, class Proj>
CUTE_HOST_DEVICE auto
local_tile(Tensor&& tensor, Tiler const& tiler, Coord const& coord, Proj const& proj) {
  return local_tile(static_cast<Tensor&&>(tensor),
                    dice(proj, tiler),
                    dice(proj, coord));
}
```

打开 `include/cute/underscore.hpp:46,138-193` 看 `X` 与 `dice` 的真身：
- **`using X = Underscore;`**（`:46`）：`cute::X` 就是下划线类型 `Underscore` 的类型别名（语义上表示“在此处打叉剔除”）。
- **`dice(proj, tuple)` 与 `slice` 恰好互补**：`slice` 只保留配对 `Underscore` 的元素，而 **`dice` 只保留配对整数（如 `_1`）的元素，把配对 `X`（`Underscore`）位置的元素同时从 `tiler` 和 `coord` 中剔除**！

这与你在 Python DSL 写的 `proj=(1, None, 1)` 一一对应：

| 目标矩阵 | C++ 4 参数 `local_tile` 写法 | `dice` 剔除 `X` 后的等效 3 参数调用 | 输出形状 | 对应 CuTe DSL 写法 |
|---|---|---|---|---|
| `mA : (M, K)` | `local_tile(mA, cta_tiler, cta_coord, Step<_1, X, _1>{})` | `local_tile(mA, (bM, bK), (bidx, _))` | `(bM, bK, K/bK)` | `cute.local_tile(mA, cta_tiler, (bidx, bidy, None), proj=(1, None, 1))` |
| `mB : (N, K)` | `local_tile(mB, cta_tiler, cta_coord, Step<X, _1, _1>{})` | `local_tile(mB, (bN, bK), (bidy, _))` | `(bN, bK, K/bK)` | `cute.local_tile(mB, cta_tiler, (bidx, bidy, None), proj=(None, 1, 1))` |
| `mC : (M, N)` | `local_tile(mC, cta_tiler, cta_coord, Step<_1, _1, X>{})` | `local_tile(mC, (bM, bN), (bidx, bidy))` | `(bM, bN)` | `cute.local_tile(mC, cta_tiler, (bidx, bidy, None), proj=(1, 1, None))` |

**小尺寸张量手算对表（`M=4, N=6, K=4`, `cta_tiler=(_2, _3, _2)`）**：
设元素值直接编码全局行列号：$A(m, k) = 10m + k$，$B(n, k) = 100n + k$，$C(m, n) = 1000m + n$。共 $2 \times 2 = 4$ 个 CTA，$K$ 维分为 $4 / 2 = 2$ 个 `k_tile`（`k_tile = 0` 对应 $k \in \{0,1\}$，`k_tile = 1` 对应 $k \in \{2,3\}$）：
- **手算推导**：
  - `CTA (bidx=1, bidy=0)`：`Step<_1, _1, X>` 选出 `m ∈ {2,3}, n ∈ {0,1,2}` $\implies$ `gC` 起点 `(2,0)`、终点 `(3,2)`，值 `[2000 2001 2002; 3000 3001 3002]`；`Step<_1, X, _1>` 忽略 `bidy=0`，选出 `m ∈ {2,3}`，`k_tile=1` 起点 `(2,2)` 值 `[22 23; 32 33]`；`Step<X, _1, _1>` 忽略 `bidx=1`，选出 `n ∈ {0,1,2}`，`k_tile=1` 起点 `(0,2)` 首行 `[2 3]`、末行 `[202 203]`。
  - `CTA (bidx=0, bidy=1)`：`gC` 落入右半区 `(0,3)..(1,5)` 值 `[3 4 5; 1003 1004 1005]`；`gA` 复用上半区 `m ∈ {0,1}`；`gB` 切换到下半区 `n ∈ {3,4,5}`（`k_tile=0` 起点 `(3,0)` 首行 `[300 301]`、末行 `[500 501]`）。
- 在 `ch03_tensor_step_host.cu:81-137` 中运行打印，4 个 CTA × 2 个 `k_tile` 的起点坐标与全部元素值与手算 100% 吻合（完整实测输出见 §9.2，**[本地 Host 验证]**）。

---

### 3.4 `make_identity_tensor`、`elem_less` 与 `copy_if` 非整除边界谓词

当问题尺寸 $(M, N)$ 不能被静态 CTA Tiler `(_64, _64)` 整除时（例如本章实测的奇素数规模 **`M = 1003, N = 509`**，`16 × 64 = 1024 > 1003`，`8 × 64 = 512 > 509`），`local_tile` 底层的 `zipped_divide` 会自动向上取整（`media/docs/cpp/cute/0y_predication.md:13-25`）。尾块线程一旦解引用越界坐标，就会产生越界全局内存读写（UB）。

CuTe 标准四步谓词法（`0y_predication.md:58-71`、`examples/cute/tutorial/tiled_copy_if.cu:99-129`）：

1. **创建全局恒等坐标张量 `make_identity_tensor(shape(mS))`**（`include/cute/tensor_impl.hpp:497-500`）：
   它不分配任何物理内存，内部绑定一个 `IntTuple` 计数迭代器——对它求值 `cS(m, n)` 直接返回逻辑坐标元组 `(m, n)` 本身！
2. **对坐标张量施加与数据张量一模一样的分块与线程分区**（铁律！）：
   - 数据路径：`mS` $\xrightarrow{\text{local\_tile}}$ `gS` $\xrightarrow{\text{thr\_copy.partition\_S}}$ `tSgS`（形状 `(CPY, CPY_M, CPY_N)`）；
   - 坐标路径：`cS` $\xrightarrow{\text{local\_tile}}$ `cTile` $\xrightarrow{\text{thr\_copy.partition\_S}}$ `tScS`（形状同为 `(CPY, CPY_M, CPY_N)`，但每个槽位返回该元素对应的全局坐标 `(m, n)`）。
3. **用 `elem_less` 生成寄存器布尔谓词张量**：
   - 为什么不能写 `tScS(i) < problem_shape`？`include/cute/int_tuple.hpp:720-735` 专门注释说明：为了防止用户混淆字典序、反字典序与逐分量比较，**CuTe 故意没有为 `cute::tuple` 重载 `<` 运算符**，而是显式提供逐分量全部小于函数 **`elem_less(coord, bound)`**（`int_tuple.hpp:885-894`，对二维坐标即 `m < M && n < N`）！
   - 分配拥有型布尔寄存器张量 `Tensor tSpS = make_tensor<bool>(shape(tScS));`（因为 `tScS` 的形状由静态 `cta_tiler` 与静态 `TiledCopy` 决定，纯静态！），循环填入 `tSpS(i) = elem_less(tScS(i), problem_shape);`。
4. **清零 SMEM 后调用 `cute::copy_if`**（`include/cute/algorithm/copy.hpp:49-100,426-432`）：
   - 先执行 `clear(tSsTile)`（`include/cute/algorithm/clear.hpp:57`）把本线程负责的 SMEM 槽位写 `0`；
   - 再调 `copy_if(tiled_copy, tSpS, tSgS, tSsTile)`：仅当 `tSpS` 对应位置为 `true` 时才真正发起 GMEM 读取与 SMEM 写入；`__syncthreads()` 后同理调 `copy_if(tiled_copy, tSpS, tDsTile, tDgD)` 安全写回 GMEM。
   - **重要前置约束（`tiled_copy_if.cu:55`）**：若使用打包向量化 `UniversalCopy<uint128_t>`（单条指令一次读写 8 个 `half_t` = 16B），则矩阵连续维长度与行步长必须能被向量长度 `8` 整除（首地址 16B 对齐且单条指令不跨边界）。对于 `M = 1003, N = 509` 这种**行宽为奇素数**（第 1 行偏移 `509 × 2 = 1018` Bytes 仅 2B 对齐）的任意未填充矩阵，必须使用逐元素 **`Copy_Atom<UniversalCopy<half_t>, half_t>`**，实现任意奇偶尺寸的逐元素精确掩码。

---

## 4. 最小示例

本章配套工程 `src/cute_cpp/ch3/` 包含三份独立源码（CMake 同时生成 `sm_120a` 目标与本地 `sm_75` 逻辑验证目标）：
1. `ch03_tensor_step_host.cu`（**[c220 已验证]** / **[本地 Host 验证]**）：`ViewEngine` vs `ArrayEngine`（含 `CH03_TRIGGER_DYNAMIC_OWNING_ERROR` 编译报错开关）、`GemmSharedStorage` 16B/128B 对齐验证，以及 `M=4, N=6, K=4` 全 CTA `Step` 投影对表。
2. `ch03_copy_if_predication.cu`（`sm_120a` 版为 **[c220 已验证]**；`sm_75` 版为 **`[本地 sm_75 逻辑验证]，非目标机`**）：完整实现 `M=1003, N=509` `half_t` 的 GMEM → Swizzled SMEM → GMEM 谓词安全搬运及 `--no-pred` 越界反例。核心核函数如下（改编自 CUTLASS `v4.9.0` `examples/cute/tutorial/tiled_copy_if.cu:95-130` 与 `media/docs/cpp/cute/0y_predication.md:143-223`）：

```cpp
// 文件：src/cute_cpp/ch3/ch03_copy_if_predication.cu（核函数部分）
template <class Element, class SmemLayout>
struct TileSharedStorage {
  cute::array_aligned<Element, cute::cosize_v<SmemLayout>> smem_tile; // 默认 16B 对齐
};

template <bool UsePredication, class ProblemShape, class CtaTiler, class SmemLayout, class TiledCopy>
__global__ void gmem_smem_gmem_copy_kernel(half_t const* __restrict__ S_ptr,
                                           half_t*       __restrict__ D_ptr,
                                           ProblemShape problem_shape,
                                           CtaTiler     cta_tiler,
                                           SmemLayout   smem_layout,
                                           TiledCopy    tiled_copy) {
  auto [M, N] = problem_shape;

  Tensor mS = make_tensor(make_gmem_ptr(S_ptr), make_shape(M, N), make_stride(N, _1{}));
  Tensor mD = make_tensor(make_gmem_ptr(D_ptr), make_shape(M, N), make_stride(N, _1{}));
  Tensor cS = make_identity_tensor(shape(mS)); // (M, N) -> 逻辑坐标 (m, n)

  auto cta_coord = make_coord(int(blockIdx.x), int(blockIdx.y));
  Tensor gS    = local_tile(mS, cta_tiler, cta_coord); // (_64, _64)
  Tensor gD    = local_tile(mD, cta_tiler, cta_coord); // (_64, _64)
  Tensor cTile = local_tile(cS, cta_tiler, cta_coord); // (_64, _64) -> (m, n)

  extern __shared__ char raw_smem[];
  using Storage = TileSharedStorage<half_t, SmemLayout>;
  Storage& storage = *reinterpret_cast<Storage*>(raw_smem);
  Tensor sTile = make_tensor(make_smem_ptr(storage.smem_tile.begin()), smem_layout);

  ThrCopy thr_copy = tiled_copy.get_slice(threadIdx.x);
  Tensor tSgS    = thr_copy.partition_S(gS);    // (CPY, CPY_M, CPY_N)
  Tensor tSsTile = thr_copy.partition_D(sTile); // (CPY, CPY_M, CPY_N)
  Tensor tDsTile = thr_copy.partition_S(sTile); // (CPY, CPY_M, CPY_N)
  Tensor tDgD    = thr_copy.partition_D(gD);    // (CPY, CPY_M, CPY_N)
  Tensor tScS    = thr_copy.partition_S(cTile); // (CPY, CPY_M, CPY_N) -> (m, n)

  clear(tSsTile);

  if constexpr (UsePredication) {
    Tensor tSpS = make_tensor<bool>(shape(tScS));
    CUTE_UNROLL
    for (int i = 0; i < size(tSpS); ++i) {
      tSpS(i) = elem_less(tScS(i), problem_shape);
    }
    copy_if(tiled_copy, tSpS, tSgS, tSsTile);
    __syncthreads();
    copy_if(tiled_copy, tSpS, tDsTile, tDgD);
  } else {
    copy(tiled_copy, tSgS, tSsTile);
    __syncthreads();
    copy(tiled_copy, tDsTile, tDgD);
  }
}
```

3. `ch03_smem_probe.cu`（`sm_120a` 版为 **[c220 已验证]**；`sm_75` 版为 **`[本地 sm_75 逻辑验证]，非目标机`**）：查询 `MaxSharedMemoryPerMultiprocessor` / `MaxSharedMemoryPerBlockOptin` / `ReservedSharedMemoryPerBlock` 与 `cutlass::arch::sm120_smem_capacity_bytes`，并用二分法实测 `cudaFuncSetAttribute` + 首尾字节读写上限。

---

## 5. 逐行解读

- **`ch03_copy_if_predication.cu` 第 31–33 行**：`mS`、`mD` 用 `make_gmem_ptr` 打上 `gmem_ptr` 类型标签（`is_gmem_v == true`）；`cS` 用 `make_identity_tensor(shape(mS))` 生成零存储开销的虚拟坐标张量。
- **第 36–39 行 & 第 48–53 行（同构分区链）**：`cS` 严格复刻 `mS` 的两步切分 `local_tile(..., cta_coord)` $\to$ `thr_copy.partition_S(...)`。注意第 51 行从 SMEM 写回 GMEM 时，源侧 `tDsTile` 调用的是 `partition_S(sTile)`，目的侧 `tDgD` 调用的是 `partition_D(gD)`——严格区分 `S`（Source）与 `D`（Destination）角色。
- **第 56 行**：`clear(tSsTile)` 在本线程分区上把 SMEM 清零。由于所有 256 个线程的 `tSsTile` 合起来无重叠覆盖整个 `64×64` `sTile`，无需额外分支即可消灭尾块未写入区的垃圾位模式。
- **第 59–68 行**：`make_tensor<bool>(shape(tScS))` 创建每线程 `1 × 4 × 4 = 16` 字节的寄存器谓词片段；注意第 65 行传给 `copy_if` 的第 1 参数是 **`tiled_copy`** 而非 `thr_copy`（`include/cute/algorithm/copy.hpp:452` 已将 `copy_if(ThrCopy, ...)` 显式 `= delete`！）；两段拷贝之间必须插入 `__syncthreads()` 确保全 CTA 完成 SMEM 写入后再读取。
- **第 127–133 行**：Host 侧复用第 2 章的 `Swizzle<3, 3, 3>` 原子通过 `tile_to_shape(swizzle_atom, cta_tiler)` 生成 `64×64` 无冲突 SMEM 布局，把第 2 章的纯 Host 布局真正跑在了 GPU 共享内存硬件上。

---

## 6. 与 DSL 的对照

以下条目取自 [[03_dsl_cpp_mapping]] §2.2 并经 `$CUTLASS_ROOT` 头文件核实：

| 概念 | CuTe DSL (Python) 写法 | CuTe C++ (`cute::`) 写法 | 语义差异与迁移要点 | 依据（`v4.9.0`） |
|---|---|---|---|---|
| 外部全局张量导入 | `from_dlpack(torch_t).mark_layout_dynamic()` | **无直接对应**（直接对裸指针调 `make_tensor(make_gmem_ptr(ptr), shape, stride)`） | C++ 不依赖 DLPack；动静态完全由 `shape`/`stride` 中各元素的 C++ 类型决定 | `media/docs/cpp/cute/03_tensor.md:93-127`；`include/cute/pointer.hpp:104` |
| 共享内存分配与对齐 | `SmemAllocator` / `cute.arch.alloc_smem(dtype, n, byte_alignment=16)` | `struct SharedStorage { array_aligned<T, cosize_v<L>, Align> a; };` + `extern __shared__ char smem[];` | `array_aligned` 默认第 3 模板实参 `Alignment = 16`（16B）；TMA 场景需显式传 `128`；超 48 KiB 必须在 Host 调 `cudaFuncSetAttribute` | `include/cute/container/array_aligned.hpp:39`；`examples/cute/tutorial/sgemm_sm80.cu:48-52,412-415` |
| 寄存器拥有型 Tensor | `cute.make_rmem_tensor(shape_or_layout, dtype)` / `cute.make_fragment_like(t)` | `make_tensor<T>(static_layout)` / `make_tensor_like(t)` / `make_fragment_like(t)` | C++ 拥有型 `ArrayEngine` 强制要求 `Layout` 纯静态，否则触发 `tensor_impl.hpp:370` `static_assert` 编译失败；值传递为深拷贝 | `include/cute/tensor_impl.hpp:370-371,398-474` |
| 元素索引与整维切片 | **方括号** `T[i, j]`；整维切片用 `None`：`T[None, None, k]` | **圆括号** `T(i, j)`；整维切片用 `cute::_`：`T(_, _, k)` | C++17 `operator[]` 仅支持单参数，多维索引与切片一律用圆括号 `(i, j)` 与 `_` | `media/docs/cpp/cute/03_tensor.md:179-275`；`include/cute/underscore.hpp:41-44` |
| 带投影的 `local_tile` | `cute.local_tile(mA, cta_tiler, (bidx, bidy, None), proj=(1, None, 1))` | `local_tile(mA, cta_tiler, make_coord(blockIdx.x, blockIdx.y, _), Step<_1, X, _1>{})` | DSL `proj` 中的 `1` 对应 `_1`，`None` 对应 `cute::X`（底层由 `dice(proj, ...)` 剔除 `X` 模态） | `include/cute/tensor_impl.hpp:1061-1069`；`include/cute/underscore.hpp:46,162` |
| 边界谓词与掩码拷贝 | `make_identity_tensor` + `elem_less` 循环填 `Boolean` rmem tensor | `make_identity_tensor(shape)` + `elem_less(crd, shape)` + `copy_if(tiled_copy, pred, src, dst)` | C++ `copy_if` 第 1 参须传 `TiledCopy` 或 `Copy_Atom`（传 `ThrCopy` 会命中 `= delete`）；未对齐奇素数行宽须用逐元素 `UniversalCopy<T>` | `media/docs/cpp/cute/0y_predication.md`；`include/cute/algorithm/copy.hpp:75,426,452`；`include/cute/int_tuple.hpp:885` |

---

## 7. 常见坑（含本章预判与实操深坑）

1. **`Step` 中 `_1` / `X` 的位置与 `cta_tiler` 模态错位**：`Step<...>` 的长度必须等于 `cta_tiler`（如 `(bM, bN, bK)` 3 维），且留下的 `_1` 个数必须等于被切张量的秩（如 2D 矩阵留两个 `_1`）。最常见手误是切 `mB:(N, K)` 时照抄 `mA` 写成了 `Step<_1, X, _1>{}`——结果拿 `bM` 和 `blockIdx.x` 去切 `B` 的 `N` 维，当 `M != N` 时直接越界或算错分块！切 `mB:(N, K)` 必须是 **`Step<X, _1, _1>{}`**。
2. **谓词坐标张量的分块/分区链路与数据张量不一致**：如果数据张量走的是 `thr_copy.partition_S(gS)`（TV 交错布局），而坐标张量却误用了 `local_partition(cTile, thr_layout, threadIdx.x)`（规整外切分），那么 `tSpS(i)` 判断的坐标根本不是 `tSgS(i)` 实际读取的那个元素，尾块掩码会整体错位！**坐标张量必须逐字复刻数据张量的每一步切分调用**。
3. **动态 SMEM 启动字节数与 `cudaFuncSetAttribute` 不一致或漏算对齐填充**：如果只用 `cosize_v<SmemLayoutA> * 2 + cosize_v<SmemLayoutB> * 2` 手算字节数，一旦 `SharedStorage` 中第二个成员因 `Alignment = 128` 产生了结构体内部对齐 padding，`sizeof(SharedStorage)` 就会大于手算和，导致 `reinterpret_cast<SharedStorage*>(raw_smem)` 尾部越界！**永远统一用 `sizeof(SharedStorage)` 同时喂给 `cudaFuncSetAttribute` 和 `<<<grid, block, smem_bytes>>>`**。
4. **在未对齐/非整除行宽上盲目套用 `UniversalCopy<uint128_t>` + `copy_if`**：`copy_if` 在 `Copy_Atom` 粒度上掩码整条拷贝指令（`copy.hpp:88,96`），不会把一条 128-bit 指令拆成半截字节写！当行宽 `N=509` 不能被 `8` 整除时，不仅尾列 `col=504..511` 无法靠单条 128-bit 指令半截掩码，而且第 1 行首地址 `base + 1018B` 直接违反 `uint128_t` 16B 对齐触发硬件异常。非向量倍数的任意尺寸拷贝需退回逐元素 `UniversalCopy<half_t>`（或由调用方保证行步长 padding 到 8 的倍数且尾列单独处理）。
5. **不跑 `compute-sanitizer --tool memcheck` 误以为无谓词代码“没崩就是对的”**：由于 GPU `cudaMalloc` 底层按大页对齐分配，越界几百字节的读写在裸跑时往往**不会触发崩溃**，`cudaDeviceSynchronize()` 照样返回 `cudaSuccess`，但在线上推理引擎（如 PyTorch / vLLM 紧凑内存池）中会静默踩坏相邻 Tensor！边界代码必须以 `compute-sanitizer --tool memcheck` 报告 `0 errors` 为唯一准绳。
6. **把本地 `sm_75` 逻辑对拍结果外推为 `sm120` 性能或容量结论**：本地 `RTX 2060 (sm_75)` 的单 Block 最大动态 SMEM 仅为 `64 KiB`（连贯穿 GEMM 的 `96 KiB` 3 级流水都无法启动），其验证结果**仅限证明 `UniversalCopy` + `copy_if` 的寻址逻辑与越界安全性（`[本地 sm_75 逻辑验证]，非目标机`）**，绝不能当作 `sm120` 的硬件容量或吞吐结论。

---

## 8. 练习（附答案）

本章两道实战练习已完整集成在 `src/cute_cpp/ch3/` 中：

### 练习 1：非整除奇素数尺寸 `M=1003, N=509` 的 FP16 安全分块拷贝与越界反例对拍

- **题目**：编写 GMEM → Swizzled SMEM（`64×64`, `Swizzle<3,3,3>`）→ GMEM 分块拷贝核函数，处理 `M=1003, N=509` 的 `half_t` 矩阵。① 用 `make_identity_tensor` + `elem_less` + `copy_if` 保护边界，与 Host 参考做 `uint16_t` 逐位比对并跑 `compute-sanitizer --tool memcheck`；② 去掉谓词（`--no-pred`）重跑 `memcheck`，观察并解释越界报错位置。
- **参考答案与实测结果**（源码见 `src/cute_cpp/ch3/ch03_copy_if_predication.cu`；`sm_120a` 目标等级：**[c220 已验证]**；本地 `sm_75` 目标等级：**`[本地 sm_75 逻辑验证]，非目标机`**）：
  1. **目标机 `c220`（`RTX 5070 Ti`, `sm_120`）开启谓词（`copy_if`）实测 `memcheck` 输出（[c220 已验证]）**：
     ```text
     ========= COMPUTE-SANITIZER
     === Ch03 GMEM -> Swizzled SMEM -> GMEM 边界谓词测试 ===
     [Device] GPU: NVIDIA GeForce RTX 5070 Ti (sm_120) | Matrix: M=1003, N=509 (510527 half_t = 1021054 Bytes) | Mode: PREDICATED (copy_if)
     [Launch] grid=(16, 8), block=256, dynamic_smem=8192 Bytes
     [Verify] PASS: 全部 510527 个 half_t 元素与 Host 参考逐位 (uint16_t bit-exact) 一致！
     ========= ERROR SUMMARY: 0 errors
     ```
  2. **目标机 `c220`（`RTX 5070 Ti`, `sm_120`）去掉谓词（`--no-pred` 反例）实测 `memcheck` 关键报错行（[c220 已验证]）**：
     ```text
     ========= COMPUTE-SANITIZER
     ========= Invalid __global__ read of size 2 bytes
     =========     at void gmem_smem_gmem_copy_kernel<(bool)0, ...>+0x250
     =========     by thread (160,0,0) in block (15,2,0)
     =========     Address 0x7af14c2f957e is out of bounds
     =========     and is 130 bytes before the nearest allocation at 0x7af14c2f9600 of size 1,021,054 bytes
     ```
     *解析*：`grid=(16, 8)` 中 `block (15, 2, 0)` 是最后一行尾块（负责行 `15 × 64 = 960 .. 1023`）。`ThrLayout = (16, 16):(16, 1)`、`ValLayout = (4, 4):(4, 1)` 下，`thread 160`（线程行号 `160 / 16 = 10`）负责行 `960 + 10 × 4 = 1000 .. 1003`；当读到 `m = 1003` 时越过了 `S_ptr` 的末尾（落在了紧随其后按 256B 对齐分配的 `D_ptr` 起始地址 `0x7af14c2f9600` 前 130 字节处），被 `memcheck` 当场抓获越界 2 字节全局读取！（本地 `sm_75` 对照同样捕获 `block (15,1,0)` `thread 160` 越界读取。）

### 练习 2：动态共享内存硬件属性查询与实测可申请上限探测

- **题目**：不依赖预设常数，编写程序用 `cudaDeviceGetAttribute` 查询 `cudaDevAttrMaxSharedMemoryPerBlockOptin`、`cudaDevAttrMaxSharedMemoryPerMultiprocessor`、`cudaDevAttrReservedSharedMemoryPerBlock`，对照 `cutlass::arch::sm120_smem_capacity_bytes`，并用 `cudaFuncSetAttribute` + 实际启动读写首尾字节测出单 Block 最大可申请动态 SMEM。
- **参考答案与实测输出**（源码见 `src/cute_cpp/ch3/ch03_smem_probe.cu`，**[c220 已验证]**）：
  - 头文件核实：`include/cutlass/arch/arch.h:47` 定义 `cutlass::arch::sm120_smem_capacity_bytes = 101376`，`:120` 定义 `cutlass::arch::Sm120::kSharedMemoryCapacityBytes = sm120_smem_capacity_bytes`。
  - **目标机 `c220`（`RTX 5070 Ti`, `sm_120`）实测完整输出（[c220 已验证]）**：
    ```text
    === Ch03 动态共享内存 (Dynamic SMEM) 硬件属性与实测上限探测 ===
    [Device] GPU                                    : NVIDIA GeForce RTX 5070 Ti (sm_120)
    [Attr  ] MaxSharedMemoryPerMultiprocessor       : 102400 Bytes (100.00 KiB)
    [Attr  ] MaxSharedMemoryPerBlock (default)      : 49152 Bytes (48.00 KiB)
    [Attr  ] ReservedSharedMemoryPerBlock (driver)  : 1024 Bytes (1.00 KiB)
    [Attr  ] MaxSharedMemoryPerBlockOptin           : 101376 Bytes (99.00 KiB)
    [Kernel] static sharedSizeBytes                 : 0 Bytes
    [Kernel] initial maxDynamicSharedSizeBytes      : 49152 Bytes
    [Header] cutlass::arch::sm120_smem_capacity_bytes          = 101376 Bytes
    [Header] cutlass::arch::Sm120::kSharedMemoryCapacityBytes  = 101376 Bytes

    [实测关键容量点 cudaFuncSetAttribute + <<<1, 32, bytes>>> 首尾字节读写验证]
      Default PerBlock               ( 49152 Bytes): SetAttr=OK   | Launch&RW=PASS
      Running GEMM 3-Stage (96 KiB)  ( 98304 Bytes): SetAttr=OK   | Launch&RW=PASS
      PerBlockOptin                  (101376 Bytes): SetAttr=OK   | Launch&RW=PASS
      PerBlockOptin + 4B             (101380 Bytes): SetAttr=FAIL | Launch&RW=FAIL
      PerMultiprocessor              (102400 Bytes): SetAttr=FAIL | Launch&RW=FAIL

    [实测结论] 当前 GPU 单 Block 最大可申请并成功启动读写的动态 SMEM = 101376 Bytes (99.00 KiB)
    ```

---

## 9. 与原笔记差异

本轮未修改 `notebook/cutlass_cute/` 与 `notebook/cute_dsl/` 下的任何现有文件。本章涉及的 3 处差异对比与依据如下：

| 位置 | 原笔记说法 | 本章说法 | CUTLASS `v4.9.0` 官方依据 |
|---|---|---|---|
| `notebook/cutlass_cute/01_layout_and_tensor_cpp.md:99-101` | `extern __shared__ float smem[]; Tensor sA = make_tensor(make_smem_ptr(smem), make_layout(make_shape(Int<128>{}, Int<32>{})));` | ① 裸 `extern __shared__ float smem[]` 仅有 4B 对齐，不满足 128-bit 向量化 / `ldmatrix` / TMA 的 16B~128B 对齐要求，应封装 `SharedStorage` + `cute::array_aligned`（默认 16B，可指定 128B）；② 省略 `Stride` 会使 `sA` 默认变成 `LayoutLeft` 列主序 `(_128,_32):(_1,_128)`。 | `include/cute/container/array_aligned.hpp:39`；`examples/cute/tutorial/sgemm_sm80.cu:48-52,108-112`；`include/cute/layout.hpp:345-349` |
| `notebook/cutlass_cute/01_layout_and_tensor_cpp.md:108,114-115`、`04_dsl_cpp_bridge.md:16-17` | DSL 列写为 `cute.shared_alloc(...)` 与 `cute.local_tile(T, tiler)[i, j]` | Python DSL 无 `cute.shared_alloc`，实际用 `SmemAllocator` / `cute.arch.alloc_smem`；`cute.local_tile(T, tiler, coord, proj=...)` 直接接收 `coord` 返回单个子块而非返回集合再 `[i, j]` 索引（与你自己在 `notebook/cute_dsl/02_tensor_slicing.md:50,74-75` 的纠偏一致）。 | `python/CuTeDSL/cutlass/cute/`；`include/cute/tensor_impl.hpp:1037-1069` |
| `notebook/cute_dsl/02_tensor_slicing.md:11-12,260` | `CuTe 的 Tensor 是视图（view），不拥有数据` | 在 DSL GMEM 参数上成立；但在 **CuTe C++** 中 `Tensor<Engine, Layout>` 严格分为非拥有视图 `ViewEngine`（浅拷贝）和**拥有数据的 `ArrayEngine`**（`make_tensor<T>(static_layout)` 内联持有定长数组，拷贝时执行深拷贝）。 | `media/docs/cpp/cute/03_tensor.md:77-92,143-151`；`include/cute/tensor_impl.hpp:70-130,358-383` |

---

## 10. 验证记录

### 10.1 双架构 CMake 构建命令

```bash
cmake -S /home/hz/code/cpp/src/cute_cpp/ch3 -B /home/hz/code/cpp/build/cute_cpp_ch3
cmake --build /home/hz/code/cpp/build/cute_cpp_ch3 --parallel --verbose
```

- 目标机配置（`-arch=sm_120a`）：生成 `ch03_tensor_step_host`（**[c220 已验证]** / **[本地 Host 验证]**）、`ch03_copy_if_sm120a`（**[c220 已验证]**）、`ch03_smem_probe_sm120a`（**[c220 已验证]**）；在无 `cmake` 的目标机 `c220` 上由 `verify_cute_cpp.sh` 自动回退至等价 `nvcc -std=c++17 -O3 -arch=sm_120a --expt-relaxed-constexpr -lineinfo` 直编。
- 本地逻辑配置（`-arch=sm_75`，由 `CUTE_CPP_BUILD_SM75_LOGIC=ON` 控制）：生成 `ch03_copy_if_sm75` 与 `ch03_smem_probe_sm75`（一律标 **`[本地 sm_75 逻辑验证]，非目标机`**）。
- 编译失败演示目标：`cmake --build /home/hz/code/cpp/build/cute_cpp_ch3 --target ch03_dynamic_owning_fail`（**[本地 Host 验证]**，报错原文已贴于 §3.1）。

### 10.2 `ch03_tensor_step_host` 实跑输出（[本地 Host 验证]）

```text
=== 1. Tensor<Engine, Layout>：ViewEngine vs ArrayEngine ===
mA_view (ViewEngine)  = gmem_ptr[32b](0x65132555f0e0) o (4,8):(8,_1)
rFrag   (ArrayEngine) = ptr[32b](0x7ffc4af77d10) o (_2,_4):(_4,_1)
sizeof(mA_view)=24, sizeof(rFrag)=32 (alignof(rFrag)=16)

=== 2. SharedStorage + array_aligned 对齐字节数与 _ / group_modes 切片 ===
StorageDefault16: sizeof=98304 Bytes (96.0 KiB), alignof=16 Bytes
StorageTma128   : sizeof=98304 Bytes (96.0 KiB), alignof=128 Bytes
sA_stage0  shape = ((_8,_16),((_8,_8),_1))
sA_grouped shape = (((_8,_16),((_8,_8),_1)),(_1,_3))

=== 3. 4 参数 local_tile + Step 投影：小尺寸 GEMM (M=4, N=6, K=4, Tiler=(_2,_3,_2)) 全 CTA 对表 ===
--- CTA (bidx=0, bidy=0) ---
  gC 起点坐标=(0,0), 终点坐标=(1,2) | 值=[   0    1    2; 1000 1001 1002]
  k_tile=0 | gA 起点=(0,0) 值=[ 0  1; 10 11] | gB 起点=(0,0) 首行值=[  0   1], 末行值=[200 201]
  k_tile=1 | gA 起点=(0,2) 值=[ 2  3; 12 13] | gB 起点=(0,2) 首行值=[  2   3], 末行值=[202 203]
--- CTA (bidx=1, bidy=0) ---
  gC 起点坐标=(2,0), 终点坐标=(3,2) | 值=[2000 2001 2002; 3000 3001 3002]
  k_tile=0 | gA 起点=(2,0) 值=[20 21; 30 31] | gB 起点=(0,0) 首行值=[  0   1], 末行值=[200 201]
  k_tile=1 | gA 起点=(2,2) 值=[22 23; 32 33] | gB 起点=(0,2) 首行值=[  2   3], 末行值=[202 203]
--- CTA (bidx=0, bidy=1) ---
  gC 起点坐标=(0,3), 终点坐标=(1,5) | 值=[   3    4    5; 1003 1004 1005]
  k_tile=0 | gA 起点=(0,0) 值=[ 0  1; 10 11] | gB 起点=(3,0) 首行值=[300 301], 末行值=[500 501]
  k_tile=1 | gA 起点=(0,2) 值=[ 2  3; 12 13] | gB 起点=(3,2) 首行值=[302 303], 末行值=[502 503]
--- CTA (bidx=1, bidy=1) ---
  gC 起点坐标=(2,3), 终点坐标=(3,5) | 值=[2003 2004 2005; 3003 3004 3005]
  k_tile=0 | gA 起点=(2,0) 值=[20 21; 30 31] | gB 起点=(3,0) 首行值=[300 301], 末行值=[500 501]
  k_tile=1 | gA 起点=(2,2) 值=[22 23; 32 33] | gB 起点=(3,2) 首行值=[302 303], 末行值=[502 503]
```

### 10.3 本地 `sm_75` 逻辑与 `memcheck` 验证记录（`[本地 sm_75 逻辑验证]，非目标机`）

- `/usr/local/cuda-13.2/bin/compute-sanitizer --tool memcheck ./ch03_copy_if_sm75`：`510527` 个 `half_t` 逐位一致，`ERROR SUMMARY: 0 errors`（输出原文见 §8 练习 1）。
- `/usr/local/cuda-13.2/bin/compute-sanitizer --tool memcheck ./ch03_copy_if_sm75 --no-pred`：成功捕获尾块 `block (15,1,0)` 越界 2 字节读取（输出原文见 §8 练习 1）。
- `./ch03_smem_probe_sm75`：在 `RTX 2060 (sm_75)` 上输出 `MaxSharedMemoryPerMultiprocessor = 65536 Bytes`、`MaxSharedMemoryPerBlockOptin = 65536 Bytes`、实测最大可申请并启动读写的动态 SMEM = `65536 Bytes (64.00 KiB)`（仅用于检验探测程序本身，不代表目标机 `c220`）。

### 10.4 与预期差异（供后续章节避坑）

1. **`copy` / `copy_if` 显式禁止传入 `ThrCopy` 作为首参**：`include/cute/algorithm/copy.hpp:452-465` 将 `copy(thr_copy, ...)` 与 `copy_if(thr_copy, ...)` 声明为 `= delete`；分区动作（`partition_S/D`）用 `thr_copy`，而触发拷贝算法的第一参数必须传未切片的 **`tiled_copy`**（或 `copy_atom`）。
2. **非向量整除的奇数行宽（`N=509`）不能直接用 `UniversalCopy<uint128_t>`**：`copy_if` 的谓词掩码作用于 `Copy_Atom` 调用粒度，不会拆分单条 128-bit 访存指令，且奇数行宽破坏了第 1 行以后的 16B 地址对齐；处理任意非对齐尺寸时，搬运原子需选逐元素 `UniversalCopy<half_t>`（或在填充对齐前提下向量化）。
3. **裸跑 `--no-pred` 在无 `compute-sanitizer` 时可能“静默成功”**：越界百余字节未跨出驱动分配的大页边界时，普通运行不会报错；必须使用 `compute-sanitizer --tool memcheck` 才能稳定检出尾块越界。

### 10.5 目标机 `c220`（`RTX 5070 Ti`, `sm_120`）实机验证记录（[c220 已验证]）

- **目标机基线**（日志 `verify_logs/20261209_c220.log`）：Ubuntu `22.04.5 LTS`，`2 × NVIDIA GeForce RTX 5070 Ti`（`sm_120`，Driver `580.196.07`），CUDA Toolkit `12.8.61`（`/usr/local/cuda/bin/nvcc` + `/usr/local/cuda/bin/compute-sanitizer`），GCC `11.4.0`。
- **实测通过项（全部 `exit_code=0`）**：
  1. `ch03_tensor_step_host`（**[c220 已验证]**）：输出与 §10.2 逐字一致。
  2. `ch03_copy_if_sm120a` 及 `compute-sanitizer --tool memcheck ./ch03_copy_if_sm120a`（**[c220 已验证]**）：`510,527` 个 `half_t` 逐位一致，`ERROR SUMMARY: 0 errors`；反例 `--no-pred` 在 `RTX 5070 Ti` 上捕获 `block (15,2,0)` `thread (160,0,0)` 越界 2 字节读取（输出原文见 §8 练习 1）。
  3. `ch03_smem_probe_sm120a`（**[c220 已验证]**）：实测 `MaxSharedMemoryPerMultiprocessor = 102400 Bytes (100.00 KiB)`、`ReservedSharedMemoryPerBlock = 1024 Bytes (1.00 KiB)`、`MaxSharedMemoryPerBlockOptin = 101376 Bytes (99.00 KiB)`；`98304 Bytes`（96 KiB 3 级流水）与 `101376 Bytes` 启动读写 `PASS`，单 Block 动态 SMEM 实测上限为 **`101376 Bytes (99.00 KiB)`**（输出原文见 §8 练习 2）。

---

## 11. 来源

1. **CUTLASS `v4.9.0` 官方文档（优先级 ①）**：
   - `media/docs/cpp/cute/03_tensor.md:7-176`（`Engine`、`make_gmem_ptr`/`make_smem_ptr`、Owning vs Non-owning `Tensor` 深浅拷贝语义）、`:177-333`（索引、`_` 切片、`inner/outer_partition` 与 `local_tile`/`local_partition`）
   - `media/docs/cpp/cute/04_algorithms.md:10-142,195-217`（`copy`、`copy_if`、`axpby`、`fill`、`clear`）
   - `media/docs/cpp/cute/0y_predication.md:1-223`（向上取整分块与四步恒等坐标张量谓词法）
   - `media/docs/cpp/cute/0x_gemm_tutorial.md:131-145`（`Step<_1,X,_1>` 三矩阵 CTA 投影切分）
2. **CUTLASS `v4.9.0` 官方示例（优先级 ②）**：
   - `examples/cute/tutorial/tiled_copy.cu:66-120`
   - `examples/cute/tutorial/tiled_copy_if.cu:55,61-130,175-295`
   - `examples/cute/tutorial/sgemm_sm80.cu:44-53,96-113,403-419`（`SharedStorage`、`local_tile` 投影、`cudaFuncAttributeMaxDynamicSharedMemorySize`）
3. **CUTLASS `v4.9.0` 头文件源码（优先级 ③，核对真实签名与行号）**：
   - `include/cute/tensor_impl.hpp:70-130`（`ArrayEngine` / `ViewEngine` / `ConstViewEngine`）、`:352-501`（`MakeTensor` 第 `370` 行静态断言、`make_tensor`、`make_tensor_like`、`make_fragment_like`、`make_identity_tensor`）、`:694-713`（`group_modes`）、`:980-1111`（`inner/outer_partition`、3/4 参 `local_tile` 与 `local_partition`）
   - `include/cute/pointer.hpp:86-185`（`gmem_ptr`、`smem_ptr`、`make_gmem_ptr`、`make_smem_ptr`）
   - `include/cute/underscore.hpp:40-56,120-193`（`Underscore`、`_`、`using X = Underscore`、`slice` 与 `dice`）
   - `include/cute/container/array_aligned.hpp:39-40`、`include/cute/container/alignment.hpp:51-55`（`array_aligned` 默认 `Alignment = 16` 与 `CUTE_ALIGNAS`）
   - `include/cute/algorithm/copy.hpp:44-100,310-326,426-465`（`copy_if`、`copy` 及 `ThrCopy` `= delete` 防误用重载）
   - `include/cute/algorithm/clear.hpp:55-62`、`include/cute/algorithm/fill.hpp:80-85`、`include/cute/algorithm/axpby.hpp:69-92`
   - `include/cute/int_tuple.hpp:720-735,885-894`（禁止 `tuple` `<` 比较的原因与 `elem_less`）
   - `include/cutlass/arch/arch.h:45-48,118-121`（`cutlass::arch::sm120_smem_capacity_bytes` 与 `Sm120::kSharedMemoryCapacityBytes`）
