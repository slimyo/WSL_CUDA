# CuTe C++ 01 · Layout 与 Tensor：DSL 概念的 C++ 语法

> 目标：把 cute_dsl 01-02 篇的 Layout 代数逐条翻译成 C++，全部在 host 端 print 验证
> 时长：1-2 天（cute_dsl 01-02 已会的话 1 天）｜ 前置：cute_dsl 01、02 篇
> 本地材料：`third_party/LeetCUDA/third-party/cutlass/examples/cute/tutorial/`、
> `media/docs/cute/01_layout.md`、`02_layout_algebra.md`

---

## 1. 从 Python 到 C++：同一个 Layout

cute_dsl 01 篇的核心结论不变：**Layout 是一个函数，逻辑坐标 → 物理偏移**。
变的只是写法：

```cpp
#include <cute/tensor.hpp>
using namespace cute;

// ── 动态 layout（运行时值）──
auto l1 = make_layout(make_shape(4, 8), make_stride(8, 1));   // 4×8 行优先
auto l2 = make_layout(make_shape(4, 8), make_stride(1, 4));   // 4×8 列优先

// ── 静态 layout（编译期值，用 Int<N>{} 或 _N{}）──
auto l3 = make_layout(make_shape(Int<4>{}, Int<8>{}));        // 缺省 stride = 紧凑行优先
//   等价于 shape=(4,8), stride=(8,1)，但 shape/stride 是类型的一部分：
//   编译期可算偏移、可进模板参数 —— 这是 C++ 版相比 DSL 多出来的维度

printf("l1(2,3) = %d\n", int(l1(2, 3)));   // 2*8+3 = 19
printf("l2(2,3) = %d\n", int(l2(2, 3)));   // 2*1+3*4 = 14
print(l1);  // (4,8):(8,1)
```

**静态 vs 动态是 C++ CuTe 的第一课**：
- `Int<N>{}`（或字面量 `_4{}`）把值编码进类型 → 编译期常量折叠、寄存器省、可进模板
- 普通 `int` → 运行时值，灵活但多占寄存器
- 实战套路：**tile 形状全静态，问题规模（M/N/K）动态**——shape 混写
  `make_shape(M, Int<128>{})`

### 与 DSL 的对照

| 概念 | CuTe DSL (Python) | CuTe C++ |
|------|------|------|
| 建 layout | `cute.make_layout(cute.make_shape(4,8), cute.make_stride(8,1))` | `make_layout(make_shape(4,8), make_stride(8,1))` |
| 静态形状 | `cute.constexpr` 参数 | `Int<4>{}` / `_4{}` |
| 求值 | `layout(2,3)` | `layout(2,3)` |
| 元信息 | `len(shape)` 等 | `size(l)`、`cosize(l)`、`rank(l)`、`shape(l)`、`stride(l)` |
| 打印 | `print(layout)` | `print(l)` / `print_layout(l)`（ASCII 图）/ `print_latex(l)`（出 tikz） |

## 2. Layout 代数四大运算（C++ 版）

cute_dsl 01 篇手算过的四件事，C++ 里一一对应：

```cpp
// ① composition：复合 —— "先按 B 排，再按 A 取"
auto A = make_layout(make_shape(8, 8),  make_stride(8, 1));   // 行优先 8×8
auto B = make_layout(make_shape(2, 4),  make_stride(4, 1));   // 把线性下标按 2×4 解释
auto C = composition(A, B);   // C(i,j) = A(B(i,j)) → 从 8×8 里按 2×4 块取左上角
print_layout(C);

// ② logical_divide / zipped_divide：切分 —— GEMM tiling 的全部基础
auto L = make_layout(make_shape(128, 256), make_stride(256, 1));
auto tiles = zipped_divide(L, make_tile(Int<32>{}, Int<64>{}));
//   → ((32,64), (4,4)):  ((tile 内坐标), (tile 编号))  —— "tile 内"和"哪个 tile"分两层的形状
print(tiles);

// ③ coalesce：合并连续维度（化简 layout，DEBUG 时确认"这两个变换抵消了"）
auto simple = coalesce(tiles);

// ④ complement / inverse 等：进阶，用到再查
```

**手算练习（对答案前不许 print）**：`composition(make_layout(make_shape(16,16), make_stride(16,1)), make_layout(make_shape(4,4), make_stride(1,4)))` 是什么？（答：隔 4 行取一行的 4×4 子块，shape (4,4) stride (16,64)。）

### swizzle 也是 Layout（P2 v3 的理论根据）

```cpp
// smem 消 bank conflict 的 xor-swizzle，在 CuTe 里就是一个 composition：
auto smem_layout = composition(
    Swizzle<3, 3, 3>{},                        // 对下标做位运算
    make_layout(make_shape(Int<8>{}, Int<64>{}), make_stride(Int<64>{}, Int<1>{})));
// Swizzle<B,M,S>：取第 M..M+B 位与第 S..S+B 位做 xor
// 效果 = P2 hgemm_v3 手工 padding / kernels/swizzle/ 手写 xor 的"编译期正规版"
print_latex(smem_layout);   // 生成 tikz 图，面试讲 swizzle 时这层抽象直接背出来
```

**关键认知**：`kernels/swizzle/` 里手写的 `col ^ ((row & 7) << 3)` 这类位运算，
CuTe 用 `Swizzle` 类型表达为**可组合、可打印、可证明正确**的 Layout 变换。
这就是 14 章 §3.2 "layout 抽象解决了什么"的代码级答案。

## 3. Tensor = 指针 + Layout

```cpp
// ── gmem tensor（包装已有指针）──
float* d_ptr;  // cudaMalloc 好的
Tensor gA = make_tensor(make_gmem_ptr(d_ptr),
                        make_layout(make_shape(M, K), make_stride(K, Int<1>{})));

// ── smem tensor（kernel 内）──
extern __shared__ float smem[];
Tensor sA = make_tensor(make_smem_ptr(smem),
                        make_layout(make_shape(Int<128>{}, Int<32>{})));

// ── rmem / 拥有所有权的 tensor（host 或寄存器上的真数组）──
Tensor rA = make_tensor<float>(make_shape(Int<16>{}, Int<16>{}));   // 编译期分配

// 切片：local_tile = zipped_divide + 取一片（GEMM 里每天写）
Tensor gA_tile = local_tile(gA, make_tile(Int<128>{}, Int<32>{}), make_coord(bm, bk));
//   等价 DSL: cute.local_tile(A, ...)[bm, bk]
```

| 概念 | DSL | C++ |
|------|-----|-----|
| gmem tensor | `cute.make_tensor(ptr, layout)` | `make_tensor(make_gmem_ptr(p), layout)` |
| smem tensor | `cute.shared_alloc(...)` | `make_tensor(make_smem_ptr(smem), layout)` |
| 切 tile | `cute.local_tile(T, tiler)[i,j]` | `local_tile(T, tiler, make_coord(i,j))` |
| 元素访问 | `T[i, j]` | `T(i, j)` 或 `T(make_coord(i,j))` |

## 4. 打印工具链（host 端就能学完整章）

CuTe 最友好的地方：**layout 代数不需要 GPU**。写个 `main()` 直接跑：

```cpp
int main() {
    auto l = make_layout(make_shape(Int<4>{}, Int<8>{}), make_stride(Int<8>{}, Int<1>{}));
    print(l);            // (_4,_8):(_8,_1)        —— 类型+值
    print_layout(l);     // ASCII 表格，每个格子是偏移量
    print_latex(l);      // 输出 tikz 源码，编译出彩色图
}
```

编译（无需 -arch，纯 host）：
```bash
nvcc -std=c++17 -I$CUTLASS/include layout_playground.cu -o layout_playground
# 或 g++ -std=c++17 -I$CUTLASS/include layout_playground.cc   # 不碰 CUDA API 就行
```

**建议：把本篇所有代码片段粘进一个 `layout_playground.cu`，边改边 print——
这一天的手感决定了 02 篇和 P2 的速度。**

## 5. 本篇练习

1. 用 `make_layout` 构造 4×8 行优先/列优先，print_layout 验证每个坐标的偏移。
2. 手算后验证：对 128×256 行优先 layout 做 `zipped_divide(_, make_tile(_32{},_64{}))`，
   写出结果的 shape/stride，再 print 对答案。
3. 构造 `composition(Swizzle<3,3,3>{}, layout_8x64)`，print_layout 观察同列元素的
   bank 分布，对照 `bank_conflict_learning.md` 的结论。
4. （连接 P2）把 P2 `hgemm_v3_padded.cuh` 的 smem 寻址公式翻译成 CuTe layout 表达式。

**验收**：练习 2、3 的手算与 print 结果一致；练习 4 能说出"padding 是加 stride，
swizzle 是 composition 一个位运算函数"的差别。

## 6. 本篇要点回顾

- Layout=(Shape,Stride) 是函数；C++ 版新增维度：**静态（Int<N>）vs 动态（int）**
- 四大代数运算 composition / divide / coalesce / complement，GEMM tiling 全靠 zipped_divide
- Swizzle 是 Layout 的一种 → smem 消 bank conflict 的正规表达
- Tensor = gmem/smem/rmem 指针 + Layout；local_tile 是每天写的切片操作
- 全部可在 host 端 print 验证，零 GPU 成本
