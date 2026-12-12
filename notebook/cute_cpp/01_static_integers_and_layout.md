---
title: "CuTe C++ 01 · 先决定一个坐标指向哪里"
tags: [cute, cute-cpp, cutlass]
cutlass_version: "v4.9.0"
status: "draft"
sources:
  - "include/cute/int_tuple.hpp"
  - "include/cute/layout.hpp"
  - "include/cute/util/print.hpp"
  - "include/cute/util/debug.hpp"
  - "media/docs/cpp/cute/01_layout.md"
  - "include/cute/stride.hpp"
  - "include/cute/numeric/integral_constant.hpp"
  - "media/docs/cpp/cute/0x_gemm_tutorial.md"
---

# 01 · 先决定一个坐标指向哪里

**如何把矩阵的逻辑位置变成内存偏移，并让已知尺寸参与编译期推导？** 布局（Layout）是从坐标到元素偏移的函数；坐标可以是一棵树。

GEMM 是矩阵乘累加。起点是 A 的行 m 与归约轴 k；本章交给下一章一个可被切分的地址函数。 **贯穿例**：把 2×3 的 A 放大为 128×64；贯穿跟踪 A(1,2)，再把 K 拆成内外两层。

M、N 分别数输出的行和列，K 数每个点积包含多少项。FP16（half）用两个字节表示一个浮点值。 术语索引见 [[appendix_a_glossary]]。

```mermaid
flowchart LR
  H0["★ 形状和步长"]
  H1["★ 三种坐标"]
  H2["★ 静态与动态"]
  H3["★ 默认次序与 major"]
  H2 -->|已知尺寸| H0
  H0 -->|解码坐标| H1
  H0 -->|观察连续轴| H3
```

图中 ★ 是本章枢纽。**读完能做三件事**：写出带行尾填充的地址；把三种坐标还原到同一点；从 stride 判断 TN 两侧哪一轴连续。

## 1. 一个矩阵为什么需要两棵树？

用一组坐标找到一个元素，需要分别指定哪些位置存在，以及每走一步跨过多少元素。将形状树的叶子按从左到右的顺序编号，普通整数步长布局写作

$$
A=(S_0,\ldots,S_{r-1}):(D_0,\ldots,D_{r-1}),\qquad
A:\prod_{j=0}^{r-1}[S_j]\to\mathbb Z,\quad
A(\mathbf c)=\sum_{j=0}^{r-1}c_jD_j.
$$

这里 $[S_j]$ 表示从零到 $S_j-1$ 的合法坐标，r 数展开后的叶子。每一项是沿一条轴走过的元素数。对于矩阵，代入 $S=(M,N)$，得到 $A(m,n)=mD_M+nD_N$。紧凑行优先时跨一行要越过 N 列，故 $A=mN+n$；紧凑列优先时跨一列要越过 M 行，故 $A=m+Mn$。

先确定“哪个格”和“离首地址多远”，下一步才有办法比较两种坐标写法。**形状**（shape）列出各轴有多少位置，**步长**（stride）给出沿各轴一步跨过多少个元素。把二者配成 `Layout` 后，才有从坐标到元素偏移的函数。拿同一个形状 (M,K)=(2,3) 填表：

| A 的坐标 | k=0 | k=1 | k=2 |
|---|---:|---:|---:|
| 左优先，m=0 | 0 | 2 | 4 |
| 左优先，m=1 | 1 | 3 | 5 |
| 右优先，m=0 | 0 | 1 | 2 |
| 右优先，m=1 | 3 | 4 | 5 |

固定 A(1,2) 容易被右下角骗过：左优先算 1×1+2×2=5，右优先算 1×3+2×1 也等于 5。**要区别布局，沿一条轴走一步**：A(1,0) 的偏移分别为 1 和 3。如果真实数据每行留一个空格，就要显式给 (dM,dK)=(4,1)，A(1,2) 变成 1×4+2=6。逻辑上只有六个点，却要七个元素的位置。

放大到 (128,64)，取行跨度 68 的视图。相同的 A(1,2) 现在位于 1×68+2=70 号元素；元素是 FP16（16 位浮点数）时，地址增量为 140 B。调用 `make_layout(make_shape(128,64),make_stride(68,_1{}))` 就是在写这条函数。布局不持有指针，下章因此可以单独变换它。

### 为什么给二维布局传一个整数也能找到元素？

假设你在写一个循环，每次只拿到一个从 0 开始的序号。现在循环走到 5，调用 `layout(5)` 时，CuTe 如何知道应该取哪一行、哪一列？

```cpp
auto S = make_shape(_2{}, _3{});
auto D = make_stride(_4{}, _1{});
auto layout = make_layout(S,D);
auto coord = idx2crd(5,S);
auto offset = crd2idx(coord,S,D);
```

先遮住代码中的 D。只看形状 $S=(M,K)=(2,3)$，按照 CuTe 最左轴优先的逻辑编号规则，行坐标先变化。把同一列的两个位置看作一组，就会得到下面两行对应关系。

|逻辑序号 $i$|0|1|2|3|4|5|
|---|---|---|---|---|---|---|
|坐标 $(m,k)$|(0,0)|(1,0)|(0,1)|(1,1)|(0,2)|(1,2)|
|元素偏移|0|4|1|5|2|6|

第 k 列之前已有 k 个完整的列，每列 M 个位置，进入这一列后再走 m 格。于是

$$
i=Mk+m,\qquad 0\le m<M.
$$

例如 $5=2\times2+1$。这正好满足带余除法的条件，商是完整列数，余数是当前列内的位置。现在才有理由写出

$$
\begin{aligned}
m&=i\bmod M=5\bmod2=1,\\
k&=\lfloor i/M\rfloor=\lfloor5/2\rfloor=2.
\end{aligned}
$$

接下来揭开 D。实际存储每行跨 4 个元素，沿列走一步只跨 1 个元素。要从起点走到 (1,2)，先跨一行，再走两列：

$$
\begin{aligned}
L(i)&=(i\bmod M)D_M+\lfloor i/M\rfloor D_K\\
L(5)&=1\times4+2\times1=6.
\end{aligned}
$$

`coord` 保存第一步得到的坐标，`offset` 是第二步的结果。直接调用 `layout(5)` 也得到元素偏移 6。若改成从指针直接读 `ptr[5]`，从表中反查会取到 (1,1)。即使程序仍在数组内部，取出的矩阵元素也已经变了。

完整推导见 [[M01_layout_mathematics]]。

## 2. 同一点为何能有三种坐标？

将形状展开成 r 个叶子。定义 $P_0=1$、$P_{j+1}=P_jS_j$，它是沿第 j 轴前进一步时，所有低位合计走过的位置数。于是 $i=\sum_j c_jP_j$。低于 j 的贡献至多为 $P_j-1$，高于 j 的贡献都是 $P_jS_j$ 的倍数，故

$$
c_j=\lfloor i/P_j\rfloor\bmod S_j,\qquad
A(i)=\sum_jD_j(\lfloor i/P_j\rfloor\bmod S_j).
$$

先整除去掉低位，再取余去掉高位。这一公式用于有限逻辑域内的序号。若已经给出了某一层的元组坐标，就只对尚未展开的分支使用同样的规则。

要把一维线程工作号交给二维矩阵，需要先展开**逻辑序号**，再求物理偏移。CuTe 允许坐标是一棵树，一条可独立取坐标的轴叫一个**模态**。把 K=64 拆成内层 U=8、外层 V=8，给 A 形状 (M,(U,V))=(128,(8,8))，步长为 (68,(1,8))。同一行内 k=u+8v，例如 k=10 对应 u=2、v=1。

| 给布局的输入 | 代表同一个格子 | 怎样读 |
|---|---|---|
| 一维序号 i | 1281 | 按最左叶优先分解，先取 m |
| 顶层二维 (m,k) | (1,10) | 只展开第二个模态 |
| 自然坐标 (m,(u,v)) | (1,(2,1)) | 叶子已与步长一一对应 |

手算第一条：1281÷128 得商 10 余 1，再用 10÷8 得商 1 余 2。三种写法最后都得到元素偏移 1×68+2×1+1×8=78。小矩阵中同样有这个区别：形状 (2,3) 的逻辑序号 2 展成 (0,1)，右优先偏移是 1。把序号 2 原样当指针偏移就会读另一列。

`idx2crd(i,shape)` 做逻辑展开；`crd2idx(c,shape,stride)` 让坐标和真实步长相乘求和。三参 `idx2crd` 涉及物理步长，其适用条件不同：广播布局的两行可以共享同一偏移，仅凭一个地址无法唯一反查原坐标。

## 3. 哪些长度值得写进类型？

后面要在编译期组合固定的硬件块，又要让矩阵行数可变；把所有数字都写成普通 int 会丢失前一类信息。**静态整数**把数值编码进类型，`Int<64>{}` 的类型就说明它只能是 64；动态整数的类型只说明它可以存整数。

小矩阵的 2 和 3 若都静态，乘积可在类型层面确定为 6。放大后令 M 在运行期取 128、K 用 `Int<64>{}`：形状的第二轴仍可证明是 64，但总数要由 M 决定；这次取值时才有 128×64=8192。反过来，运行期的 `int K=64` 即便这次相等，也不能用作 `Int<K>` 的模板实参。这一选择决定下一章哪些分块关系可由类型检查。

## 4. 如何把 major 与 BLAS 字母读到同一张表上？

提交给下一章前，最后确认 A/B 各自沿哪条轴连续。**major** 在这里指哪条物理步长为 1；**leading dimension**（ld）是跨到下一行或列的元素跨度。CuTe 读 A 为 (M,K)、B 为 (N,K)，点积取 A(m,k) 和 B(n,k)。按这两个坐标约定读官方 GEMM 教程：

| 若选择 | A 的步长 | B 的步长 | 何时选 |
|---|---|---|---|
| LayoutLeft／平铺 NT | (1,ldA)，M 连续 | (1,ldB)，N 连续 | 数据实际沿 M/N 连续；紧凑时可用默认左优先 |
| LayoutRight／平铺 TN | (ldA,1)，K 连续 | (ldB,1)，K 连续 | 本书沿 K 连取 half；有填充时显式传 ld |

例如 A tile 为 (128,64)，紧凑左优先 A(1,2)=1+2×128=257，右优先为 64+2=66；填充后的 TN 仍是 K 连续，只把 66 改成 70。BLAS 的 NT/TN 是操作数约定，Left/Right 是构造步长的策略，表里的对应限于这里的二维形状和 A/B 读法。嵌套树应逐叶看 stride。

## 5. 把地址函数写成 C++17 程序

下一章要把一个布局作为另一个模板的参数。先弄清楚编译器在看到指针之前已经知道了什么。以下是教学改写，各代码块按顺序读。

```cpp
#include <cute/tensor.hpp>
#include <cute/util/debug.hpp>
using namespace cute;

template<int K, class Rows>
CUTE_HOST_DEVICE auto packed(Rows rows) {
  return make_layout(make_shape(rows, Int<K>{}),
                     make_stride(Int<K>{}, _1{}));
}
```

CUDA 的 .cu 编译单元同时容纳 CPU 端（Host）和 GPU 端（Device）定义。这里的宏让函数可在两侧使用。`K` 是非类型模板参数，必须能作为编译期整数传入；`Rows` 是类型参数，由实参推断。`rows` 才是函数接收的对象。函数体中两个 `Int<K>{}` 分别表达列数和行跨度，紧凑排列恰好使它们相等。

```cpp
using Width = Int<64>;
using SameWidth = _64;
constexpr Width width{};
using Twice = decltype(width + width);
static_assert(Twice::value == 128);
```

`using` 给类型取名，花括号构造该类型的对象。`Int<64>` 对应整数常量包装 `C<64>`，数值由静态成员提供。空类的独立对象仍需可区分的地址，常见 sizeof 为 1；不能据此计算 GPU 寄存器数。`decltype` 查看表达式类型，无需执行加法。沿 integral_constant.hpp 中的运算符重载读，两个静态操作数的值可直接生成新的常量类型。若另一个操作数是普通 int，结果一般退回普通算术类型。即使 `constexpr int k=64` 可用于模板参数，直接把 k 传给按值推断的函数，推断结果仍是 int。

```cpp
void inspect(int M) {
  auto fixed = packed<64>(_128{});
  auto mixed = packed<64>(M);
  static_assert(is_static<decltype(fixed)>::value);
  CUTE_STATIC_ASSERT_V(size<1>(mixed) == _64{});
  print(mixed);
  print_layout(make_layout(Shape<_2,_3>{}, LayoutRight{}));
}
```

传 128 时两份布局都能寻址 8192 格。前者的行数从类型得到，后者从对象得到。`static_assert` 接受常量布尔表达式；CuTe 的 V 宏沿表达式类型找静态值。所以第二轴的断言可以成立，换成对 mixed 第一轴的动态比较便失去了这种证据。`auto` 省去完整类型拼写，嵌套结构仍保留在返回类型里。

### 顺着括号读模板路径

要看懂后面的 TV 表，先练习从一条路径取叶子。IntTuple 指整数或由这些对象递归组成的元组。`cute::tuple` 用不同类型的成员承载同一棵树；Shape 和 Stride 给树赋予不同用途。

```cpp
using S = Shape<_2, Shape<_2,_4>>;
using D = Stride<_4, Stride<_2,_8>>;
using Grid = Layout<S,D>;
constexpr Grid grid{};
constexpr auto inner = get<1,0>(S{});
constexpr auto count = size<1>(grid);
```

先取顶层 1 得 (2,4)，再取 0 得 2；整个分支有 8 格。顶层 rank 为 2，depth 为 2。把步长改写为平坦三元组，叶子总数相同，`congruent` 要求的括号对应关系却丢了。`Layout::operator()` 收到完整坐标便交给 crd2idx；遇到未展开的标量则按该子树的长度继续分解。

令坐标为 (m,(u,v))。每递增两格 u 前进一步，每四格 v 前进一步。序号 13 除 2 得 6 余 1，再除 2 得 3 余 0，坐标 (1,(0,3)) 给偏移 4+0+24=28。下表每列固定 (m,u)，每行固定 v，格内是序号→偏移。

|v|(0,0)|(1,0)|(0,1)|(1,1)|
|---|---|---|---|---|
|0|0→0|1→4|2→2|3→6|
|1|4→8|5→12|6→10|7→14|
|2|8→16|9→20|10→18|11→22|
|3|12→24|13→28|14→26|15→30|

逻辑域是 16 个坐标，像集是 16 个偶数，非负偏移所需跨度为 31。若第一轴步长变 0，序号 0 与 1 同指偏移 0。这种广播适合重复读取，独立写两个结果就会互相覆盖。

### 交给 GEMM 的全局布局

后面的 K=64 是每次搬入的块深度。整张 A 的 K=320 时行距也要跟着变化，不能直接套用上面的紧凑小块。

```cpp
CUTE_HOST_DEVICE auto layouts(int M, int N, int K) {
  auto A = make_layout(make_shape(M,K), make_stride(K,_1{}));
  auto B = make_layout(make_shape(N,K), make_stride(K,_1{}));
  auto Cmat = make_layout(make_shape(M,N), make_stride(N,_1{}));
  return make_tuple(A,B,Cmat);
}
```

M=N=256 时，A(1,2) 与 B(1,2) 都离各自基址 322 个 half，C(1,2) 离输出基址 258 个 half。后续切片必须保留这些全局行距。设备侧观察某个布局可用 `if (thread0()) print(A);`，若只关注块 1 的线程 32 则用 `thread(32,1)`。二维地址用 print_layout，线程和值的归属图用 print_latex 生成 TikZ 描述。

> [!question]- 把 packed 的 rows 参数固定写成 int，再传入静态 128，会保留哪个静态尺寸？
> K 仍由模板参数确定。rows 进入函数体时已经转换为 int，返回布局的第一轴丢失静态信息。

## 一页纸带走

`输入坐标→按 shape 展开→与 stride 点积→元素偏移`

1. 形状给合法位置，步长给移动距离。
2. 嵌套坐标和线性序号可指向同一点。
3. 偏移乘元素字节数才是字节距离。
4. 静态叶子把已知尺寸写入类型。
5. 选择 major 要看哪条逻辑轴步长为一。

| 遇到的问题 | 选择 | 判断依据 |
|---|---|---|
| 要表示行尾填充 | 显式 stride | 行跨度含空洞 |
| 需要逻辑序号 | idx2crd 二参 | 按 shape 的最左叶优先展开 |
| 读 BLAS 字母 | TN 与 NT 对照 | 先固定 A(M,K)、B(N,K) |

### API 速查 · 常用接口合表（B）

下面这组构造把已知 K 和未知行距交给同一个布局，供下一章切分。

| 签名 | 作用 | 输入 → 输出 | 注意 |
|---|---|---|---|
| `make_shape(xs...)`、`make_stride(ds...)` | 构造同构的长度树和步长树 | (128,64)、(68,1) → 两个二元组 | 步长单位为元素 |
| `is_static<T>::value`、`CUTE_STATIC_ASSERT_V(expr)` | 检查静态证据 | 静态 K=64 → 可证明 K 可被 16 整除 | 普通 bool 没有类型级 value |

综合起来，若 M 取 128，可让 `make_shape(M,Int<64>{})` 配上 `make_stride(ld,_1{})`。K 分成 4 拍的证明可以固定，ld 的运行期数值仍能表达 64 或 68。

### 查询与调试工具箱（C）

要解释为什么“元素总数相同但末地址不同”，用查询工具一次回答，不必逐个展开接口。

| 想看什么 | 工具 | 本例读法 |
|---|---|---|
| 树节点、层级 | `tuple/get/rank/depth/congruent` | (128,(8,8)) 有两个顶层模态，第二个又含两叶 |
| 域、步长、跨度 | `shape/stride/size/coshape/cosize` | 大小看坐标数，分配还要看跨度 |
| 结构、地址表、线程图 | `print/print_layout/print_latex` | 先看结构，再取二维切片看逐格偏移 |
| 只关注一个参与者 | `thread(tid,bid)/thread0()` | 后者选整个 grid 的第 0 块第 0 线程 |

综合读法：看到 (2,3):(4,1) 先用 size 数出六格，再用 cosize 得到跨度七，最后在二维地址表里找缺少的偏移 3。

**易错处**：拿序号当物理偏移；省略 stride 却按行优先解释。 **一句话**：先说清坐标的含义，再决定地址。

**接下来**：有了 A 的地址函数，怎样把它切成块、铺出共享内存而不丢坐标？ [[02_layout_algebra_and_swizzle]]

> [!question]- 手算与读码：A 的形状 (128,64)，行跨度 68 个 half。A(1,2) 在第几个字节？
> 元素偏移 1×68+2=70，half 占 2 B，离基址 140 B。逻辑编号仍按形状算，不能把行跨度 68 当作逻辑轴长。

**实现入口**　[int_tuple.hpp](../../third_party/cutlass/include/cute/int_tuple.hpp) · [layout.hpp](../../third_party/cutlass/include/cute/layout.hpp) · [print.hpp](../../third_party/cutlass/include/cute/util/print.hpp) · [debug.hpp](../../third_party/cutlass/include/cute/util/debug.hpp)

**官方出处**（CUTLASS v4.9.0）：[01_layout.md](../../third_party/cutlass/media/docs/cpp/cute/01_layout.md) · [stride.hpp](../../third_party/cutlass/include/cute/stride.hpp) · [integral_constant.hpp](../../third_party/cutlass/include/cute/numeric/integral_constant.hpp) · [0x_gemm_tutorial.md](../../third_party/cutlass/media/docs/cpp/cute/0x_gemm_tutorial.md)。

> [!note] 验证记录
> 预留。
