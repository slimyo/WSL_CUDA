---
title: "CuTe C++ 03 · 同一个 CTA 怎样找到 A、B、C"
tags: [cute, cute-cpp, cutlass]
cutlass_version: "v4.9.0"
status: "draft"
sources:
  - "include/cute/pointer.hpp"
  - "include/cute/algorithm/copy.hpp"
  - "examples/cute/tutorial/tiled_copy_if.cu"
  - "media/docs/cpp/cute/04_algorithms.md"
  - "media/docs/cpp/cute/03_tensor.md"
  - "media/docs/cpp/cute/0y_predication.md"
  - "include/cute/tensor_impl.hpp"
  - "include/cute/container/array_aligned.hpp"
  - "examples/cute/tutorial/hopper/wgmma_tma_sm90.cu"
---

# 03 · 同一个 CTA 怎样找到 A、B、C

**怎样把布局挂到真实存储上，并保证边缘块只访问合法元素？** 张量（Tensor）由存储引擎和布局组成；切片调整起点与坐标规则，底层数据仍在原处。

上章交付共享布局；本章让 CTA（共同使用共享内存的线程块）取得 A/B 输入与 C 输出视图，交给下一章做线程分工。 **贯穿例**：问题 (M,N,K)=(250,253,320)，CTA 块 (128,128,64)，追踪块 (1,1) 的第 2 个 K 块（编号 1）。

谓词是判断某个坐标能否访问的布尔条件；投影指 A、B、C 各自只保留问题坐标中的两条轴。 术语索引见 [[appendix_a_glossary]]。

```mermaid
flowchart LR
  H0["★ 引擎与布局"]
  H1["★ 投影分块"]
  H2["★ 坐标谓词"]
  H3["★ 共享容量"]
  H0 --> H1
  H1 -->|边缘坐标| H2
  H0 -->|布局跨度| H3
```

图中 ★ 是本章枢纽。**读完能做三件事**：给出三块起点；判断最后一个有效局部坐标；从布局跨度算出三级共享预算。

## 1. 先问“取哪里”，再问“谁拥有它”

对张量视图，令 p 为存储起点，$L(\mathbf c)=\sum_jD_jc_j$ 为元素偏移，访问表达式为 $p[L(\mathbf c)]$。固定轴集合 F 上的坐标为 $a_j$，剩余轴集合 U 上的自由坐标为 $u_j$，可将地址写成

$$
p'=p+\sum_{j\in F}D_ja_j,\qquad
L'(\mathbf u)=\sum_{j\in U}D_ju_j.
$$

这样每个自由坐标在新视图中访问 $p'[L'(\mathbf u)]$，与原张量对应点一致。

下一步要让 A 的全局视图和共享视图表示同一逻辑矩形。若把“形状相同”理解为“同一份数据”，就分不清切片和复制。**引擎**提供迭代器或存储，**布局**把坐标换成引擎可以使用的偏移。这两个选择相互独立。

设 A 行跨度 320、K 连续，CTA (1,1) 的编号 1 的 K 块从全局 (128,64) 开始。全局视图的起点偏移是 128×320+64=41024 个 half；局部 (1,2) 再跨 320+2，取到 41346。共享内存中同一局部格却可以通过 8×64 Swizzle 原子访问：原局部偏移 66，异或 8 得 74。两者数值在显式搬运之后才对应。

| 构造 | 引擎的职责 | 在这里得到什么 | 何时选 |
|---|---|---|---|
| `make_tensor(ptr,L)` / ViewEngine | 引用外部存储 | gA 子视图与 A 别名 | 切块、切片、引用共享区 |
| `make_tensor<T>(L)` / ArrayEngine | 随对象保存定长数组 | 私有值，可独立更新 | 已知静态布局的寄存器片段 |

再看一个会出错的选择：若把运行期的 250 行直接交给拥有型构造，编译期并不知道数组长度；指针视图却可以引用它。反过来复制一个指针视图后再写局部 (1,2)，会写原数组的该格。切片改变视图的起点和剩余轴，不能用来制作独立副本。

## 2. 为什么一套 CTA 坐标能切三种张量？

设公共块长为 $\mathbf b$、块号为 $\mathbf q$，操作数保留轴集 J。先用相同投影取出两者在 J 上的分量，再写出原坐标 $c_j=b_jq_j+u_j$。普通布局的偏移为

$$
L=\sum_{j\in J}D_jb_jq_j+\sum_{j\in J}D_ju_j.
$$

固定块号时第一项成为块首；保留块号时对应的 $b_jD_j$ 就是余项轴的步长。

要复用同一个调度坐标，必须说明哪个操作数依赖哪两条轴。令公共 tiler（每轴的块尺寸）为 (bM,bN,bK)=(128,128,64)，坐标为 (x,y,q)=(1,1,1)。若原样用三轴切二维 A，就把与 A 无关的 N 引了进来。**投影** `Step` 先筛选 tiler 和块坐标，随后 `local_tile` 负责按轴切分并挑块。这里 X 删除相应位置；写在块坐标中的下划线则保留该余项轴供以后索引。

| 视图 | 投影 | q=1 时的块首 | 若让 q 为下划线 |
|---|---|---|---|
| A(m,k) | `Step<_1,X,_1>` | (1×128,1×64)=(128,64) | (128,64,5)，保留 5 个 K 块 |
| B(n,k) | `Step<X,_1,_1>` | (128,64) | (128,64,5)，按 N 块选行 |
| C(m,n) | `Step<_1,_1,X>` | (128,128) | (128,128)，无 K 块轴 |

两个输入的起点这次相同，容易掩盖投影写反。只把 y 改为 0，A 仍从 (128,64) 开始，B 改从 (0,64) 开始，C 改从 (128,0) 开始。写法 `local_tile(mA,tiler,make_coord(x,y,_),Step<_1,X,_1>{})` 允许消费者改变 q 而不重算 CTA 归属。三参形式适合 tiler、coord 已经只含本操作数轴的情况。

### 选完一个块，新的指针到底指到哪里？

以 A 的 (x,q)=(1,1) 为例，设块内坐标为 (u,v)。全局行距为 320，块高 128，块宽 64。代入原布局后把与局部坐标无关的项分离：

$$
\begin{aligned}
L(128x+u,64q+v)
 &=320(128x+u)+64q+v\\
 &=\underbrace{40960x+64q}_{\text{起点}}+
   \underbrace{320u+v}_{\text{局部布局}}.
\end{aligned}
$$

代入 (1,1) 得起点 41024。局部坐标 (1,2) 再前进 322 个元素。这里的块宽只有 64，但局部行距仍是 320，因为视图中的两行还在全局矩阵原来的位置。

完整推导见 [[M10_tensor_partition]]。

## 3. 为什么用相同的分区处理数据和坐标？

下一步要保护最后一个 tile。规则切分保留整块形状，所以不能靠局部索引不越过 128 来证明全局点存在。**谓词**决定某一次访问是否有效；最可靠的推导是让候选坐标与被保护的数据走同一分区。

1. **构造坐标张量。** `make_identity_tensor(shape(mC))` 在位置 (m,n) 返回 (m,n) 自身，无须从结果数组读值。
2. **切同一个块。** 与 mC 同样投影并分给相同线程。局部 (u,v) 在本 CTA 映到 (128+u,128+v)。
3. **逐轴比较。** 本块只剩 250−128=122 行和 253−128=125 列。`elem_less(coord,shape)` 对非负坐标要求两个分量都小于各自上界。
4. **按访问粒度执行。** 对每个元素先判再取／写；若无效输入仍将进入点积，确保对应槽值为零。输出越界则跳过写回。

| 局部候选 | 全局格 | 结论 |
|---|---|---|
| (121,124) | (249,252) | 合法末格 |
| (122,124) | (250,252) | 行失败 |
| (121,125) | (249,253) | 列失败 |

`copy_if` 的检查粒度要与实际拷贝匹配。尝试从局部列 120 开始一次写 8 个 half，将覆盖 120～127，但只剩 120～124 这 5 项合法。仅给宽拷贝首元素一个 true 会写出边界；能拆成合法粒度时再复制。即使全部合法，还要单独满足地址对齐条件。

## 4. 为什么“算得出布局”还不能保证能装下？

要把一个真实共享指针交给下一章，最后一步是预算与探测。一个 128×64 的紧凑或同跨度重排输入块需 8192 个 half；A、B 合计 2×8192×2=32768 B。即使边缘只有 122 有效行，按满 tile 建的共享存储仍占完整跨度。P=2 槽要 65536 B，P=3 要 98304 B。如果用带填充的布局，要从 `cosize` 求物理跨度，不能只乘有效点数。

**容量有三个数。** 设备每块的 opt-in 上限、具体 kernel 的静态共享开销、此次 launch 请求的动态字节分别有不同含义。假设上限 100 KiB=102400 B，三级动态数据区 98304 B，再加一个假定为 128 B 的静态开销，总计 98432 B；若另加 4096 B 独立输出缓冲，总量 102528 B 就超过这个假设上限。若要重用输入区写 C，则要等所有输入读者离开。这里的数字是预算例，设备能力由属性查询确定。

`cudaDeviceGetAttribute(...,cudaDevAttrMaxSharedMemoryPerBlockOptin,...)` 获取上界；`cudaFuncSetAttribute(...,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes)` 给函数申请可使用的动态区上限，启动时仍需传入实际动态字节。若数组和屏障一起放入 `SharedStorage` 结构，可用结构大小计入成员间及尾部对齐；静态区与动态区分开声明时分别核算。

## 5. 从一根指针走到一次受保护的访问

为了让第 04 章接收到可用的共享数据，先沿着一次读取追踪对象的生命周期。以下教学代码沿用 02 的 PipeLayout。

```cpp
template<class T>
CUTE_HOST_DEVICE auto matrix(T* ptr, int rows, int cols) {
  return make_tensor(make_gmem_ptr(ptr), make_shape(rows,cols),
                     make_stride(cols,_1{}));
}
```

以 const half_t* 调用，T 保留 const，返回的视图只允许从该指针读取。tensor_impl.hpp 的构造路径把迭代器装入 ViewEngine。`t(i,j)` 用布局求出偏移，再交给引擎索引。复制视图复制的是访问入口，原数组的寿命必须覆盖最后一次访问。GMEM 指整个设备可寻址的全局内存，SMEM 在块内共享，RMEM 是教程对线程私有计算片段的简称，实际放置由编译器决定。

```cpp
auto mA = matrix(a,M,K);
auto row = mA(129,_);
auto local = make_tensor<half_t>(Layout<_8>{});
auto converted = make_fragment_like<float>(local);
```

固定行 129 后，起点前进 129×320=41280，留下长度 320、步长 1 的列轴。`row(66)` 与原点 (129,66) 都指 41346。切片分支先把坐标中的固定部分换成偏移，再把含下划线的分支组成新布局。local 则走 ArrayEngine，编译器要知道数组长度；动态 M 不能直接代替这里的静态 8。converted 另有八个 float 的位置，转换动作仍需 copy 或显式赋值。

### 将同一份分块描述用于三个操作数

```cpp
auto block = Shape<_128,_128,_64>{};
auto pos = make_coord(blockIdx.x,blockIdx.y,_);
auto gA = local_tile(mA,block,pos,Step<_1,X,_1>{});
auto gB = local_tile(matrix(b,N,K),block,pos,Step<X,_1,_1>{});
auto gC = local_tile(matrix(c,M,N),block,pos,Step<_1,_1,X>{});
```

沿 local_tile 的投影重载阅读，dice 对 block 与 pos 做相同的筛选，A 留 (128,64) 和 (x,_)。接下来的切分给出 ((128,64),块行数,5)，选择 x 后保留块内两轴与五个 K 块。`gA(_,_,2)` 把 K 起点移到 128；`group_modes<0,2>(gA)` 将前两轴嵌成一组，第三轴仍有五个选择。分组操作不会把不连续的全局行变成紧凑存储。

### 给共享视图提供真实空间

```cpp
template<int P>
struct SharedStorage {
  using L = PipeLayout<P>;
  array_aligned<half_t, cosize_v<L>, 128> A;
  array_aligned<half_t, cosize_v<L>, 128> B;
};
// 在 kernel 内
extern __shared__ __align__(128) unsigned char raw[];
auto& storage = *reinterpret_cast<SharedStorage<3>*>(raw);
auto sA = make_tensor(make_smem_ptr(storage.A.begin()), PipeLayout<3>{});
```

这里的引用避免复制整个结构。一个数组 24576×2=49152 B，第二个起点正好是 128 B 的整数倍。若在两数组之间插入一个 8 B 屏障，下一处 128 B 对齐点还差 120 B。预算应看 sizeof 整体，并把分开声明的静态共享区也算进去。make_smem_ptr 把地址空间交给后面的拷贝策略，不能修复错位的基址。

### 用相同分区保护每个元素

教学版选择标量访问，先将失效输入补零，再把完整局部块交给下一层。下例置于设备函数中，q 是 K 块号，sA 的 p 槽已获写入权。

```cpp
auto ids = make_identity_tensor(shape(mA));
auto coords = local_tile(ids,block,pos,Step<_1,X,_1>{});
auto team = Layout<Shape<_16,_8>,Stride<_8,_1>>{};
auto src = local_partition(gA(_,_,q),team,threadIdx.x);
auto dst = local_partition(sA(_,_,p),team,threadIdx.x);
auto xy  = local_partition(coords(_,_,q),team,threadIdx.x);
auto pred = make_tensor<bool>(shape(xy));
for (int i=0; i<size(pred); ++i)
  pred(i) = elem_less(xy(i), shape(mA));
clear(dst);
copy_if(pred,src,dst);
__syncthreads();
```

线程网格 16×8 在 128×64 上沿两轴各重复 8 次，每线程负责 64 个候选点。local_partition 根据线程在网格的位置选取余下的遍历域；下章的 partition_S 和 partition_D 还要适配指令两侧不同的分配。这里先清零，因为受保护的普通拷贝可以跳过失效位置，旧槽可能还留有上一轮的值。输出 gC 只写有效点，不能先清空越界目的地。

取 K=317，块 4 从 256 开始，局部列 60 对应 316，61 对应 317，故最后三列贡献零。若一条指令覆盖 56～63，起点 312 合法，尾点 319 已越界。可将完整段和尾段分开，尾段按标量判断。M 越界影响 A 行，N 越界影响 B 行，两者共同决定 C 的写入范围。

|动作|接口|在同一块上的用途|
|---|---|---|
|覆盖全部位置|fill(t,x)、clear(t)|初始化为常数或零|
|读取并写入|copy(src,dst)|源和目的已经满足有效域条件|
|选择性更新|copy_if(pred,src,dst)|边缘块保留未选位置|
|组合结果|axpby(alpha,x,beta,y)|如 2×3+1×4=10，需保证旧 y 的读取合法|

> [!question]- 对 1003×509 的矩阵用 128×64 切块，最后一块的有效范围是多少？
> 两轴最后起点分别为 896 和 448，剩 107 行、61 列。若转置写出，还要把全局坐标及目的布局一起交换。

## 一页纸带走

`全局张量→按操作数投影→局部候选坐标→谓词→有效搬运`

1. 引擎决定值来自哪里。
2. 布局决定按哪个偏移访问。
3. 投影为 A、B、C 分别保留两条轴。
4. 先判断全局坐标再读取数据。
5. 共享容量按物理跨度和对齐预算。

| 遇到的问题 | 选择 | 判断依据 |
|---|---|---|
| 已有内存 | make_tensor(ptr,L) | 创建视图 |
| 统一三轴划块 | local_tile 与 Step | 先投影再切 |
| 边缘不齐 | 坐标谓词 | 逐轴判断并选择安全粒度 |

### API 速查 · 常用接口与工具箱

将本章的所有权、投影与预算放回到同一个表达式，可从这里选接口。

| 级 | 签名／工具 | 输入 → 输出与作用 | 注意 |
|---|---|---|---|
| B | `local_tile(t,tiler,coord)` | A(250,320)、块 (128,64)、(1,1) → 一个名义 128×64 子块 | 只含 M/K 时可用三参 |
| B | `t(_,_,p)`、`group_modes<0,2>(t)` | (128,64,3) → 单槽，或 ((128,64),3) | 分组上界为尾后；分组不选择槽 |
| B | `array_aligned<T,N,A>`、SharedStorage | 8192 个 half → 16384 B 有效负载 | 对齐单位是 B，外部起点也须满足 |
| C | `make_gmem_ptr / make_smem_ptr`、`clear` | 标全局／共享地址空间，或给选定片段清零 | 贴标签不分配空间 |

综合例：用指针视图取得 gA，再给三级 sA 选 p=1；两侧形状均为 (128,64)。需要写零的是这次消费会读到的无效位置，不是 gA 在全局内存中的邻居。

**易错处**：默认所有 Tensor 都拥有数据；只看首元素合法就发整段宽拷贝。 **一句话**：线程拿到的数据必须同时满足坐标、地址和容量约束。

**接下来**：输入已在共享内存中，哪一个 lane 应接收哪几个值？ [[04_atoms_and_retile]]

> [!question]- 手算与读码：块 (1,1) 的输出局部 (121,124) 和 (122,124) 各应怎样处理？
> 前者映到 (249,252)，是末个合法点。后者映到 (250,252)，行等于尾后界，不能写。

**实现入口**　[pointer.hpp](../../third_party/cutlass/include/cute/pointer.hpp) · [copy.hpp](../../third_party/cutlass/include/cute/algorithm/copy.hpp) · [tiled_copy_if.cu](../../third_party/cutlass/examples/cute/tutorial/tiled_copy_if.cu) · [04_algorithms.md](../../third_party/cutlass/media/docs/cpp/cute/04_algorithms.md)

**官方出处**（CUTLASS v4.9.0）：[03_tensor.md](../../third_party/cutlass/media/docs/cpp/cute/03_tensor.md) · [0y_predication.md](../../third_party/cutlass/media/docs/cpp/cute/0y_predication.md) · [tensor_impl.hpp](../../third_party/cutlass/include/cute/tensor_impl.hpp) · [array_aligned.hpp](../../third_party/cutlass/include/cute/container/array_aligned.hpp) · [wgmma_tma_sm90.cu](../../third_party/cutlass/examples/cute/tutorial/hopper/wgmma_tma_sm90.cu)。

> [!note] 验证记录
> 预留。
