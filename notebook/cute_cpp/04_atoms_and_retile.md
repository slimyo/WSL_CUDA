---
title: "CuTe C++ 04 · 让共享内存的数据落到正确寄存器"
tags: [cute, cute-cpp, cutlass]
cutlass_version: "v4.9.0"
status: "draft"
sources:
  - "include/cute/swizzle_layout.hpp"
  - "include/cute/layout.hpp"
  - "include/cute/atom/copy_traits_sm90.hpp"
  - "include/cute/algorithm/cooperative_gemm.hpp"
  - "media/docs/cpp/cute/0t_mma_atom.md"
  - "include/cute/atom/mma_traits_sm80.hpp"
  - "include/cute/atom/copy_traits_sm75.hpp"
  - "include/cute/atom/copy_atom.hpp"
  - "include/cute/atom/mma_atom.hpp"
  - "include/cute/algorithm/gemm.hpp"
  - "examples/cute/tutorial/sgemm_sm80.cu"
---

# 04 · 让共享内存的数据落到正确寄存器

**怎样证明一次 warp 加载交付的每个值，恰好到了下一条矩阵指令需要的位置？** TV 布局把（线程，线程内值号）映到操作数坐标；Copy 和 MMA 可从两侧索引同一份寄存器。

上章得到 CTA 的共享输入；本章把一个 128×128×64 块算成部分和，下章沿 K 重复这件事。 **贯穿例**：一个 warp（32 个线程）做 16×8×16 的矩阵乘累加（MMA）；四个 warp 合作，基础块扩成 32×32×16。

TV 是 thread/value，即线程号与线程内值号；lane 是 warp 内从 0 开始的线程号。 术语索引见 [[appendix_a_glossary]]。

```mermaid
flowchart LR
  H0["★ 读 TV 布局"]
  H1["★ 线程与值扩展"]
  H2["★ 两侧分区"]
  H3["★ 寄存器重排"]
  H4["★ 累加循环"]
  H0 --> H1 --> H2
  H2 -->|Copy 与 MMA 的值分组| H3
  H3 -->|寄存器已就位| H4
```

图中 ★ 是本章枢纽。**读完能做三件事**：反查 C(9,3) 的 lane；解释第三参为何只扩值；找出 B 的第五个 half 应写的槽。

## 0. 先备概念 · 指令把哪些条件固定下来？

设操作由 $N_T$ 个线程参与，每个线程有 $N_V$ 个值位。线程编号集合 $\mathcal T=[N_T]$、值号集合 $\mathcal V=[N_V]$ 共同构成 TV 布局的输入。对操作数坐标域 $\mathcal C$，映射为

$$
L_{TV}:\mathcal T\times\mathcal V\to\mathcal C,\qquad(t,v)\mapsto\mathbf c.
$$

若源码返回的是逻辑编号，还需按操作数的 Shape 将编号解成坐标。每个位置的原像给出所有使用它的线程和值号。

后面的加载必须满足计算指令的要求，先从计算端反推。**lane** 是 warp 内的线程位置 0～31；**fragment** 是该线程持有的操作数片段。**Op** 封装具体指令，**Traits** 给出该指令的形状与线程分配表，**Atom** 将二者结合成最小计算单元。本例的 `Shape_MNK` 是 (16,8,16)，即 D 的范围 16×8，每次沿 K 累加 16 项。`ThrID=Layout<_32>` 说明有 32 个参与者，谁持有哪个值还要看 TV。

## 1. 先从一个输出格找回它的线程

设线程号与值号的叶子坐标分别是 $\tau_i$ 与 $\nu_j$，对应的 TV 步长是 $d_i$ 与 $e_j$。若 C 的原子形状为 $(M_a,N_a)$，先计算逻辑编号，再恢复自然坐标：

$$
z=\sum_i \tau_i d_i+\sum_j\nu_j e_j,\quad
(m,n)=(z\bmod M_a,\lfloor z/M_a\rfloor).
$$

这里以第一轴长度作基数，与结果写回时采用的物理行距无关。

为了把共享加载的目标接到计算上，先读输出的归属。输出的 CLayout 把 (lane,值号) 变为 16×8 逻辑矩阵的编号。读法是把 shape 和 stride 按括号对齐：

| 输入 | shape | stride | 取 lane=5、v=3 |
|---|---|---|---|
| lane 的内外分量 | (4,8) | (32,1) | 5÷4 商 1 余 1，贡献 1×32+1×1=33 |
| 值号的内外分量 | (2,2) | (16,8) | 3÷2 商 1 余 1，贡献 1×16+1×8=24 |

合并两行便有 i = 32×(lane mod 4) + floor(lane/4) + 16×(v mod 2) + 8×floor(v/2)。前两项选线程对应的行列起点，后两项在该线程的四个结果中选一个。代入 lane=5、v=3，逻辑编号 i=32+1+16+8=57。以 M=16 为基数拆开，57÷16 商 3 余 9，得 C(9,3)。若行跨度为 128，实际写回偏移是 9×128+3=1155，不能用 57 代替。反向也能查：行 9 的低三位给 lane 外分量 1；列 3 除以 2 给内分量 1，于是 lane=4×1+1=5。下半行、奇数列又给值号 2+1=3。

| lane | v=0 | v=1 | v=2 | v=3 |
|---:|---|---|---|---|
| 0 | (0,0) | (0,1) | (8,0) | (8,1) |
| 5 | (1,2) | (1,3) | (9,2) | (9,3) |
| 31 | (7,6) | (7,7) | (15,6) | (15,7) |

同一 lane 在 A、B 上使用不同的布局。A 的 16×16=256 个 half 分给 32 个线程，每 lane 8 个；B 的 8×16=128 个 half 每 lane 4 个。域的大小相等只是一项初检；定位到格子还需各自的 stride。

### 为什么每个线程恰好有四个 C 值？

一条指令产生 16×8 个输出位置，由 32 个 lane 共同持有。若每点只归一个 lane 且均匀分配，每人有 $16\times8/32=4$ 个值。这个数只决定表格有几列，具体哪四个位置还要读 CLayout。

把 lane 写成 $4r+s$，值号写成 $2b+a$，其中 s 取 0～3，a、b 取 0 或 1。由上表的步长可整理为

$$
i=32s+r+16a+8b=(r+8b)+16(2s+a).
$$

括号中的行号最多为 15，故除以 16 的余数直接给出行，商直接给出列。lane 5、v=3 得 r=s=a=b=1，坐标 (9,3)。反过来看，列的奇偶性给 a，行是否在下半区给 b。

完整推导见 [[M11_tv_layout]]。

## 2. 扩大计算块，何时增加线程、何时增加每线程工作？

设 Atom 的形状为 $(M_a,N_a,K_a)$，参与线程数为 W。按 $(p_M,p_N,p_K)$ 独立复制时，基础覆盖范围与线程数为

$$
(B_M,B_N,B_K)=(p_MM_a,p_NN_a,p_KK_a),\qquad N_T=Wp_Mp_Np_K.
$$

若在基础覆盖上再沿某轴安排整数倍的值域，线程总数仍由复制网格决定。A 使用 M、K，B 使用 N、K，C 使用 M、N，因此沿 N 增加值域只要求 B、C 选择新的位置。

为了让 B 一次接收四个 32-bit 字，先算已有硬件分工能提供多少值。`make_tiled_mma(op,warp_layout,permutations)` 的第二参说明沿哪些轴复制 Atom；第三参在各轴上规定值域的 tile 或坐标置换。纯整数 tile 是这里采用的一种选择。

| 计划 | warp 数 | 基础计算域 (M,N,K) | 每 lane 基础 A / B / C 值数 |
|---|---:|---|---|
| 一个 Atom | 1 | (16,8,16) | 8 / 4 / 4 |
| `Layout<Shape<_2,_2>>` | 4 | (32,16,16) | 8 / 4 / 4 |
| 再给 `Tile<_32,_32,_16>` | 4 | (32,32,16) | 8 / 8 / 8 |

第二行的 M=2×16、N=2×8。第三行再覆盖一组 N，A 可复用，B/C 每线程多做一组，仍是 128 线程。取 warp 1：在这个左优先 warp 网格中它沿 M 移一格，起始行为 16；加第三参时它并没有变成另一个 warp。若给 N 轴传带 stride 的 Layout，还可改变坐标置换；不能把第三参一律理解成“线程倍增器”。对本例的 x4，四个字×每字两个 half=8 个 B 值，正好是两组 N 所需的数量。

### 第三参数扩大 N 后，新的值从哪里来？

令 w 表示 warp 编号。2×2 的左优先网格将它拆成 $w_M=w\bmod2$、$w_N=\lfloor w/2\rfloor$。每个 Atom 的列宽是 8，因此第一轮覆盖 $8\times2=16$ 列。要补满 32 列，原来的 warp 必须再去计算后半区。

$$
n=n_{\rm atom}+8w_N+16h,\qquad h\in\{0,1\}.
$$

例如 warp 1 的 $w_N=0$，原子内第 3 列会分别落在 3 和 19。第二次计算的行号与 K 坐标都没有变化，所以仍需相同 A，而 B 的行从 3 换到 19。

完整推导见 [[M12_tiled_mma]]。

## 3. 分区怎样把整块交给一个线程？

要让拷贝与计算相接，第一步是确定**谁负责什么**，第二步才是分配值的存储。CTA 的 tid=37 对应 warp 1 的 lane 5；`get_slice(37)` 在计划上绑定它。只传 37 mod 32=5 会丢失上节的 warp 位置。

以共享 A 的 (128,64) 为输入，`thr.partition_A(sA)` 仍访问共享内存；`thr.partition_fragment_A(sA)` 则为计算创建每线程 (8,4,4) 个 half：8 是基本值数，4 是 128÷32 个 M 重复，另一个 4 是 64÷16 个 K 拍。后者本身没有搬数据。B 同一 CTA 中的 MMA 视图为 (4,8,4)，同样每线程 128 个 half，但 N 扩展有一部分仍在重复轴上。

要加载它们，`make_tiled_copy_A/B(load,mma)` 从对应操作数的 TV 表建立搬运计划，`lane.partition_S(sA)` 从整块共享源选出该线程的供址视图。一次 `ldmatrix.x4` 由整个 warp 提供四个 8×8 half 子矩阵的行地址，再把四个字发给每个接收 lane。先取无填充、四矩阵连续的教学布局，每行 16 B、每矩阵 128 B：

| 供址 lane → 行首（B） | 提供的行 | 接收 lane 5 取哪两格 | 寄存器字 |
|---|---|---|---|
| 1 → 16 | 矩阵 0，行 1 | 列 2、3 → 20、22 B | d0 |
| 9 → 144 | 矩阵 1，行 1 | 同两列 → 148、150 B | d1 |
| 17 → 272 | 矩阵 2，行 1 | 同两列 → 276、278 B | d2 |
| 25 → 400 | 矩阵 3，行 1 | 同两列 → 404、406 B | d3 |

接收 lane l 取行 floor(l/4)、列对从 2(l mod 4) 开始：lane 5 得行 1、列 2/3；lane 31 得行 7、列 6/7，最后一个字来自 508、510 B。若 SMEM 有 Swizzle，各行的起点要按第 2 章重算，不能照抄连续矩阵的字节地址。

## 4. 为什么分对线程之后还需要 retile_D？

设 MMA 片段的坐标域为 $\mathcal C_M$，Copy 的坐标域为 $\mathcal C_C$，F 将 MMA 坐标映到线程私有槽。要让两种访问方式引用同一份值，需要找到对应关系 G：

$$
G:\mathcal C_C\to\mathcal C_M,\qquad
D=F\circ G,\qquad D(c)=F(G(c)).
$$

这里 D 是 Copy 目的布局。若当前线程根本不拥有目标值，仅仅重写索引就无法完成配对。

现在解决**同一个线程里的哪一个槽**。以 B 为例：MMA 视图有 4 个基本值、8 个 N 重复、4 个 K 拍。由该计划的 fragment 布局展开，逻辑 half 槽号为 v+16n+4k。Copy 的一次 x4 则要交付同一 K 拍的两组 N。固定 k=0、第一组 Copy 重复，列出实际配对：

| Copy 内值 j | MMA 的 (v,n) | 应写槽 | 若直接顺写 |
|---|---|---|---|
| 0～3 | (0～3,0) | 0～3 | 恰好正确 |
| 4～7 | (0～3,1) | 16～19 | 错写 4～7，那里留给下一 K 拍 |

把 j=4 的值标成 104。它应写 0+16×1+4×0=16；顺写到槽 4，当前拍在槽 16 找不到 104，后续还可能在下一拍读到错误来源。升到 k=1 两组都加 4，应写 4～7 和 20～23。`lane.retile_D(tCrB)` 复用 fragment 的存储，按 Copy 契约建立目的视图；真正写入的动作在 `copy`。对 A，第一组八值恰好连续为 0～7，照 A 的现象推断 B 也连续正是这个错误的来源。

### 怎样把五个下标的关系写成一个函数？

先明确 j 和 v 的范围。一次 x4 搬入 8 个 half，j 取 0～7；一次 B 操作数只消耗其中 4 个，v 取 0～3。用 h 表示第几次八值搬运，k 表示当前 K 拍。将 j 除以 4，余数选基本值，商选这一对 N 中的前一组或后一组：

$$
\begin{aligned}
v&=j\bmod4,\\
n&=2h+\lfloor j/4\rfloor,\\
D(j,h,k)&=F(v,n,k)\\
&=(j\bmod4)+16(2h+\lfloor j/4\rfloor)+4k.
\end{aligned}
$$

取 j=4、h=0、k=0，余数回到 0，商第一次变成 1，写入位置从前一个值的 3 跳到 16。这一步跳跃正是顺序写入无法表达的地方。

完整推导见 [[M13_retile]]。

## 5. 四拍 K 怎样得到一个输出？

最后将寄存器接到数学上的归约。`gemm(mma,A,B,C)` 将当前拍原地累加，显式五参顺序为 `gemm(mma,D,A,B,C)`。每个 K=16 的指令片段都在 M/N 的重复位置上工作；CTA 深度 64 因此要做四拍。若每项乘积为 1，部分和从 0 依次成 16、32、48、64。若第一拍只有 15 项有效并已给剩余输入补零，四拍结果为 63。把 clear 放进 K 循环会只留下 16。

```cpp
auto thr = mma.get_slice(threadIdx.x);
auto tCrA = thr.partition_fragment_A(sA);
auto ldA = make_tiled_copy_A(load, mma);
auto lane = ldA.get_slice(threadIdx.x);
auto src = lane.partition_S(sA);
auto dst = lane.retile_D(tCrA);
copy(ldA, src(_,_,k), dst(_,_,k));       // B 同理，使用自己的 TV
gemm(mma, tCrA(_,_,k), tCrB(_,_,k), tCrC);
```

**结果怎样回到内存？** FP32 部分和先数值转换成 half；用 `make_tiled_copy_C` 对接 C 的归属，这次寄存器是源端，所以用 `retile_S`，SMEM 是目的端，所以用 `partition_D`。warp 协作写出后，CTA 汇合，再沿连续的 N 段写全局内存。如果输出区与输入共用存储，覆盖前必须等所有旧输入读者离开。

## 6. 从 Traits 独立复原三个操作数

要证明第 4 节的错位，先把线程内值号还原成矩阵坐标。本节各片段用于独立读码，Load 是下一节定义的 Copy_Atom<SM75_U32x4_LDSM_N, half_t>，thr、mma、sB 来自第 3 节的分区上下文。下面的写法让编译器选择具体特化，读头文件时还要沿继承关系找到复用的布局。

```cpp
using Instruction = SM80_16x8x16_F32F16F16F32_TN;
using Info = MMA_Traits<Instruction>;
using MapA = Info::ALayout;
using MapB = Info::BLayout;
using MapC = Info::CLayout;
```

把 lane 拆成 r=floor(lane/4)、s=lane mod 4。lane 5 得 r=1、s=1。值号按二进制从低到高记 a,b,c，例如 5=1+0×2+1×4，得 (1,0,1)。下表的编号先以操作数第一轴为基数解开，A/C 用 16，B 用 8。

|操作数|Traits 的线程项与值项|解出的坐标|lane 5 的代入|
|---|---|---|---|
|A|32s+r+16a+8b+128c|(r+8b,2s+a+8c)|v=5 得 32+1+16+128=177，即 (1,11)|
|B|16s+r+8a+64b|(r,2s+a+8b)|v=3 得 16+1+8+64=89，即 (1,11)|
|C|32s+r+16a+8b|(r+8b,2s+a)|v=3 得 57，即 (9,3)|

|lane|A 的 v=0→7 两端|B 的 v=0→3 两端|C 的 v=0→3 两端|
|---|---|---|---|
|0|(0,0)→(8,9)|(0,0)→(0,9)|(0,0)→(8,1)|
|5|(1,2)→(9,11)|(1,2)→(1,11)|(1,2)→(9,3)|
|31|(7,6)→(15,15)|(7,6)→(7,15)|(7,6)→(15,7)|

同一线程的 A、B 列表只覆盖点积的一部分。以 C(9,3) 为例，k=0 用 A(9,0) 和 B(3,0)。反查上表公式，前者在 lane 4 的 v=2，后者在 lane 12 的 v=0，结果却归 lane 5。矩阵指令由整个 warp 协作执行，无法用每个线程独立对自己的两个数组求点积来替代。

### 从位号推到供址 lane

接下来要知道上述值怎样进入线程。Copy_Traits 以 bit 为单位描述同一批数据在两端的视角。非转置 x4 的 SrcLayout 为 (32,128):(128,1)，DstLayout 为 (32,(32,4)):(32,(1,1024))，RefLayout 选目的侧。源 lane i 的第 b 位编号 128i+b，例如 i=9 的行首在 1152 bit。目的 lane l 的字 d 内第 j 位编号 32l+1024d+j，例如 l=5,d=1,j=0 得 1184。除以 128 得供址 lane 9、行内偏移 32 bit，即第 2 个 half。字的后 16 位带来第 3 个 half。

|字|供址 lane 范围|接收 lane 5 的供址者|四矩阵连续模型的字节起点|
|---|---|---|---|
|d0|0～7|1|20|
|d1|8～15|9|148|
|d2|16～23|17|276|
|d3|24～31|25|404|

换回 A 的真实行距，第一个矩阵第 1 行从 half 偏移 64 开始，异或后移到 72，列 2 对应 74，即 148 B。前表的 20 B 只用于解释指令内部的线性编号。Copy_Atom 按 16 bit 元素换算位表，每个线程的 128 bit 对应 8 个 half，TiledCopy 再把这个局部关系接到外部坐标。

|需要的动作|指令或策略|选择条件|
|---|---|---|
|普通定宽搬运 / 自动选宽|UniversalCopy / AutoVectorizingCopy|前者由调用者保证宽度，后者依据可证明的连续性|
|异步写共享|SM80_CP_ASYNC_CACHEALWAYS|全局到共享，完成需另行等待|
|共享到寄存器|LDSM_N 的 U32x1/2/4，LDSM_T 的 U16x2/4/8|先匹配 N/T 的元素排列，再匹配矩阵数量|
|寄存器回共享|STSM_N 或 STSM_T 对应系列|检查方向、位宽与目标特性宏|

### 重新推导为什么 B 的第二组跨过 16 个槽

先看 `partition_fragment_B` 的两步展开。这里 thr 已绑定 tid，`partition_B` 返回共享视图。

```cpp
auto partB = thr.partition_B(sB);
auto fragB = thr.make_fragment_B(partB);
auto planB = make_tiled_copy_B(Load{}, mma);
auto writer = planB.get_slice(threadIdx.x);
auto dstB = writer.retile_D(fragB);
```

1. 4 个 warp 沿 N 有两份 Atom，跨过它们后回到同一 warp 要加 2×8=16 行 B。沿 K 前进一拍只加 16 列。因此 K-major 的未异或内布局中，N 重复步长为 16×64=1024，K 重复步长为 16。二者对应 128÷16=8 个 N 位置和 64÷16=4 个 K 位置。
2. `make_fragment_B` 先检查 VNK 的秩及首轴值数。此处 FrgTypeB 是数值，进入 make_fragment_like。swizzle_layout.hpp 将计算交给内部布局。layout.hpp 将首轴的 4 个值紧凑排列，剩余两轴按原步长大小排序。K 的 16 小于 N 的 1024，故 K 紧随 V，压紧后跨 4 个 half，走完 4 拍才跨到下一 N，得到 4×4=16。这样才有 (4,8,4):(1,16,4)。
3. `TiledCopy::retile` 从 TV 的 right_inverse 反查坐标属于哪组值。原片段首轴 V=4，AtomNumVal=8，logical_product 收进另一组 N，zipped_divide 将一次可交付的八值放在一起。最后 compose 回原张量并沿用 data()。于是 j=6 对应 v=2、n=1、k=0，槽号 18；到下一拍是 22。若原片段换成 N 先变化，必须重新排序推导。

这里的 right_inverse 只要能在目标编号上找回一个可用的输入。A 在两个 N warp 间复用，不能从某个 A 坐标唯一确定全 CTA 中唯一的读者。构造计划时要区分全体参与者和选定的代表映射。

## 7. 把两端装配成可复用的设备函数

后两章将共用下面两段教学实现。它们依赖 02 的 SmemAtom。accumulate 接收单槽视图，引用传入累加器以便多次更新。store 的 scratch 必须等所有旧读者离开后才可用。

```cpp
using namespace cute;
using Op = SM80_16x8x16_F32F16F16F32_TN;
using Warps = Layout<Shape<_2,_2>>;
using Mma = decltype(make_tiled_mma(Op{}, Warps{}, Tile<_32,_32,_16>{}));
// SmemAtom 来自 02
using Load = Copy_Atom<SM75_U32x4_LDSM_N, half_t>;

template<class SA, class SB, class RC>
__device__ void accumulate(SA sA, SB sB, RC& tCrC) {
  Mma mma;
  auto thr = mma.get_slice(threadIdx.x);
  auto tCrA = thr.partition_fragment_A(sA);
  auto tCrB = thr.partition_fragment_B(sB);
  auto ldA = make_tiled_copy_A(Load{}, mma);
  auto ldB = make_tiled_copy_B(Load{}, mma);
  auto a = ldA.get_slice(threadIdx.x);
  auto b = ldB.get_slice(threadIdx.x);
  auto tSsA = a.partition_S(sA);
  auto tSsB = b.partition_S(sB);
  auto tSrA = a.retile_D(tCrA);
  auto tSrB = b.retile_D(tCrB);
  auto load = [&](auto k) {
    copy(ldA, tSsA(_,_,k), tSrA(_,_,k));
    copy(ldB, tSsB(_,_,k), tSrB(_,_,k));
  };
  load(0);
  CUTE_UNROLL
  for (int k = 0; k < size<2>(tCrA); ++k) {
    if (k + 1 < size<2>(tCrA)) load(k + 1);
    gemm(mma, tCrA(_,_,k), tCrB(_,_,k), tCrC);
  }
}

template<class RC, class GC>
__device__ void store(RC const& tCrC, half_t* scratch, GC gC) {
  auto sC = make_tensor(make_smem_ptr(scratch),
      tile_to_shape(SmemAtom{}, Shape<_128,_128>{}));
  auto halfC = make_fragment_like<half_t>(tCrC);
  copy(tCrC, halfC);
  auto st = make_tiled_copy_C(Copy_Atom<SM90_U32x4_STSM_N, half_t>{}, Mma{});
  auto t = st.get_slice(threadIdx.x);
  copy(st, t.retile_S(halfC), t.partition_D(sC));
  __syncthreads();
  auto out = make_tiled_copy(Copy_Atom<UniversalCopy<uint128_t>, half_t>{},
      Layout<Shape<_16,_8>,Stride<_8,_1>>{}, Layout<Shape<_1,_8>>{});
  auto lane = out.get_slice(threadIdx.x);
  copy(out, lane.partition_S(sC), lane.partition_D(gC));
}

```

`gemm(mma,A,B,C)` 转发到 `gemm(mma,C,A,B,C)`。切掉 k 后，A 留 (8,4)、B 留 (4,8)，C 为 (4,4,8)。沿 algorithm/gemm.hpp 找到两个二维输入更新三维结果的重载。它枚举 4×8 个输出位置，将每个位置的首轴交给 Atom；具体遍历可以蛇形往返以复用输入。每 warp 每拍 32 次指令覆盖，四拍四 warp 共 512 次。另一路按面积算 128÷16×128÷8×64÷16=512。每线程累加 4×4×8=128 个 float，128 个线程合计 16384 格。

### 单块调用次序

下段放在 128 线程的设备入口中，沿用 03 的 gA/gB/gC、raw、storage 与 sA，假设只有一整块 K，输入已满足整除和对齐。这里的普通拷贝先建立同步基线。

```cpp
auto sB = make_tensor(make_smem_ptr(storage.B.begin()), PipeLayout<3>{});
auto team = Layout<Shape<_16,_8>,Stride<_8,_1>>{};
auto mine = [&](auto tile) { return local_partition(tile,team,threadIdx.x); };
copy(mine(gA(_,_,0)),mine(sA(_,_,0)));
copy(mine(gB(_,_,0)),mine(sB(_,_,0)));
__syncthreads();
Mma mma;
auto acc = mma.get_slice(threadIdx.x).partition_fragment_C(gC);
clear(acc);
accumulate(sA(_,_,0),sB(_,_,0),acc);
__syncthreads();
store(acc,storage.A.begin(),gC);
```

输出端先做数值转换，再用 retile_S 让 STSM 按它的读法取得结果。partition_D 选共享目的，最后一次块级会合将写者与下一批向量读者隔开。128×128 个 half 需 32768 B，三槽 A 区有 49152 B，能容纳这份临时输出。

> [!question]- 若每个 K 块都把 acc 按值传入一个独立函数，为什么要检查 Engine？
> 拥有型片段复制后更新的是另一份数组。这里用 RC& 保留同一累加器；输入的借用视图按值复制仍访问原共享区。

## 一页纸带走

`指令 TV→warp 复制→源分区→寄存器视图→同一累加器`

1. 指令规定一次操作的值归属。
2. 线程复制与值扩展是两件事。
3. 分区为选定线程取视图。
4. retile 给已有 fragment 换一套索引。
5. 所有 K 拍必须更新同一份部分和。

| 遇到的问题 | 选择 | 判断依据 |
|---|---|---|
| 不知道谁算某格 | 读 CLayout | 先解逻辑坐标 |
| 共享源分配 | partition_S | 对整块切分 |
| 寄存器已属本线程 | retile_D | 仅重组值轴 |

### API 速查 · 常用接口与工具箱

用这张表区分指令的三个方向，配合上面的组合例读取 Op 名。

| 级 | 签名／类型 | 输入 → 输出与选择条件 |
|---|---|---|
| B | `Copy_Atom<SM75_U32x4_LDSM_N,half_t>` | SMEM → 每 lane 四个 32-bit 字，N 表示此加载不转置 |
| B | `MMA_Atom<SM80_16x8x16_F32F16F16F32_TN>` | 16×8×16；四种类型依次是 D、A、B、C |
| B | `Copy_Atom<SM90_U32x4_STSM_N,half_t>` | 每 lane 四字 → SMEM，写前先转换为 16-bit 元素 |
| B | `plan.get_slice(tid)`、`make_fragment_like<half_t>(acc)` | tid=37 绑定线程；后者另建用于数值转换的片段 |
| B | ThrID、Shape_MNK | 本例查到 32 个参与者、16×8×16 的指令尺寸 |
| C | ThrCopy、ThrMMA | Copy 与 MMA 各自绑定线程后的视角 |

例如同一个 tid=37 在 Copy 上负责提供共享地址，在 MMA 上负责一组 A/B/C 值；这两种视角都属于它，却不能互换。

**易错处**：把寄存器逻辑槽号当作汇编寄存器编号；以为 Copy 供址 lane 独占整行。 **一句话**：判断接口能否相接，要核对每个值的归属。

**接下来**：单块部分和已经正确，怎样提前搬下一块又不覆盖正在读取的输入？ [[05a_cp_async_pipeline]]

> [!question]- 手算与读码：B 的第一次 x4 加载若把第 5 个 half 写入槽 4，会影响哪两次消费？
> 当前拍的第二组 N 本应读槽 16，却拿不到这个值。下一拍的第一组还会从槽 4 读到错误来源。两处都可能在合法数组范围内。

**实现入口**　[swizzle_layout.hpp](../../third_party/cutlass/include/cute/swizzle_layout.hpp) · [layout.hpp](../../third_party/cutlass/include/cute/layout.hpp) · [copy_traits_sm90.hpp](../../third_party/cutlass/include/cute/atom/copy_traits_sm90.hpp) · [cooperative_gemm.hpp](../../third_party/cutlass/include/cute/algorithm/cooperative_gemm.hpp)

**官方出处**（CUTLASS v4.9.0）：[0t_mma_atom.md](../../third_party/cutlass/media/docs/cpp/cute/0t_mma_atom.md) · [mma_traits_sm80.hpp](../../third_party/cutlass/include/cute/atom/mma_traits_sm80.hpp) · [copy_traits_sm75.hpp](../../third_party/cutlass/include/cute/atom/copy_traits_sm75.hpp) · [copy_atom.hpp](../../third_party/cutlass/include/cute/atom/copy_atom.hpp) · [mma_atom.hpp](../../third_party/cutlass/include/cute/atom/mma_atom.hpp) · [gemm.hpp](../../third_party/cutlass/include/cute/algorithm/gemm.hpp) · [sgemm_sm80.cu](../../third_party/cutlass/examples/cute/tutorial/sgemm_sm80.cu)。

> [!note] 验证记录
> 预留。
