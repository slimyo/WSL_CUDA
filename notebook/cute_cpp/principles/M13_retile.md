---
title: "M13 · Retile · 用另一组坐标访问同一片段"
tags: [cute, cute-cpp, principles]
cutlass_version: "v4.9.0"
status: "draft"
sources: ["include/cute/atom/copy_atom.hpp","include/cute/atom/mma_atom.hpp","include/cute/swizzle_layout.hpp","include/cute/layout.hpp"]
---

# Retile · 用另一组坐标访问同一片段

设 MMA 片段的坐标域为 $\mathcal C_M$，Copy 的坐标域为 $\mathcal C_C$，F 将 MMA 坐标映到线程私有槽。要让两种访问方式引用同一份值，需要找到对应关系 G：

$$
G:\mathcal C_C\to\mathcal C_M,\qquad
D=F\circ G,\qquad D(c)=F(G(c)).
$$

这里 D 是 Copy 目的布局。若当前线程根本不拥有目标值，仅仅重写索引就无法完成配对。

## 对应关系什么时候存在？

先给两端的值标上同一种逻辑标签，例如原矩阵坐标。设 $U_M$ 和 $U_C$ 分别从两种片段坐标映到标签。要让 Copy 写入的值恰好被 MMA 消费，需要

$$
U_M(G(c))=U_C(c).
$$

存在某种集合映射 G 的条件是 $\operatorname{im}U_C\subseteq\operatorname{im}U_M$。若 $U_M$ 单射，每个标签只有一个候选位置，可在其像集上求逆。若要求两个域彼此一一对应，则每个标签在两侧的出现次数必须相同。若只是重复读同一值，可以选择代表；若需要写满不同槽，就必须区分重复出现的副本。CuTe 的实现还要求这种配对能够用其布局操作表达。

### 一个可直接手算的整倍分组模型

设基本值数 V，Copy 每次给出 $C=bV$ 个值。假定这 b 组沿同一重复轴 n 取得，原轴长 N 是 b 的倍数，另有 K 拍。设原片段布局为 $F(v,n,k)=d_vv+d_nn+d_kk$。给定组内编号 j 和外部重复 h，带余除法恢复

$$
\begin{aligned}
v&=j\bmod V,\qquad n=bh+\lfloor j/V\rfloor,\\
D(j,h,k)&=d_v(j\bmod V)+d_n\lfloor j/V\rfloor+bd_nh+d_kk.
\end{aligned}
$$

令 $j=v+Va$，输出布局就可读成 $((V,b),N/b,K):((d_v,d_n),bd_n,d_k)$。反向由 $a=n\bmod b$、$h=\lfloor n/b\rfloor$ 恢复 j，因此两侧点数与归属都相符。若 $d_n=Vd_v$，首轴可按 M02 合并；若不相等，强行顺写就会在第一次跨组时发生偏差。

源码通过 TV 逆向恢复额外值来自哪一轴，再以 product 组合、divide 分组、compose 作用到原片段。上式针对单个重复轴的模型，多个方向交织时必须从实际 TV 映射重新确定 G。

## 典型算例 · 从条件选规则

1. V=4、C=4，b=1，第一组没有跨轴。

2. V=4、C=8、$d_v=1,d_n=4$，前八值连续。

3. 只将 $d_n$ 改成 16，j=4 时目的偏移变成 16。

4. N=5、b=2 时末组只剩一份，不能直接套用完整分组的双射。

### 继续跟算

输入线程私有布局 F，求 Copy 值号到 MMA 坐标的映射 G，返回共享存储的 $F∘G$。B 的第 5 个 half 从 j=4 解为 (0,1,0)，落槽 16。

## 从源码中的每一次变换读出坐标

固定 M12 的 B，令 n 为该线程的 N 重复号，k 为指令拍。共享 B 的 N 重复跨 16 行即 1024 个 half，K 重复只跨 16。make_fragment_like 紧排四个基本值，剩余维按步长小者优先，于是先排四拍 K，最后才换 N。得到 $F(v,n,k)=v+16n+4k$，例如 F(2,1,1)=22。

|TiledCopy::retile 中的操作|本例输入 → 输出的逻辑含义|
|---|---|
|right_inverse(TiledLayout_TV) 与 with_shape|把 32×16 的 B 逻辑域还原到 128 线程×8 值编号；按代表线程理解共享的 B 位置|
|upcast 按线程数×V|每 128×4 个编号归为一组，只需辨认额外的 N 组|
|right_inverse(frg_layout_mn)|从额外值组找回沿 N 的重复位置 0 或 1|
|logical_product|基本 4 值和 2 个 N 位置组成 8 值|
|zipped_divide 按 AtomNumVal|一次交付 8 值，组内剩余次数为 1|
|对 tensor 做 zipped_divide|按 (4,2,1) 分块，外面剩 (1,4,4)|
|compose 和去掉固定轴|Copy 索引 (j,h,k) 对应原坐标 (j mod 4,2h+floor(j/4),k)|

上表按有效坐标大小列出，实际类型可带单例或嵌套模式。h 是新 N 重复号。令 j=6、h=1、k=1，先得 v=2、n=3，再算 2+48+4=54。对所有 j 排表：

|h,k|j=0～3|j=4～7|
|---|---|---|
|0,0|0～3|16～19|
|0,1|4～7|20～23|
|1,0|32～35|48～51|

## 为什么不搬寄存器

ThrCopy::retile_D 取原 tensor.data() 并配上新布局。新旧索引各有 128 个点，反向令 j=v+4(n mod 2)、h=floor(n/2)，即可唯一恢复。例如 (2,3,1) 还原 (6,1,1)。只有随后 copy 才写入值。若把 k 轴提前切掉，应先确认 retile 所需的模式仍完整。

## 从两张表推导出中间布局

先假设完全不知道 retile 的实现，只知道两件事：MMA 的每个 B 操作数有 4 个值，而 Copy 一次希望写 8 个值。多出来的四个值可以来自下一拍 K，也可以来自另一组 N。只知道总数没有办法选出答案。

### 第一步，先观察一条 Copy 覆盖的矩形

本例 B 的逻辑域是 N×K=32×16。K 已经恰好等于一条指令的深度，所以该矩形只含一拍 K。沿 N 的两个 warp 先各取 8 行，覆盖前 16 行，余下 16 行由同一批线程再取一次。对于指定的线程，额外的四个值只能来自相差 16 行的另一组 N。

以 lane 5 为例，MMA 的 BLayout 给出行 1，列 2、3、10、11。固定第一个 N warp，第二组行号就是 17。把两个 8×8 子矩阵的列半区和两个 N 组写成表：

|Copy 字|N 行|K 列|Copy 值号|MMA 基本值号|
|---|---|---|---|---|
|d0|1|2、3|0、1|0、1|
|d1|1|10、11|2、3|2、3|
|d2|17|2、3|4、5|0、1|
|d3|17|10、11|6、7|2、3|

### 第二步，从物理跨度推导私有数组的排列

令 v 为基本值号，n 为 N 重复号，k 为 K 拍号。未施加异或的共享内布局中，换 n 会跨过 16 行，每行宽 64，换 k 只跨 16 个元素。因而两者的相对次序是 K 在内，N 在外。构造私有片段时，不必继续为别的线程保留中间间隙。每个 K 拍只存本线程的 4 个值，四拍组成一组 N。

$$
\begin{aligned}
D_v&=1,\\
D_k&=4D_v=4,\\
D_n&=4D_k=16,\\
F(v,n,k)&=v+16n+4k.
\end{aligned}
$$

取 (3,1,2)，F=3+16+8=27。相应的三条轴打印顺序为 V、N、K，但变化最快的顺序为 V、K、N。下表从存储侧看前两组 N，格内是四个连续的私有槽号。

|N 重复号|K 拍 0|K 拍 1|K 拍 2|K 拍 3|
|---|---|---|---|---|
|0|0～3|4～7|8～11|12～15|
|1|16～19|20～23|24～27|28～31|

沿表的一行读取会跨 K 拍；一次 x4 要读的是同一列的两个格子。这就是重新组织索引的动机。

### 第三步，如何在源码里识别这两个格子

TiledLayout_TV 从线程和值出发，回答它们负责哪个 B 位置。现在要问相反的问题：固定一个 B 位置，哪一部分属于同一批基本值？right_inverse 先在可恢复范围选取代表。由于 B 在不同 M warp 之间复用，128×8=1024 个线程值对只对应 32×16=512 个不同矩阵格，不能把这一步解释成全域双射。

在按线程最快变化的编号里，前四值占据首个 $128\times4=512$ 的编号区间。编号 5 和 517 虽然对应相同线程号 5，却分别属于值 0 和值 4。upcast 的作用可以从这两个区间理解：忽略区间内部的编号细节，保留额外值组如何分布在矩阵方向上。随后的逆向恢复告诉我们，这两个组沿 N 排列。

### 第四步，把两次分块接起来

令 $b=\lfloor j/4\rfloor$ 表示组内的 N 选择。logical_product 将基本值和 b 组合为 $j=v+4b$，例如 v=2、b=1 得 j=6。按 AtomNumVal=8 切分后，这八个值刚好完成一次指令。另一侧，已有 fragment 按 (4,2,1) 切开，余项为

$$
(4/4,8/2,4/1)=(1,4,4).
$$

去掉恒为零的第一个余项，留下 h 与 k。原 N 轴由 $n=2h+b$ 恢复。因此 compose 需要将 Copy 的 (j,h,k) 先送到 (v,n,k)，再交给 F。

$$
\begin{aligned}
D(6,1,1)&=F(6\bmod4,2\times1+\lfloor6/4\rfloor,1)\\
&=F(2,3,1)\\
&=2+16\times3+4=54.
\end{aligned}
$$

若把 j 再拆成 (v,b)，便能直接读出这份教学模型中的嵌套布局：

$$
((4,2),4,4):((1,16),32,4).
$$

其中 h 每走一步要越过两个 n，所以步长是 32。实际模板还可能保留单例模式；这里列出决定有效偏移的各项。将 j=6 代回 (2,1)，有 $2+16+32+4=54$。

### 第五步，反向证明没有漏写或重复写

从任意有效槽 z 出发，先按 16 分出 n 和组内余数，再按 4 分出 k 与 v。取 z=54，

$$
\begin{aligned}
54&=16\times3+6,\\
6&=4\times1+2,\\
3&=2\times1+1,\\
j&=2+4\times1=6.
\end{aligned}
$$

恢复得到 (6,1,1)。这些除法的余数范围分别对应实际轴长，所以每一个槽只能反查到一个 Copy 输入。若换用另一种基础片段排列，必须重做第二步；若换用不同宽度的加载指令，则先回到第一步重新确定取值矩形。

## 对照 C++

```cpp
auto frag = thr_mma.partition_fragment_B(sB);
auto plan = make_tiled_copy_B(load,mma);
auto dst = plan.get_slice(tid).retile_D(frag);
```

> [!question]- A 的八值已经连续，能否直接推出 B 也连续？
> A 首轴已有八值，B 需要跨 N 重复方向。应先查首轴大小与原片段步长。

回到 [[04_atoms_and_retile]] · [[M00_mathematical_map]] · 下一篇 [[M14_cp_async_pipeline]]

官方实现　[atom/copy_atom.hpp](../../../third_party/cutlass/include/cute/atom/copy_atom.hpp) · [atom/mma_atom.hpp](../../../third_party/cutlass/include/cute/atom/mma_atom.hpp) · [swizzle_layout.hpp](../../../third_party/cutlass/include/cute/swizzle_layout.hpp) · [layout.hpp](../../../third_party/cutlass/include/cute/layout.hpp)
