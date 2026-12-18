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

# CuTe C++ 04 · 让共享内存的数据落到正确寄存器

> **本章问题**：一个 warp 加载进来的每个值，怎样证明它恰好落在下一条 MMA 指令要读的那个寄存器槽里？

上一章得到了 CTA 的共享输入 sA、sB。本章把一个 128×128×64 的块算成部分和。下一章沿 K 重复这件事。

**贯穿例**

| 项 | 取值 |
|---|---|
| MMA 指令 | `SM80_16x8x16_F32F16F16F32_TN`：一个 warp 完成 16×8×16 的乘累加 |
| warp 网格 | 2×2，共 4 个 warp，128 个线程 |
| 值扩展 | `Tile<_32,_32,_16>` |
| CTA 块 | sA、sB 都是 (128,64)，K-major；C 为 128×128 |
| 加载指令 | `SM75_U32x4_LDSM_N`，即 `ldmatrix.x4` |
| 追踪对象 | tid=37（warp 1 的 lane 5）、输出格 C(9,3)、B 加载的第 5 个 half（j=4） |

```mermaid
flowchart LR
  H0["★ 解 TV 布局"]
  H1["★ 线程复制与值扩展"]
  H2["★ 两侧分区"]
  H3["★ retile 对格"]
  H4["★ K 循环累加"]
  H0 --> H1 --> H2
  H2 -->|Copy 与 MMA 的值分组不同| H3
  H3 -->|寄存器已就位| H4
```

**读完能做三件事**：
1. 从 C(9,3) 反查出它在 lane 5 的 v=3。
2. 解释 `make_tiled_mma` 的第三参数为什么只增加每个线程的值，不增加线程。
3. 算出 B 加载的第 5 个 half 应该写进槽 16，而不是槽 4。

术语索引见 [[appendix_a_glossary]]。

---

## 0. 定义

本章的每一步都在处理同一类函数：**TV 布局**。T 是线程号（thread），V 是线程内的值号（value）。设有 $N_T$ 个线程参与，每个线程持有 $N_V$ 个值：

$$
L_{TV}:[N_T]\times[N_V]\to[\,|\mathcal C|\,],\quad (t,v)\mapsto z,\qquad \mathbf c=\text{idx2crd}(z,\ \text{Shape}_{\mathcal C})
$$

Copy 和 MMA 用同一块寄存器存储，各自按自己的值号去索引它。设 F 把 MMA 的值坐标映射到线程私有的槽号，G 把 Copy 的值坐标映射到 MMA 的值坐标。那么 Copy 的目的布局是：

$$
D=F\circ G,\qquad D(c)=F(G(c))
$$

- **TV 布局输出的是逻辑编号 z，不是内存偏移。** z 要按操作数的第一轴（列主序）解成坐标。写回内存时，再乘上真实的行距。
- 同一个线程在 A、B、C 上用的是三张不同的 TV 表，Copy 和 MMA 也各有一张。**判断两个接口能否相接，要逐个核对每个值归谁、放在哪，只比较值的个数是不够的。**
- 本章需要手算的有四件事：
  1. 某个坐标归哪个 (lane, v)。
  2. 扩展之后坐标怎样偏移。
  3. 每个线程的 fragment 是什么形状。
  4. Copy 值号 j 对应哪个 MMA 槽号。

几个对象的分工：
- **Op** 封装一条具体的 PTX 指令。
- **Traits** 给出这条指令的 `Shape_MNK`、`ThrID` 和 A/B/C 三张 TV 表。
- **Atom** 把 Op 和 Traits 组合成最小的计算单元。

本例中 `Shape_MNK=(16,8,16)`，表示 D 是 16×8，每次沿 K 累加 16 项。`ThrID=Layout<_32>` 只说明有 32 个参与者；谁持有哪个值，要看 TV 表。

---

## 1. 心智模型与手算法

**把寄存器想成一个配货仓库。**

| 比喻 | 数学对象 |
|---|---|
| 货物 | 操作数矩阵里的一个坐标 |
| 柜子主人 | 线程（lane；在 CTA 里是 tid） |
| 柜子里的格号 | 值号 v，也就是 fragment 的槽 |
| 配货表：(谁, 第几格) → 哪件货 | TV 布局 |
| 取货方 | MMA，按 MMA 配货表从格子里取货 |
| 送货方 | Copy，按 Copy 配货表往格子里放货 |
| 格号翻译单 | `retile_D` 给出的视图，也就是 D = F∘G |
| 账本 | 累加器 C |

一个块的计算分五步完成：

1. **查配货表（解 TV）**：把 lane 和 v 拆成叶子坐标，各乘 stride 再求和得到 z，然后按第一轴长度做 mod 和 div 得到坐标。反查时，按 stride 从大到小逐项除回去。
2. **排班（TiledMMA 扩展）**：
   - 加人是第二参数，即 warp 网格。线程总数会变。
   - 加轮次是第三参数，即值 tile。线程总数不变，同一个线程领更多的货。
3. **分柜（partition）**：用 tid 确定线程属于哪个 warp、是哪个 lane。柜子的尺寸是"每轮的格数 × 各轴的轮次"。
4. **对格号（retile）**：送货方按自己的顺序 j 递货。
   - 如果送货方一次送来的货正好对应取货方连续的格，按顺序写就是对的。
   - 否则必须按 D = F∘G 跳格写入。
5. **记账（K 循环）**：同一本账连续记四拍。账本只在开始前清零一次。

> 口诀：**先查谁的货，再看谁加班，后对哪一格；一本账记到底。**

---

## 2. 算法

### 第 1 步：解 TV 编号（正查与反查）

```
输入：TV 布局 ((T0,T1),(V0,V1,…)) : ((d0,d1),(e0,e1,…))，操作数第一轴长度 M0
正查 (t, v)：
    τ0 = t mod T0,  τ1 = t / T0                 # 线程号按列主序拆开
    ν = v 按 (V0,V1,…) 列主序拆开               # 每轴都是 2 时，就是 v 的二进制位
    z = Σ τi·di + Σ νj·ej
    坐标 = (z mod M0, z / M0)
反查 坐标 (x, y)：
    z = x + M0·y
    → 按 stride 从大到小逐项做 div/mod，得到每个 τ 和 ν
    要求 TV 是单射。C 表满足；A、B 在 TiledMMA 中会被多个 warp 复用（见 §5）
```

本指令三张表的 stride 来自 `mma_traits_sm80.hpp`。记 lane = 4r + s（r = lane/4，s = lane mod 4），把 v 的二进制位从低到高记为 a、b、c：

| 操作数 | TV 布局 | z | 坐标（基数） |
|---|---|---|---|
| A (16×16) | `((4,8),(2,2,2)):((32,1),(16,8,128))` | 32s + r + 16a + 8b + 128c | (r+8b, 2s+a+8c)，基数 16 |
| B (8×16，按 N×K) | `((4,8),(2,2)):((16,1),(8,64))` | 16s + r + 8a + 64b | (r, 2s+a+8b)，基数 8 |
| C (16×8) | `((4,8),(2,2)):((32,1),(16,8))` | 32s + r + 16a + 8b | (r+8b, 2s+a)，基数 16 |

以 C 为例，坐标公式可以直接从 z 整理出来：

$$
z=(r+8b)+16(2s+a)
$$

括号里的行号最大是 15，所以 z 除以 16 的余数就是行，商就是列。

### 第 2 步：TiledMMA 的覆盖范围

```
make_tiled_mma(op, warp_layout, tile)
  Atom 形状 (Ma,Na,Ka)，每个 Atom 有 W 个线程
  第二参数 (pM,pN,pK)：线程复制      → 基础覆盖 (pM·Ma, pN·Na, pK·Ka)，NT = W·pM·pN·pK
  第三参数 Tile<TM,TN,TK>：值扩展     → 覆盖 (TM,TN,TK)，NT 不变
                                         每个线程多做 TN/(pN·Na) 轮（其他轴同理）
  整数 tile 只扩大覆盖；带 stride 的 Layout tile 还会对坐标做置换
```

A 只用到 M、K，B 只用到 N、K，C 只用到 M、N。所以沿 N 扩展时，A 可以复用，只有 B 和 C 的每线程值数会翻倍。

warp 号 w 在左优先的 2×2 网格中拆成 $w_M=w\bmod2$、$w_N=\lfloor w/2\rfloor$。扩展后的坐标为：

$$
m=m_{\rm atom}+16\,w_M,\qquad n=n_{\rm atom}+8\,w_N+16\,h,\quad h\in\{0,1\}
$$

### 第 3 步：分区出每个线程的 fragment

```
tid → warp = tid / 32,  lane = tid mod 32     # get_slice 必须传 tid，传 lane 会丢掉 warp 位置
thr = mma.get_slice(tid)
thr.partition_A(sA)            → 仍是共享内存视图，不搬数据
thr.partition_fragment_A(sA)   → 新建寄存器 fragment，形状 (V, 块长/覆盖长, …)，不搬数据
    A: (8, 128/32, 64/16) = (8,4,4)
    B: (4, 128/16, 64/16) = (4,8,4)
    C: (4, 128/32, 128/16) = (4,4,8)
fragment 的槽排列 F（make_fragment_like）：
    第 0 个 mode（V）紧凑排列；其余 mode 按源分区的 stride 从小到大排
```

### 第 4 步：`ldmatrix.x4` 的供址与收件

```
供址：lane i 提供第 floor(i/8) 个 8×8 矩阵、第 (i mod 8) 行的行首地址
收件：lane l 的第 d 个 32-bit 字
        = 矩阵 d 第 floor(l/4) 行的两列：2(l mod 4) 和 2(l mod 4)+1
      这一行的供址者是 lane 8d + floor(l/4)
行首地址 = SMEM 布局在 (行, 0) 处的值；有 swizzle 时必须按真实布局计算
```

这个规则可以从 Copy_Traits 的位表推出来：
- `SrcLayout = (32,128):(128,1)`
- `DstLayout = (32,(32,4)):(32,(1,1024))`

目的端 lane l、字 d 的第 0 位，编号是 32l + 1024d。除以 128 后，商是 8d + floor(l/4)，即供址 lane；余数是 32(l mod 4)，即行内的位偏移。

### 第 5 步：retile 对格

```
Copy 一次交付 N_copy 个值（编号 j），MMA 每个 Atom 消费 V 个值
v = j mod V
n = (N_copy/V)·h + floor(j/V)        # h：同一个 k 拍内第几次 Copy
槽号 = F(v, n, k)
```

本例中，B 的 F = `(4,8,4):(1,16,4)`，N_copy = 8，V = 4：

$$
D(j,h,k)=(j\bmod4)+16\,(2h+\lfloor j/4\rfloor)+4k
$$

`retile_D` 复用 fragment 的 `data()`，只换一套索引；真正写入发生在 `copy` 里。源码路径如下：
1. 用 TV 的 `right_inverse` 反查每个坐标属于哪组值。
2. 用 `logical_product` 把一次能交付的 8 个值收集到一起。
3. 用 `zipped_divide` 把它们放进同一个 mode。
4. 最后 compose 回原张量。

### 第 6 步：K 循环与写回

```
clear(acc)                                   # 只在循环外清零一次
for k in 0 .. K_blk/Ka - 1:                  # 64/16 = 4 拍
    copy(ld, src(_,_,k), retile_D(frag)(_,_,k))
    gemm(mma, A(_,_,k), B(_,_,k), acc)        # 等价于 gemm(mma, acc, A, B, acc)
写回：
    float → half 转换到一个新 fragment
    make_tiled_copy_C：寄存器作源用 retile_S，SMEM 作目的用 partition_D
    __syncthreads()
    按连续的 N 段做向量写，写到全局内存
```

`gemm` 在切掉 k 之后，处理的是二维 A (8,4)、二维 B (4,8) 和三维 C (4,4,8)。它遍历 4×8 个输出位置，把每个位置的首轴交给 Atom 处理。遍历可能是蛇形往返，以便复用输入。

### 特殊情况速记

| 情况 | 结论 |
|---|---|
| Copy 一次交付的值在 MMA fragment 里正好连续（本例的 A：0～7） | 按顺序写也对，但不能据此推断 B 也一样 |
| Copy 交付的值跨越了 MMA 的重复轴（本例的 B：0～3 之后是 16～19） | 必须用 `retile_D` |
| 只想知道某个输出格归谁 | 查 CLayout，C 表单射，结果唯一 |
| 想知道某个 A 坐标归谁 | Atom 内唯一；在 TiledMMA 中会被沿 N 的两个 warp 复用 |
| 寄存器回写 SMEM | 源端用 `retile_S`，目的端用 `partition_D`，和加载方向相反 |

---

## 3. 手算例子

### 例 1（CLayout 的正查和反查）

**正查** lane 5、v 3：
- 拆分：lane 5 = 4×1 + 1，所以 r = 1，s = 1；v 3 = 1 + 2×1，所以 a = 1，b = 1。
- 求和：z = 32×1 + 1 + 16×1 + 8×1 = 57。
- 解坐标：57 ÷ 16 = 3 余 9 → **C(9,3)**。

**反查** C(9,3)：
- 行 9 = r + 8b，所以 r = 1，b = 1。
- 列 3 = 2s + a，所以 s = 1，a = 1。
- 合起来 lane = 4×1 + 1 = 5，v = 1 + 2×1 = 3 ✓

**写回偏移**：如果 C 的行跨度是 128，实际偏移是 9×128 + 3 = 1155，不能用 57。

| lane | v=0 | v=1 | v=2 | v=3 |
|---:|---|---|---|---|
| 0 | (0,0) | (0,1) | (8,0) | (8,1) |
| 5 | (1,2) | (1,3) | (9,2) | (9,3) |
| 31 | (7,6) | (7,7) | (15,6) | (15,7) |

每个 lane 恰好有 16×8/32 = 4 个值。这个数只决定表有几列；具体是哪四格，要看 stride。

### 例 2（三个操作数同时代入 lane 5）

| 操作数 | 代入 | z | 坐标 |
|---|---|---|---|
| A | v=5 → (a,b,c) = (1,0,1) | 32 + 1 + 16 + 128 = 177 | 177 = 1 + 16×11 → (1,11) |
| B | v=3 → (a,b) = (1,1) | 16 + 1 + 8 + 64 = 89 | 89 = 1 + 8×11 → (n=1, k=11) |
| C | v=3 | 57 | (9,3) |

| lane | A：v=0 → 7 | B：v=0 → 3 | C：v=0 → 3 |
|---|---|---|---|
| 0 | (0,0) → (8,9) | (0,0) → (0,9) | (0,0) → (8,1) |
| 5 | (1,2) → (9,11) | (1,2) → (1,11) | (1,2) → (9,3) |
| 31 | (7,6) → (15,15) | (7,6) → (7,15) | (7,6) → (15,7) |

**C(9,3) 在 k=0 时需要的两个输入归谁：**
- A(9,0)：r + 8b = 9，2s + a + 8c = 0，得到 **lane 4、v=2**。
- B(n=3,k=0)：r = 3，2s + a + 8b = 0，得到 **lane 12、v=0**。

而 C(9,3) 本身归 lane 5。可见没有一个线程能用自己手上的数据算完这个点积；MMA 必须由整个 warp 协作执行。

### 例 3（第三参数扩展 N 后，新值从哪里来）

| 计划 | warp 数 | 覆盖 (M,N,K) | 每 lane 的 A / B / C 值数 |
|---|---:|---|---|
| 一个 Atom | 1 | (16,8,16) | 8 / 4 / 4 |
| 加 `Layout<Shape<_2,_2>>` | 4 | (32,16,16) | 8 / 4 / 4 |
| 再加 `Tile<_32,_32,_16>` | 4 | (32,32,16) | 8 / 8 / 8 |

取 warp 1：
- 拆分：w_M = 1，w_N = 0，所以起始行是 16。
- Atom 内第 3 列：h = 0 时 n = 3，h = 1 时 n = 3 + 16 = **19**。
- 两次计算的行号和 K 坐标都不变，所以 A 相同，只有 B 从第 3 行换到第 19 行。

线程仍然是 128 个，B 和 C 的每线程值数从 4 变成 8。`ldmatrix.x4` 每次交付 4 个字 × 2 个 half = 8 个 B 值，正好满足两组 N 的需要。

### 例 4（tid=37 的分区与 ldmatrix 地址）

- **定位**：37 = 32×1 + 5，即 warp 1 的 lane 5。`get_slice(37)` 是对的；`get_slice(5)` 会把它放进 warp 0，M 起点就错了。
- **A 的 fragment**：(8,4,4)。8 是 Atom 的值数，4 = 128÷32 是 M 方向的重复次数，4 = 64÷16 是 K 方向的拍数。共 128 个 half。
- **B 的 fragment**：(4,8,4)，同样是 128 个 half；N 方向的扩展有一部分落在重复轴上。

**lane 5 收件的四个字**：行 floor(5/4) = 1，列 2(5 mod 4) = 2、3。

这里先用一个教学模型：四个矩阵连续存放、没有填充，每行 16 B，每个矩阵 128 B。

| 字 | 供址 lane = 8d + 1 | 行首（B） | 列 2、3 的字节地址 |
|---|---:|---:|---|
| d0 | 1 | 16 | 20、22 |
| d1 | 9 | 144 | 148、150 |
| d2 | 17 | 272 | 276、278 |
| d3 | 25 | 400 | 404、406 |

**位级验算**：取 lane 5、d=1、第 0 位，编号 32×5 + 1024×1 = 1184。1184 ÷ 128 = 9 余 32，即供址 lane 9、行内第 32 位，也就是第 2 个 half ✓

**换回真实 sA**：sA 的行距是 64 个 half。假设 02 章的 SmemAtom 是 `Swizzle<3,3,3>` 作用在 `(8,64):(64,1)` 上：
- 第 1 行、第 2 列的线性偏移是 64 + 2 = 66 个 half。
- swizzle 把第 6～8 位异或到第 3～5 位：66 ^ 8 = 74 个 half，即 148 B。

这里的 148 和教学模型 d1 的 148 只是巧合。有 swizzle 时，地址一律按真实布局重新计算。

### 例 5（B 的第 5 个 half 应该写到哪）

固定 k = 0，取第一次 Copy（h = 0）：

| Copy 值号 j | 拆分 (v, n) | 应写的槽 F(v,n,0) | 如果按顺序写 |
|---|---|---|---|
| 0～3 | (0～3, 0) | 0～3 | 正确 |
| 4～7 | (0～3, 1) | **16～19** | 写进 4～7，那是 k=1 的槽 |

把 j=4 的值记作 104。按公式：
- D(4,0,0) = 0 + 16×(0+1) + 0 = **16**。从 j=3 到 j=4，槽号从 3 跳到 16，这个跳跃按顺序写是表达不出来的。
- 其他验算：j=6 得到槽 18；到 k=1 时变成 22。

如果把 104 写进槽 4，会有两个后果：
1. 当前拍第二组 N 去读槽 16 时，拿不到 104。
2. 槽 4 属于 k=1 的第一组，被写进了 k=0 的数据。

两个位置都在合法数组范围内，所以这个错误是**静默的**。

### 例 6（四拍 K 与指令计数）

- **累加**：假设每项乘积都是 1，部分和依次是 16、32、48、64。
- **补零**：如果第一拍只有 15 项有效，剩下的输入已经补零，结果是 63。
- **clear 位置**：如果把 `clear` 放进 K 循环里，最后只剩 16。
- **指令数**：每个 warp 每拍执行 4×8 = 32 条 MMA，4 拍 × 4 个 warp 共 512 条。按面积验算：(128/16)×(128/8)×(64/16) = 8×16×4 = 512 ✓
- **累加器**：每个线程有 4×4×8 = 128 个 float，128 个线程合计 16384 个，正好是 128×128 ✓

---

## 4. 手算技巧

1. **先拆 lane 和 v**：lane = 4r + s，v 写成二进制位 (a,b,c)。三张 TV 表都可以写成"r、s、a、b、c 的线性组合"，代入就能得到结果。
2. **反查时先看列的奇偶、再看行的上下半**：在 C 中，列的奇偶决定 a，行是否在下半区（≥ 8）决定 b，剩下的部分直接给出 r 和 s。
3. **判断 fragment 槽序，只比较源分区的 stride**：V 永远排在最前面，其他 mode 按 stride 从小到大排。K-major 时 K 的 stride（16）小于 N 的 stride（1024），所以 K 紧跟在 V 后面，N 的步长就成了 4×4 = 16。
4. **验证 retile 只需看一处**：在 Copy 的值号 j 越过 V 的那一刻（本例 j=3 → j=4），检查槽号是否发生跳跃。不跳就可以按顺序写，跳了就必须用 `retile_D`。
5. **用面积核对指令数**：块面积 ÷ Atom 面积，应该等于"每线程 MMA 次数 × warp 数 × 拍数"。

---

## 5. 边界条件

| 情况 | 行为 | 例子 / 后果 |
|---|---|---|
| **`get_slice` 传 lane 而不是 tid** | 编译能通过，坐标算错 | `get_slice(5)` 把 tid 37 当作 warp 0，M 起点从 16 变成 0 |
| **把逻辑编号 z 当成内存偏移** | 写回位置错误 | C(9,3) 的 z = 57，行跨度为 128 时实际偏移是 1155 |
| **把 fragment 槽号当成汇编寄存器号** | 推理错误 | 槽号是 CuTe 的逻辑索引，编译器怎样分配物理寄存器不在本章讨论范围 |
| **以为供址 lane 独占它提供的那一行** | 推理错误 | lane 9 提供一行的地址，这一行的 8 个 half 分给 lane 4～7 四个线程 |
| **SMEM 有 swizzle** | 行首地址必须按真实布局计算 | 例 4：列 2 的线性偏移 66 经过 swizzle 变成 74 |
| **fragment 槽序依赖源 SMEM 的 stride** | 换成 N-major 后，F 和 D 都要重新推导 | K-major 时是 `(4,8,4):(1,16,4)`；N 先变化时 N、K 的顺序会交换 |
| **反查 A 坐标** | `right_inverse` 只返回一个可用的原像 | A 被沿 N 的两个 warp 复用，不能由 A 坐标唯一确定全 CTA 的读者 |
| **Copy 和 MMA 的值分组不同但直接顺写** | 静默错误，不越界 | 见例 5 |
| **`clear` 放进 K 循环** | 只剩最后一拍的结果 | 64 变成 16 |
| **累加器按值传给函数** | 拥有型 fragment 被拷贝，外面的累加器没有更新 | 用 `RC&` 传引用。借用视图（例如 SMEM tensor）按值传仍指向原存储 |
| **输出复用输入的 SMEM 区域** | 必须等所有旧读者结束后再写 | 写 scratch 之前加 `__syncthreads()`（由调用方保证） |
| **`SM90_U32x4_STSM_N` 用在 sm80 上** | 架构宏没有定义，无法使用 | 编译目标改为 sm_90a；或者在 sm80 上换成 `UniversalCopy` 系列写 SMEM（向量宽度待核实） |
| **K、M、N 不整除或没有对齐** | 本章假设已经整除和对齐 | 余量处理见后续章节 |

---

## 6. C++ 代码示例

### API

| 函数 / 类型 | 输入 | 输出 | 说明 |
|---|---|---|---|
| `MMA_Traits<Op>::ALayout/BLayout/CLayout` | 类型 | TV `Layout` | (lane, v) → 操作数的逻辑编号 |
| `make_tiled_mma(op, warp_layout, tile)` | Atom、线程复制网格、值 tile | `TiledMMA` | 第二参数加线程，第三参数只扩展值或做置换 |
| `mma.get_slice(tid)` | CTA 内线程号 | `ThrMMA` | 必须传 tid |
| `thr.partition_A/B/C(t)` | 共享或全局 tensor | 同一存储上的视图 | 不搬数据 |
| `thr.partition_fragment_A/B/C(t)` | 同上 | 寄存器 tensor，形状 `(V, 重复, 重复)` | 新建存储，不搬数据 |
| `make_tiled_copy_A/B/C(copy_atom, mma)` | Copy_Atom、TiledMMA | `TiledCopy` | 按对应操作数的 TV 表建立搬运计划 |
| `cp.get_slice(tid)` | 线程号 | `ThrCopy` | 同一个 tid 在 Copy 和 MMA 中的角色不能互换 |
| `ThrCopy::partition_S/D(t)` | 源 / 目的 tensor | 视图 | 对整块切分 |
| `ThrCopy::retile_D/S(frag)` | 已有的寄存器 fragment | 复用 `data()` 的新视图 | 只重组值轴，不搬数据 |
| `copy(cp, src, dst)` | 两个视图 | 无 | 真正执行搬运 |
| `gemm(mma, A, B, C)` | fragment | 无（原地更新 C） | 转发到 `gemm(mma, C, A, B, C)` |
| `make_fragment_like<T>(frag)` | fragment | 同形状、新元素类型的 fragment | 用于把 float 转成 half |

| 需要的动作 | 指令或策略 | 选择条件 |
|---|---|---|
| 普通定宽搬运 / 自动选宽 | `UniversalCopy` / `AutoVectorizingCopy` | 前者由调用者保证宽度；后者根据能证明的连续性自动选择 |
| 全局内存异步写入共享内存 | `SM80_CP_ASYNC_CACHEALWAYS` | 需要另外等待完成 |
| 共享内存到寄存器 | `LDSM_N` 的 U32x1/2/4，`LDSM_T` 的 U16x2/4/8 | 先匹配 N/T 的元素排列，再匹配矩阵数量 |
| 寄存器回写共享内存 | `STSM_N` / `STSM_T` | 需要 sm90；检查方向、位宽和架构宏 |

### 程序 1：在 host 上检查本章的手算结果

> 注释中的输出和断言是手推的，没有运行验证过。首次运行后请换成真实输出。

```cpp
// ch04_check.cu —— 只构造布局，不启动 kernel，也不解引用指针
#include <cute/tensor.hpp>
#include <cassert>
using namespace cute;

using Op     = SM80_16x8x16_F32F16F16F32_TN;
using Traits = MMA_Traits<Op>;
using Mma    = decltype(make_tiled_mma(Op{}, Layout<Shape<_2,_2>>{}, Tile<_32,_32,_16>{}));
using Load   = Copy_Atom<SM75_U32x4_LDSM_N, half_t>;

int main() {
  // 例 1、例 2：解 TV
  auto LA = typename Traits::ALayout{};
  auto LB = typename Traits::BLayout{};
  auto LC = typename Traits::CLayout{};
  print(LC); print("\n");               // ((_4,_8),(_2,_2)):((_32,_1),(_16,_8))
  assert(LC(5, 3) == 57);
  auto c = idx2crd(57, Shape<_16,_8>{});
  assert(get<0>(c) == 9 && get<1>(c) == 3);   // C(9,3)
  assert(LA(5, 5) == 177);                    // A(1,11)
  assert(LB(5, 3) == 89);                     // B(n=1,k=11)
  assert(LA(4, 2) == 9);                      // A(9,0) 在 lane 4、v=2
  assert(LB(12, 0) == 3);                     // B(3,0) 在 lane 12、v=0

  // 例 4：分区（K-major、无 swizzle 的替身布局；只用布局，不访问内存）
  Mma mma;
  auto sA = make_tensor(make_smem_ptr((half_t*)nullptr), make_layout(Shape<_128,_64>{}, LayoutRight{}));
  auto sB = make_tensor(make_smem_ptr((half_t*)nullptr), make_layout(Shape<_128,_64>{}, LayoutRight{}));
  auto gC = make_tensor(make_gmem_ptr((float*)nullptr),  make_layout(Shape<_128,_128>{}, LayoutRight{}));
  auto thr  = mma.get_slice(37);
  auto tCrA = thr.partition_fragment_A(sA);
  auto tCrB = thr.partition_fragment_B(sB);
  auto tCrC = thr.partition_fragment_C(gC);
  print(tCrA.layout()); print("\n");    // ((_2,_2,_2),_4,_4):((_1,_2,_4),_32,_8)
  print(tCrB.layout()); print("\n");    // ((_2,_2),_8,_4):((_1,_2),_16,_4)
  assert(size<0>(tCrA) == 8 && size<1>(tCrA) == 4 && size<2>(tCrA) == 4);
  assert(size<0>(tCrB) == 4 && size<1>(tCrB) == 8 && size<2>(tCrB) == 4);
  assert(size<0>(tCrC) == 4 && size<1>(tCrC) == 4 && size<2>(tCrC) == 8);
  assert(tCrB.layout()(0, 1, 0) == 16);       // N 的步长
  assert(tCrB.layout()(0, 0, 1) == 4);        // K 的步长

  // 例 4：ldmatrix 位表
  using CT = Copy_Traits<SM75_U32x4_LDSM_N>;
  int z = typename CT::DstLayout{}(5, make_coord(0, 1));   // lane 5、字 1、第 0 位
  assert(z == 1184 && z / 128 == 9 && z % 128 == 32);

  // 例 4：swizzle 后的地址（假设 02 章的 SmemAtom 是这种形式）
  auto sw = composition(Swizzle<3,3,3>{}, Layout<Shape<_8,_64>, Stride<_64,_1>>{});
  assert(sw(1, 2) == 74);

  // 例 5：retile_D 对格
  auto ldB  = make_tiled_copy_B(Load{}, mma);
  auto wB   = ldB.get_slice(37);
  auto dstB = wB.retile_D(tCrB);
  print(dstB.layout()); print("\n");    // 第 0 个 mode 有 8 个值（具体嵌套待核实）
  int expect[8] = {0, 1, 2, 3, 16, 17, 18, 19};
  for (int j = 0; j < 8; ++j) assert(dstB.layout()(j, 0, 0) == expect[j]);

  print("all checks passed\n");
  return 0;
}
```

### 程序 2：可复用的设备函数（后两章共用）

依赖 02 章的 `SmemAtom`。`accumulate` 接收单个 K 块的视图，累加器按引用传入。`store` 的 scratch 必须在所有旧读者结束之后才能使用。

```cpp
using namespace cute;
using Op    = SM80_16x8x16_F32F16F16F32_TN;
using Warps = Layout<Shape<_2,_2>>;
using Mma   = decltype(make_tiled_mma(Op{}, Warps{}, Tile<_32,_32,_16>{}));
using Load  = Copy_Atom<SM75_U32x4_LDSM_N, half_t>;
// SmemAtom 来自 02 章

template <class SA, class SB, class RC>
__device__ void accumulate(SA sA, SB sB, RC& tCrC) {
  Mma mma;
  auto thr  = mma.get_slice(threadIdx.x);               // 第 3 步：传 tid
  auto tCrA = thr.partition_fragment_A(sA);             // (8,4,4)
  auto tCrB = thr.partition_fragment_B(sB);             // (4,8,4)

  auto ldA = make_tiled_copy_A(Load{}, mma);            // 第 4 步
  auto ldB = make_tiled_copy_B(Load{}, mma);
  auto a = ldA.get_slice(threadIdx.x);
  auto b = ldB.get_slice(threadIdx.x);
  auto tSsA = a.partition_S(sA);
  auto tSsB = b.partition_S(sB);
  auto tSrA = a.retile_D(tCrA);                         // 第 5 步：对格
  auto tSrB = b.retile_D(tCrB);

  auto load = [&](auto k) {
    copy(ldA, tSsA(_,_,k), tSrA(_,_,k));
    copy(ldB, tSsB(_,_,k), tSrB(_,_,k));
  };
  load(0);
  CUTE_UNROLL
  for (int k = 0; k < size<2>(tCrA); ++k) {             // 第 6 步：4 拍
    if (k + 1 < size<2>(tCrA)) load(k + 1);             // 预取下一拍，写的是不同的 k 切片
    gemm(mma, tCrA(_,_,k), tCrB(_,_,k), tCrC);
  }
}

template <class RC, class GC>
__device__ void store(RC const& tCrC, half_t* scratch, GC gC) {   // STSM 需要 sm90
  auto sC = make_tensor(make_smem_ptr(scratch),
                        tile_to_shape(SmemAtom{}, Shape<_128,_128>{}));
  auto halfC = make_fragment_like<half_t>(tCrC);
  copy(tCrC, halfC);                                    // 数值转换 float → half

  auto st = make_tiled_copy_C(Copy_Atom<SM90_U32x4_STSM_N, half_t>{}, Mma{});
  auto t  = st.get_slice(threadIdx.x);
  copy(st, t.retile_S(halfC), t.partition_D(sC));       // 寄存器作源，SMEM 作目的
  __syncthreads();

  auto out = make_tiled_copy(Copy_Atom<UniversalCopy<uint128_t>, half_t>{},
                             Layout<Shape<_16,_8>, Stride<_8,_1>>{},   // 128 个线程
                             Layout<Shape<_1,_8>>{});                  // 每个线程 8 个 half
  auto lane = out.get_slice(threadIdx.x);
  copy(out, lane.partition_S(sC), lane.partition_D(gC));
}
```

### 程序 3：单块调用顺序

放在 128 线程的设备入口里，沿用 03 章的 `gA/gB/gC`、`storage`、`sA`、`PipeLayout`。这里假设只有一个完整的 K 块，并且已经整除和对齐。普通拷贝在这里作为同步基线。

```cpp
auto sB   = make_tensor(make_smem_ptr(storage.B.begin()), PipeLayout<3>{});
auto team = Layout<Shape<_16,_8>, Stride<_8,_1>>{};
auto mine = [&](auto tile) { return local_partition(tile, team, threadIdx.x); };
copy(mine(gA(_,_,0)), mine(sA(_,_,0)));
copy(mine(gB(_,_,0)), mine(sB(_,_,0)));
__syncthreads();

Mma mma;
auto acc = mma.get_slice(threadIdx.x).partition_fragment_C(gC);   // (4,4,8)
clear(acc);                                                        // 只清零一次
accumulate(sA(_,_,0), sB(_,_,0), acc);
__syncthreads();                                                   // 旧输入的读者全部结束
store(acc, storage.A.begin(), gC);   // 128×128 个 half = 32768 B，三槽 A 区有 49152 B，放得下
```

### 编译运行

```bash
# 程序 1：host 检查
nvcc -std=c++17 -arch=sm_80 -I<cutlass>/include ch04_check.cu -o ch04_check && ./ch04_check
# 程序 2、3：STSM 需要 sm90
nvcc -std=c++17 -arch=sm_90a -I<cutlass>/include <kernel>.cu -o <kernel>
```

---

## 一页纸带走

`指令 TV → warp 复制 / 值扩展 → 两侧分区 → retile 对格 → 同一个累加器`

| 遇到的问题 | 选择 | 判断依据 |
|---|---|---|
| 不知道某一格由谁计算 | 查 CLayout | 先解出逻辑坐标，再换算成物理偏移 |
| 想扩大计算块 | 第二参数加线程，第三参数加每线程的值 | 线程数只由第二参数决定 |
| 共享内存的源怎么分 | `partition_S` | 对整块切分 |
| 寄存器已经属于本线程 | `retile_D` | 只重组值轴，检查 j 越过 V 时槽号是否跳跃 |
| K 拍之间 | 同一个累加器，按引用传递 | `clear` 只在循环外做一次 |

> [!question]- 手算：B 的第一次 x4 加载如果把第 5 个 half 写进槽 4，会影响哪两次消费？
> 1. 当前拍第二组 N 应该从槽 16 读到这个值，但读不到。
> 2. 槽 4 属于 k=1 的第一组，被写进了 k=0 的数据。
>
> 两处都在合法数组范围内，不会报错。

> [!question]- 读码：为什么本例中 A 按顺序写恰好正确？
> A 的 fragment 是 `(8,4,4)`，Copy 一次交付 8 个值，正好等于 V。j 不会越过 V，所以槽 0～7 是连续的。B 的 V 是 4，j=4 时就越过了 V。

**接下来**：单块部分和已经正确。怎样提前搬运下一块，又不覆盖正在被读取的输入？见 [[05a_cp_async_pipeline]]。

**实现入口**　[swizzle_layout.hpp](../../third_party/cutlass/include/cute/swizzle_layout.hpp) · [layout.hpp](../../third_party/cutlass/include/cute/layout.hpp) · [copy_traits_sm90.hpp](../../third_party/cutlass/include/cute/atom/copy_traits_sm90.hpp) · [cooperative_gemm.hpp](../../third_party/cutlass/include/cute/algorithm/cooperative_gemm.hpp)

**官方出处**（CUTLASS v4.9.0）：[0t_mma_atom.md](../../third_party/cutlass/media/docs/cpp/cute/0t_mma_atom.md) · [mma_traits_sm80.hpp](../../third_party/cutlass/include/cute/atom/mma_traits_sm80.hpp) · [copy_traits_sm75.hpp](../../third_party/cutlass/include/cute/atom/copy_traits_sm75.hpp) · [copy_atom.hpp](../../third_party/cutlass/include/cute/atom/copy_atom.hpp) · [mma_atom.hpp](../../third_party/cutlass/include/cute/atom/mma_atom.hpp) · [gemm.hpp](../../third_party/cutlass/include/cute/algorithm/gemm.hpp) · [sgemm_sm80.cu](../../third_party/cutlass/examples/cute/tutorial/sgemm_sm80.cu)

完整推导见 [[M11_tv_layout]] · [[M12_tiled_mma]] · [[M13_retile]]。

> [!note] 验证记录
> - 手算的数值（57、177、89、1184、74、16、512）已经按 TV 表和位表逐项复核。
> - 程序 1 的断言和打印格式是手推的，没有运行过。以下几点待核实：
>   - `tCrA`、`tCrB` 第 0 个 mode 的嵌套形式。
>   - `retile_D` 结果的 mode 结构。
>   - sm80 上替代 STSM 的方案。
