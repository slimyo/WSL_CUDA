# CuTe DSL 06 · Copy / MMA API 全解析：从硬件焊死的映射到 tmem
> **前置**：05 篇（GEMM 分块与 Atom 底层原理）。本篇把 Copy/MMA 两条 API 链路逐个函数过一遍，并把 Ampere → Hopper → Blackwell 三代硬件的差异映射回同一套 API 骨架。

**核心心智模型一句话**：`mma.sync`、`ldmatrix`、`wgmma`、`tcgen05.*` 都是"排布契约焊死的硬件指令"；CuTe 的 API 体系（Atom → Tiled → Thr 切片 → partition/fragment → 执行）是把每张焊死的表封装成可派生、可对表、可检查的对象——**软件从不摆数据，只精确复述电路的期望**。下文按"硬件契约 → API 框架 → 逐 API 解析 → 跨代演进"展开。

---

## 一、起点：两条硬件焊死的 TV 映射表

### 1.1 Tensor Core 的 fragment 表
Tensor Core 不是 32 线程各自算标量，而是一个 warp 合作触发一条 `mma.sync`，硬件里的专用矩阵电路（脉动阵列式）在同一个周期并行从 32 个线程的寄存器里拽数据。这要求每个元素放在哪个线程的哪个寄存器**由芯片布线焊死**。以 `mma.sync.m16n8k16` 为例：
- A（16×16，256 个 f16 元素）→ 每线程 8 个 f16 = 4 个 32-bit 寄存器，**交错分布**（不是"线程 i 拿第 i 行"）；
- B（16×8）→ 每线程 4 个 f16 = 2 个寄存器，**又是另一张表**；
- C/D（16×8，f32）→ 每线程 4 个 f32 = 4 个寄存器，**按两行一组交错**——这就是为什么累加器必须用 `make_fragment_C` 建，手动 `local_partition` 会做出"形状相同、排布错误"的视图，`cute.gemm` 按表读寄存器 → 不报错、算错值。

这张表**可知但不可改**：PTX ISA 手册白纸黑字，CuTe 把它编码进 `MmaAtom`。

### 1.2 ldmatrix 的两张表
`ldmatrix` 是"smem → 寄存器"的搬运指令，天然有**两张**契约表：
- **源侧表**：每条 lane 提供一个 smem 地址（指向一个 8×8 块的某一行）；x4 时 32 条 lane 共提供 4 个块的 32 个行地址。软件算地址，但"哪条 lane 发哪行"也焊死；
- **目的侧表**：搬完后，块内哪个元素落到哪条 lane 的哪个寄存器，由硬件分发电路焊死（大致是 lane 按 4 个一组对应块内的行、组内偏移决定取块内哪两个元素——具体到某个 num/trans 变体的精确映射，以 PTX ISA 手册 `ldmatrix` 章节的表为准）。

**关键认知**：焊死的是"块内相对路由"，不是"寄存器 ↔ smem 绝对位置"。搬哪个块由软件填的地址决定——正因如此 swizzle 才成立、转置才可能。硬件锁死"怎么分发"，软件保留"分发什么"。

### 1.3 两张表为什么能对上
`ldmatrix` 是和 `mma.sync` **同期协同设计**的：它的目的侧分发模式就是照着 mma 的 fragment 表设计的，连"x4 搬 4 个 8×8 子块 ↔ m16n8k16 的 A 正好 4 个子块、每线程正好 4 个寄存器"都是配好对的。两张焊死的表，一张管"取哪"，一张管"块内怎么撒"，中间由软件填的地址做胶水——合起来正好是 mma 要的完整映射。真正对不上的场景（换指令、需要转置、swizzle 干扰），由 `retile_D` 在**编译期**做 Layout 代数验证：能重合就零开销直通，不能重合直接报错。

### 1.4 一共三张表，别混成两张

容易把"MMA 的 a\*b+c 焊死映射"也算进 §1.2 的两张表里——其实不是，一共有**三张独立的硬件表**，分别来自两条不同的指令、管三件不同的事：

| 表 | 出自哪条指令 | 管什么 |
|---|---|---|
| **MMA fragment 表**（§1.1） | `mma.sync`（或 `wgmma`/`tcgen05.mma`） | 寄存器里的内容该被当成 A/B/C 矩阵的哪个元素来做乘加——**用法** |
| **ldmatrix 源侧表**（§1.2） | `ldmatrix` | 32 条 lane 各自该去 smem 的哪个地址取数、哪条 lane 发哪一行——**入口** |
| **ldmatrix 目的侧表**（§1.2） | `ldmatrix` | 取回来的数据，块内第几个元素落到哪条 lane 的哪个寄存器——**出口** |

三者的关系不是"两两对齐"，而是**出口对用法、入口独立**：
- **ldmatrix 目的侧表 ≈（物理重合）≈ MMA fragment 表**（针对同一个 A 或 B 操作数）——这正是 §1.3"同期协同设计"说的那回事：`ldmatrix` 的出口就是照着 `mma.sync` 的用法焊出来的，两张表在物理寄存器层面完全重合，`retile_D` 只是把这个已经重合的事实，从两套不同的 Layout 表达式里显式对出来。
- **ldmatrix 源侧表则完全独立**，跟 MMA 表没有直接对应关系——它解决的是"数据从 smem 哪里取"，不涉及"取来的数据该落进哪个寄存器、按什么用法解释"，那两件事分别是目的侧表和 MMA 表管的。也正因为源侧表独立于 MMA，swizzle、转置这些"改变取数方式但不改变最终寄存器用法"的操作才有空间——软件改的是源侧地址，不动目的侧和 MMA 那两张已经焊死重合的表。

一句话记：**源侧表管入口（取哪儿），目的侧表管出口（落哪个寄存器），MMA 表管用法（这个寄存器该被当成矩阵的哪个元素来算）——目的侧表和 MMA 表被设计成同一个出口对同一个用法，源侧表是完全独立的、由软件填地址驱动的一道工序。**

---

## 二、API 框架：两条链路，六步同构

无论 Copy 还是 MMA，都是同一套六步流程，只是每步装的内容不同：

| 步骤 | Copy 链路 | MMA 链路 | 本步的"表" |
|---|---|---|---|
| ① 选指令 | `LdMatrix8x8x16bOp(t, n)` 等 | `MmaF16BF16Op(dt, acc, MNK)` 等 | 指令族决定表的存在 |
| ② 封装 Atom | `make_copy_atom(op, vt)` → **源表 + 目的表** | `make_mma_atom(op)` → **A/B/C 三张表** | **硬件焊死** |
| ③ 铺排 Tiled | `make_tiled_copy`（自由）/ `make_tiled_copy_A`（反推） | `make_tiled_mma(atom, layout_mnk)` | 副本分配 = 软件选择 |
| ④ 查表切片 | `get_slice` → `ThrCopy` | `get_slice` → `ThrMma` | 查静态调度表 |
| ⑤ 分区/落地 | `partition_S/D`（按端点）+ `retile_D`（换标签） | `partition_A/B/C`（按角色）+ `make_fragment_*`（创建契约视图） | ②的表落到单线程 |
| ⑥ 执行 | `cute.copy` → ldmatrix / cp.async / TMA | `cute.gemm` → mma.sync / wgmma / tcgen05.mma | 契约检查通过后交给电路 |

两条链路的交汇点在寄存器：`cute.copy` 按目的侧表填好的 fragment，正好被 `cute.gemm` 按操作数表读走——`retile_D` 就是编译期"两张表指向同一组物理寄存器"的证明（详见 05 篇 §8）。

---

## 三、MMA 链路 API 详解

### ① `cute.nvgpu.warp.MmaF16BF16Op(ab_dtype, acc_dtype, (M,N,K))`
选具体 MMA 指令，三参数共同唯一确定一条硬件指令和它的三张表。`acc_dtype` 典型 f32（f16 输入 + f32 累加是标准精度做法）。同家族：`MmaTF32Op`、`MmaI8Op`；Hopper 走 `cute.nvgpu.warpgroup.*`（wgmma，M=64 量级）；Blackwell 数据中心走 `cute.nvgpu.tcgen05.*`（`MmaF16BF16Op`/`MmaFP8Op`/`MmaMXF4Op`/`MmaMXF4NVF4Op`/`MmaMXF8Op`/`MmaI8Op`/`MmaTF32Op`/`MmaF16BF16SparseOp` 等一整个家族，覆盖窄精度和结构化稀疏）。

### ② `cute.make_mma_atom(op)`
固化四样东西：指令签名、A/B/C 三张 TV 表、ThrID（多少线程合作发射——`mma.sync` 是 32 线程，`wgmma` 128，`tcgen05` 是单线程）。与 CopyAtom 的关键差异：MmaAtom **没有"源"概念**——`mma.sync` 看不见存储来源，只见寄存器（`wgmma`/`tcgen05` 例外，A/B 可指 smem 描述符）。

### ③ `cute.make_tiled_mma(atom, atom_layout_mnk)`
把小 Atom 复制 `(X,Y,Z)` 份铺满 CTA tile。**副本数 × 单 Atom 线程数 = CTA 线程数**（32 线程 Atom × (4,2,1) = 256 线程 = 8 warp）。线程到副本的映射由 Atom 的 ThrID 决定，**不允许自由指定**——这是与 Copy 侧 `make_tiled_copy`（自由版）的最大差别。tcgen05 还支持 `permutation_mnk` 自定义副本排布，以及 `CtaGroup.TWO` 让相邻两个 CTA 共同执行一条 MMA（M 翻倍到 256，跨 CTA 拆分）。

### ④ `tiled_mma.get_slice(tidx)` → `ThrMma`
纯查表：本线程属于哪份 Atom 副本、A/B/C fragment 各覆盖原矩阵哪些交错位置。`partition_*` 必须挂在查过表的 `ThrMma` 上，因为"我是谁"决定了"我该拿哪部分"。**`local_partition` 在此不适用**——m16n8k16 的交错 fragment 表不是任何规整 tiler 能表达的几何切分（`local_partition` 表达的是"给定 compact 布局、按固定间隔重复"的规整映射，参见 05 篇 §1.2）。

### ⑤ `thr_mma.partition_A/B/C(tensor)` + `thr_mma.make_fragment_A/B/C(tCsX)`
- `partition_*`：对全量 tensor 应用该角色的 TV 表，得到本线程的分片视图（元素绑定"最终应落在哪个寄存器"的坐标）；
- `make_fragment_*`：把分片视图升级为寄存器 fragment（空壳），**这是累加器 C 唯一合法的创建方式**——`make_fragment_C` 生成的布局就是 `mma.sync` 期望的交错排布，`cute.zeros` + `local_partition` 手写的是规整排布，形状巧合相同但排布错 → 静默算错。

命名规则 `t⟨视角⟩⟨位置⟩⟨操作数⟩`：第一个大写字母 = 视角（C=MMA，S=Copy 源，D=Copy 目的），小写 = 存储位置（g/s/r/t），尾缀 = 矩阵角色（A/B/C）。

### ⑥ `cute.gemm(tiled_mma, D, A, B, C)`
按 Atom 的指令签名把四个 fragment **直接展开成精确到寄存器号的 PTX 操作数**。三个内建行为：
1. **编译期契约检查**：形状、dtype、排布必须与三张表完全吻合；
2. **自动线程选举**：检查 ThrID，`mma.sync` 全 warp 发射，单线程变体（如 `tcgen05.mma`）自动 `elect_one`，上层无感；
3. **累加语义**：Ampere/Hopper 靠 `D` 与 `C` 传同一个寄存器 fragment（原地累加）实现 k 维滚动累加；**`tcgen05` 不一样**——累加器活在 tmem 里，不是"新分配的寄存器要不要读旧值"这种问题，而是要显式告诉硬件"这条 MMA 该不该累加到 tmem 里已有的值"：`tiled_mma.set(cute.nvgpu.tcgen05.Field.ACCUMULATE, False)`（K 循环第一条指令，清空累加）之后再 `set(..., True)`（后续指令，累加）。忘记这个 runtime 字段是 tcgen05 场景一个常见的隐蔽 bug 来源。

执行模型的架构差异全部藏在 Atom 内部：Ampere 同步 warp 发射；Hopper **异步**（需配套 `commit_group`/`wait_group` 或 pipeline barrier 同步）；SM100 也异步、单线程发射。

---

## 四、Copy 链路 API 详解

### ① `cute.nvgpu.warp.LdMatrix8x8x16bOp(transposed, num_matrix)`
- `transposed`：对应 PTX 的 `.trans` 变体——**转置不是软件后处理，是分发电路的硬件行为**；
- `num_matrix` ∈ {1,2,4}：一次搬几个 8×8 块；x4 最常用，每线程回 4 个寄存器。

同家族：`LdMatrix16x16x8bOp`（8-bit 类型的变体）、`StMatrix8x8x16bOp`/`StMatrix16x8x8bOp`（寄存器→smem 的反向搬运，epilogue 写回常用）；`cute.nvgpu.cpasync.CopyG2SOp`（`cp.async`，Ampere 的 gmem→smem 异步预取）、`CopyBulkTensorTileG2SOp`/`CopyBulkTensorTileG2SMulticastOp`（TMA，Hopper+，后者带 cluster 多播）、`CopyBulkTensorTileS2GOp`（TMA store 回写）、`CopyUniversalOp`（逐元素/规整向量化兜底，通用 Load/Store 走这个）。

### ② `cute.make_copy_atom(op, value_type)`
`value_type` 是**每次搬运的原子打包类型**——`ldmatrix` 固定 32-bit（一个寄存器打包 2×f16），填错会在 partition 阶段报错或悄悄降低打包效率；`CopyUniversalOp` 还可以额外传 `num_bits_per_copy` 关键字参数手动指定每次拷贝的位宽（不传则编译器自动最佳打包）。CopyAtom 内部固化**源侧 + 目的侧两张表**，这是它与 MmaAtom（三张寄存器侧表）的结构差异，也是 `partition_S/D` 分成两个函数的根源。

### ③-α `cute.make_tiled_copy(atom, thr_layout, val_layout)` — 自由版
线程布局和值布局完全由你指定，覆盖 = 两者相乘。**只能用于"表不焊死"的场景**：gmem→smem 整块拷贝、寄存器→gmem 的 epilogue 写回（`ld.global`/`st.shared`/`cp.async` 都是每线程独立的规整搬运）。

### ③-β `cute.make_tiled_copy_A/B/C(atom, tiled_mma)` — 对齐版
**从 `TiledMma` 反推出线程布局和值布局**，数学上保证 Copy 调度表与 MMA 的表能重合——兼容就构造成功，不兼容直接抛异常。三个后缀对齐三种 fragment：

| 后缀 | 对齐 | 用途 |
|---|---|---|
| `_A` | A fragment | smem→reg 供 A（配 ldmatrix） |
| `_B` | B fragment | 供 B（A/B 表不同，不能混用） |
| `_C` | 累加器 fragment | epilogue 写回前的反向 copy |

### ④ `tiled_copy.get_slice(tidx)` → `ThrCopy`
与 `ThrMma` 同构的查表：本线程每轮读哪些源地址、写哪些目的位置。

### ⑤ `thr_copy.partition_S/D` + `thr_copy.retile_D`
- `partition_S(src)` / `partition_D(dst)`：Copy 不分 A/B/C 只分源/目的——**它不关心数据是什么角色**，同一条 `ldmatrix` 可搬 A 也可搬 B。`tSsA`（ldmatrix 源侧表的 smem 视图）和 `tCsA`（MMA 表的 smem 视图）切的是**同一块 smem**，但两张表不同，它们只在"最终寄存器内容"处汇合；
- `retile_D(tCrA)`：**纯编译期的"换标签"**，零指令开销。输入"按 MMA 表解释的寄存器"，输出"同一组物理寄存器改按 ldmatrix 目的侧表解释"。与 `make_fragment_*` 的分工：后者是"创建契约视图"（新分配占位），前者是"对齐两个契约视图"（复用物理寄存器）。

### TMA 专用：`cute.nvgpu.make_tiled_tma_atom_A(...)`
```python
tma_atom, gA_tma = cute.nvgpu.make_tiled_tma_atom_A(
    tma_op,        # CopyBulkTensorTileG2SOp / ...G2SMulticastOp
    mA,            # gmem 张量
    sA_layout,     # smem 里一个 stage 的目标 layout（含 swizzle）
    mma_tiler_mnk, # CTA 级 MMA tiler，比如 (BM, BN, BK)
    tiled_mma,     # 已经构造好的 TiledMma——用来反推 TMA 的搬运粒度要对齐哪个 fragment
    cluster_shape_vmnk=None,  # 需要 cluster 多播时传
)
# 返回 (CopyAtom, Tensor)：gA_tma 是绑定了 TMA 描述符的"逻辑 gmem 视图"，
# 之后用它做 local_tile / partition，坐标才会正确映射进 TMA 描述符。
```
TMA 与 `ldmatrix` 本质不同：**地址由硬件按描述符算**，不需要 32 线程合作，一个 elected 线程发指令、硬件 DMA 整个 box。它专门带上 `tiled_mma` 这个参数，就是为了让 TMA 一次搬运的粒度**天然对齐 MMA 需要的操作数分块**，这体现了 Atom 抽象的换架构可移植性——Ampere 用 `cp.async`，Hopper 换 TMA，`cute.copy` 的调用形状不变。

### ⑥ `cute.copy(atom_or_tiled, src, dst)`
按 Atom 的指令签名生成并发射指令，同时做契约检查（src/dst 形状一致 + dst 排布 ∈ 该 CopyAtom 目的侧表允许集）。

---

## 五、跨代演进：框架恒定，内容代换

### 5.1 Hopper (SM90)：wgmma 让 ldmatrix 半失业
`wgmma.mma_async.m64nNk16`：一个 **warpgroup（128 线程）** 合作发射，且 **A 操作数可以直接从 smem 描述符读，不经过寄存器**——A 链路上的 `ldmatrix` 可以直接省掉，`thr_mma.make_fragment_A(sA)` 此时返回的不是寄存器 fragment，而是一个 **smem 描述符 tensor**（`tCrA` 这个名字不变，但底层不再是物理寄存器）。B 操作数仍可走寄存器（需要 `ldmatrix` + `retile_D`）或 smem 描述符。

API 变化很小：
```python
# 只换 op，框架不动
op        = cute.nvgpu.warpgroup.MmaF16BF16Op(...)    # (M,N,K)=(64,N,K) 量级
tiled_mma = cute.make_tiled_mma(op, (2,1,1))           # 128 线程铺排
tCrA      = thr_mma.make_fragment_A(sA)                # ★ 返回 smem 描述符
cute.gemm(tiled_mma, tCrC, tCrA, tCrB, tCrC)           # 异步，需 commit/wait
```
代价是同步责任上移：`wgmma` 异步发射，需要 `wgmma.commit_group` + `wgmma.wait_group`（或 pipeline barrier）管理。

### 5.2 Blackwell 数据中心 (SM100)：累加器搬进 tmem
`tcgen05.mma` 是第五代 Tensor Core，三件事同时变了：

**变化 ① 单线程发射**。不再是 warp/warpgroup 合作，一个 elected 线程发一条指令，硬件算整个 tile（如 128×256×16）——但 `cute.gemm` 自动做 `elect_one`，上层无感。

**变化 ② 累加器进 tmem**。Tensor Memory 是每个 SM 独占的一块片上专用存储：**128 行（lane）× 512 列，每格 32-bit，总共 256 KB**（与寄存器文件容量相当），按 `tcgen05.alloc`/`tcgen05.dealloc` 动态分配（必须由同一个 warp 配对调用，分配粒度是列，且列数须是不小于 32 的 2 的幂）。累加器不再占用寄存器，主循环里寄存器文件被释放给其他用途。MMA 把结果直接写进 tmem（`D` 的操作数是 tmem 坐标，不是寄存器），且是否累加由前面 §3⑥ 提到的 `Field.ACCUMULATE` 运行时字段显式控制，不再是"D 和 C 传同一个 fragment"这种隐式约定。

**变化 ③ 引入新的 tmem 搬运指令**。SMEM→tmem 走 `tcgen05.cp`（比如 `Cp4x32x128bOp` 这类变体，常用于把 block-scale 缩放因子广播进 tmem 的多个 lane 分区）；epilogue 读结果走 `tcgen05.ld`（tmem→寄存器，指令族包括 `Ld32x32bOp`/`Ld16x64bOp`/`Ld16x128bOp`/`Ld16x256bOp`/`Ld16x32bx2Op` 等不同粒度的变体，异步，需要配合等待原语确认完成）。

对应的 tmem 布局契约也焊死：M=128 时逻辑行直接映射到 tmem 的 128 条 lane；M=64 的小 tile 则按硬件数据通路把 128 条 lane 分成 4 个 32-lane 区，分组存放。这又是一张"可知但不可改"的表。

**CuTe API 的变化**（框架仍然没动）：
```python
# ① op 换成 tcgen05 家族，多了几个关键参数
op = cute.nvgpu.tcgen05.MmaF16BF16Op(
    cutlass.Float16, cutlass.Float32,
    (128, 256, 16),              # 指令 tile 大得多
    cute.nvgpu.tcgen05.CtaGroup.ONE,        # 或 TWO：两个 CTA 合作一条 MMA
    cute.nvgpu.tcgen05.OperandSource.SMEM,  # A 从 smem 描述符读（或 TMEM）
    OperandMajorMode.K, OperandMajorMode.K,
)
tiled_mma = cute.make_tiled_mma(op)                      # ③ 同一 API

# ⑤ 累加器 fragment 变成 tmem tensor：先申请 tmem，再绑定指针
tCtAcc = tiled_mma.make_fragment_C(mma_tiler_mnk[:2])    # tmem 布局的空壳
tmem_alloc = cutlass.utils.TmemAllocator(...)            # 具体命名以本地安装版本为准
tmem_alloc.allocate(num_cols=512)
tCtAcc = cute.make_tensor(tmem_alloc.retrieve_ptr(cutlass.Float32), tCtAcc.layout)

# 主循环：A/B 的 fragment 仍可以是 smem 描述符（wgmma 同款思路）
tiled_mma.set(cute.nvgpu.tcgen05.Field.ACCUMULATE, k == 0 and False or True)  # 首次清零、之后累加
cute.gemm(tiled_mma, tCtAcc, tCrA[stage], tCrB[stage], tCtAcc)   # ⑥ 同一 API，异步

# ===== epilogue：多出一条 tmem→寄存器的 copy 链路 =====
copy_atom_t2r  = cute.make_copy_atom(cute.nvgpu.tcgen05.Ld32x32bOp(...), cutlass.Float32)
tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(copy_atom_t2r, tCtAcc)  # 具体命名以本地安装版本为准
thr_copy_t2r   = tiled_copy_t2r.get_slice(tidx)
tTR_tAcc = thr_copy_t2r.partition_S(tCtAcc)    # S = tmem 源（tmem lane 表）
tTR_gC   = thr_copy_t2r.partition_D(tCgC)      # D = gmem 目的
cute.copy(tiled_copy_t2r, tTR_tAcc[i], tTR_rAcc)   # tmem → 寄存器
cute.copy(store_atom,     tTR_rAcc,    tTR_gC[i])  # 寄存器 → gmem
```
> tmem 相关的具体分配器类名、`make_tmem_copy` 之类辅助函数的确切归属命名空间，不同 CUTLASS 版本略有出入，落地时以本地安装版本的官方 `tcgen05` GEMM 教程/示例代码为准；但**框架层面**（Atom → Tiled → Thr → partition/S/D → copy/gemm）与前几代完全一致，需要改的只是"这一步该填哪个类名"。

两个关键 API 的语义要记牢：`tcgen05.*` 的 tmem 拷贝辅助函数用 tmem 布局表构造 TiledCopy（一个 warp 天然对齐 tmem 的 32 条 lane 分区）；`partition_S/D` 完全复用 Copy 链路的命名——**tmem 在这条链路里扮演"源"，与其他 CopyAtom 的 S/D 语义一致**。

### 5.3 消费级 Blackwell (SM120)：走回头路
RTX 50 系用的是**扩展版 `mma.sync`**——Ampere 指令家族的延续，没有 `wgmma`、没有 `tcgen05`、没有 tmem（详见 05 篇 §4）。所以"ldmatrix + mma.sync 两步链路"在 SM120 上原样适用，CUTLASS 面向消费级 Blackwell 的 GEMM 示例（含窄精度 block-scaled 变体）仍是这套流程，只是搬运侧大量依赖 TMA + Warp Specialization 来弥补 `mma.sync` 单指令算力小的短板。

### 5.4 三代架构总结表

| | Ampere / Ada / SM120 | Hopper (SM90) | Blackwell 数据中心 (SM100) |
|---|---|---|---|
| MMA 指令 | `mma.sync.m16n8k16`（32 线程） | `wgmma.mma_async`（128 线程） | `tcgen05.mma`（单线程，异步） |
| A 来源 | 寄存器（ldmatrix 填） | smem 描述符，硬件直读（可选） | smem 或 tmem 描述符 |
| 累加器位置 | 寄存器 fragment | 寄存器 fragment | **tmem**（128 lane × 512 列 × 32-bit） |
| 累加语义 | D/C 传同一 fragment，隐式原地累加 | 同左 | 显式 `Field.ACCUMULATE` 运行时开关 |
| smem→reg 的 copy | ldmatrix（A、B 都要） | B 可选；A 不需要 | 不需要参与主循环；epilogue 用 `tcgen05.ld`（tmem→reg），块缩放因子用 `tcgen05.cp`（smem→tmem） |
| gmem→smem | cp.async 或 TMA | TMA 为主 | TMA + cluster multicast + CTA-pair |
| 同步模型 | 同步 | 异步，`wgmma.wait_group` | 异步，mbarrier + tcgen05 相关 fence/wait |
| API 变化 | 基准 | 只换 op + fragment 变描述符 | op 加 `CtaGroup`/`OperandSource` + tmem 分配 + 累加字段 + epilogue 多一条 tmem→reg copy 链路 |
| 不变的 | Atom/Tiled/Thr/partition/`cute.copy`/`cute.gemm` 全套框架 | 同 | 同 |

---

## 六、贯穿三代的本质

回看所有架构，"焊死的表"在**数量和位置**上一直变化——从 Ampere 的"寄存器 fragment 表 + ldmatrix 双表"，到 Hopper 的"smem 核心矩阵布局描述符 + wgmma fragment 表"，到 SM100 的"smem 布局 + tmem lane/列布局 + tcgen05.cp 分发表"——但**三件事从未变过**：

1. **每张表都可知但不可改**：PTX 手册写明，CuTe 编码进对应的 Atom；
2. **每张表都无法用规整几何切分（`local_partition`）复现**：交错、跨 lane、跨 warp-rank 的分布，只能由知道表的 `partition_*`/`make_fragment_*`/`retile_D`/tmem 专用 copy 派生；
3. **每张表都在执行点被检查**：`cute.copy`/`cute.gemm` 的契约检查把"硬件隐式契约"变成"编译期显式契约"——形状巧合的静默错误是唯一漏网之鱼，而根治方法永远是"让视图出身于 Atom，而不是手动拼"。

一句话收拢全篇：**从 ldmatrix 到 tmem，硬件焊死的表换了三代、位置从寄存器扩展到描述符再到独立存储空间，但"Atom 封装契约、Tiled 铺排、Thr 查表、partition 落地、执行点验证"这套 API 骨架一步未动——学一代架构时真正要学的只是"这代的表长什么样"，而不是"这套 API 怎么用"。**