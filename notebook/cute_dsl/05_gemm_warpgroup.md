# CuTe DSL 05 · GEMM 分块与 Warpgroup MMA 深度解析
> **目标**：深入理解 tiled GEMM 的 CuTe 实现，掌握 Hopper warpgroup 与 sm_120 的分工及底层机制。
> **时长**：3 天 ｜ **前置**：04 篇（向量化 kernel）
> **官方对应**：Guides → MMA Programming Guide → Warpgroup MMA
> **可跑示例**：
> - `examples/python/CuTeDSL/blackwell_geforce/dense_gemm.py`（sm_120 生产级 GEMM）
> - `examples/python/CuTeDSL/ampere/tensorop_gemm.py`（入门版 mma.sync，SM75/SM80 可跑）

---

## 0. tiled GEMM 长什么样（先看结论）

一个生产级 GEMM（对照 `blackwell_geforce/dense_gemm.py`）的组成：
```
TMA 加载 A/B（global→shared，单线程 issue，硬件级异步搬运）
   → smem 布局带 swizzle（消除 Bank Conflict，配合 ldmatrix 对齐）
   → ldmatrix.x4 从 smem 读 fragment（smem→寄存器，满足 MMA 指令对齐要求）
   → warp 级 mma.sync（m16n8k16，累加器在寄存器）
   → 累加器 → smem（stmatrix）→ TMA store 写回 C
```
加上两大性能压榨工具：
- **多 stage pipeline**（软件流水：TMA + mbarrier 同步，彻底隐藏访存延迟）
- **Warp specialization**（部分 warp 专职发 TMA 搬数据，其余 warp 专职算 MMA，软调度解耦计算与访存）

**核心论点**：sm_120 计算指令仍是 `mma.sync`，但数据搬运全权交给了 TMA + Warp Spec。这是它区别于 Ampere 手写 GEMM 的本质。

> 本地硬件是 RTX 2060（SM75，Turing），没有 TMA 硬件单元，也没有 `cp.async`（SM80+ 才有）。实操以 `ampere/tensorop_gemm.py`（`mma.sync` + 手写流水）为基线；本篇 §3、§4 的 TMA/Pipeline/Warpgroup 内容作为架构认知储备，代码不在本地跑。

---

## 1. Tiled GEMM 的两层切分：Block 级 tile 与 Thread 级 partition

标准 GEMM：`C[M, N] = A[M, K] * B[K, N]`。在 CuTe 中，分块是**张量视图与布局的重塑**，不是数据拷贝，这里有两层完全不同的 API。

### 1.1 Block 级：`cute.local_tile`
```python
cute.local_tile(tensor, tiler, coord, proj=None, *, loc=None, ip=None) -> cute.Tensor
```
- **作用**：在整张 gmem 张量上，按 `tiler` 形状、`coord` 坐标切出一个 CTA 负责的子块，**零拷贝**，只是调整了 Layout 的 stride/offset。
- **`coord` 中的 `None`**：保留该维度全部范围（这个维度暂不切，等 K 循环里再切）。
- **`proj`**：当 A/B/C 用同一个 `cta_tiler=(BM,BN,BK)` 时，`proj` 用来"投影掉"某个张量不需要的维度——A 只需要 M、K，投影掉 N；B 只需要 N、K，投影掉 M；C 只需要 M、N，投影掉 K。
- **原理**：底层等价于先 `zipped_divide(tensor, tiler)` 把张量重排成 `(tile_shape, rest_shape)`，再按 `coord` 从 rest 维度里选一个 tile 出来。

### 1.2 Thread 级：`cute.local_partition` 确实存在，但 MMA 场景不用它——用 `TiledMma` + `ThrMma`

`cute.local_partition(tensor, tile, index, proj=None)` 是真实存在的 API（对应 CuTe C++ 的 `local_partition`），语义和 `local_tile` 几乎是镜像的：
```python
# local_tile:      zipped_divide(tensor, tiler)[rest_coord]   —— 取"第几块 tile"
# local_partition: zipped_divide(tensor, tiler)[tile_coord]   —— 取"tile 内第几个元素"，
#                   并把这个"tile 内坐标"重复应用到整个 rest 维度上
```
换句话说，`local_partition` 做的是**"用一个 compact 的 tile 布局，把张量按线程均匀切一遍，每个线程拿到分散在整个 tile 范围里、按同一个固定间隔重复出现的若干元素"**——这正是最朴素的 coalesced copy/transpose kernel 里"每个线程读写若干个等间隔元素"的模式，本篇最早的向量化 kernel（04 篇）、naive transpose 这类只涉及**普通内存搬运**的场景就是用它。

**但 GEMM 的线程级切分不用它，原因不是"这个函数不存在"，而是它表达能力不够、也不该由用户手写：**

- `local_partition` 能表达的映射，本质上是**"给一个 compact 的 `thr_layout`，线程到元素的对应关系就是这个 layout 决定的一个规则重复模式"**——只要 `thr_layout` 定下来，映射就是规整、可以用简单公式算出来的。这种表达力对付"哪个线程读写哪几个连续/等间隔的内存地址"（即普通 Copy）綽綽有余，因为普通 Load/Store 指令对"谁读哪个地址"没有额外的硬件约束，你想让线程 i 读地址 i、还是读地址 `i*stride`，硬件都无所谓，只要地址算对就行——这本质上还是 §1.1 里说的"纯几何问题"。
- 但 `mma.sync`/`wgmma` 这类 Tensor Core 指令，"哪个线程持有操作数的哪几个元素"**不是一个你可以自由选择的几何映射，而是芯片电路焊死的、往往不规整的映射**（PTX ISA 文档里逐条列出的 Thread-Value 表：比如 `mma.sync.m16n8k16` 里，A 矩阵某个 16x16 子块的 256 个元素具体分给 32 个线程里的哪几个、每个线程拿哪 8 个，是一张查表得到的固定对应关系，不是"线程 i 拿第 i 个元素"这种可以用简单 stride 表达的规律）。这种映射本质上是一个**由硬件指令类型决定的 Thread-Value（TV）布局**，而不是一个"给定 tile 形状就能反推"的通用几何规则——`local_partition` 只吃一个笼统的 tile/thread 参数，没有、也不可能知道某条具体 MMA 指令要求的这张查表。
- 所以如果强行用 `local_partition` 给 MMA 操作数切片，切出来的东西"形状可能凑巧对"，但"线程 i 实际拿到的是原张量的哪几个元素"完全对不上 `mma.sync` 期望在寄存器里看到的排布——指令依然会执行，只是算出来的结果是错的数值，而且不会报错、不会崩溃，非常难排查。

正因如此，CuTe 把"线程怎么切"这个决定权，在 MMA/Copy-Atom 语境下交给**跟某条具体硬件指令绑定的 Atom 对象**（它内部持有官方验证过的 TV 布局），而不是让用户拿着一个通用几何工具（`local_partition`）去凭空构造：
```python
mma_atom  = cute.make_mma_atom(op)          # 硬件 MMA 指令的原子描述（op 决定了寄存器映射规则）
tiled_mma = cute.make_tiled_mma(mma_atom)   # 把 atom 铺满一个 CTA 的所有线程/重复次数
thr_mma   = tiled_mma.get_slice(tidx)       # 查表取出"当前线程"看到的那一份切片

tCgA = thr_mma.partition_A(gA)   # (MMA, MMA_M, MMA_K)
tCgB = thr_mma.partition_B(gB)   # (MMA, MMA_N, MMA_K)
tCgC = thr_mma.partition_C(gC)   # (MMA, MMA_M, MMA_N)
```
- **两步拆分（`TiledMma` → `ThrMma`）的意义**：`make_tiled_mma` 产出的 `TiledMma` 是一份**纯静态、host 侧就能确定的调度表**——"这个 Atom 在 M/N/K 上重复几次、每一份副本由哪些线程负责"；`get_slice(tid)` 是**查表**，给定线程号查出它对应哪一份副本、该读写张量的哪个偏移。`partition_A/B/C` 因此只能挂在查过表的 `ThrMma` 上，而不能挂在还没确定"这是第几号线程"的 `TiledMma` 上——这也是为什么它不是一个只吃 `(tensor, layout, tid)` 三个参数就能独立存在的函数：它必须先绑定一个具体的 Atom（知道要满足哪条指令的寄存器契约），再绑定一个具体线程号，两个前提缺一不可。
- `partition_A/B/C` 生成的是分片视图（形状里带一个 `MMA` 维度，表示单条硬件指令处理的最小单元），还要再调用 `make_fragment_A/B/C` 才能拿到寄存器布局的 fragment，且**顺序固定必须先 partition 再 make_fragment**：
```python
tCrA = thr_mma.make_fragment_A(tCgA)  # 寄存器 fragment，供 ldmatrix / TMA-descriptor 填充
tCrB = thr_mma.make_fragment_B(tCgB)
tCrC = thr_mma.make_fragment_C(tCgC)  # 累加器 fragment
```
换句话说：`local_tile`/`local_partition` 这一层只需要知道"形状与重复规律"，所以是不挂任何硬件语义的通用几何工具，适合普通 Copy；MMA 的线程级切分还需要知道"要满足哪条硬件指令的 TV 排布契约"，这份契约只有 Atom 知道，所以必须挂在 `ThrMma`（或后面会讲到的 `ThrCopy`）这种和具体 Atom 绑定的对象上，而不是拿通用的 `local_partition` 去凑。

---

## 2. CuTe 的 tiled GEMM 结构（核心骨架）

```python
import cutlass
import cutlass.cute as cute

@cute.kernel
def gemm_kernel(mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor,
                 tiled_mma: cute.TiledMma):          # TiledMma 一般在 host 侧构造好传入
    bidx, bidy, _ = cute.arch.block_idx()
    tidx, _, _ = cute.arch.thread_idx()

    BM, BN, BK = 128, 256, 64
    cta_tiler = (BM, BN, BK)
    mma_coord = (bidx, bidy, None)

    # 1. Block 级切分：三个张量共用同一个 cta_tiler，各自 proj 掉不需要的维度
    gA = cute.local_tile(mA, cta_tiler, mma_coord, proj=(1, None, 1))   # (BM, BK, k)
    gB = cute.local_tile(mB, cta_tiler, mma_coord, proj=(None, 1, 1))   # (BN, BK, k)
    gC = cute.local_tile(mC, cta_tiler, mma_coord, proj=(1, 1, None))   # (BM, BN)

    # 2. Thread 级切分：通过 TiledMma -> ThrMma
    thr_mma = tiled_mma.get_slice(tidx)
    tCgA = thr_mma.partition_A(gA)
    tCgB = thr_mma.partition_B(gB)
    tCgC = thr_mma.partition_C(gC)

    # 3. 累加器 fragment：由切片后的 thr_mma 生成
    tCrC = thr_mma.make_fragment_C(tCgC)
    # 生产级代码通常用 cute.clear(tCrC) 显式清零

    # 4. K 维主循环（教学版：直接从 gmem 分片取寄存器，对应 ampere/tensorop_gemm.py；
    #    生产版会先经 TMA 搬进 smem，再从 smem 走 ldmatrix 出寄存器，见 §3、§8）
    k_tiles = gA.shape[2]
    for k in cutlass.range(k_tiles):
        tCrA = thr_mma.make_fragment_A(tCgA[None, None, k])
        tCrB = thr_mma.make_fragment_B(tCgB[None, None, k])
        cute.copy(cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), mA.element_type),
                  tCgA[None, None, k], tCrA)
        cute.copy(cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), mB.element_type),
                  tCgB[None, None, k], tCrB)
        # 原地累加：C = A * B + C
        cute.gemm(tiled_mma, tCrC, tCrA, tCrB, tCrC)

    # 5. 写回
    cute.copy(cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), mC.element_type),
              tCrC, tCgC)
```
> **要点**：
> 1. smem 不存在 `cute.shared_alloc` 这种入口，走 `cutlass.utils.SmemAllocator()`（不同版本文档里也写作 `cutlass.memory.SmemAllocator()`，以本地安装版本实际导出的为准），在 kernel 侧统一分配，保证编译期内存隔离。
> 2. 累加器/操作数 fragment 一律 `thr_mma.partition_X(...)` 得到分片视图，再 `thr_mma.make_fragment_X(...)` 得到寄存器 fragment，顺序固定。
> 3. `cute.gemm(tiled_mma, D, A, B, C)` 第一个参数传 `mma_atom` 或 `tiled_mma` 语义等价，但传 `tiled_mma` 更常见，携带了完整线程布局信息更安全。
> 4. 上面第 4 步用最朴素的 `CopyUniversalOp` 做 gmem→寄存器的简单搬运，只为了先把 partition/fragment 的关系讲清楚；生产代码里 smem→寄存器这一步要换成 `ldmatrix`，gmem→smem 要换成 TMA（§3、§8 详解）。

---

## 3. 多级流水与 TMA 异步同步机制

### 为什么需要 Multi-stage Buffering？
MMA 计算速度远超 HBM 访存速度。如果串行执行 `Load -> Compute -> Load`，Tensor Core 会因等数据而空转，所以要让"当前 stage 算"和"下一个 stage 的数据搬运"在时间上重叠。

### 3.1 构造 TMA Copy Atom：`make_tiled_tma_atom`
```python
tma_op = cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp()   # Global -> Shared 的 TMA 操作类型

tma_atom_a, tma_tensor_a = cute.nvgpu.cpasync.make_tiled_tma_atom(
    tma_op,
    mA,            # gmem 张量（描述整个矩阵，不是某个 tile）
    sA_layout,     # smem 里一个 stage 的目标 layout（含 swizzle）
    cta_tiler_ak,  # CTA 级 tiler，比如 (BM, BK)
    num_multicast=1,
)
# 返回 (CopyAtom, Tensor)：tma_tensor_a 是绑定了 TMA 描述符的"逻辑 gmem 视图"，
# 后续要用它（而不是原始 mA）去做 local_tile，才能让坐标正确映射进 TMA 描述符。
```
**原理**：TMA 靠一份硬件描述符（tensormap）驱动，描述符里编码了张量的维度、stride、swizzle 模式。`make_tiled_tma_atom` 根据 gmem 张量 + 目标 smem layout + CTA tiler，反推出一份能让硬件一次性搬完一个 tile 的描述符，所以它必须同时知道这三者。

### 3.2 构建 Pipeline：`PipelineTmaAsync.create`
```python
pipeline = cute.pipeline.PipelineTmaAsync.create(
    barrier_storage=mbar_ptr,                 # 预先在 smem 里分配好的 mbarrier 存储
    num_stages=3,
    producer_group=cutlass.pipeline.CooperativeGroup(cutlass.pipeline.Agent.Thread, 1),
    consumer_group=cutlass.pipeline.CooperativeGroup(cutlass.pipeline.Agent.Thread, 128),
    tx_count=BM * BK * mA.element_type.width // 8,   # 一次 TMA 搬运的字节数
)
```
- **`barrier_storage`**：mbarrier（Hopper 引入的硬件同步原语）必须显式分配在 smem 上，`Pipeline` 只是对它的一层软件封装。
- **`producer_group`/`consumer_group`**：显式声明"谁来 arrive/wait"（比如只有 1 个 DMA 线程作为 producer，128 个线程作为 consumer），允许"1 个线程发起搬运、多个线程等待"这种非对称模式，正是 Warp Specialization 需要的。
- **`tx_count`**：TMA 完成通知走的是"事务字节数"计数，而不是"到达次数"计数——因为一条 TMA 指令由硬件后台异步完成、只有一个线程 issue，如果只数"到达次数"根本不知道数据搬完了没有，必须让 mbarrier 知道"应该累计收到多少字节才算完成"。

### 3.3 主循环里的调用序列
```python
for k in cutlass.range(k_tiles):
    # ---- Producer（通常只有 1 个 warp/线程执行）----
    pipeline.producer_acquire(producer_state)          # 等待这个 stage 的 buffer 被上一轮消费完
    cute.copy(
        tma_atom_a, tAgA[None, None, k], tAsA[None, producer_state.index],
        tma_bar_ptr=pipeline.producer_get_barrier(producer_state),  # 告诉 TMA 完成后去 arrive 哪个 mbarrier
        mcast_mask=0,
    )
    pipeline.producer_commit(producer_state)            # 对 TMA 而言这一步在硬件层面是 no-op（TMA 完成即自动 arrive）
    producer_state.advance()

    # ---- Consumer（计算 warp）----
    pipeline.consumer_wait(consumer_state)               # 阻塞直到 mbarrier 字节计数达到 tx_count
    cute.gemm(tiled_mma, tCrC, tCrA_from_smem, tCrB_from_smem, tCrC)
    pipeline.consumer_release(consumer_state)             # 释放 buffer，允许下一轮 producer 复用这个 stage
    consumer_state.advance()
```
- **`producer_commit` 为什么是 no-op**：TMA 是硬件级单线程发射的异步拷贝，"搬运完成"本身就是硬件自动去 arrive 目标 mbarrier（通过 `tma_bar_ptr` 告诉它到哪 arrive），软件侧不需要也没法手动确认搬运完成；`producer_commit` 只是为了让 `PipelineTmaAsync` 这套统一接口（也兼容 `cp.async` 等需要显式 commit 的搬运方式）保持调用形状一致。
- **`consumer_wait` 阻塞的本质**：等的是 mbarrier 内部字节计数器达到 `tx_count`，不是"到达次数"。

---

## 4. Warpgroup MMA（SM90 Hopper）与 sm_120 的鸿沟

SM90 引入了 Warpgroup（4 个 Warp = 128 线程），协作执行一条 `wgmma` 指令：
```python
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import warpgroup

op = warpgroup.MmaF16BF16Op(
    cutlass.Float16, cutlass.Float32,     # A/B 元素类型，累加器类型
    (64, 256, 16),                        # 指令形状 M x N x K
    warpgroup.OperandSource.SMEM,         # A 操作数直接从 SMEM 读，不经寄存器
    warpgroup.OperandMajorMode.K,         # A 是 K-major
    warpgroup.OperandMajorMode.K,         # B 是 K-major
)
```
> 官方示例（`blackwell_geforce`/`hopper` 目录）更常用 `cutlass.utils.sm90_utils.make_trivial_tiled_mma(...)` 这类帮助函数，直接产出配好 `AtomLayoutMNK`/tiler 的 `TiledMma`，是同一层概念的更省事写法，原理不变。

**为什么 sm_120 (GeForce Blackwell) 不用 wgmma？**
1. **面积与功耗**：`wgmma` 和 TMEM（Tensor Memory）是数据中心级特性。GeForce 系列为控制芯片面积和成本，阉割了 TMEM 和 wgmma 硬件单元。
2. **替代方案**：sm_120 依然使用 warp 级的 `mma.sync`（16x8x16）。为弥补指令粒度小带来的发射开销，它极度依赖 **TMA + Warp Specialization** 来压榨并行度。

面试加分点：
> 数据中心 Blackwell（sm_100a+）的终极形态是 `tcgen05.mma`，其累加器直接放在 TMEM（独立内存池），彻底解放通用寄存器。对应的 Python 侧是 `cute.nvgpu.tcgen05.MmaF16BF16Op(...)`，构造参数比 warpgroup 版多了 `CtaGroup`（单 CTA 还是双 CTA 协作）这一维。这是后 Hopper 时代的架构跨越，而 sm_120 只是 Blackwell 的消费级马甲，没有 tcgen05/TMEM。

---

## 5. 性能基准线

| GPU | 架构 | MMA 形状 | FP16 TC 峰值（FP32 累加） |
|------|----------|-------------|------|
| RTX 2060 | SM75 (Turing) | 16x8x8 | ~26 TFLOPS |
| A100 | SM80 (Ampere) | 16x8x16 | ~312 TFLOPS |
| H100 SXM | SM90 (Hopper) | wgmma 64xNx16 | ~990 TFLOPS |
| RTX 5070 Ti | SM120 (Blackwell GeForce) | mma.sync 16x8x16 | ~176 TFLOPS |

> 本地基准以第一行 RTX 2060（SM75）为准：FP16 Tensor Core 理论峰值约 26 TFLOPS，指令是 `mma.sync.aligned.m16n8k8`，没有 TMA、没有 `cp.async`（SM80+ 才有），流水线要靠手写 ping-pong 实现。以 `ampere/tensorop_gemm.py` 的产出作为 diff 基线。

---

## 6. 本篇练习
1. **跑通基线**：本地执行 `ampere/tensorop_gemm.py`，记录 TFLOPS 并验证正确性。
2. **调参分析**：修改 `BM, BN, BK` 和 stage 数，观察 TFLOPS 波动，理解寄存器溢出对性能的影响。
3. **Ncu 剖析**：用 `ncu` 抓取 GEMM kernel，关注：
   - `smsp__pipe_tensor_op_hmma_cycle_active`（MMA 阵列利用率）
   - `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`（访存压力）
4. **思考题**：为什么 `wgmma`/`tcgen05.mma` 强制 A 操作数从 SMEM 取，而不能像 Ampere `mma.sync` 那样全走寄存器？（提示：单条指令处理的数据量和寄存器容量的矛盾，以及 TMA 延迟隐藏需要"数据常驻 SMEM 供硬件直接寻址"这一前提）
5. **API 练习**：照着 §1、§2，把 `thr_mma.partition_A/B/C` + `make_fragment_A/B/C` 的完整调用链手写一遍，不看示例代码，检验是否记混了 `TiledMma` 和 `ThrMma` 的职责边界。

---

## 7. 本篇要点回顾
- **切分哲学**：`local_tile`/`local_partition` 是不挂硬件语义的通用几何工具，负责 Block 切分和"规整重复"式的线程切分（适合普通 Copy）；MMA 场景的线程切分必须走 `TiledMma.get_slice(tid) -> ThrMma`，因为只有 Atom 知道具体指令要求的、往往不规整的 Thread-Value 映射——`local_partition` 表达不了这种由硬件电路决定的查表关系。
- **累加器/操作数构建**：`thr_mma.partition_X(...)` 得到分片视图，再 `thr_mma.make_fragment_X(...)` 得到寄存器 fragment，顺序固定，且都挂在切片后的 `ThrMma` 上而不是 `mma_atom` 上。
- **sm_120 GEMM 三件套**：TMA 搬运（硬件异步，靠 `make_tiled_tma_atom` 构造）+ warp 级 `mma.sync` + Warp Specialization（软流水）。
- **流水线核心**：`PipelineTmaAsync.create(...)` 是静态工厂方法；真正的搬运通过 `cute.copy(tma_atom, ..., tma_bar_ptr=pipeline.producer_get_barrier(state))` 发起；`producer_commit` 对 TMA 是接口层面的占位，`consumer_wait` 等的是字节计数（`tx_count`）而非到达次数。
- **架构边界**：`wgmma`（SM90）/`tcgen05.mma`（SM100+）是数据中心专属硬件指令。GeForce sm_120 没有这些，性能上限靠 TMA 与 Warp Spec 的软压榨逼近数据中心算力；SM75 连 TMA 都没有，是更早一代的纯手写流水范式。

---
![alt text](image.png)

## 8. MMA / Atom 底层深度解析

这一节把"Atom"这个贯穿全篇的概念讲透：它是什么、为什么这么设计、MmaAtom 和 CopyAtom 各自怎么用。在讲 Atom 之前，先把 Tensor Core 和普通 CUDA core 的本质区别、以及"fragment"到底是什么讲清楚——这是理解后面一切设计动机的前提。

### 8.1 预备知识：CUDA core 的 `a*b+c` 和 Tensor Core 的 `mma.sync` 是两种完全不同的计算模型

**CUDA core：纯 SIMT，线程之间互不耦合。**
普通 CUDA core 做 `a*b+c`（FMA 指令）时，32 个线程组成一个 warp，但每个线程完全独立：线程 0 从自己的寄存器里拿 `a0,b0,c0`，算出 `a0*b0+c0` 存回自己的寄存器；线程 1 做的是完全独立的另一组数 `a1,b1,c1`。线程之间没有任何数据交换，你把 `a0` 放在线程 0 的哪个寄存器、`a1` 放在线程 1 的哪个寄存器，完全由你（或编译器）自由决定，只要每个线程自己内部对得上号就行。这就是为什么写普通 CUDA kernel 时几乎不用关心"我的数据在寄存器里长什么样"——这个问题根本不存在，每个线程管好自己的一亩三分地。

**Tensor Core：32 个线程合作触发一条指令，硬件一次性算出一整块矩阵。**
Tensor Core（执行 `mma.sync`/`wgmma` 这类指令）不是"32 个线程各自算一次乘加"，而是**一个 warp 的 32 个线程共同凑出一整个小矩阵的数据，一起触发一条指令，由硬件里一个专门的矩阵乘加电路（不是普通 ALU）一次性算出一整块 `C = A@B+C`**。

关键的反直觉之处：这一整块矩阵的数据，**不是**由你决定"哪个线程放哪个元素"，而是**由芯片电路的物理布线焊死的**。Tensor Core 内部是一个类似脉动阵列（systolic array）的专用电路，它在某个时钟周期需要同时从 32 个线程的寄存器里"并行拽出"很多个数据——这要求这些寄存器在物理上、电气上就排布在特定的位置，才能被这套专用电路一次性读出来。这不是软件层面的约定，是芯片设计时就刻进硬件里的东西，写 PTX/CUDA C++ 的人完全没法改。

举个具体的数字感受一下：`mma.sync.m16n8k16`（sm_120 上最常用的那条）一次算的是 A 为 16×16、B 为 16×8 的小矩阵乘。A 矩阵总共 256 个元素，分给 32 个线程，平均每个线程要拿 8 个——这 8 个元素在原始 16×16 矩阵里的位置，是按照一个**交错（interleaved）模式**散布的，不是"前 8 行给线程 0，接下来 8 行给线程 1"这种直觉写法。每个线程手里这 8 个元素，就是它的一个 **fragment**。

**Fragment 就是"某个线程按照硬件强制的那张对应表，应该在自己的寄存器里持有的那几个矩阵元素"。** 之所以专门起名叫 fragment 而不直接叫数组，是为了强调"这几个寄存器里的值，必须严格对应原矩阵里那几个特定位置的元素，顺序和位置是硬件规定死的，没有自由度"——这跟普通数组"你想放什么顺序都行"是完全不同的心智模型。

**这为什么直接决定了"不能手写、不能瞎摆"：**
普通 CUDA core 的 `a*b+c`，你随便怎么把数据摆进线程的寄存器都行，算出来结果都对——因为线程之间本来就没有耦合。但 Tensor Core 不一样：如果你手写一个数组，按自己觉得顺眼的顺序把 A 矩阵的元素塞进 32 个线程的寄存器（比如很自然地想"线程 i 拿第 i 行"），这跟硬件真正期望的那张交错对应表**大概率对不上**。而 `mma.sync` 指令并不会检查你给的数据对不对——它只会机械地把 32 个线程当前寄存器里的值，按照它焊死的那套读取规则去解释、去做乘加。结果就是：程序不会崩溃、不会报错，**但算出来的矩阵乘结果是错的数值**——因为电路读到的"A 矩阵"其实是你数据的一个乱序重排版本。这种 bug 极难发现，你只能看着一堆数值对不上，却看不出哪里错了。

**为什么这套对应表不能简单靠"查手册自己拼"：**
- **因指令而异**：`mma.sync.m16n8k8`（Turing）、`m16n8k16`（Ampere/sm_120）、`wgmma.m64n256k16`（Hopper）、`tcgen05.mma`（Blackwell 数据中心）——每一种的表都不同，而且随着新架构还在增加新表。
- **本身也不简单**：不是"跳着取"这么简单的规律，很多情况下还跟 swizzle（为了消除 shared memory bank conflict 而做的额外重排）叠加在一起，人工推导极易出错。

一张表总结这两种计算模型的区别：

| | CUDA core（`a*b+c`） | Tensor Core（`mma.sync`/`wgmma`） |
|---|---|---|
| 谁在算 | 1 个线程算 1 次标量乘加 | 32 个线程（整个 warp）合作触发 1 条指令，一次算出一整块小矩阵 |
| 线程间关系 | 完全独立，互不耦合 | 强耦合，少一个线程的数据都不行 |
| 数据摆放自由度 | 随便摆，只要地址对 | 被硬件电路焊死，必须严格对齐 |
| 摆错了会怎样 | 不存在"摆错"这回事 | 不报错，但结果是错的数值 |
| 谁来保证摆对 | 程序员自己算地址 | Atom（`make_mma_atom`）+ `ThrMma` 帮你生成对齐好的 fragment |

正因为这张对应表既复杂又因指令而异，CuTe 才把它**封装进一个专门的对象（Atom）**，而不是让用户凭手册自己拼——这正是下面几节要讲的内容。

### 8.2 Atom 是什么：硬件指令的最小可组合单元
CuTe 里的 Atom（`MmaAtom` / `CopyAtom`）**不是一段可以任意拆分的数据块，而是一条具体硬件指令的静态描述**：它规定了
- 这条指令一次处理多大的 `(M, N, K)`（MMA）或多大的一块数据（Copy）；
- 操作数在寄存器/共享内存里必须是什么 Layout（硬件线路焊死的，不能改）；
- 需要多少个线程协作发射这条指令（`ThrID`：一个 warp？一个 warpgroup？还是单线程？）。

**为什么要单独抽出一个 Atom 概念，而不是直接在 kernel 里写 PTX？**
因为 `mma.sync`/`wgmma`/`tcgen05.mma`/`ldmatrix`/TMA 这些指令，每一条都对操作数的内存排布有极其苛刻且互不相同的硬件约束（比如 `mma.sync.m16n8k16` 要求 A 的 16x16 子块按特定的"每线程持有哪几个元素"映射放进寄存器）。如果每次都手写这个映射关系，极易出错且不可移植。CuTe 把"一条硬件指令 + 它对操作数排布的硬性要求"封装成一个 Atom 对象，之后所有的 `partition_*`/`make_fragment_*` 都是**从这个 Atom 反推**出"哪个线程该拿张量的哪一部分、排成什么样"，从而保证用户只要用官方 API 生成的 fragment，天然满足硬件对齐要求——这也是"累加器不能用 `cute.zeros` 手写"的根本原因：`cute.zeros` 不知道 MMA 指令的寄存器映射规则，只有 `make_fragment_C` 知道。

### 8.3 从 Atom 到 Tiled：为什么还要再包一层
单个 `MmaAtom` 往往只覆盖很小的计算量（比如 `mma.sync` 一条指令只算 `16x8x16`），远小于一个 CTA 要算的 tile（比如 `128x256x64`）。`make_tiled_mma` 做的事情是：
- 在 `M/N/K` 三个方向上，把这个小 Atom **重复多份**（比如重复 8x32x4 次，凑够 CTA tile）；
- 同时决定这些重复的份，分别由 CTA 里的哪些线程/warp 承担（`AtomLayoutMNK`，本质是"线程到 Atom 副本"的映射表）。

`TiledMma` 是一份纯静态、host 侧就能确定的调度表；`get_slice(tid)` 是查表——给定线程号，查出它对应哪一份 Atom 副本、该读写张量的哪个偏移，生成的 `ThrMma` 对象把查表结果缓存下来，后续 `partition_A/B/C` 直接用。这正是 §1.2 里"`partition_*` 只能挂在查过表的 `ThrMma` 上"的根源。

### 8.4 MMA Atom vs Copy Atom：同一套心智模型，两类硬件指令
| | MmaAtom | CopyAtom |
|---|---|---|
| 描述的硬件指令 | `mma.sync` / `wgmma` / `tcgen05.mma` | `ldmatrix` / `cp.async` / TMA (`cpasync.CopyBulkTensorTileG2SOp` 等) |
| 构造函数 | `cute.make_mma_atom(op)` | `cute.make_copy_atom(op, value_type)` 或 TMA 专用的 `cute.nvgpu.cpasync.make_tiled_tma_atom(...)`（见 §3） |
| 铺满一个 CTA | `cute.make_tiled_mma(mma_atom, atom_layout_mnk=...)` | `cute.make_tiled_copy(copy_atom, thr_layout, val_layout)`，或复用已有 `TiledMma` 线程布局的 `make_tiled_copy_A/B/C(copy_atom, tiled_mma)` |
| 线程切片 | `tiled_mma.get_slice(tid)` → `thr_mma` | `tiled_copy.get_slice(tid)` → `thr_copy` |
| 取分片视图 | `thr_mma.partition_A/B/C(tensor)` | `thr_copy.partition_S(src)` / `partition_D(dst)`（S=Source, D=Destination，Copy 不区分"矩阵角色"，所以命名和 MMA 不同） |

**为什么 `ldmatrix` 要单独用 `CopyAtom` 而不是塞进 `MmaAtom` 里**：`ldmatrix` 是"从 smem 搬到寄存器"这一步的硬件指令，它的操作数排布约束（每个线程从 smem 的哪个地址读、写到哪个寄存器）**不等同于** `mma.sync` 对寄存器操作数的排布要求，两者之间还需要一次"retile"（`thr_copy.retile_D(tCrA)`）把 `ldmatrix` 写出来的寄存器视图，重新解释成 `mma.sync` 期望的寄存器视图。典型的 smem→寄存器→MMA 完整链路（Ampere warp `mma.sync` 场景）：
```python
s2r_atom   = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(...), mA.element_type)
tiled_s2r  = cute.make_tiled_copy_A(s2r_atom, tiled_mma)   # 复用 tiled_mma 的线程布局
thr_s2r    = tiled_s2r.get_slice(tidx)

tCsA = thr_mma.partition_A(sA)          # smem 里，MMA 视角看到的操作数分片
tCrA = thr_mma.make_fragment_A(tCsA)    # 寄存器里，MMA 期望的排布（目标）

tSsA = thr_s2r.partition_S(sA)          # smem 里，ldmatrix 视角看到的源
tSrA = thr_s2r.retile_D(tCrA)           # 把 MMA 的寄存器视图，重新套上 ldmatrix 的目标排布
cute.copy(s2r_atom, tSsA, tSrA)         # 真正执行 ldmatrix 指令
```
换句话说，从 smem 取数不存在一个能一步到位的"类型转换"，必须经过"用 `CopyAtom` 描述的搬运指令 + `retile` 对齐两套 Atom 的寄存器排布"这两步。

### 8.5 `cute.gemm` 到底在做什么
```python
cute.gemm(mma_atom_or_tiled_mma, D, A, B, C)   # D = A @ B + C，通常 D 和 C 是同一个 fragment（原地累加）
```
它不是一个通用矩阵乘，而是**按 `mma_atom`/`tiled_mma` 里记录的那条硬件指令签名**，直接把 `A`、`B`、`C`、`D` 四个 fragment 的指针喂给底层 `mma.sync`/`wgmma`/`tcgen05.mma` 的 PTX/IR。因此：
- 传入的 `A/B/C/D` **必须**是对应 Atom 的 `make_fragment_*` 生成的，形状、dtype、寄存器排布对不上会在编译期报错，而不是运行时算错——这是 CuTe 用类型系统把"硬件指令的隐式契约"变成"显式可检查契约"的核心设计。
- `cute.gemm` 内部会根据 Atom 是否要求"单线程发射"（比如某些 tcgen05 变体）自动做线程选举（`elect_one`），使用者不需要手动判断 `lane == 0`。

### 8.6 一句话总结
Atom = 硬件指令的静态契约；Tiled = 把契约在 CTA 内铺开的调度表；Thr 切片 = 查表拿到某个线程的那一份；`partition_*` + `make_fragment_*` = 按契约生成保证对齐的视图；`cute.gemm`/`cute.copy` = 真正按契约触发硬件指令。全篇所有"为什么不能手写 xxx"的答案，本质都是"手写绕开了 Atom 的契约检查，容易生成硬件不认的排布"——`local_partition` 用在 MMA 上也是同一个根源：它是脱离 Atom、只按 `(tensor, tile, index)` 规整重复的通用几何工具，能生成合法的 Layout，但生成不出某条具体 MMA 指令要求的那张不规整 Thread-Value 查找表，所以 MMA 操作数的切片必须让位给知道这张表的 `ThrMma`。

![alt text](image-1.png)

- 左右两条轨道分别是 Copy 和 MMA 的完整流程，六步做的事情本质相同（选指令 → 封装成 Atom → 铺满 CTA → 线程切片 → 取分片/落地寄存器 → 触发真正的硬件指令），只是 Copy 的终点是把数据摆进寄存器,MMA 的终点是用这些寄存器算出结果——图中间那条箭头就是两条流程真正交汇的地方：`cute.copy` 填好的 fragment,直接喂给 `cute.gemm`。

- 对应一份可以对照抄的最小代码骨架（把两条轨道拼在一起,S2R + MMA 场景）:

```python
# ===== MMA 侧：选指令 → Atom → Tiled → 落地 fragment =====
mma_op    = cute.nvgpu.warp.MmaF16BF16Op(cutlass.Float16, cutlass.Float32, (16, 8, 16))
mma_atom  = cute.make_mma_atom(mma_op)                       # ① ②
tiled_mma = cute.make_tiled_mma(mma_atom)                    # ③
thr_mma   = tiled_mma.get_slice(tidx)                        # ④
tCsA      = thr_mma.partition_A(sA)                          # ⑤ 分片视图（smem）
tCrA      = thr_mma.make_fragment_A(tCsA)                    # ⑤ 寄存器落地（空壳，还没填数）

# ===== Copy 侧：选指令 → Atom → Tiled → 把数据填进上面那个 fragment =====
s2r_op    = cute.nvgpu.warp.LdMatrix8x8x16bOp(...)
s2r_atom  = cute.make_copy_atom(s2r_op, mA.element_type)     # ① ②
tiled_s2r = cute.make_tiled_copy_A(s2r_atom, tiled_mma)      # ③ 复用 tiled_mma 的线程布局
thr_s2r   = tiled_s2r.get_slice(tidx)                        # ④
tSsA      = thr_s2r.partition_S(sA)                           # ⑤ smem 里，ldmatrix 视角的源
tSrA      = thr_s2r.retile_D(tCrA)                             # ⑤ 把 MMA 的寄存器视图套上 ldmatrix 的排布

cute.copy(s2r_atom, tSsA, tSrA)                                # ⑥ 落地执行：真正跑 ldmatrix，把数据填进 tCrA
cute.gemm(tiled_mma, tCrC, tCrA, tCrB, tCrC)                   # ⑥ 落地执行：真正跑 mma.sync，算出结果
```

---
## 一、API 总结（按“选指令 → Atom → Tiled → 线程切片 → 分片/落地 → 执行”六步）
### MMA 链路
| API | 作用 |
|---|---|
| `cute.nvgpu.warp.MmaF16BF16Op(dtype, acc_dtype, (M,N,K))` | ① 选具体 MMA 指令（如 m16n8k16） |
| `cute.make_mma_atom(op)` | ② 把指令封装成 Atom（含线程-寄存器映射契约） |
| `cute.make_tiled_mma(mma_atom, atom_layout_mnk)` | ③ 把 Atom 按 (M,N,K) 铺满 CTA，得到调度表 |
| `tiled_mma.get_slice(tidx)` | ④ 查表：该线程负责哪份 Atom 副本 → `ThrMma` |
| `thr_mma.partition_A/B/C(tensor)` | ⑤ 得到该线程视角下 smem/global 中 A、B、C 的分片视图 |
| `thr_mma.make_fragment_A/B/C(tCsX)` | ⑤ 生成寄存器 fragment（按硬件映射的空壳，C 累加器只能这样建） |
| `cute.gemm(tiled_mma, D, A, B, C)` | ⑥ 触发 `mma.sync`/`wgmma`/`tcgen05.mma` |
### Copy 链路
| API | 作用 |
|---|---|
| `cute.nvgpu.warp.LdMatrix8x8x16bOp(...)` 等 | ① 选搬运指令 |
| `cute.make_copy_atom(op, value_type)` | ② 封装成 CopyAtom |
| `cute.make_tiled_copy(atom, thr_layout, val_layout)` | ③ 铺满 CTA（自由指定线程/值布局） |
| `cute.make_tiled_copy_A/B/C(atom, tiled_mma)` | ③ 复用 `TiledMma` 的线程布局（保证和 MMA 对齐） |
| `tiled_copy.get_slice(tidx)` | ④ → `ThrCopy` |
| `thr_copy.partition_S(src)` / `partition_D(dst)` | ⑤ 源/目的分片视图（Copy 不分 A/B/C，只分源和目的） |
| `thr_copy.retile_D(tensor)` | ⑤ **重排目的端寄存器视图**：把一种 Atom 的寄存器排布套上另一种 Atom 期望的排布 |
| TMA 专用：`cute.nvgpu.cpasync.make_tiled_tma_atom(...)` | ②③ TMA 的 Atom 构造（描述 gmem↔smem 的 box） |
| `cute.copy(atom, src, dst)` | ⑥ 触发 `ldmatrix`/`cp.async`/TMA |
---
## 二、命名规则：`tCsA` 这类名字怎么读
CuTe（CUTLASS 3.x 内核代码通用约定）的格式是四段：
```
t  ⟨分区者⟩  ⟨存储位置⟩  ⟨操作数⟩
│      │         │          │
│      │         │          └─ A / B / C：矩阵角色
│      │         └─ g = global memory
│      │            s = shared memory
│      │            r = register
│      └─ 用哪个 Atom 的线程映射来切的：
│          C = TiledMma（因为 MMA 的本职是算 C = A@B+C，用 C 代指 MMA 视角）
│          S = TiledCopy 的 Source（源）端
│          D = TiledCopy 的 Destination（目的）端
└─ tensor（张量），固定前缀
```
### 逐一解读你代码里的变量
| 变量名 | 展开 | 谁切出来的 |
|---|---|---|
| `tCsA` | tensor，**MMA 视角**，**shared memory**，操作数 **A** | `thr_mma.partition_A(sA)` |
| `tCrA` | tensor，**MMA 视角**，**register**，操作数 **A** | `thr_mma.make_fragment_A(tCsA)` |
| `tSrA` | tensor，**Copy 源视角**，**register**，操作数 **A** | `thr_s2r.retile_D(tCrA)` |
| `tSsA` | tensor，**Copy 源视角**，**shared memory**，操作数 **A** | `thr_s2r.partition_S(sA)` |
| `tCrC` | tensor，**MMA 视角**，**register**，累加器 **C** | `thr_mma.make_fragment_C(...)` |
### 这套命名为什么这样设计
1. **第一个大写字母标注“视角”**——这正是全篇的核心矛盾所在：同一块 smem 里的 A（`sA`），在 `ldmatrix` 眼里和在 `mma.sync` 眼里需要的线程-元素对应关系**不同**，所以 `tSsA` 和 `tCsA` 是对同一个 `sA` 的两种合法但不同的分片视图。命名上强制你分清“这是谁的视角”。
2. **第二个小写字母标注存储位置**——因为“shared 里的视图”和“寄存器里的视图”是两个必须显式转换的东西（`make_fragment_*` / `retile_D` 就是这个转换），命名里能一眼看出这条 smem→register 的转换链：
   ```
   sA → tCsA（MMA 切 smem）→ tCrA（落地为寄存器 fragment）
   sA → tSsA（copy 切 smem）                       ↘
                        tCrA ──retile──→ tSrA ←── 两视图在此对齐
   ```
3. **操作数字母放最后**——因为一条链路上同一个操作数会派生出多个变量（gmem→smem→register），尾缀不变、前缀变化，读代码时按尾缀对齐就能追踪同一个矩阵在各层存储间的流转。全局加载同理：`tAgA` = Copy-A 视角、global、操作数 A（即 gA 的分片）。
---
## 三、一句话串联
`partition_*` 生成的是“**这个线程按硬件契约应该持有谁**”的布局描述（命名用 `t⟨视角⟩⟨位置⟩⟨操作数⟩` 编码视角和位置）；`make_fragment_*`/`retile_D` 负责“**把不同视角的寄存器排布对齐**”；`cute.copy`/`cute.gemm` 才真正让硬件指令按焊死的电路规则读写这些寄存器——软件从头到尾只维护“契约 + 布局”，不手动摆任何一个元素。
