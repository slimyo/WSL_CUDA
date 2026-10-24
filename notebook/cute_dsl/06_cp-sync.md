# CuTe DSL 06 · cp.async 与多级流水的 GEMM 优化
> **目标**：深入理解 SM80+ 引入的 `cp.async` 异步拷贝机制，掌握基于 `commit_group/wait_group` 的手写多级软件流水线，实现高效 GEMM。
> **时长**：3 天 ｜ **前置**：05 篇（GEMM 分块与 Warpgroup MMA）
> **官方对应**：Guides → Asynchronous Memory Copies → cp.async
> **可跑示例**：
> - `examples/python/CuTeDSL/ampere/tensorop_gemm.py`（SM80 入门版多级流水）
---
## 0. cp.async 到底解决什么问题（先看结论）
在 05 篇的朴素 GEMM 中，GMEM→SMEM 的搬运是通过 `LDG` (Load Global) + `STS` (Store Shared) 完成的。这带来两个痛点：
1. **指令开销**：搬一个 Tile 需要 128 个线程各自发数条 `LDG` 和 `STS`，挤占了 SM 的发射槽。
2. **同步开销**：`LDG` 是阻塞的，且写到 SMEM 后需要 `__syncthreads()` 才能被 Tensor Core 读取，导致访存与计算完全串行。
SM80 (Ampere) 引入了 `cp.async` 指令，它将 `LDG` 和 `STS` 合二为一。而在 SM90+ (Hopper/Blackwell) 中，由于你有 TMA 硬件单元，通常会优先使用 TMA，但 `cp.async` 依然是处理不规则形状、Epilogue 以及小批量搬运的利器。
**核心论点**：`cp.async` 是一条硬件级的异步加载指令，它让数据直接从 GMEM 飞向 SMEM，不经过寄存器中转。配合 `commit_group` / `wait_group` 机制，软件可以精确控制多级流水的同步，彻底隐藏访存延迟。
> **本地硬件约束**：RTX 5070 Ti (SM120) 完美支持 `cp.async`。本篇代码可在本地跑通。如果你还在用 RTX 2060 (SM75)，`cp.async` 不可用，只能手写 LDG+STS 的 ping-pong 缓冲。
---
## 1. cp.async 硬件架构与流水线机制
### 1.1 cp.async 的破局思路
```
传统 LDG+STS:  线程发 LDG -> 等待 L2 返回 -> 写入寄存器 -> 发 STS -> 写入 SMEM
cp.async:      线程发 cp.async -> 线程继续干别的 -> 硬件自动把数据从 GMEM 搬到 SMEM
```
| 维度 | LDG + STS | cp.async |
|------|-----------|----------|
| 寄存器占用 | 需要中间寄存器暂存数据 | 零寄存器占用（直通 SMEM） |
| 指令数 | 2N 条 | N 条 |
| 执行特性 | 阻塞式（线程需等数据到达） | 异步式（发完指令即可离开） |
| 同步机制 | `bar.sync`（线程级硬同步） | `commit_group` + `wait_group`（组级软同步） |
### 1.2 Group 机制：流水线的基石
`cp.async` 没有类似 TMA 的 mbarrier 字节计数，它靠的是**组提交计数**：
- **`cp.async.commit_group()`**：将在此之前发出的所有未完成的 `cp.async` 指令打成一个“组”。硬件会记录当前有多少个未完成的组。
- **`cp.async.wait_group(N)`**：阻塞当前线程，直到未完成的组数量 **小于等于 N**。
**为什么需要 group？** 
假设我们要做 3 级流水（Stage 0, 1, 2）。我们希望：
1. 发起 Stage 0 的搬运 -> commit (未完成组=1)
2. 发起 Stage 1 的搬运 -> commit (未完成组=2)
3. 发起 Stage 2 的搬运 -> commit (未完成组=3)
4. `wait_group(2)`：等未完成组 <= 2。这意味着 Stage 0 必须完成了（未完成组从 3 变成 2）。
5. 计算 Stage 0 的数据。
6. 回到步骤 1，发起 Stage 3 的搬运，覆盖 Stage 0 的 SMEM。
通过这种“攒批+定量等待”的方式，我们可以在不引入 `bar.sync` 全局阻塞的情况下，让多个 SMEM 缓冲区轮转起来。
---
## 2. CuTe DSL 的 cp.async 实现
### 2.1 构造 CopyAtom
在 CuTe DSL 中，使用 `cp.async` 非常简单，只需选择带 `cp_async` 标记的 Op：
```python
# 传统同步拷贝
# op = cute.nvgpu.CopyUniversalOp()
# 异步 cp.async 拷贝
op = cute.nvgpu.CopyUniversalOp(cp_async=True)
g2s_atom = cute.make_copy_atom(op, dtype, num_bits_per_copy=128)
```
这里 `num_bits_per_copy=128` 告诉 CuTe 使用 `cp.async.cg.shared.global`（128-bit 粒度），这是最高效的搬运模式。
### 2.2 SMEM 多级缓冲布局
要实现多级流水，SMEM 必须分配多块缓冲。在 CuTe 中，我们给 SMEM 布局加一个 `stage` 维度：
```python
num_stages = 3
# 布局变为 (BM, BK, num_stages)
sA_layout = cute.make_layout((BM, BK, num_stages))
sB_layout = cute.make_layout((BN, BK, num_stages))
sA = smem_allocator.allocate_tensor(dtype, sA_layout)
sB = smem_allocator.allocate_tensor(dtype, sB_layout)
```
### 2.3 核心骨架代码
结合 `commit_group/wait_group`，一个完整的多级流水 GEMM 主循环如下：
```python
@cute.kernel
def gemm_kernel_cp_async(mA, mB, mC, tiled_mma, ...):
    # ... 省略初始化与 partition ...
    # 假设 sA, sB 是 3D 带有 stage 维度的张量
    # 1. Prolog：预先发起 num_stages-1 个搬运
    for k in range(num_stages - 1):
        cute.copy(tiled_copy_A, tAgA[None, None, k], sA[None, None, k % num_stages])
        cute.copy(tiled_copy_B, tBgB[None, None, k], sB[None, None, k % num_stages])
        cute.arch.cp_async_commit_group()  # 提交第 k 组
    
    # 2. Main loop：边搬边算
    for k in range(k_tile_count):
        # 计算当前 K 块的 stage 索引
        stage = k % num_stages
        
        # 如果不是最后一块，发起下一次搬运
        if k + num_stages - 1 < k_tile_count:
            k_load = k + num_stages - 1
            cute.copy(tiled_copy_A, tAgA[None, None, k_load], sA[None, None, stage])
            cute.copy(tiled_copy_B, tBgB[None, None, k_load], sB[None, None, stage])
            cute.arch.cp_async_commit_group()
        
        # 等待 k_load - num_stages + 1 的搬运完成
        # 即等待最多保留 num_stages - 1 个未完成的组
        cute.arch.cp_async_wait_group(num_stages - 1)
        
        # 此时 sA[stage] 和 sB[stage] 的数据已就位
        # 必须加 sync_threads，因为 cp.async 是各线程自己搬的，
        # 需要 warp 间同步确保整个 CTA 都搬完了
        cute.arch.sync_threads()
        
        # 从 SMEM 读取到寄存器
        cute.copy(s2r_atom, sA[stage], tCrA)
        cute.copy(s2r_atom, sB[stage], tCrB)
        
        # 执行 MMA
        cute.gemm(tiled_mma, tCrC, tCrA, tCrB, tCrC)
    
    # 3. 尾部：等待所有未完成的搬运
    cute.arch.cp_async_wait_group(0)
```
---
## 3. 与 TMA Pipeline 的深度对比
既然你手头有 5070 Ti (支持 TMA)，你可能会问：为什么还要学 `cp.async` 的手写流水？什么时候用哪个？
| 维度 | cp.async + wait_group | TMA + mbarrier |
|------|----------------------|----------------|
| **线程占用** | 128 线程各自发指令 | 1 线程发指令，其余去算 |
| **同步粒度** | 组计数（只数有几个组完成） | 字节计数（精确到字节数） |
| **流水线控制** | 程序员手写 `commit/wait` 逻辑 | `PipelineTmaAsync` 自动管理 |
| **Warp Spec 友好度** | 差（大家都要发指令，无法解耦） | 极好（DMA warp 专职发指令） |
| **适用场景** | 规则形状搬运、Epilogue、非 TMA 场景 | 生产级大块 GEMM Mainloop |
**关键差异：`sync_threads` 的存在**
你看上面的代码，`cp.async.wait_group` 之后，**必须跟一个 `cute.arch.sync_threads()`**。因为 `cp.async` 是每个线程各自搬各自负责的那一小块数据。线程 0 等待 `wait_group` 返回，只代表线程 0 发出的搬运完成了，不代表线程 127 发出的搬运完成了！必须通过 `sync_threads` 做一次 CTA 级硬同步。
而 TMA 只有一个线程 issue，硬件保证整块 Tile 搬完才 arrive mbarrier，所以 `consumer_wait` 后不需要 `sync_threads`。这就是 TMA 能彻底解耦计算与访存的本质原因。
---
## 4. 底层深度解析
### 4.1 commit_group 到底做了什么？
`commit_group` 并不是一条 PTX 指令，它是一个编译器内置函数，会被翻译为对 MIO（Memory I/O Operations）状态寄存器的读取和标记。硬件内部维护了一个异步操作队列，commit 相当于在这个队列里打了一个“书签”，后续的 `wait_group` 会检查书签的数量。
### 4.2 为什么 cp.async 不经过寄存器？
传统 `LDG` 必须把数据放进通用寄存器（如 `R0`），因为后续的 `STS` 只能从寄存器取数。
而 `cp.async` 是一条特殊的 PTX 指令（`cp.async.cg.shared.global`），它的微架构直接在 L1/TEX 单元内部建立了一条通往 SMEM 的物理通路，数据从 L2 返回后，不污染寄存器堆，直接写进 SMEM。这极大地缓解了寄存器压力，对 FA（Flash Attention）这种寄存器极度吃紧的场景至关重要。
---
## 5. 本篇练习
1. **跑通基线**：在本地跑通 `ampere/tensorop_gemm.py`，观察其多级流水结构。
2. **修改 Stage 数**：将 `num_stages` 从 2 改为 3 或 4，观察 SMEM 容量溢出导致的报错或性能波动。
3. **删去 `sync_threads`**：把 `wait_group` 后的 `sync_threads` 删掉，观察计算结果是否错乱（因为部分线程可能读到了未初始化的 SMEM）。
4. **API 练习**：照着 §2.3 的骨架，自己手写一个基于 `cp.async` 的 G2S 拷贝 kernel。
---
## 6. 要点回顾
- **cp.async 的本质**：硬件级直通 GMEM→SMEM 的异步加载，零寄存器占用。
- **同步机制**：依靠 `commit_group` 攒批，`wait_group(N)` 等待未完成组数 <= N。但这只是**线程级**的等待，跨线程通信仍需 `sync_threads`。
- **与 TMA 的鸿沟**：TMA 是“单线程 issue + 硬件全局通知”，`cp.async` 是“多线程 issue + 软件组计数”。TMA 能彻底解耦计算与访存，而 `cp.async` 仍有 CTA 级同步开销。
- **架构边界**：SM75 无 `cp.async`；SM80 有 `cp.async` 但无 TMA；SM90/SM120 两者皆有。生产级代码优先用 TMA，但 `cp.async` 依然是手写流水和 Epilogue 的核心工具。
