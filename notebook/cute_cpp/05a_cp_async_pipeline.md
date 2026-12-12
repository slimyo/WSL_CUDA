---
title: "CuTe C++ 05A · 让搬运与计算相隔一拍"
tags: [cute, cute-cpp, cutlass]
cutlass_version: "v4.9.0"
status: "draft"
sources:
  - "examples/cute/tutorial/sgemm_1.cu"
  - "examples/cute/tutorial/sgemm_2.cu"
  - "include/cute/algorithm/gemm.hpp"
  - "examples/cute/tutorial/sgemm_sm80.cu"
  - "include/cute/arch/copy_sm80.hpp"
  - "include/cute/atom/copy_traits_sm80.hpp"
---

# 05A · 让搬运与计算相隔一拍

**怎样在仍计算当前 K 块时预取下一块，并证明槽已到齐且可以复用？** 流水把工作沿时间错开：组记录提交顺序，槽记录物理位置，寄存器记录下一条 MMA 的输入。

上章单块计算成为消费者；本章把五块输入接成完整归约，下章更换搬运与完成通知方式。 **贯穿例**：K=320，块深 64，共五块；三个共享槽 P=3，每块内有四个 K=16 的寄存器拍。

异步拷贝允许发起线程先继续执行。组记录一个线程提交的一批拷贝，槽（stage）是存放一块输入的共享内存空间。 术语索引见 [[appendix_a_glossary]]。

```mermaid
flowchart LR
  H0["★ 提交组与等待"]
  H1["★ 槽的周转"]
  H2["★ 双层重叠"]
  H3["★ 线程间可见性"]
  H0 -->|老组完成| H3
  H1 --> H2
  H3 -->|允许跨线程读取与复用| H2
```

图中 ★ 是本章枢纽。**读完能做三件事**：画出五轮读写槽；解释 wait<1> 的范围；指出何处必须等其他 warp。

## 1. 先弄清楚 wait 究竟在数什么

设输入沿 K 分为 Q 个逻辑块，使用 P 个循环槽，消费号为 $0\le q<Q$。在每个发起线程内部，令 h 为最新提交组号，r 为当前读取所依赖的最后组号。允许最近 N 个组在途，意味着确定完成到 $h-N$，所以

$$
h-N\ge r\quad\Longleftrightarrow\quad N\le h-r.
$$

每块一组、预填 P−1 组、消费前先等待的调度中，$h=q+P-2$、$r=q$，于是最大等待深度为 $P-2$。

要决定何时可读槽 0，先把搬运看成每个线程自己的有序记录。**cp.async** 是从全局内存向共享内存发起异步拷贝的指令，发射后还可能在途。一个线程为同一个 K 块发 A、B 两侧拷贝后，`cp_async_fence()` 结束当前批次并形成一个已提交组。把 A/B 各提交一次会产生两组，后面的等待深度就不能照搬。

预取 tile 0 和 1 后，组序为 [0,1]。执行 `cp_async_wait<1>()` 表示最多允许最新的一个组仍未完成，故组 0 必须完成，组 1 可以在途。若只有 [0]，同一操作允许组 0 继续在途。这解释了为什么“等完一组”这个读法在短 K 或尾部会失效。三槽方案通常有 P−1=2 个预取组，要消费最老一个，允许剩 P−2=1 个；双槽同理取 0。在该版本中零深度分支发出 wait_all。

## 2. 逻辑 K 块号为什么不能直接当槽号？

有了组的先后，才能排出共享地址的复用顺序。每槽存 A/B 各一块 128×64 的 half，负载为 2×128×64×2=32768 B。三槽共 98304 B，可复用，但五块输入都必须各算一次。令当前块为 k，消费槽 p=k mod 3，预取 k+2。于是 k=1 时读槽 1，却把 tile 3 写向槽 0。若误把 k=3 用作槽号，会越过三个槽。

| 时间 | 消费前已提交的最近组 | 保证可以消费 | 本轮再提交 | 读完后可释放 |
|---|---|---|---|---|
| 预取 | 0→槽0，1→槽1 | 尚未等 | — | — |
| k=0 | 0、1 | tile 0 / 槽0 | 2→槽2 | 槽0 |
| k=1 | 1、2 | tile 1 / 槽1 | 3→槽0 | 槽1 |
| k=2 | 2、3 | tile 2 / 槽2 | 4→槽1 | 槽2 |
| k=3 | 3、4 | tile 3 / 槽0 | 空组 | 槽0 |
| k=4 | 4、空组 | tile 4 / 槽1 | 空组 | 槽1 |

表中采用**教学排空策略**：没有下一块时不发数据拷贝，仍提交空组，保持最后一个真实组与最近组之间的距离。官方 SM80 示例采用自己的尾部索引推进策略，读它时应按实际提交顺序推导。两种容易核对的边界是：P=2 时使用 wait<0>；只有一个真实块时，不能无条件预读第二个全局块。

### 为什么下一笔写入恰好落在上一轮读过的槽？

设缓冲区共有 P 个槽，正在消费的逻辑块编号为 q。进入稳定阶段时，已经预取了包含当前块在内的 P−1 块。因此第一块尚未发出的数据编号为 q+P−1。

$$
\begin{aligned}
p_{\rm read}(q)&=q\bmod P,\\
p_{\rm write}(q)&=(q+P-1)\bmod P\\
&=(q-1)\bmod P.
\end{aligned}
$$

当 P=3、q=2 时，读槽为 2，新数据块 4 写入槽 1，槽 1 恰好装过上一轮的块 1。等式只证明地址相同。要允许新的写入，还需要保证上一轮每个读者都已离开槽 1，所以本例在上一轮末安排 CTA 会合。

完整推导见 [[M14_cp_async_pipeline]]。

## 3. 为什么还要在槽内部再做一层预取？

外层解决下一块从哪里来，内层解决当前块的乘加还在等哪一组寄存器。一个 K 块深 64，指令只吞 16，因而有 j=0、1、2、3 四个寄存器拍。若先读一拍、算完再读下一拍，每次加载都位于下一次计算的依赖链上。分配不同的 fragment 切片后，允许先发**下一拍的加载**，再发**当前拍的计算**。

| 当前算到哪里 | GMEM → SMEM | SMEM → 寄存器 | MMA 使用 |
|---|---|---|---|
| k=0，进入块 | 下个可写槽可接 tile 2 | 先取得槽0的 j=0 | 还不能消费缺数据的 fragment |
| k=0，j=0 | tile 2 可在途 | 加载 j=1 到另一片段 | j=0，即列 0～15 |
| k=0，j=2 | 同一外层预取 | 加载 j=3 | j=2，即列 32～47 |
| k=0，j=3 | 下块须满足自己的等待 | 若跨块预取，先切到已就绪的新槽 | j=3，即列 48～63 |

例如 j=2 的数据正被 MMA 使用，j=3 必须写自己的寄存器切片；若两个指针实际别名，提前加载就会覆盖本拍。到 j=3 时，“再加 1”已跨出当前 tile。可以在本块内止步，也可以像官方双层循环那样切槽、等待，再读新块的 j=0。两层预取给调度留下重叠机会，源码的排列本身不决定耗时。

## 4. 为什么个人的 wait 还保护不了整个 CTA？

重用旧槽前要分别证明“所有写者完成”和“所有读者离开”。设 warp 0 稍后用 ldmatrix 读一行，而这行的一段由 warp 3 的线程搬入。warp 0 的 wait 只约束自身各线程提交的拷贝；只有各写者都执行等待，再由 `__syncthreads()` 做块级会合，读方才能依赖这整行。

复用时方向反过来：k=0 快读者已离开槽 0，慢 warp 还准备加载 j=3。若 k=1 的生产者立即将 tile 3 投到槽 0，慢读者会把新旧输入相混。此处需要覆盖前的读者释放条件。教学时间线在每轮消费后统一汇合；其他调度也可以移动屏障，只要能指出最后一个旧读者早于第一个新写者。CTA 的所有参与线程必须一致到达块级屏障。

## 5. 从同步循环推到完整的异步入口

要判断每次等待能否移动，先把 04 的设备函数当成一对有明确条件的操作。accumulate 读完给定槽，将结果累加进引用；store 需要所有输入读者离开，才能借用同一份空间。以下为对应官方 SM80 教程机制的教学组合，面向 sm_120a 目标。依次使用 01 的头文件和命名空间、02 的 SmemAtom 与 PipeLayout、03 的 matrix 与 SharedStorage 模板、04 的类型及 accumulate/store。全局 A/B 紧凑 K 连续，C 紧凑 N 连续，三个数组独立且起点 16 B 对齐。

### 先画出能提前发出的那一步

同步单槽版本每拍先由所有线程搬一块，等彼此完成后加载寄存器，再计算。若另一线程仍在读槽就不能覆写。

```text
单槽   写0 → 会合 → 读0并算 → 会合 → 写1 → 会合 → 读1并算
三槽   写0、写1 → 等0 → 写2与读0可重叠 → 等1 → 写3与读1可重叠
内层   取0 → 取1、算0 → 取2、算1 → 取3、算2 → 算3
```

普通 copy 的源与目的可以是两个已分区的视图。cp.async 将一次全局读取和共享写入交给异步指令，发起线程可以继续提交。沿 copy_sm80.hpp 看 CACHEALWAYS 的 .ca 和 CACHEGLOBAL 的 .cg 包装，前者允许 4、8、16 B，后者选 16 B。这里 uint128_t 表达一段 128 bit，等于八个 half。指令宽度必须与两侧地址、连续长度和可访问范围同时匹配。

```cpp
using Threads = Layout<Shape<_16,_8>,Stride<_8,_1>>;
using Values  = Layout<Shape<_1,_8>>;
using Async = Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS<uint128_t>,half_t>;
```

线程 11 在第 1 行、第 3 段，取列 24～31，下一次重复读第 17 行同一段。沿 M 共有 128÷16=8 次重复；每线程每个操作数搬 8×16=128 B，A+B 共 256 B。128 线程恰好搬 32768 B。每线程发出的这些指令在本例只封一个组。若把每次重复都单独封组，组号与逻辑块号的对应就变了。

### 可连续阅读的设备入口

```cpp
template<int P>
__global__ void async_gemm(half_t const* a, half_t const* b, half_t* c,
                           int M, int N, int K) {
  static_assert(P >= 2 && P <= 4);
  extern __shared__ __align__(128) unsigned char raw[];
  auto& mem = *reinterpret_cast<SharedStorage<P>*>(raw);
  auto sA = make_tensor(make_smem_ptr(mem.A.begin()), PipeLayout<P>{});
  auto sB = make_tensor(make_smem_ptr(mem.B.begin()), PipeLayout<P>{});
  auto gA = local_tile(matrix(a,M,K), Shape<_128,_64>{}, make_coord(blockIdx.x,_));
  auto gB = local_tile(matrix(b,N,K), Shape<_128,_64>{}, make_coord(blockIdx.y,_));
  auto gC = local_tile(matrix(c,M,N), Shape<_128,_128>{},
                       make_coord(blockIdx.x,blockIdx.y));
  Mma mma;
  auto acc = mma.get_slice(threadIdx.x).partition_fragment_C(gC);
  clear(acc);
  auto cp = make_tiled_copy(Async{},Threads{},Values{});
  auto lane = cp.get_slice(threadIdx.x);
  int tiles = K / 64;
  auto issue = [&](int q) {
    if (q < tiles) {
      copy(cp,lane.partition_S(gA(_,_,q)),lane.partition_D(sA(_,_,q%P)));
      copy(cp,lane.partition_S(gB(_,_,q)),lane.partition_D(sB(_,_,q%P)));
    }
    cp_async_fence();
  };
  for (int q=0; q<P-1; ++q) issue(q);
  for (int q=0; q<tiles; ++q) {
    cp_async_wait<P-2>();
    __syncthreads();
    issue(q+P-1);
    accumulate(sA(_,_,q%P),sB(_,_,q%P),acc);
    __syncthreads();
  }
  cp_async_wait<0>();
  __syncthreads();
  store(acc,mem.A.begin(),gC);
}
```

`[&]` 让局部函数按引用取得 cp、lane 与各视图。issue 只接受逻辑号，先判断源存在才做切片，最后封组。循环中 P 是模板参数，所以等待深度可以进入指令的立即数；q 只负责运行期索引。`clear` 在外层之前，保证五个 tile 都向同一累加器贡献。

### 把两层循环放在同一张表上

P=3，q=1 时最新提交为 1、2。等待深度 1 后 1 一定可用。块级会合以后可把 3 发到已经释放的槽 0。下表 j 是 04 的 accumulate 中的寄存器拍。

|q,j|读槽 / 投递槽|已提交与等待|新取的寄存器片段|当前 MMA|释放点|
|---|---|---|---|---|---|
|1，入口|1 / 0|等 1，允许 2 在途，提交 3|A/B 的 j0|无|槽 1 仍在用|
|1,0|1 / —|无新增组|j1|j0，K=64～79|保留|
|1,1|1 / —|无新增组|j2|j1，K=80～95|保留|
|1,2|1 / —|无新增组|j3|j2，K=96～111|最后的加载已发出|
|1,3|1 / —|无新增组|无|j3，K=112～127|会合后释放 1|
|2，入口|2 / 1|等 2，允许 3 在途，提交 4|新块 j0|无|下一轮|

官方 sgemm_sm80 使用跨块的寄存器预取，把下一块首拍接到本块末拍附近。读它时先定位读槽切换、等待与首次读取，再看写槽索引递增。这里将跨块切换留在外循环，内层只提前一拍，因此 j=3 后不会越界访问 j=4。

|真实块数|预填组|最后一次等待前的组序|结果|
|---|---|---|---|
|1|0、空|0、空|只消费 0|
|2|0、1|1、空|只消费 0、1|
|5|0、1|4、空|第 5 次只消费 4|

空组承担距离标记。若短 K 分支连 fence 也跳过，只剩单个真实组时 wait<1> 无法给出完成保证。排空后的会合还保护了 store 将 A 区改作输出的动作。

### Host 如何将静态配置与运行参数接起来

```cpp
template<int P>
cudaError_t launch_async(half_t const* a, half_t const* b, half_t* c,
                         int M, int N, int K) {
  if (M<=0 || N<=0 || K<=0 || M%128 || N%128 || K%64)
    return cudaErrorInvalidValue;
  constexpr int bytes = sizeof(SharedStorage<P>);
  auto status = cudaFuncSetAttribute(async_gemm<P>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
  if (status != cudaSuccess) return status;
  async_gemm<P><<<dim3(M/128,N/128),128,bytes>>>(a,b,c,M,N,K);
  return cudaGetLastError();
}
```

调用者提供满足对齐、容量和生命周期约定的设备指针。`launch_async<3>(a,b,c,256,256,320)` 对应 2×2 个 CTA，每个处理五个块。启动返回值只描述提交阶段。P=2、3、4 的 A/B 负载依次 65536、98304、131072 B，是否可申请按 03 的设备属性和函数限制判断。增加 P 同时改变布局类型、等待深度和预填量，不能只改启动字节。

### 输出路径为何放在循环外

每个输出位置用 float 累加 320 项，最后在 store 中转换一次。主例取 alpha=1、beta=0。若要计算 alpha×acc+beta×旧C，应先按同一 C 归属取旧值并提升到 float，在转换前组合。例如 acc=3、旧值=4、alpha=2、beta=1 时得到 10。beta 为零时可省掉旧值读取。若输入 K=317，入口按约定拒绝；泛化时需将末块替换成 03 的有效元素搬运与补零，并让参与者遵循一致的组协议。

> [!question]- P=4 时预取几组？如果仅有两块，第一次等待是否足够？
> 预取三组，顺序为 0、1、空。允许最近两组在途，故能消费 0。随后再提交空组，下一轮才能依靠同样的距离消费 1。

## 一页纸带走

`发出→提交组→等老组→全块可读→全块读完→复用`

1. 一个线程把同一 tile 的 A、B 拷贝提交为一组。
2. 等待深度约束最近仍可在途的组。
3. 槽号循环而逻辑块号前进。
4. 下一拍的加载可以先于当前拍的计算发出。
5. 跨线程读取与覆盖各有独立条件。

| 遇到的问题 | 选择 | 判断依据 |
|---|---|---|
| 需要组织多笔传输 | cp_async_fence | 形成提交组 |
| 要读最老组 | cp_async_wait | 按组距离推理 |
| 新写者跨 warp 复用旧槽 | CTA 屏障 | 等最后一个读者 |

### API 速查 · 常用接口与工具箱

把上面的证明落回第 4 章计算端，只改 G2S（全局到共享）和槽索引。**Epilogue** 指归约完成后的结果转换与写回。

| 级 | 签名／工具 | 本例的输入 → 输出 | 注意 |
|---|---|---|---|
| B | `make_tiled_copy(atom,thr,val)` | (16,8) 线程×(1,8) 值 → 一轮 16×64 half | tid=11 对应行1、列24～31，行内线程布局取步长 (8,1) |
| B | `SM80_CP_ASYNC_CACHEALWAYS<uint128_t>` | 每 lane 16 B → 共享槽 | 需两侧对齐和有效范围 |
| B | `UniversalCopy<uint128_t>`、结果转换 | FP32 部分和 → FP16 连续结果段 | 全部 K 拍结束后再舍入 |
| C | `size/cosize`、AutoVectorizingCopy | 由槽跨度算 98304 B，或按连续性选宽度 | 对齐假设不能修复奇数行宽 |

综合读法：先看线程 11 的源地址是否支持 16 B，再把同一 tile 的搬运提交成一组；其后能否读取或覆盖由本章时间线决定，与向量宽度是两个问题。

**易错处**：把 commit 当作完成；把 wait<1> 读成一定等完一组。 **一句话**：流水正确性取决于能证明每次读取和覆盖的时刻。

**接下来**：如果一笔矩形传输由专用硬件执行，该等什么完成信号？ [[05b_tma_barrier]]

> [!question]- 手算与读码：P=3 时最后一个真实组后没有更新组，直接 wait<1> 能否保证它完成？
> 不能。它可以是被允许仍在途的最新组。教学调度可追加空组维持距离，或在排空阶段显式 wait<0>。

**实现入口**　[sgemm_1.cu](../../third_party/cutlass/examples/cute/tutorial/sgemm_1.cu) · [sgemm_2.cu](../../third_party/cutlass/examples/cute/tutorial/sgemm_2.cu) · [gemm.hpp](../../third_party/cutlass/include/cute/algorithm/gemm.hpp)

**官方出处**（CUTLASS v4.9.0）：[sgemm_sm80.cu](../../third_party/cutlass/examples/cute/tutorial/sgemm_sm80.cu) · [copy_sm80.hpp](../../third_party/cutlass/include/cute/arch/copy_sm80.hpp) · [copy_traits_sm80.hpp](../../third_party/cutlass/include/cute/atom/copy_traits_sm80.hpp)。

> [!note] 验证记录
> 预留。
