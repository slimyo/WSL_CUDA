---
title: "CuTe C++ 05B · 把搬运交给 TMA，把完成交给屏障"
tags: [cute, cute-cpp, cutlass]
cutlass_version: "v4.9.0"
status: "draft"
sources:
  - "include/cutlass/arch/config.h"
  - "include/cute/arch/cluster_sm90.hpp"
  - "examples/cute/tutorial/hopper/wgmma_tma_sm90.cu"
  - "media/docs/cpp/cute/0z_tma_tensors.md"
  - "include/cute/atom/copy_traits_sm90_tma.hpp"
  - "include/cute/arch/copy_sm90_desc.hpp"
  - "include/cute/arch/copy_sm90_tma.hpp"
  - "include/cute/arch/config.hpp"
  - "examples/cute/tutorial/blackwell/02_mma_tma_sm100.cu"
---

# 05B · 把搬运交给 TMA，把完成交给屏障

**一个发起线程如何让整个 CTA 知道两笔矩形传输都已到齐？** TMA 是按描述符搬运矩形的硬件；mbarrier 是同时记录到达和异步事务完成的共享内存屏障。

继承 5A 的计算端与每块 64 深度；用逐槽字节数和相位替换逐线程提交组，给架构对照留下明确的释放条件。 **贯穿例**：同样五个 K 块，这次只给两个槽；从 A/B 各 16384 B 的投递追到槽 0 的第三次使用。

TMA（Tensor Memory Accelerator）按描述符搬运张量；mbarrier 是共享内存中记录到达次数、事务完成与当前相位的屏障。 术语索引见 [[appendix_a_glossary]]。

```mermaid
flowchart LR
  H0["★ 描述符"]
  H1["★ 到达与事务字节"]
  H2["★ 逐槽相位"]
  H3["★ 读者释放"]
  H0 -->|发出传输| H1 -->|到达与字节条件满足| H2
  H2 -->|可读| H3
  H3 -->|下一代可投递| H1
```

图中 ★ 是本章枢纽。**读完能做三件事**：写出每代登记字节；推导五轮相位；分辨输入已到与读者已离开。

## 1. 搬一个矩形时，哪些信息可以只描述一次？

给定张量的元素步长 $D_j$、元素字节数 w 和传输区域各轴长度 $b_j$。第 $\mathbf q$ 个矩形的起点是 $\mathbf c_0=\mathbf b\odot\mathbf q$，其中乘法逐轴进行。对矩形内坐标 $\mathbf u$，普通仿射源地址为

$$
a(\mathbf q,\mathbf u)=a_0+w\sum_jD_j(b_jq_j+u_j).
$$

描述符保存共同的寻址与传输信息。发射时改变源起点坐标和目的槽，就可以沿不同轴移动同一个矩形。

要理解谁通知消费者，先看谁在发起搬运。5A 需要线程分别计算行段的位置；**tensor map** 是将全局基址、形状、步长、传输 box 和共享内存重排信息编码起来的描述符。本章每次 box 为 128×64 个 half。更换 K 块时共享同一个描述符，发起线程只给这次的源坐标、目的地址和完成通知位置。

取一个全局形状 (M,K)=(256,320) 的 A，CTA 行块 1、逻辑块 k=3，源左上角是 (128,192)，box 末点 (255,255)。换 k=4，左上角变为 (128,256)，末点到 (255,319)，描述符不变。K=320 恰好只有五块，k=5 已经没有可发的新矩形。`get_tma_tensor` 给出的源张量按坐标索引；此处列的是逻辑 (m,k)，指令的轴次序由 tensor map 编码。

**源的 k 与目的的 p 是两种索引。** P=2 时，k=3 写槽 1，两槽的目标布局为 (128,64,2)，但 Host 构造描述符只选择一个 (128,64) 单槽布局。若把软件槽也编成数据轴，就改变了传输矩形。共享重排亦须可编码：第 2 章低 3 位 half 偏移代表 8 个 half，等价于保留字节地址低 4 位即 16 B。`GMMA::Layout_K_SW128_Atom<half_t>` 保留了这种编码所需的单位信息。这里借用布局，不会将计算换成 GMMA。

### 矩形坐标如何变成首地址？

先考虑一张紧凑 A，每行 320 个 half。行块号 x 和 K 块号 q 的单位都是块，描述符需要的是元素坐标。两轴的块长分别是 128 和 64，故

$$
\begin{aligned}
(m_0,k_0)&=(128x,64q),\\
\Delta_{\rm byte}&=2(320m_0+k_0).
\end{aligned}
$$

当 x=1、q=3 时，左上角为 (128,192)，字节偏移为 $2(40960+192)=82304$。这是理解传输位置的地址模型。程序给 TMA 提供坐标和描述符，后者已经包含计算该偏移所需的行距。

完整推导见 [[M15_tma_coordinates]]。

## 2. 为什么一次到达还要登记字节？

把一代屏障的逻辑状态记作 $(A,T,\phi)$，分别表示尚需到达次数、尚欠事务字节和当前相位。一次到达并登记 B 字节的操作，将前两项变成 $(A-1,T+B)$。完成一笔 b 字节的事务后，T 减去 b。只有两项同时归零才满足本代完成条件。

若每槽从相位 $\phi_0$ 开始，每轮使用完成一次，则逻辑块 q 等待的旧位为

$$
p=q\bmod P,\quad g=\lfloor q/P\rfloor,\quad
\phi_{\rm old}=\phi_0\oplus(g\bmod2).
$$

现在给“到齐”一个可推导的定义。每槽有独立的 64-bit mbarrier。初始化 `initialize_barrier(done[p],1)` 中的 1 是每代预期的 arrival（到达）数：一个发起线程可同时安排 A、B，128 个消费者无需各到达一次。初始化还要按所用协议将屏障对异步代理发布，并让参与者看见，再发第一笔传输。

每块 A/B 各为 128×64×2=16384 B，两笔绑定同一槽。发起者执行 `set_barrier_transaction_bytes(done[p],32768)`，这个封装包含 **arrive.expect_tx**：它既到达一次，又登记本代尚欠的事务字节。随后两次 `copy(atom.with(done[p]),src,dst)` 将各自的完成记到同一屏障。

| 本代经历的事件 | 尚需 arrival | 尚欠事务字节 | 消费者 |
|---|---:|---:|---|
| 初始化后，本代尚未登记 | 1 | 0 | 等待 |
| 发起者登记 A+B | 0 | 32768 | 等待 |
| 假设 B 先完成 | 0 | 16384 | 仍等待 |
| A 也完成 | 0 | 0 | 本代可完成，相位翻转 |

若只发一个 16384 B 的 A，就应只登 16384 B；少发 B 却仍登 32768 B，剩余负债没有对应完成事件。反过来重复 arrival、把字节错算成 half 个数或把 B 绑到另一个槽，都会破坏这张账。等待人数和待传字节不能互相替代。

## 3. 两槽循环中为什么不能用 k 的奇偶性？

要在有限槽上长期工作，必须辨认当前数据属于哪一次使用。**相位**是每个屏障自己的代数奇偶。消费者给 `wait_barrier` 的是本代开始时的旧相位，要等它翻转。先算 p=k mod P，再算代数 floor(k/P)。这里 P=2：

| k | 槽 p | 该槽代数 | 等待旧相位 | 发生什么 |
|---:|---:|---:|---:|---|
| 0 | 0 | 0 | 0 | 第一次写槽0 |
| 1 | 1 | 0 | 0 | 第一次写槽1 |
| 2 | 0 | 1 | 1 | 槽0第二次到齐 |
| 3 | 1 | 1 | 1 | 槽1第二次到齐 |
| 4 | 0 | 2 | 0 | 槽0第三次到齐 |

取 k=1，若用 k mod 2 会给 1，实际槽 1 的第一次必须等 0。再取 k=4，等待位虽与 k=0 相同，已经跨了两代；相位只有一位，所以还需要下节的释放规则，确保生产者不能“套圈”。用 C++ 表达即 `wait_barrier(done[k%P],(k/P)&1)`。

### 从访问次数推导相位

每隔 P 个输入块，才会再次使用同一个槽。固定槽 p 后，所有访问它的逻辑块号都能写成 $q=p+gP$，其中 g 从 0 开始计数。由带余除法直接得到

$$
\begin{aligned}
p&=q\bmod P,\\
g&=\lfloor q/P\rfloor,\\
\phi&=g\bmod2.
\end{aligned}
$$

P=2 时，q=2、3 虽属于不同的槽，却分别是各自槽的第二次使用，因此两者传入等待函数的旧位都是 1。q=4 回到槽 0，已经是第三次使用，旧位再次为 0。

完整推导见 [[M16_mbarrier]]。

## 4. 为什么输入到齐还不能覆盖旧槽？

为第 6 章比较计算架构，先画清生产者与消费者的两条依赖。**满槽条件**由 TMA 的完成屏障证明；**空槽条件**由最后一个消费者完成对该槽的读取证明。以槽 0 为例，三次事件必须依次发生：

```text
生产者写 tile 0 → 满槽通知 → 各 warp 加载 tile 0 → 最慢读者离开
                                                     ↓
生产者可写 tile 2 ←────────────── 空槽条件成立 ────────┘
```

在本书同一 CTA 的简化调度中，所有读者加载、计算后用块级会合保护下一次覆盖；若用不同 warp 专职生产／消费，可以另设每槽一个 empty 屏障：若约定四个消费 warp 各派一名代表，预期到达数就是 4。各代表确认本 warp 对旧输入的最后一次读取完成后到达；前三次仍有一名未到，第四次才允许生产者重用该槽。首轮由初始化协议授予生产者可写权，之后每轮复用都等自己的 empty 相位。这个计数取决于选定的参与协议，不能只依赖 full barrier。例：warp 0 读完 k=0 的最后一拍时，warp 3 若还停在 j=2，写 k=2 就会破坏 warp 3 的 j=3。反之，只要所有消费者已经把所需输入真正装入私有寄存器，之后的同步 warp MMA 不再读这块 SMEM，释放点便可按这个依赖确定。

| 同一条判断 | 5A：cp.async | 5B：单播 TMA | 何时选这种模型 |
|---|---|---|---|
| 谁发射 | 各线程搬自己的段 | 一名发起者提交一个矩形 | 规则可编码的矩形可选描述符；显式线程分区可选前者 |
| 谁证明到齐 | 各自组等待，再 CTA 汇合 | 同槽的 arrival 与事务字节完成 | 查组的时间顺序，或查槽的事务账 |
| 谁证明可覆盖 | 旧槽的读者离开 | 同一要求，另有逐槽相位 | 两者都要列出最后一次读 |
| 如何读计数 | 普通搬运与 TMA 通路不同 | 引擎单独执行矩形搬运 | 不能单凭普通 LSU 加载计数推断总流量 |

## 5. 将同一计算侧接到描述符上

为了逐行比较两个入口，沿用 03 的 matrix、04 的 Mma、accumulate 与 store。下面按 v4.9.0 官方 TMA 示例组合教学代码。沿用 05A 的设备指针约定，另要求输入满足 tensor map 编码和对齐条件。每个 CTA 独立搬入，cluster 大小取 1。

### 先弄清是哪一个接口把盒子固定下来

```cpp
#include <cute/atom/mma_traits_sm90_gmma.hpp>
#include <cute/atom/copy_traits_sm90_tma.hpp>
using Box = Shape<_128,_64>;
using TmaAtomLayout = GMMA::Layout_K_SW128_Atom<half_t>;
using TwoSlots = decltype(tile_to_shape(TmaAtomLayout{},Shape<_128,_64,_2>{}));
```

主机用 `TwoSlots{}(_,_,_0{})` 取第 0 槽。第三轴仅用于选择本地目的地址，源张量另有五个 K 块。以 A 为例，沿 K 相邻元素相差 2 B，跨行相差 320×2=640 B。box 沿连续轴一次覆盖 64×2=128 B。行跨度、盒子宽度和目标槽跨度 16384 B 各自回答不同问题。

```cpp
auto stage = TwoSlots{}(_,_,_0{});
auto atom = make_tma_atom(SM90_TMA_LOAD{},matrix(a,M,K),stage,Box{});
auto tiled = make_tma_copy(SM90_TMA_LOAD{},matrix(a,M,K),stage,Box{},_1{});
```

第一条构造路径将描述信息和逻辑坐标步长装入 Copy_Atom，适合显式 tma_partition。第二条进一步建立 TiledCopy，其线程切片与 partition_S/D 是另一套分区入口。末参 1 描述单播规模。读 copy_traits_sm90_tma.hpp 时分别追踪描述符构造与 TV 分配，避免把模板返回对象混用。固定的描述符通过 grid constant 参数传入，整个网格共享同一套寻址信息，CTA 只选自己的起点。

### Device 如何从坐标构造一次投递

```cpp
template<class TA, class TB>
__global__ void tma_gemm(__grid_constant__ TA const ta,
                         __grid_constant__ TB const tb,
                         half_t* c, int M, int N, int K) {
  extern __shared__ __align__(128) unsigned char raw[];
  auto buf = reinterpret_cast<half_t*>(raw);
  auto sA = make_tensor(make_smem_ptr(buf),TwoSlots{});
  auto sB = make_tensor(make_smem_ptr(buf+cosize(TwoSlots{})),TwoSlots{});
  __shared__ __align__(16) cute::uint64_t done[2];
  if (threadIdx.x == 0) {
    initialize_barrier(done[0],1);
    initialize_barrier(done[1],1);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  __syncthreads();
  auto gA = local_tile(ta.get_tma_tensor(make_shape(M,K)),Box{},
                       make_coord(blockIdx.x,_));
  auto gB = local_tile(tb.get_tma_tensor(make_shape(N,K)),Box{},
                       make_coord(blockIdx.y,_));
  auto [tAgA,tAsA] = tma_partition(ta,_0{},Layout<_1>{},
      group_modes<0,2>(sA),group_modes<0,2>(gA));
  auto [tBgB,tBsB] = tma_partition(tb,_0{},Layout<_1>{},
      group_modes<0,2>(sB),group_modes<0,2>(gB));
  auto gC = local_tile(matrix(c,M,N),Shape<_128,_128>{},
                       make_coord(blockIdx.x,blockIdx.y));
  Mma mma;
  auto acc = mma.get_slice(threadIdx.x).partition_fragment_C(gC);
  clear(acc);
  int tiles = K/64;
  auto issue = [&](int q) {
    if (threadIdx.x == 0 && q < tiles) {
      int p = q%2;
      set_barrier_transaction_bytes(done[p],2*128*64*sizeof(half_t));
      copy(ta.with(done[p]),tAgA(_,q),tAsA(_,p));
      copy(tb.with(done[p]),tBgB(_,q),tBsB(_,p));
    }
  };
  issue(0);
  for (int q=0; q<tiles; ++q) {
    issue(q+1);
    int p = q%2;
    wait_barrier(done[p],(q/2)&1);
    accumulate(sA(_,_,p),sB(_,_,p),acc);
    __syncthreads();
  }
  store(acc,buf,gC);
}
```

逐行读时，先固定 q=3。gA 第一组轴给出 128×64 个逻辑位置，余项轴有五个选择；sA 的对应余项只有两个。group_modes 把矩形交给分区算法，保留余项。tma_partition 接收共享、全局，结构化绑定取回源、目的。`tAgA(_,3)` 给出源矩形的坐标信息，`tAsA(_,1)` 给出槽 1 的存储入口。`with` 返回绑定具体屏障的可执行操作，原 atom 仍可在下一次绑定槽 0。

初始化写入由普通线程执行，异步代理指执行搬运的另一条访问路径。代理栅栏负责发布初始化写入，CTA 会合负责所有线程到达同一程序点。投递端只允许线程 0 执行；若换成 elect_one_sync，需要先限定一个 warp。四个 warp 各选一个人会破坏每代一次到达的假设。

### 两个屏障对象怎样覆盖五轮

表中欠账按先完成 A、再完成 B 的一个可能顺序列出。初始化后每代开始需要一次到达，登记后为零。四个 warp 都通过同一轮的读取后会合。

|q|槽 / 代 / 旧相位|投递前的写入许可|登记后欠字节 → A 完成 → B 完成|允许谁重用|
|---|---|---|---|---|
|0|0 / 0 / 0|初始空|32768→16384→0|读完后 q=2|
|1|1 / 0 / 0|初始空|32768→16384→0|读完后 q=3|
|2|0 / 1 / 1|q=0 已会合|32768→16384→0|读完后 q=4|
|3|1 / 1 / 1|q=1 已会合|32768→16384→0|结束后输出复用|
|4|0 / 2 / 0|q=2 已会合|32768→16384→0|结束后输出复用|

投递 q=2 发生在消费 q=1 的入口，此时 q=0 的会合已结束。末轮 issue(5) 跳过全部登记，消费者也没有等待第六块。若只有一个块，先投递 0，跳过 1，仍能等到槽 0 的首代完成。与 05A 的空组对比，这里每次等待显式指定对象和代数，不需要插入空事务维持距离。

### Host 入口与架构选择

```cpp
cudaError_t launch_tma(half_t const* a, half_t const* b, half_t* c,
                       int M, int N, int K) {
  if (M<=0 || N<=0 || K<=0 || M%128 || N%128 || K%64)
    return cudaErrorInvalidValue;
  auto stage = TwoSlots{}(_,_,_0{});
  auto ta = make_tma_atom(SM90_TMA_LOAD{},matrix(a,M,K),stage,Box{});
  auto tb = make_tma_atom(SM90_TMA_LOAD{},matrix(b,N,K),stage,Box{});
  constexpr int bytes = 2*cosize_v<TwoSlots>*sizeof(half_t);
  auto status = cudaFuncSetAttribute(tma_gemm<decltype(ta),decltype(tb)>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
  if (status != cudaSuccess) return status;
  tma_gemm<<<dim3(M/128,N/128),128,bytes>>>(ta,tb,c,M,N,K);
  return cudaGetLastError();
}
```

两份动态区合计 65536 B，done 另占静态共享空间。K=317 的例子需要重新设计尾块处理，不能用 K/64 截断后继续声称覆盖整张矩阵。实际集成还需让描述符构造的前提与调用者的输入约束一致。

读宏时从 cutlass/arch/config.h 的目标特性进入 cute/arch/config.hpp。SM120A 分支可开启 CUTE_ARCH_TMA_SM90_ENABLED 与 STSM，普通 sm_120 的架构号不能单独推出该分支。再读 copy_sm90_tma.hpp 内层 CUTE_ARCH_TMA_SM120_ENABLED 对 shared::cta 的选择。最后看 copy_sm90_desc.hpp 的屏障包装与各自保护条件。缺少功能时，有的分支进入无效控制路径，有的包装受条件编译排除；具体构建行为留给独立阶段。

> [!question]- 若把线程 0 的 issue 放进独立生产 warp，其他 warp 不再经过同一个循环尾部，会失去哪项证明？
> 会失去旧槽所有读者已离开的证明。需让消费者显式释放对应槽，并由生产者等到释放后再写。

## 一页纸带走

`描述符与坐标→投递→字节清零→相位翻转→消费→释放`

1. 描述符保存共用的寻址规则。
2. 发射时选择源坐标和目的槽。
3. 单次到达可以登记 A、B 合计的事务字节数。
4. 奇偶位属于各自槽的代数。
5. 完成通知与读后释放分别维护。

| 遇到的问题 | 选择 | 判断依据 |
|---|---|---|
| 换源矩形 | get_tma_tensor 与 local_tile | 沿逻辑坐标选块 |
| 绑定目的代数 | with 与 expect_tx | 两笔都用同槽 |
| 准备覆盖 | 读者释放条件 | 到齐本身不够 |

### API 速查 · 常用接口与工具箱

沿一笔 k=3 的加载读这张表：Host 指定单槽布局，设备源选块 3、目的地选槽 1，发射完成记到 done[1]。

| 级 | 签名／工具 | 本例输入 → 输出 | 注意 |
|---|---|---|---|
| B | `make_tma_atom(op,g,L,tile)` / `make_tma_copy(...)` | 一个 128×64 box → Atom 或 TiledCopy | 按后续分区接口选择 |
| B | `atom.get_tma_tensor(shape)` | (256,320) → 坐标张量 | 不从该视图取 half 数值 |
| B | `tma_partition(atom,_0{},Layout<_1>{},s,g)` | 已归组的单槽域 → 源按 k，目的按 p | 本例传入 s,g，返回源、目的 |
| B | 架构宏与 SM90_TMA_LOAD | SM120 分支选单播 shared::cta | 外层仍检查 CUTE_ARCH_TMA_SM90_ENABLED；基础号 1200 本身不能证明架构专属路径已启用，区分 sm_120 与 sm_120a |
| B | `atom.with(bar)` | 将本次传输绑定至 done[1] | 必须与登记事务的槽一致 |
| C | `elect_one_sync()` | 每 warp 选一人 | 四个 warp 可选出四人，本例需 CTA 内唯一发起者 |

**易错处**：用 k 的奇偶代替该槽代数的奇偶；将传输字节计成 half 个数。 **一句话**：等对了这一代，还要等对这一槽的最后一个读者。

**接下来**：如果计算指令本身也是异步的，旧输入何时可以释放？ [[06_architecture_comparison]]

> [!question]- 手算与读码：P=2 时 k=4 读哪个槽、等哪个旧相位？若 B 尚欠 16384 B，能否开算？
> 槽 0，代数 floor(4/2)=2，旧相位 0。B 未到齐时本代仍有事务字节未完成，不能消费。

**实现入口**　[config.h](../../third_party/cutlass/include/cutlass/arch/config.h) · [cluster_sm90.hpp](../../third_party/cutlass/include/cute/arch/cluster_sm90.hpp) · [wgmma_tma_sm90.cu](../../third_party/cutlass/examples/cute/tutorial/hopper/wgmma_tma_sm90.cu)

**官方出处**（CUTLASS v4.9.0）：[0z_tma_tensors.md](../../third_party/cutlass/media/docs/cpp/cute/0z_tma_tensors.md) · [copy_traits_sm90_tma.hpp](../../third_party/cutlass/include/cute/atom/copy_traits_sm90_tma.hpp) · [copy_sm90_desc.hpp](../../third_party/cutlass/include/cute/arch/copy_sm90_desc.hpp) · [copy_sm90_tma.hpp](../../third_party/cutlass/include/cute/arch/copy_sm90_tma.hpp) · [config.hpp](../../third_party/cutlass/include/cute/arch/config.hpp) · [02_mma_tma_sm100.cu](../../third_party/cutlass/examples/cute/tutorial/blackwell/02_mma_tma_sm100.cu)。

> [!note] 验证记录
> 预留。
