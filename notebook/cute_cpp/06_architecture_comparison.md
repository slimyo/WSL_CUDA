---
title: "CuTe C++ 06 · 换了架构，重新查哪三个对象"
tags: [cute, cute-cpp, cutlass]
cutlass_version: "v4.9.0"
status: "draft"
sources:
  - "include/cute/atom/mma_traits_sm120.hpp"
  - "include/cute/arch/mma_sm90_gmma.hpp"
  - "include/cute/arch/mma_sm100_umma.hpp"
  - "include/cute/arch/copy_sm100.hpp"
  - "examples/cute/tutorial/blackwell/01_mma_sm100.cu"
  - "media/docs/cpp/blackwell_functionality.md"
  - "include/cute/arch/mma_sm120.hpp"
  - "examples/79_blackwell_geforce_gemm/79a_blackwell_geforce_nvfp4_bf16_gemm.cu"
  - "examples/cute/tutorial/hopper/wgmma_tma_sm90.cu"
  - "examples/cute/tutorial/blackwell/02_mma_tma_sm100.cu"
  - "examples/cute/tutorial/blackwell/04_mma_tma_2sm_sm100.cu"
  - "include/cute/arch/tmem_allocator_sm100.hpp"
---

# 06 · 换了架构，重新查哪三个对象

**同一个 K 循环，哪些数学职责固定，哪些指令和存储生命周期必须改写？** 每拍都让 A/B 对同一个输出贡献部分和；移植时分别查输入表示、累加器位置和完成信号。

上章把数据到齐和读者释放分开；本章把这一区分推广到块缩放、异步计算和专用累加存储。 **贯穿例**：跟踪同一 128×128 输出块、K=64 的一段归约；三种架构采用各自合法的指令粒度，不要求逐条同形。

块缩放让一组低位宽数值共享尺度；GMMA 是 Hopper 的 warpgroup 矩阵运算，UMMA 是这里讨论的 SM100 矩阵运算，TMEM 是它用于累加器等对象的专用张量内存。 术语索引见 [[appendix_a_glossary]]。

```mermaid
flowchart LR
  H0["★ 数值与尺度"]
  H1["★ 描述符与异步批次"]
  H2["★ TMEM 生命周期"]
  K["同一段 K 归约"] --> H0
  K --> H1
  K --> H2
  H0 --> E["何时读结果、何时释放输入"]
  H1 --> E
  H2 --> E
```

图中 ★ 是本章枢纽。**读完能做三件事**：计算四个尺度组的贡献；解释 Hopper 不能立即覆盖旧槽；画出 SM100 累加器从分配到释放。

## 1. SM120：同一个点积为什么又多了两份输入？

设共同归约长度为 K，每 V 项共享一个尺度。用 $g(k)=\lfloor k/V\rfloor$ 表示组号，$I_g=[gV,\min((g+1)V,K))\cap\mathbb Z$ 表示组内有效位置。若解码值为 q、尺度为 s，则恢复值为 $a_{mk}=q^A_{mk}s^A_{m,g(k)}$，B 同理。将点积按组拆开得到

$$
C_{mn}=\sum_{g=0}^{\lceil K/V\rceil-1}s^A_{mg}s^B_{ng}
\sum_{k\in I_g}q^A_{mk}q^B_{nk}.
$$

提取尺度使用分配律，成立依据是两侧尺度在该组内均为常量。

要把同一段 K=64 的循环换成窄精度计算，先写下实际参加乘法的数。**块缩放**让一组低位宽编码共享一个尺度。以 FP4 的 E2M1 数值为例，A、B 各有编码 qA、qB，还各有按组取的尺度 SFA、SFB；同一输出块的每个元素都要沿 K 把这些组贡献相加。

取 16×8×64 的块缩放指令、每组 VS=16，一拍 K=64 有 64÷16=4 组。为了只看尺度，设 64 对编码值都为 1。若每组 A 的尺度都是 1/2、B 的都是 1/4，则每组贡献 16×1/2×1/4=2，一段 K 共 8。现在只把第二组 B 的尺度改为 1/2：组贡献依次为 2、4、2、2，总和变成 10。若先将 64 个裸乘积求和，再统一乘第一组尺度，仍会算成 8。不能把不同组的因子提出整个点积。

尺度的逻辑坐标也不同：A 取 (m,g)、B 取 (n,g)，g=floor(k/VS)。k=15 属组 0，k=16 属组 1。官方 79a 分别组织数值数组和尺度数组；推进 K=64 时每行推进 64 个编码，却只推进 4 个逻辑尺度组，物理地址还要各自套用布局。所选 E2M1 特化的 VS 要与具体 Op 的约束相符，普通窄精度 MMA 与带 VS 的块缩放 MMA 有不同的输入契约。

### 什么时候能把尺度提出求和号？

令 q 表示解码后的低精度数，s 表示对应组的尺度。对固定输出位置 (m,n)，第 k 项使用的组号为 $g=\lfloor k/VS\rfloor$。将同组的 k 组成集合 $I_g$，则

$$
C_{mn}=\sum_g s^A_{mg}s^B_{ng}
\left(\sum_{k\in I_g}q^A_{mk}q^B_{nk}\right).
$$

例如 VS=16 时，k=15 仍使用第 0 组尺度，k=16 转到第 1 组。若两组裸和都为 16，尺度乘积分别为 1/8 和 1/4，正确贡献为 $16/8+16/4=6$。把第一组尺度用在全段只能得到 4。

完整推导见 [[M17_block_scaled_mma]]。

## 2. Hopper：描述符为什么改变共享输入的生命期？

接下来保留同一逻辑循环，只换“指令从哪里拿 A/B”。**warpgroup** 是此处四个 warp 共 128 线程的协作单位；**WGMMA** 是它们执行的异步矩阵指令。示例的 SS 后缀表示两个操作数都从 SMEM 取。**GMMA 描述符**编码共享内存位置与排布，寄存器里持有描述符时，并没有持有整块输入的数值。

对 128×128 的输出、同一 K=64 段，选一块 64×64×16 的 SS 指令观察。沿 M、N 各要覆盖 128÷64=2 个位置；对其中一个 64×64 子块，沿 K 的四次发射才累计完这 64 项。第一拍推进到第二拍，描述符可以改指下一段输入，上一拍的异步计算却可能仍读旧槽。即使 TMA 已把下一槽装满，也没有给出上一个计算读者的完成证明。

| 时间 | 发射端 | 旧 SMEM 可覆盖吗？ |
|---|---|---|
| 输入到齐 | 检查 TMA 屏障，准备描述符 | 当前数据正要使用 |
| 建立寄存器顺序 | `warpgroup_arrive()`，再发出 WGMMA | 异步计算可能尚未读取 |
| 提交与等待 | `warpgroup_commit_batch()`，再按依赖 `warpgroup_wait<N>()` | 要等所有引用此槽的相关批次结束 |

取两批已提交工作，wait<1> 允许最新一批在途。若只有旧批引用槽 0，则旧批完成可解除它的依赖；若两批都引用槽 0，等到只剩一批就覆盖仍会出错。官方示例使用 wait<0> 排空。第 4 章显式 ldmatrix 之后输入已在寄存器；这里 SS 指令持有 SMEM 描述符，这正是释放条件变化的原因。

## 3. SM100：为什么有了结果还需要一次读回？

最后改变部分和的住处。**UMMA** 是本例 SM100 的 tcgen05 矩阵操作；**TMEM** 是该路径用于保存累加器的专用片上存储。可以先建立结果张量的逻辑布局，但必须取得并绑定有效的 TMEM 地址后才能更新该区域。1-SM 示例用 `TMEM::Allocator1Sm` 申请列，由指定 warp 进入 MMA 路径，包装层管理指令的单线程发射。

令 K=64 内各项乘积为 1，将其分成若干合法的指令拍。以每拍贡献 16 的四拍数值模型为例：首拍取 `UMMA::ScaleOut::Zero`，忽略目的地旧值，得到 16；后续拍改 `One`，依次得到 32、48、64。若每次都设 Zero，最后只剩 16。这一控制位定义旧部分和的数学权重；它不分配地址，也不通知等待者。

计算到最后一拍时有两个独立问题。输入屏障已经允许读取 A/B；还要用 MMA 完成通知确认结果可用、旧输入可回收。结果在 TMEM 中，普通线程的收尾运算需要 `make_tmem_copy(SM100_TMEM_LOAD_32dp32b1x{},acc)` 建立分区再读回寄存器。该形态的一组有 32 条 32-bit 数据通路，即 128 B；整个输出显然不止一组。申请 64 列要以对应基址和列数归还，并等最后一次读取完成。2-SM 协作示例还要求两 CTA 的分配、发射、通知范围配套，单独替换一条 Copy Op 不足以完成移植。

### 将同一段 K 循环并排阅读

把上面三种变化装回同一循环，下次读陌生 kernel 时先定位这几行，再读具体 Op 名。

| 同一职责／选择依据 | SM120 块缩放 warp MMA | SM90a WGMMA SS | SM100a 1-SM UMMA |
|---|---|---|---|
| 准备输入 | 按组准备编码和 SFA/SFB 寄存器 | 准备两侧 SMEM 描述符 | 按示例准备 SMEM 操作数描述 |
| 沿 K 发射 | 按当前指令形状累计 | warpgroup 异步发出并提交批次 | 指定发射路径，首拍 Zero、以后 One |
| 旧输入释放 | 所需输入已装入寄存器，跨线程读者都已离开 | 所有使用该 SMEM 的相关批次完成 | 等负责该段的 MMA 完成通知 |
| 收尾选择 | 从寄存器取部分和 | 等批次后从寄存器取 | 从 TMEM 读回寄存器后写出 |

## 4. 沿官方示例追踪变量的真实类型

为了让同一套读法可以迁移到陌生内核，下面从声明、构造、消费、最后一次访问四个位置读代码。各片段按对应官方示例简写，属于不同架构的独立上下文。

### SM120 的模板参数怎样改变数据流

```cpp
template<class A, class B, class Acc>
using Narrow = SM120_16x8x32_TN<A,B,Acc>;
template<class A, class B, class Acc, class SF, int VS>
using Scaled = SM120::BLOCKSCALED::SM120_16x8x64_TN_VS<A,B,Acc,SF,VS>;
```

A、B 指输入格式，Acc 指累加类型，SF 指尺度的表示，VS 是一个尺度覆盖的逻辑元素个数。读 mma_sm120.hpp 要从主模板继续找到匹配的特化；主模板中的 dependent_false 在不支持的组合被实例化时触发。只凭参数数量无法判断指令可用。再看对应 Traits 怎样让调用者提供尺度寄存器。

|读码问题|普通 F8/F6/F4 路径|块缩放 FP4 路径|
|---|---|---|
|一行 64 项有多少有效编码位|分别 512、384、256 bit|256 bit，另计尺度和格式要求的填充|
|指令 K 取 32 或 64 时|32 深度覆盖两拍|64 深度覆盖一拍|
|乘法前怎样解释输入|按匹配的浮点类型解码|将解码值与该组尺度配对|

E2M1 的四位由符号、两位指数和一位尾数组成。以正的规格化数为例，指数域 01 对应指数 0，尾数位 1 给有效数 1.5，故编码 0011 表示 1.5；组尺度若为 0.5，恢复值为 0.75。若原值是 0.8，这个表示相差 0.05；累加采用 float 也无法恢复量化时已经舍去的信息。打包时两个 4-bit 编码占一个字节，但寄存器打包和物理张量布局仍应沿具体特化读取。

NVFP4 的典型分组为 16 项配 UE4M3 尺度，MXFP4 为 32 项配 UE8M0 尺度。后者用指数编码尺度。对 K=64，每行分别需要四个和两个组。若模型还有张量级倍率，应在数学式中单独处理。不能把本章第一节的四组数直接套给 VS=32。

```cpp
using Mainloop = typename Gemm::GemmKernel::CollectiveMainloop;
using ScaleLayout = typename Mainloop::LayoutSFA;
auto problem = make_shape(256,256,320,1);
auto layoutA = Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(problem);
auto layoutB = Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(problem);
auto slotsA = size(filter_zeros(layoutA));
```

79a 中最后一维 1 表示一个批次。类型路径从 Gemm 进入内核，再进入主循环，typename 指明依赖名称代表类型。尺度在逻辑坐标上广播，物理排列又有交错。例如 k=16 与 31 在 VS=16 下都索引组 1，不能据此分配两份独立的尺度。filter_zeros 去掉由零步长带来的重复计数。逻辑上 A 有 256×20=5120 个组，物理容量仍要尊重构造出来的布局和填充。

### Hopper 的 fragment 为什么能直接传给 gemm

```cpp
auto tCrA = thr_mma.make_fragment_A(tCsA);
auto tCrB = thr_mma.make_fragment_B(tCsB);
warpgroup_arrive();
gemm(tiled_mma,tCrA(_,_,_,p),tCrB(_,_,_,p),tCrC);
warpgroup_commit_batch();
warpgroup_wait<0>();
```

在 04 章看过的 make_fragment_A 内，若目标片段支持解引用，CuTe 可从原张量创建视图。SS 路径中的 GMMA::DescriptorIterator 随坐标推进产生描述符，`p` 选择描述符所引用的共享槽。寄存器里只需带上指令可以解释的共享位置与布局。RS 路径则要求 A 已在寄存器，B 仍给共享描述符，A 的准备工作因此移回显式加载路径。

|依赖|发起者应找的证据|过早推进的后果|
|---|---|---|
|TMA → WGMMA|输入槽的事务完成|读到尚未完整的数据|
|寄存器访问 → WGMMA|warpgroup_arrive 对应的寄存器顺序要求|普通访问与异步操作缺少必要排序|
|WGMMA → 结果读取|包含该结果的批次完成|部分和仍可能在更新|
|WGMMA → 槽重用|所有引用旧描述符的读者离开|后续写覆盖仍需读取的输入|

若一个 cluster（可协作的 CTA 集合）有四个 CTA，编号 0、2 要共享 A，目标位掩码可以表达为二进制 0101，即 5。多播还要求各目标的共享地址与通知协议匹配。读 SM90_TMA_LOAD_MULTICAST 的架构条件时，SM120 分支显式限制这条路径，05B 用单播。不能因为两处都叫 TMA 就把 cluster 目标掩码搬过去。

### SM100 从逻辑结果到可写地址

```cpp
auto tCtAcc = cta_mma.make_fragment_C(tCgC);
TMEM::Allocator1Sm allocator;
if (threadIdx.x / 32 == 0)
  allocator.allocate(TMEM::Sm100TmemCapacityColumns, &shared_storage.tmem_base_ptr);
__syncthreads();
tCtAcc.data() = shared_storage.tmem_base_ptr;
```

官方 02 示例申请的是容量常量，前文 64 列用于解释配对关系。参与分配的是选定 warp，基址经共享内存发布。分配单位是列，返回值是 TMEM 地址编码。分配、绑定、首拍忽略旧值这三步缺一不可。单线程发射描述的是底层 tcgen05 指令的发射职责，不能据此把需要整个 warp 参与的分配也改成单线程。

```cpp
tiled_mma.accumulate_ = UMMA::ScaleOut::Zero;
// 在指定发射路径中，输入完成后
for (int j=0; j<size<2>(tCrA); ++j) {
  gemm(tiled_mma,tCrA(_,_,j,q),tCrB(_,_,j,q),tCtAcc);
  tiled_mma.accumulate_ = UMMA::ScaleOut::One;
}
```

Zero 初始化在所有 q 之前。若每个 q 重新设为 Zero，连续五个各贡献 64 的块会只留下 64，正确结果为 320。发射后沿 umma_arrive 与 wait_barrier 找到完成通知，再进入下面的消费端。

```cpp
auto plan = make_tmem_copy(SM100_TMEM_LOAD_32dp32b1x{},tCtAcc);
auto reader = plan.get_slice(threadIdx.x);
auto src = reader.partition_S(tCtAcc);
auto dst = reader.partition_D(tCgD);
using AccType = typename decltype(tCtAcc)::value_type;
auto reg = make_tensor<AccType>(shape(dst));
copy(plan,src,reg);
axpby(alpha,reg,beta,tDrC);
copy(tDrC,dst);
__syncthreads();
if (threadIdx.x / 32 == 0) {
  allocator.release_allocation_lock();
  allocator.free(shared_storage.tmem_base_ptr,TMEM::Sm100TmemCapacityColumns);
}
```

tDrC 是前面按相同目的分区读入的旧输出。32dp32b1x 的 dp 表示数据通路，32b 表示每条通路的位宽，1x 表示一次该模式；16dp256b 的基础组对应 16×256÷8=512 B。选型还要让读回覆盖范围和输出归属匹配。释放分配锁让后继分配可以推进，free 归还具体区域。

|从哪个示例开始|新增问题|先找的标识符|
|---|---|---|
|01_mma_sm100|部分和落在哪里|make_fragment_C、Allocator1Sm|
|02_mma_tma_sm100|输入完成与计算完成怎么分开|tma_barrier、mma_barrier|
|04_mma_tma_2sm_sm100|两个 CTA 怎样共同拥有资源|Allocator2Sm、SM100_TMA_2SM_LOAD_MULTICAST|

双 CTA 版本中运算的协作范围、传输目标集合和 TMEM 管理范围要分别追踪。2SM 说明运算协作范围，multicast 说明一次传输的接收方式，两者可以同时出现。

> [!question]- 读到 tCrA 时，怎样判断它含数值还是描述符？
> 找选中的 Op 和 Traits，沿 make_fragment_A 的分支检查底层类型，再看第一次使用前是否有显式 S2R copy。最后用共享槽释放点交叉判断它是否仍依赖原输入。

## 一页纸带走

`输入表示→计算发射→部分和驻留→等最后依赖→写回`

1. 数值域仍是同一段 K 归约。
2. 块缩放为输入增加尺度坐标。
3. Hopper 的共享输入描述符延长源槽生命。
4. SM100 的部分和可驻留 TMEM。
5. 回收前要等最后一次真实访问。

| 遇到的问题 | 选择 | 判断依据 |
|---|---|---|
| 低位宽值分组缩放 | 追踪 SFA 和 SFB | 每组按 K 取尺度 |
| SS 输入 | 描述符和批次等待 | 找最后读者 |
| 累加器在 TMEM | 匹配分配与读回 | 确认地址生命期 |

### API 速查 · 常用接口与工具箱

把接口当作沿数据流查找的索引。例如只追最后一拍：先找完成事件，再看结果是普通寄存器还是 TMEM，最后决定是否需要专门的 Copy。

| 级 | 签名／工具 | 输入 → 输出 | 注意 |
|---|---|---|---|
| B | `SM120_16x8x32_TN<A,B,C>` / 带 VS 的块缩放 Op | 32 或 64 深度的具体特化 → warp 部分和 | 按实际格式、尺度与硬件特化选 |
| B | `SM90_64x64x16_F16F16F16_SS<...>` | 两份 SMEM 描述 → 64×64 部分和 | SS 路径有异步输入依赖 |
| B | `allocate(cols,&addr)` / `free(addr,cols)` | 如 64 列 → 地址 → 配对释放 | 分配按列，地址大小不代表分配容量 |
| C | `32dp32b1x` 等读回后缀 | 一组 32×32 bit → 128 B | 位宽／通路编码不是矩阵形状 |

两 CTA 协作与 multicast（一次输入向多个目的 CTA 投递）是不同条件。阅读官方双 CTA 版本时，应单独圈出计算伙伴和数据接收者，不能拿单播 FP16 教学例的屏障范围直接代入。

**易错处**：凭 SM 名称猜支持范围；把描述符的寄存器当成实际矩阵值。 **一句话**：移植一段循环，先追数值、地址与完成信号。

**接下来**：回到附录 D 的官方示例，用同一套问题独立阅读另一段主循环。 [[appendix_d_sources]]

> [!question]- 手算与读码：TMA 已到齐，为什么 Hopper SS 与 SM100 示例仍各有一个计算侧等待？
> 数据到齐只允许计算开始。Hopper 的已提交 WGMMA 仍可读 SMEM；SM100 的 UMMA 仍可使用输入并更新 TMEM。各自的计算完成协议决定何时覆盖和读回。

**实现入口**　[mma_traits_sm120.hpp](../../third_party/cutlass/include/cute/atom/mma_traits_sm120.hpp) · [mma_sm90_gmma.hpp](../../third_party/cutlass/include/cute/arch/mma_sm90_gmma.hpp) · [mma_sm100_umma.hpp](../../third_party/cutlass/include/cute/arch/mma_sm100_umma.hpp) · [copy_sm100.hpp](../../third_party/cutlass/include/cute/arch/copy_sm100.hpp) · [01_mma_sm100.cu](../../third_party/cutlass/examples/cute/tutorial/blackwell/01_mma_sm100.cu) · [blackwell_functionality.md](../../third_party/cutlass/media/docs/cpp/blackwell_functionality.md)

**官方出处**（CUTLASS v4.9.0）：[mma_sm120.hpp](../../third_party/cutlass/include/cute/arch/mma_sm120.hpp) · [79a_blackwell_geforce_nvfp4_bf16_gemm.cu](../../third_party/cutlass/examples/79_blackwell_geforce_gemm/79a_blackwell_geforce_nvfp4_bf16_gemm.cu) · [wgmma_tma_sm90.cu](../../third_party/cutlass/examples/cute/tutorial/hopper/wgmma_tma_sm90.cu) · [02_mma_tma_sm100.cu](../../third_party/cutlass/examples/cute/tutorial/blackwell/02_mma_tma_sm100.cu) · [04_mma_tma_2sm_sm100.cu](../../third_party/cutlass/examples/cute/tutorial/blackwell/04_mma_tma_2sm_sm100.cu) · [tmem_allocator_sm100.hpp](../../third_party/cutlass/include/cute/arch/tmem_allocator_sm100.hpp)。

> [!note] 验证记录
> 预留。
