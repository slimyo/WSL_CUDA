---
title: "附录 B · 按章查 API 与机制"
tags: [cute, cute-cpp, cutlass]
cutlass_version: "v4.9.0"
status: "reviewed"
sources: ["media/docs/cpp/cute/00_quickstart.md"]
---

# 附录 B · 按章查 API 与机制

A 对应推导中的关键机制，B 对应组合使用的接口，C 用于查询或调试。同一名字在不同上下文有不同职责，例如三参 local_tile 直接选块，带 Step 的重载还要投影。

## 01 · [[01_static_integers_and_layout|先决定一个坐标指向哪里]]

| 级 | 查找项 | 用途 |
|---|---|---|
| A | Int（C 的整数别名）与静态整数 | 值由类型唯一确定，编译器只看类型就知道长度。 |
| C | IntTuple 与 cute::tuple | 整数或递归的整数元组构成坐标树，每层括号决定一次索引能看到什么。 |
| B | make_shape / Shape | 给一组整数命名为各轴的长度。 |
| B | make_stride / Stride | 指定各轴每增加 1 时，物理偏移增加多少。 |
| C | get | 按编译期路径取出一个子树或叶子。 |
| C | rank | 数一个节点有几个直接子模态。 |
| C | depth | 数坐标树最长路径上有几层元组。 |
| A | Layout / make_layout | 把形状与步长绑定成可调用的坐标函数。 |
| A | LayoutLeft | 从最左轴开始分配连续地址。 |
| A | LayoutRight | 在二维平铺矩阵中让最右轴连续。 |
| A | idx2crd | 把逻辑顺序号拆成分层坐标。 |
| A | crd2idx | 按指定步长把坐标压成一个元素偏移。 |
| C | size | 数逻辑域中一共有多少个坐标。 |
| C | cosize | 数布局偏移跨度占多少个元素位置。 |
| C | congruent | 比较两棵坐标树的括号是否逐层匹配。 |
| C | print | 按对象的类型显示数值或布局表达式。 |
| C | print_layout | 把坐标对应的布局偏移排成可读的表。 |
| C | print_latex | 把布局或线程归属写成可以排版的 TikZ 描述。 |
| C | shape | 取出域的轴长，可以沿静态路径只取子树。 |
| C | stride | 读取仿射布局一个或多个轴的元素偏移增量。 |
| C | coshape | 按偏移的值域结构给出覆盖范围，保留多分量余域的信息。 |
| B | is_static | 从类型判断一个值是否静态可知。 |
| B | CUTE_STATIC_ASSERT_V | 要求一个表达式的类型携带值为真的常量。 |
| C | thread | 选择一个线性线程和一个线性 CTA，便于只观察一个参与者。 |
| C | thread0 | 固定选择线性 CTA 0 内的线性线程 0。 |
| A | Layout 类型 | 把轴长树与步长树作为类型参数保存，实例可独立于实际数组存在。 |
| B | Shape 类型 | 用元组的类型结构描述各轴长度的结构。 |
| B | Stride 类型 | 以与 shape 匹配的类型树表示各轴的地址增量。 |
| C | make_coord | 收集轴坐标，允许在切片处保留下划线。 |

## 02 · [[02_layout_algebra_and_swizzle|把一个地址函数变成可复用的块]]

| 级 | 查找项 | 用途 |
|---|---|---|
| B | coalesce | 消去退化轴，再合并线性遍历中可以连续走过的轴。 |
| A | composition | 先求内布局给出的逻辑编号，再把编号送入外布局。 |
| A | complement | 找出还需要沿哪些步长复制已有布局，才能覆盖目标范围。 |
| A | logical_divide | 在每个被切的轴内保留块内、块间这对坐标。 |
| A | zipped_divide | 把多个轴的块内部分聚成一组，把块号聚成另一组。 |
| A | tiled_divide | 保留块内一组，把剩余轴展开为各自的顶层模态。 |
| A | flat_divide | 把块内和余项两组都展开到顶层。 |
| A | blocked_product | 给块的每个副本保留完整的块内连续次序。 |
| A | raked_product | 在每个轴的逻辑编号里交错枚举各副本。 |
| A | tile_to_shape | 从目标形状反推原子需要沿各轴复制多少份。 |
| A | Swizzle | 保留最低若干位，把另一段地址位异或到目标位段。 |
| B | ComposedLayout | 保留内映射、偏移和外映射，逐层求值。 |
| B | make_tile | 把各模态各自的分块或索引规则组合成一个 tiler。 |
| B | logical_product | 保留「原子」和「副本」两个顶层模态。 |
| A | bank 与 bank conflict | 同一共享内存事务中的不同地址若争用同一 bank，就可能需要额外服务轮次。 |

## 03 · [[03_tensor_and_predication|同一个 CTA 怎样找到 A、B、C]]

| 级 | 查找项 | 用途 |
|---|---|---|
| A | Tensor | 先用布局寻址，再让引擎在该位置取得元素。 |
| A | ViewEngine | 持有迭代器，复制视图后仍指向原来的数据。 |
| A | ArrayEngine | 把定长数据作为张量对象的一部分保存。 |
| B | make_tensor | 根据是否提供迭代器，构造外部视图或定长拥有型张量。 |
| B | array_aligned | 让内嵌数组的首地址满足指定位宽的对齐。 |
| B | Tensor::operator() 与 _ | 固定的坐标索引一轴，下划线保留该轴，产生子视图。 |
| B | group_modes | 给相邻的若干顶层轴增加一对括号。 |
| A | Step 与 dice | 用投影从一套公共坐标中选出某个操作数关心的轴。 |
| A | local_tile | 给定块尺寸和块号，产生一个块的张量视图。 |
| A | make_identity_tensor | 在每个逻辑坐标处返回这个坐标自身。 |
| A | elem_less | 要求坐标的每一个分量都严格小于相应上界。 |
| A | copy_if | 只对谓词允许的搬运项执行复制。 |
| C | make_gmem_ptr | 给迭代器加上全局内存空间的类型信息。 |
| C | make_smem_ptr | 把已有共享内存指针标成 SMEM 迭代器。 |
| B | SharedStorage | 用一个结构集中表达 CTA 的共享数组、屏障及各自对齐。 |
| C | clear | 按目标视图覆盖其全部逻辑元素为零。 |
| A | cudaDeviceGetAttribute | 从指定设备取得一项容量属性，作为布局预算的上界。 |
| A | cudaFuncSetAttribute | 设置一个 kernel 的函数属性，本例显式提高可用的动态共享内存上限。 |
| B | `local_tile(t,tiler,coord)` | 操作数本身已具备需要的两轴时，直接取二维块。 |

## 04 · [[04_atoms_and_retile|让共享内存的数据落到正确寄存器]]

| 级 | 查找项 | 用途 |
|---|---|---|
| B | ThrID | 描述一个 Atom 中逻辑线程与参与 lane 的对应。 |
| B | Shape_MNK | 给出一次指令完成的矩阵乘规模。 |
| B | MMA_Traits | 为一种 Op 查数据类型、指令形状与各操作数的 TV 表。 |
| B | MMA_Atom | 把 traits 与指令调用结合成可用于 CuTe 算法的最小计算单元。 |
| A | CLayout 与 TV | 把逻辑 lane、值号变为 C 的矩阵编号。 |
| A | make_tiled_mma | 在 warp 网格上复制原子，并可指定各轴置换或扩展。 |
| B | get_slice | 给共享的操作计划绑定当前线程编号。 |
| A | partition_fragment_A | 按绑定线程的 A 布局创建计算所需的局部 fragment。 |
| B | make_tiled_copy_A | 以 MMA 的 A 线程归属为目标，构造能填充这些寄存器的搬运计划。 |
| A | partition_S | 按 Copy 源端契约从共享内存取本线程提供地址的视图。 |
| A | retile_D | 为已有 MMA fragment 建立 Copy 写入视图，两个视图别名同一份寄存器数据。 |
| A | gemm | 按 MMA 的寄存器契约对一个或多个指令块执行乘加。 |
| B | Copy_Atom | 把硬件 Copy 的位级源、目的布局换算成程序所用元素的视图。 |
| B | SM75_U32x4_LDSM_N | warp 集体从四个子矩阵取数，按线程和值重新分发到寄存器。 |
| B | SM90_U32x4_STSM_N | 由 warp 把寄存器中的 16-bit 数据按矩阵行组织写入共享内存。 |
| B | SM80_16x8x16_F32F16F16F32_TN | 以 warp 为单位，用 FP16 输入更新 FP32 部分和。 |
| A | partition_A | 按 MMA 的 A 归属从已有张量生成线程视图。 |
| B | make_fragment_A | 给已经按 MMA 分区的 A 视图选择指令要求的 fragment 表示。 |
| A | partition_fragment_B | 依据 B 的 N/K 归属分配线程的输入寄存器。 |
| B | make_tiled_copy_B | 将选定 Copy 原子接到 MMA 的 B 坐标所有权上。 |
| B | make_tiled_copy_C | 依照 MMA 结果坐标建立 C 的搬运计划。 |
| A | retile_S | 把已有线程 fragment 改成 Copy 读取它所需的源视图。 |
| A | partition_D | 从整块目的张量中切出当前线程的 Copy 目的视图。 |
| B | copy | 按所选策略在已配对的源、目的视图间传送数据。 |
| B | make_fragment_like | 按分区张量的形状与值次序产生一个独立 fragment，可选择新的元素类型。 |
| A | TiledMMA | 把最小指令、参与线程的铺排和每轴的置换保存为一个计划类型。 |
| B | TiledCopy | 记录 Copy 原子及其线程、值与逻辑坐标的配对。 |
| C | ThrCopy | 保存一个线程在给定 Copy 计划中的索引，提供该线程的分区接口。 |
| C | ThrMMA | 把线性线程号变换成原子内线程与复制网格中的位置。 |
| A | partition_fragment_C | 依据输出视图生成与该线程输出格一一对应的累加器 fragment。 |

## 05A · [[05a_cp_async_pipeline|让搬运与计算相隔一拍]]

| 级 | 查找项 | 用途 |
|---|---|---|
| B | make_tiled_copy | 将每个线程的位置与线程内值布局合成整块搬运计划。 |
| B | SM80_CP_ASYNC_CACHEALWAYS | 发起线程把一组对齐数据从全局内存异步投递到共享内存。 |
| A | cp_async_fence | 结束当前线程的未提交拷贝集合，形成一个新的提交组。 |
| A | cp_async_wait | 约束最新可保留多少个未完成组，从而保证较老组已经完成。 |
| A | __syncthreads | 使 CTA 内所有参与线程到达同一个同步点，建立块内可见性。 |
| A | 环形 stage 与寄存器预取 | 每个 tile 先取得一个槽，读进寄存器后才交还共享空间。 |
| B | UniversalCopy | 按指定源和目的类型完成一次普通复制。 |
| B | TN 与 FP32 部分和 | 让 A、B 都沿 K 连续，再把同一输出格的所有 K 拍保存在 FP32 中。 |
| C | AutoVectorizingCopy | 在指定的对齐假设下，由 CuTe 选择适合布局的向量复制宽度。 |

## 05B · [[05b_tma_barrier|把搬运交给 TMA，把完成交给屏障]]

| 级 | 查找项 | 用途 |
|---|---|---|
| B | GMMA::Layout_K_SW128_Atom | 描述 TMA 可编码、K 连续的 128 B Swizzle 共享内存原子。 |
| A | make_tma_atom | 在 Host 用全局张量和单槽共享布局构造一次 TMA 操作所需的描述符。 |
| B | get_tma_tensor | 通过描述符的坐标基生成索引张量，使 tile 的源端给出硬件坐标。 |
| B | tma_partition | 让源坐标和目的共享内存按同一个 TMA 搬运域配对。 |
| A | initialize_barrier | 给共享内存中的屏障设置每代要等的 arrival 数。 |
| A | set_barrier_transaction_bytes | 执行一次 arrival，同时声明本代还要等多少传输字节。 |
| B | with 与 TMA copy | 把目的槽的屏障绑定到这次发射，让硬件在完成后归还事务字节。 |
| A | wait_barrier 与相位 | 等待指定旧相位对应的一代完成，翻转后才能消费该槽。 |
| C | elect_one_sync | 在一个参与 warp 中选出一名线程代表该 warp。 |
| A | 异步代理可见性 | 同一块共享内存的初始化，还要按异步代理的可见性规则发布。 |
| B | make_tma_copy | 在描述符原子的基础上形成带协作与分区信息的 TiledCopy。 |
| B | with | 把长期复用的 TMA 描述符与本次目的槽的屏障绑定，返回可发射的操作对象。 |
| B | SM90_TMA_LOAD | 指定由 tensor map 描述的全局矩形向本 CTA 共享内存单播加载。 |

## 06 · [[06_architecture_comparison|换了架构，重新查哪三个对象]]

| 级 | 查找项 | 用途 |
|---|---|---|
| B | SM120_16x8x32_TN | 选择已特化的窄精度输入组合，执行 warp 级稠密乘加。 |
| A | SM120_16x8x64_TN_VS | 在同一条块缩放 MMA 中把数值寄存器与尺度寄存器配对。 |
| B | SM90_64x64x16_F16F16F16_SS | warpgroup 用两份共享内存描述符发起异步矩阵乘。 |
| A | warpgroup_arrive | 在发出 WGMMA 前，为相关寄存器访问建立所需顺序。 |
| A | warpgroup_commit_batch | 把此前尚未提交的一批 WGMMA 归为可等待的组。 |
| A | warpgroup_wait | 限制可仍在途的最近 WGMMA 批次，使较早结果可安全使用。 |
| A | TMEM::Allocator1Sm | 为一个 CTA 分配和管理本例累加器要用的 TMEM 列。 |
| B | allocate | 以列数申请一区 TMEM，把返回的地址写入共享内存。 |
| A | UMMA::ScaleOut | 指示当前 MMA 是忽略旧累加值还是把它一起相加。 |
| A | make_tmem_copy | 从 TMEM 操作数布局与读指令导出线程寄存器的分发方式。 |
| B | free | 归还一个 CTA 先前申请的 TMEM 列范围。 |
| C | SM100_TMEM_LOAD_32dp32b1x | 从 TMEM 的指定数据通路取数，为参与线程产生一个 32-bit 结果字。 |
| B | 双 CTA 协作与 multicast | 区分「两个 CTA 配合一次计算」与「同一输入投递给多个 CTA」两种关系。 |
| A | GMMA::DescriptorIterator | 让对 SS fragment 的解引用返回共享内存描述符，而非该地址上的 half 数值。 |
| B | TMEM::Allocator2Sm | 为一对协作 CTA 配合执行 TMEM 分配，要求两边的调用对应。 |

## 从代码检查返回对象

|章与级别|调用|返回对象与必要条件|
|---|---|---|
|01 A|packed<64>(M)|教学函数返回布局，M 类型决定行数是否静态|
|02 A|tile_to_shape(atom,target)|重复后的布局，静态目标应可整除|
|03 B|local_partition(t,team,tid)|线程子视图，团队编号须与数据和谓词一致|
|03 B|fill(t,x)、axpby(a,x,b,y)|原地更新，检查读写域及类型|
|04 A|thr.make_fragment_B(part)|已分区 VNK 输入生成操作数片段，首轴必须匹配|
|05A A|cp_async_wait<N>()|等待操作，N 是编译期的允许在途组数|
|05B B|ta.with(done[p])|绑定当代完成屏障的可执行 Copy 对象|
|06 B|tile_atom_to_shape_SFA(problem)|交错尺度布局，保留完整问题维度|
|06 B|release_allocation_lock()|释放分配权，已分配区域仍须 free|

## 代数实现入口

|级别|调用|使用条件|
|---|---|---|
|A|right_inverse(A)、left_inverse(A)|先区分恢复编号还是原坐标，见 [[M08_layout_inverse]]|
|B|flat_product(A,T)|将块与副本展开，见 [[M07_product]]|
|B|filter_zeros(A)|广播只计一个代表，见 [[M02_coalesce_and_filter]]|

## 从题目选接口

已知序号求自然坐标用 idx2crd；已知自然坐标和步长求偏移用 crd2idx；从有空洞的地址反查原编号先读 [[M08_layout_inverse]]。从 Copy 值号找私有槽号时，先查 [[M13_retile]] 的两个中间坐标。

## 一般式与特例

通用重索引见 [[M03_layout_composition]]，逐轴重索引见 [[M04_tile_composition]]。已知大布局求分块读 [[M06_divide]]，已知原子求副本读 [[M07_product]]。
