---
title: "附录 A · 术语与首次讲解位置"
tags: [cute, cute-cpp, cutlass]
cutlass_version: "v4.9.0"
status: "reviewed"
sources: ["media/docs/cpp/cute/00_quickstart.md"]
---

# 附录 A · 术语与首次讲解位置

沿章节顺序查找。首次讲解指该词开始承担推导作用的位置，目录中的预告不计。

| 术语 | 一句话定义 | 首次讲解 |
|---|---|---|
| GEMM | 矩阵乘累加，沿公共的 K 轴求和并更新输出。 | [[01_static_integers_and_layout\|01]] |
| Shape | 记录各轴长度和嵌套方式的树。 | [[01_static_integers_and_layout\|01]] |
| Stride | 记录沿每个对应轴走一步跨过多少元素的树。 | [[01_static_integers_and_layout\|01]] |
| Layout | 把有效逻辑坐标映射成元素偏移的函数。 | [[01_static_integers_and_layout\|01]] |
| mode | 形状树的一个分支，可再含若干轴。 | [[01_static_integers_and_layout\|01]] |
| major | 指明布局中哪个逻辑方向连续，需结合操作数坐标约定。 | [[01_static_integers_and_layout\|01]] |
| FP16 或 half | 占两个字节的半精度浮点格式。 | [[01_static_integers_and_layout\|01]] |
| 静态整数 | 其数值编码在类型中的整数。 | [[01_static_integers_and_layout\|01]] |
| composition | 先用内布局选逻辑点，再用外布局将它映到偏移。 | [[02_layout_algebra_and_swizzle\|02]] |
| complement | 相对目标跨度构造补布局，使原布局和补布局的偏移相加可覆盖目标域。 | [[02_layout_algebra_and_swizzle\|02]] |
| Divide | 将坐标组织成块内与块间两部分的布局运算。 | [[02_layout_algebra_and_swizzle\|02]] |
| Product | 用布局指定基本块如何重复铺放的运算。 | [[02_layout_algebra_and_swizzle\|02]] |
| Swizzle | 用选定地址位异或另一组位的地址变换。 | [[02_layout_algebra_and_swizzle\|02]] |
| SMEM | 同一线程块内部共享的片上存储。 | [[02_layout_algebra_and_swizzle\|02]] |
| bank | 共享内存为访问提供服务的分组。 | [[02_layout_algebra_and_swizzle\|02]] |
| stage | 环形流水使用的一个暂存位置。 | [[02_layout_algebra_and_swizzle\|02]] |
| CTA | 一个协作线程块，在本书例子中共同处理一个输出块。 | [[03_tensor_and_predication\|03]] |
| Tensor | 以 Engine 提供访问入口、以 Layout 提供坐标规则的对象。 | [[03_tensor_and_predication\|03]] |
| Engine | 提供迭代器或实际存储的张量组成部分。 | [[03_tensor_and_predication\|03]] |
| Step 投影 | 在多操作数共享的分块描述中选择本操作数保留的轴。 | [[03_tensor_and_predication\|03]] |
| 谓词 | 决定给定坐标是否应执行访问的真假条件。 | [[03_tensor_and_predication\|03]] |
| 恒等张量 | 元素值等于其逻辑坐标的张量。 | [[03_tensor_and_predication\|03]] |
| warp | 由 32 个线程组成的执行单位。 | [[04_atoms_and_retile\|04]] |
| lane | 线程在一个 warp 中的编号。 | [[04_atoms_and_retile\|04]] |
| TV 布局 | 从线程号与线程内值号到操作数逻辑位置的映射。 | [[04_atoms_and_retile\|04]] |
| Op | 包装某个硬件操作的类型。 | [[04_atoms_and_retile\|04]] |
| Traits | 描述该操作的参与线程、形状和操作数值分布的类型。 | [[04_atoms_and_retile\|04]] |
| Atom | 结合 Op 与其 Traits 的基本操作单元。 | [[04_atoms_and_retile\|04]] |
| fragment | 一条线程持有或访问的操作数片段。 | [[04_atoms_and_retile\|04]] |
| MMA | 在矩阵块上计算乘加的运算。 | [[04_atoms_and_retile\|04]] |
| retile | 用另一套值分组索引同一线程已经持有的片段。 | [[04_atoms_and_retile\|04]] |
| ldmatrix | 由 warp 合作将共享内存中的矩阵片段加载到线程寄存器的指令。 | [[04_atoms_and_retile\|04]] |
| cp.async | 线程发起的全局内存到共享内存的异步拷贝。 | [[05a_cp_async_pipeline\|05A]] |
| commit group | 由发起线程提交、供后续等待的一批异步拷贝。 | [[05a_cp_async_pipeline\|05A]] |
| Epilogue | 完成 K 归约后转换、组合并写出结果的收尾阶段。 | [[05a_cp_async_pipeline\|05A]] |
| TMA | 依据张量描述符搬运多维数据的硬件单元。 | [[05b_tma_barrier\|05B]] |
| TMA 描述符 | 编码全局张量寻址和传输形状等信息的对象。 | [[05b_tma_barrier\|05B]] |
| mbarrier | 在共享内存中跟踪参与者到达与异步事务的屏障对象。 | [[05b_tma_barrier\|05B]] |
| 相位 | 区分同一屏障连续完成轮次的状态，其奇偶位每完成一轮翻转一次。 | [[05b_tma_barrier\|05B]] |
| expect_tx | 登记本轮仍需完成的异步事务字节数。 | [[05b_tma_barrier\|05B]] |
| 块缩放 | 让同一组低精度编码值共享一个数值尺度。 | [[06_architecture_comparison\|06]] |
| warpgroup | 在本章 Hopper 路径上共同执行矩阵运算的四个 warp。 | [[06_architecture_comparison\|06]] |
| GMMA 描述符 | 将共享操作数的地址和布局编码给矩阵指令的描述符。 | [[06_architecture_comparison\|06]] |
| UMMA | 本书 SM100 路径采用的 tcgen05 矩阵运算。 | [[06_architecture_comparison\|06]] |
| TMEM | SM100 路径保存累加器等对象的专用片上张量存储。 | [[06_architecture_comparison\|06]] |

## C++ 与架构补充

|术语|定义|首次深入使用|
|---|---|---|
|非类型模板参数|作为模板实参提供的编译期值，例如块深度 64。|01|
|decltype|从表达式取得类型的 C++ 语言机制。|01|
|像集|布局在所有合法输入上实际产生的偏移集合。|02|
|别名|两个访问入口指向相同存储的关系。|03|
|位布局|以 bit 为单位记录线程与值归属的映射。|04|
|Prologue / Drain|正式消费前预填及停止真实投递后的排空阶段。|05A|
|异步代理|与普通线程访问具有不同排序规则的异步访问路径。|05B|
|Cluster|可协同执行并按协议访问彼此共享存储的 CTA 集合。|06|
|VS|一份尺度因子对应的编码值个数。|06|

## 数学符号

M01 的 i 表示逻辑序号，c 表示坐标。M05 的星号表示补布局。M08 的右逆恢复连续编号，左逆在单射条件下恢复原输入。M11 的 t、v 是线程和值号，M16 的 p、g 是槽号和代数。参见 [[M00_mathematical_map]]。

## 读公式时辨别单位

$S_j$ 数第 j 轴位置，$D_j$ 表示沿该轴一步的偏移，$c_j$ 是当前坐标。$i$ 是逻辑序号，$L(i)$ 的单位由布局决定。例如 FP16 元素偏移 6 对应 12 字节，Copy Traits 中的 96 bit 也对应 12 字节。

## 一般式与特例

用 $[n]$ 表示从 0 到 n−1 的编号集合。$P_j$ 表示第 j 个叶子的逻辑前缀积，$D_j$ 表示物理步长。布局的星号表示补布局，圆圈表示右侧先求值的函数复合。详见 [[M00_mathematical_map]]。
