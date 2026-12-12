---
title: "CuTe C++ · 从一个坐标读到一段 GEMM 主循环"
tags: [cute, cute-cpp, cutlass]
cutlass_version: "v4.9.0"
status: "reviewed"
sources: ["media/docs/cpp/cute/00_quickstart.md"]
---

# CuTe C++ · 从一个坐标读到一段 GEMM 主循环

从 A(1,2) 出发：它在内存的哪里，哪个线程需要它，搬运完成后谁能读它，什么时候才能覆盖它？沿这四个问题读，就能把矩阵乘累加（GEMM）的地址、分工和时间顺序接起来。

```mermaid
flowchart TD
 L["01 坐标 → 偏移"] --> D["02 切块与重排"]
 D --> T["03 绑定存储、筛掉越界坐标"]
 T --> V["04 线程和值 → 指令寄存器"]
 V --> P["05A 每线程提交拷贝组"]
 V --> M["05B TMA 搬运与逐槽屏障"]
 P --> R["06 跨架构追踪输入与累加器"]
 M --> R
```

**快速路线**　逐章读章首与「一页纸带走」。在 04 跟一次 lane 5 的 C 值，在 05A、05B 各追一次槽 0 的第二轮使用，最后读 06 的三列对照表。能解释“值放对了、时间也对了”再回查接口。

**完整路线**　按下表从上往下。用纸分别记三列：逻辑坐标、存储地址、所有者。到 05A 再加一列“哪一拍允许使用”。各章末可先独立做读码题，再展开答案。

| 阅读位置 | 本章交给下一步的 GEMM 拼图 |
|---|---|
| [[01_static_integers_and_layout\|01 · 先决定一个坐标指向哪里]] | A 的 (m,k) 可换成元素偏移，行尾填充也能解释。 |
| [[02_layout_algebra_and_swizzle\|02 · 把一个地址函数变成可复用的块]] | 把 128×64 的 A 切给线程，并给共享槽安排地址。 |
| [[03_tensor_and_predication\|03 · 同一个 CTA 怎样找到 A、B、C]] | 在同一 CTA 坐标取得 A/B/C 视图，处理边缘。 |
| [[04_atoms_and_retile\|04 · 让共享内存的数据落到正确寄存器]] | 让一个 warp 的 16×8×16 指令接上四个 warp 的分工。 |
| [[05a_cp_async_pipeline\|05A · 让搬运与计算相隔一拍]] | 对连续五个 K 块说明三级缓冲何时读、何时覆写。 |
| [[05b_tma_barrier\|05B · 把搬运交给 TMA，把完成交给屏障]] | 同样搬五块，改用两个槽的事务字节与相位证明完成。 |
| [[06_architecture_comparison\|06 · 换了架构，重新查哪三个对象]] | 把同一段 K=64 的数学归约对应到三种输入表示与累加器。 |

查词读 [[appendix_a_glossary|附录 A · 术语]]；按操作找入口读 [[appendix_b_api|附录 B · API 总速查]]。旧说法的订正在 [[appendix_c_prior_notes|附录 C · 勘误与未核实清单]]。对照本地官方源码时从 [[appendix_d_sources|附录 D · 官方资料索引]] 进入。

## 实现 GEMM 路线

在同一个 .cu 编译单元中按下图选取定义。正文的局部观察片段和带省略上下文的官方示例独立阅读。以下组合面向 sm_120a，假设输入为有效的设备指针，输出单独存放。

```mermaid
flowchart TD
 A["01 头文件与命名空间"] --> B["02 SmemAtom、PipeLayout"]
 B --> C["03 matrix、SharedStorage"]
 C --> D["04 Mma、accumulate、store"]
 D --> E["05A Threads、Values、Async、launch_async"]
 D --> F["05B Box、TwoSlots、launch_tma"]
 E --> G["06 比较输入、累加器与完成条件"]
 F --> G
```

先用 256×256×320 追完五轮，再用 250×253×317 在 03 单独推导尾块。两个流水入口均以整除为前提。将 04 的单块调用放到独立入口，05A 与 05B 各自调用同一对设备函数。

|对象|读名字时要问的问题|
|---|---|
|mA → gA → sA|整张矩阵、CTA 的全局视图、共享副本各从哪里开始？|
|tAgA → tAsA|当前搬运计划怎样索引源块和目的槽？|
|tCsA → tCrA|按 MMA 归属切分后，fragment 持有数值还是描述符？|
|tSrA 与 tCrA|同一片段被 Copy 写入和 MMA 读取时，值号怎样对应？|
|tCrC 或 acc|哪些 K 拍更新同一累加器？何时才允许写回？|

## 数学推导路线

从 [[M00_mathematical_map|同一矩阵上的四种复合]] 进入。第一次读按 M01～09 建立布局代数，读到 04 时沿 M10～13 反查寄存器，05A～06 分别对照 M14～17。

- [[M01_layout_mathematics|一个整数如何穿过坐标树]]
- [[M02_coalesce_and_filter|Coalesce 如何消掉一次进位]]
- [[M03_layout_composition|Layout ∘ Layout · 把采样穿过混合进制]]
- [[M04_tile_composition|Layout ∘ Tile · 哪一轴接受哪个选择器]]
- [[M05_complement|Complement · 怎样找到缺失的进制位]]
- [[M06_divide|Divide · 给旧地址换一组坐标]]
- [[M07_product|Product · 副本如何落到补空间]]
- [[M08_layout_inverse|逆布局 · 能够恢复哪些坐标]]
- [[M09_swizzle|Swizzle · 从地址位到访问事务]]
- [[M10_tensor_partition|切片与分区 · 哪些坐标被固定]]
- [[M11_tv_layout|TV · 先编码归属，再反查坐标]]
- [[M12_tiled_mma|TiledMMA · 线程复制和值域扩展]]
- [[M13_retile|Retile · 用另一组坐标访问同一片段]]
- [[M14_cp_async_pipeline|组等待 · 从提交距离推导流水]]
- [[M15_tma_coordinates|TMA · 从坐标基到传输矩形]]
- [[M16_mbarrier|mbarrier · 从事务账到逐槽相位]]
- [[M17_block_scaled_mma|块缩放 · 把尺度放回正确的求和范围]]

## 从一道题开始精读

先读 [[01_static_integers_and_layout]] 的二维编号，再沿 [[M00_mathematical_map#第一次阅读时怎样安排推导|五阶段路线]] 学习。第 02 章末可用四种复合的对照表回顾整个构造过程。

## 一般式与特例

从 [[M00_mathematical_map]] 开始统一记号。先读每篇开头的一般定义和推导，再用「典型算例」选择分支，最后对照 C++。四种复合的共同基础是 [[M01_layout_mathematics]] 的混合进制分解。
