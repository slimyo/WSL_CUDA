# KV Cache 的所有权、容量与安全复用

[系列总目录](../SERIES.md) · [从第一章开始](./01_boundaries.md) · [学习计划与课前题](./PLAN.md) · 6 章，约 165 分钟

用户带着一百行历史回来，又问了十二行。日志显示“前缀匹配 100 行”，调度器却提交了 32 行前向。多出来的二十行做了什么？

![图 0　一段命中的历史，能让新请求少算多少行？](./figures/00_route.svg)

本例有 100 行相同输入，仍可读的 KV 只有前 96 行。若能配套恢复的最近一份递推矩阵停在长度 80，就要重放 80–99，再算新增的 12 行。先辨认每个数字来自哪个组件，才能判断应该补一份快照、保住几页，还是改变前缀匹配方式。

## 沿着同一段历史学习

行号从 0 开始，长度 $h$ 表示 $[0,h)$。沿用图文引擎的记号，$C$ 是已提交长度，$P$ 是已消费长度。页长用 $B$ 表示。前半段用 ABCDEF 跟踪一条分支怎样追加、分叉、交还物理页。后半段把分支换成图文报告，讨论计算身份、混合状态和容量不足时的取舍。

| 章节 | 按图复习 | 配套实验 | 分钟 |
|---|---|---|---:|
| [01　一条请求到底命中了多少行](./01_boundaries.md) | [页表寻址](./01_boundaries.md#slots) · [生成循环](./01_boundaries.md#decode) · [末词分数](./01_boundaries.md#logits) | [定位 F](./coding/01_boundaries.md) | 10 |
| [02　从一行 KV 算到预填充峰值](./02_capacity.md) | [记录大小](./02_capacity.md#bytes) · [共享页](./02_capacity.md#pages) · [内存峰值](./02_capacity.md#peak) | [按页去重](./coding/02_capacity.md) | 30 |
| [03　共享半页后，谁还可以写](./03_ownership.md) | [写时复制](./03_ownership.md#fork) · [发布与取消](./03_ownership.md#publish) · [最后一个读者](./03_ownership.md#release) | [模拟覆盖](./coding/03_ownership.md) | 30 |
| [04　两段文字相同，为什么还会用错缓存](./04_identity.md) | [前驱路径](./04_identity.md#parents) · [替换图片](./04_identity.md#media) · [匹配长度](./04_identity.md#gates) | [修改输入](./coding/04_identity.md) | 30 |
| [05　混合模型能从哪一行接着算](./05_recovery.md) | [可用交点](./05_recovery.md#sets) · [三种前向行数](./05_recovery.md#replay) · [快照周期](./05_recovery.md#periods) | [改变检查点](./coding/05_recovery.md) | 30 |
| [06　池满了，怎样腾出四张页](./06_retention.md) | [持有关系](./06_retention.md#owners) · [联合淘汰](./06_retention.md#choice) · [后备路径](./06_retention.md#fallback) | [枚举删除集合](./coding/06_retention.md) | 35 |

## 学过分页和前缀树，可以从哪里接着看

- 只想排查第二轮为何多算一行，从[未消费的末词](./01_boundaries.md#decode)接到[图文引擎的 107 与 108](../inference_runtime/02_reuse.md#ranges)。
- 想判断模型能否恢复，先做[33、95、159 行的课前题](./PLAN.md#challenge)，再对照 [GDN 的回退限制](../hybrid_models/02_gdn.md#checkpoint)和 [QSA 未满组](../hybrid_models/03_qsa.md#ring)。
- 想看长历史怎样放在主机上，先分清[持有字节与读取位置](../hybrid_models/03_qsa.md#cost)，再进入 [HiSparse 的一条记录](../inference_runtime/03_hisparse.md#address)。

每章末尾有五道题和可折叠的参考答案。配套实验使用 Python 3 标准库。正文中的页号、时延和共享关系都是教学设定，实际框架的处理见各章实验中的源码入口。
