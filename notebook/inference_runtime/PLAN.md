# 推理引擎进阶｜异步执行、调度与状态交接

[全部专题](../SERIES.md) · [进入正文](./00_README.md) · 6 篇，150 分钟 · 读过 [Zero to SGLang 中文课程](https://github.com/datawhalechina/zero-to-sglang/tree/main/course-material/ch) 后的进阶路线

**调度器已经开始安排下一批，上一批的结果却还没处理。此时它凭什么知道哪些工作可以继续，哪些资源可以交给别人？**

把熟悉的请求流程画成三条并行的时间线。调度器知道的是已经安排的工作，设备真正完成的是其中一部分，调用方收到的又可能更少。只要这三条线进度不同，系统就需要约定每次交接的条件。后面五篇逐一研究这些条件怎样影响正确性和性能。

## 只用 10 分钟接上已学内容

1. **计算进度。** 普通自回归生成中，预填充的末行给出首词分数。拿到 $G\ge1$ 个输出通常另需 $G-1$ 步解码。最后一个输出可以已交付、尚未进过模型。
2. **资源归属。** 请求身份、这一批中的行号、请求表槽位和 KV 物理页是不同的对象。批次重排、取消请求和归还页面各自改变什么？
3. **时间边界。** 在同一条时间轴标出任务提交、设备完成、主机拿到结果、调用方收到输出、资源可重用。特别留意最后两项之间是否真有固定的先后关系。

能直接画出这三点就从第 02 篇开始。遇到具体缺口再看 [本专题第 01 章](./01_progress.md)。

## 课程已经走到哪里，接下来往哪走

| 已读内容 | 这里继续追问 |
|---|---|
| [II.2 请求链路](https://github.com/datawhalechina/zero-to-sglang/blob/3a874f98472d40975556821caf2960921b5aa1e1/course-material/ch/part2/第2章_一个请求的旅程.md)、[II.5 取消与慢客户端](https://github.com/datawhalechina/zero-to-sglang/blob/3a874f98472d40975556821caf2960921b5aa1e1/course-material/ch/part2/第5章_HTTP服务与并发_代码.md) | 如果限制未交付输出的数量，怎样把压力传回调度器？在途工作占不占这个预算？ |
| [II.6 调度策略](https://github.com/datawhalechina/zero-to-sglang/blob/3a874f98472d40975556821caf2960921b5aa1e1/course-material/ch/part2/第6章_ContinuousBatching与调度.md)与[同步主循环走读](https://github.com/datawhalechina/zero-to-sglang/blob/3a874f98472d40975556821caf2960921b5aa1e1/course-material/ch/part2/第6章_ContinuousBatching与调度_代码.md) | 把处理结果推迟一轮会打破哪些隐含顺序？状态槽还有空位，为什么仍可能要拒绝新请求？ |
| [II.7 分页](https://github.com/datawhalechina/zero-to-sglang/blob/3a874f98472d40975556821caf2960921b5aa1e1/course-material/ch/part2/第7章_PagedKVCache与显存管理.md)、[II.8 前缀复用](https://github.com/datawhalechina/zero-to-sglang/blob/3a874f98472d40975556821caf2960921b5aa1e1/course-material/ch/part2/第8章_RadixAttention与前缀缓存_代码.md)、[III.3 分层缓存](https://github.com/datawhalechina/zero-to-sglang/blob/3a874f98472d40975556821caf2960921b5aa1e1/course-material/ch/part3/第3章_分层缓存.md) | 同样的命中长度，状态能否接续、恢复要等多久、是否值得等？具体恢复点转到 [KV 专题](../kv_cache/00_README.md) |
| [III.5 预填充与解码分离](https://github.com/datawhalechina/zero-to-sglang/blob/3a874f98472d40975556821caf2960921b5aa1e1/course-material/ch/part3/第5章_PrefillDecode分离.md) | 源端已发送，目标端尚未确认，此时取消、重试或超时由谁收尾？ |
| [I.5 评测](https://github.com/datawhalechina/zero-to-sglang/blob/3a874f98472d40975556821caf2960921b5aa1e1/course-material/ch/part1/第5章_Benchmark入门.md)、[IV.2 Trace 分析](https://github.com/datawhalechina/zero-to-sglang/blob/3a874f98472d40975556821caf2960921b5aa1e1/course-material/ch/part4/第2章_Profiling与Trace分析.md) | 在执行重叠、前缀命中和排队同时变化时，怎样分离各自贡献？ |

## 分篇计划

| 篇 | 这一步要解决的问题 | 需要完成的推演 | 分钟 |
|---|---|---|---:|
| 01 | 三条时间线怎样对齐？ | 用上面的三个问题标注一轮请求。对每个位置写下最后一个可能读写它的操作 | 10 |
| 02 | CPU 提前准备，怎样不读旧结果或提前释放？ | 把同步执行改成调度下一批、处理上一批的重叠执行。画出流依赖和回传事件，分别插入 EOS、取消、迟到结果，找出防重复释放还缺哪些条件 | 30 |
| 03 | 同样多的输入行，为什么要留不同的调度余量？ | 固定请求槽和行数，改变历史长度、命中位置和工作区占用。假设给定分段耗时表，倒推满足输出间隔目标的分块上限，再用长期等待检验公平性 | 30 |
| 04 | 慢客户端怎样把显存或队列占满？ | 从产出与消费速率之差推积压。设计有界输出队列，让剩余额度约束新工作。对照暂停、丢弃未提交结果、取消重算的代价 | 25 |
| 05 | 工作从一个执行端移交到另一个，断在半路怎么办？ | 分离目标端预留、内容传输、确认接管、源端释放。模拟确认丢失和重复到达，给出版本校验、重试和释放规则 | 30 |
| 06 | 只保留一条会话的执行路径，快在哪里？ | 对照完整服务、最小全量执行器与持有历史的执行器。固定输入、命中点和输出条件，单独改变一项，比较关键路径、用户等待和清理时间 | 25 |

## 先做一道课程之后的题

允许每条请求最多有 8 个已安排但尚未交付的输出。主机队列有 5 个，另有 2 个已交给设备执行，尚未回到主机。假设每步为该请求最多生成一个输出。还能提前安排几步？若把队列改成最大长度 8，却只在结果回到 CPU 后做检查，会出什么问题？

<details>
<summary>展开核对，继续追踪一次取消</summary>

剩余额度为 `8 − 5 − 2 = 1`，还能安排一步。只看主机队列会误以为还有 3 个空位。若全都提前提交，且期间没有交付，最终可能有 10 个待交付输出。把队列长度限制为 8 也要说明多出来的结果在哪里等、谁会被阻塞。

一种设计是提交前先预留额度，结果从设备转入主机队列时保持总占用不变，交付或确认丢弃后再归还。取消导致输出作废时，仍要检查设备是否已经结束对缓冲区的访问。输出额度可回收和底层存储可复用各有前提。这是待分析的教学设计。

</details>

## 源码入口

直接对照课程采用的 [mini-sglang 9a91cfa 的 scheduler.py](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/scheduler.py) 中 `normal_loop` 与 `overlap_loop`。先标 `_forward` 和 `_process_last_data` 各自对应哪个批次，再追 `copy_done`、`finished_reqs` 和取消分支。用[执行器对照](./06_attribution.md)分离主机开销与历史复用。跨轮历史能否撤回，交给[会话专题](../inference_sessions/00_README.md)。
