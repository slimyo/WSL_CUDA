# NCCL 原理与源码｜从四个本地指针到一个可用的结果

[系列总目录](../SERIES.md) · [上接 GPU 集合通信](../gpu_collectives/00_README.md) · [从第一章开始](./01_communicator.md) · 4 章，约 180 分钟

两台机器，四张 GPU。每张卡都算出一份部分和。rank 2 手里的第 2 行是 $(0,0)$，全归约后应该变成 $(1010,-2)$。现在它提交 `ncclAllReduce`，让另一条 CUDA 流读取结果。**这两个数在哪张卡上算完？其他成员怎样拿到它们？消费流怎样确认读到的是本轮结果？**

本专题沿用[四卡矩阵乘的例子](../gpu_collectives/01_layout.md#matrix)。第一章列出了全部输入，行号和元素下标均从 0 开始。约 3 小时的学习时间包括阅读正文、对照关键源码和动手推演。

每章先跟一遍例子，再用节末自查和章末五道题检验理解。展开答案前，试着在纸上重画关键一步。配套实验可单独打开。

| 章节 | 按图复习 | 合上笔记能做什么 | 代码与实验 | 分钟 |
|---|---|---|---|---:|
| [01　四个进程怎样完成同一次求和](./01_communicator.md) | [原地地址](./01_communicator.md#count) · [跨机边](./01_communicator.md#topology) · [环位置](./01_communicator.md#ring) | 计算原地偏移，画出控制信息交换与物理路径，推导 `index` 和 `userRanks` | [指针与邻居](./coding/01_communicator.md) | 45 |
| [02　一次 AllReduce 怎样分给 GPU](./02_planning.md) | [入队](./02_planning.md#enqueue) · [选型](./02_planning.md#cost) · [通道](./02_planning.md#channels) · [尾块](./02_planning.md#tail) | 区分三种字节数，给三个通道划分 40000 项，手算 Ring 尾块 | [主机规划](./coding/02_planning.md) | 40 |
| [03　一个块在环上怎样归约和转发](./03_protocols.md) | [块的路径](./03_protocols.md#trace) · [槽位复用](./03_protocols.md#credits) · [标志位](./03_protocols.md#lines) | 沿位置和块号分别追一次收发，算空片、回绕与 LL128 取整，辨认 P2P 和 SHM | [协议进度](./coding/03_protocols.md) | 45 |
| [04　数据跨过网卡以后，下一层什么时候能读](./04_completion.md) | [网络收发](./04_completion.md#net) · [跨流依赖](./04_completion.md#events) · [等待诊断](./04_completion.md#diagnosis) | 从进度差定位等待，修正组内事件，处理异步错误，并把整段程序改成 ReduceScatter | [流与日志](./coding/04_completion.md) | 50 |

## 先看哪些信息可以复用

![图 0　多次调用复用通信器的拓扑，每次按任务选执行方案，GPU 与代理共同推进通信](./figures/00_overview.svg)

上面一行跟着通信器走，下面一行跟着一次请求走。保持四张卡不变，把输入从 8 项换成 40000 项。成员和设备的对应关系可以保留，实际使用的通道数、算法和协议都可能改变。

正文以 [NVIDIA/nccl v2.28.3-1](https://github.com/NVIDIA/nccl/tree/v2.28.3-1/src) 为固定读码版本，链接直达相关文件与行段。公开契约另查[集合接口](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/colls.html)、[通信器管理](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/communicators.html)、[流](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/streams.html)和[分组](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/groups.html)。在线指南会更新，部署到其他版本时应核对对应接口和实现。

主例为便于手算，指定一条 `0 → 2 → 1 → 3 → 0` 的环，跟踪普通 Ring + Simple 分支。这样可以把每个地址和步号算到具体数值。实际的小消息可能走其他算法、协议或通道配置。文中的时间、拓扑与进度快照为教学数据。

## 边读边改一个条件

在 `notebook/nccl` 下运行[配套脚本](./trace_nccl.py)，只依赖 Python 3 标准库。先在纸上预测，再看终端。

```bash
python3 trace_nccl.py --rank 2
python3 trace_nccl.py --ring 0,1,2,3 --rank 2
python3 trace_nccl.py --count 20
python3 trace_nccl.py --count 2097160
python3 trace_nccl.py --progress 12 12 10 8
python3 trace_nccl.py --check
```

1. **只换环。** 第一次执行中 rank 2 完成块 1 的归约。换成顺序环后，谁完成块 1？为什么原地 ReduceScatter 的接收地址仍然是 `base+4`？对照[成员映射](./01_communicator.md#ring)和[两套偏移](./02_planning.md#scatter)。
2. **只换长度。** 20 项时先算四块的有效长度。2097160 项时先找出第二个大循环的起点。对照[尾轮对齐](./02_planning.md#tail)和[空片推进](./03_protocols.md#steps)。
3. **只看接收方向。** 输入的四个数按 `posted, received, transmitted, done` 排列。把第三个数从 10 改成 12，哪一类积压消失，哪一类增加？对照[接收代理](./04_completion.md#gaps)。
4. **回到用户程序。** 如果已等到事件却读出旧值，先检查[事件记录](./04_completion.md#events)和[最外层组](./04_completion.md#groups)。最后做[改用 ReduceScatter 的综合题](./04_completion.md#rewrite)。

脚本只计算指定分支的块序、有效载荷、逻辑步长与计数差。自检覆盖四个 rank 的全部排列和 2 到 16 个成员的边界样例。它不会加载 NCCL、模拟真实并发或测出链路性能。
