# NCCL 原理与源码｜从四个本地指针到一个可用的结果

[系列总目录](../SERIES.md) · [上接 GPU 集合通信](../gpu_collectives/00_README.md) · [从第一章开始](./01_communicator.md) · 4 章，约 180 分钟

两台机器各两张卡。rank 2 手里的第 2 行原本是 $(0,0)$，想要的是 $(1010,-2)$。它在通信流上提交 `ncclAllReduce`，随后要让另一条流读取结果。**这两个数在哪张卡上算完，怎样到达其他成员，下游凭什么相信自己读的是这一轮？**

本专题接续[外积与集合通信](../gpu_collectives/01_layout.md#matrix)。刚读完算法，可以直接进入代码里的地址和步长。没读过前一专题也可以独立起步，第 01 章给出了全部输入。建议用 3 小时读正文、核对选出的源码段落并做章内推演。完整阅读上游仓库另计。

| 章节 | 要跟踪的对象 | 合上笔记能做什么 | 分钟 |
|---|---|---|---:|
| [01　四个本地指针，怎样成为同一次全归约](./01_communicator.md) | 成员、设备、通道与连接器 | 计算原地偏移，画出控制信息交换与物理路径，推导 `index` 和 `userRanks` | 45 |
| [02　从一次 API 调用算到 GPU 上的第一个元素](./02_planning.md) | 任务、候选代价、启动计划与区间 | 区分三种字节数，给三个通道划分 40000 项，手算 Ring 尾块 | 40 |
| [03　一个块怎样完成归约，一段缓冲怎样安全复用](./03_protocols.md) | 设备原语、协议进度与同机传输 | 沿位置和块号分别追一次收发，算空片、回绕与 LL128 取整，辨认 P2P 和 SHM | 45 |
| [04　从一次跨机发送到下游真正读到结果](./04_completion.md) | 代理请求、CUDA 事件与用户缓冲 | 从进度差定位等待，修正组内事件，处理异步错误，并把整段程序改成 ReduceScatter | 50 |

## 读源码时把两条线画在一起

```text
建立通信器并复用
  标识与 rank → 引导连接 → 成员信息 → 拓扑搜索 → 通道的环、树和连接信息
                                                     │
一次操作                                              │
  本地参数 → 组与任务 → 估时、选型、按需建连 ←──────────┘
                               ↓
                         启动计划与分工
                          ↙          ↘
                    GPU 工作          需要代理的连接
                  块、片、步号  ←──→   网络请求与完成检查
                          ↘          ↙
                       本地流完成 → 消费 → 缓冲复用
```

正文以 [NVIDIA/nccl v2.28.3-1](https://github.com/NVIDIA/nccl/tree/v2.28.3-1/src) 为固定读码版本，链接直达相关文件与行段。公开契约另查[集合接口](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/colls.html)、[通信器管理](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/communicators.html)、[流](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/streams.html)和[分组](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/groups.html)。在线指南会更新，部署到其他版本时应核对对应接口和实现。

主例为便于手算，指定一条 `0 → 2 → 1 → 3 → 0` 的环，跟踪普通 Ring + Simple 分支。它是把输入代入指定源码得到的推演。实际的小消息可能走其他算法、协议或通道配置。文中的时间、拓扑与进度快照为教学数据。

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
