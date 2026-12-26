# 第 4 章配套实验　对照代理计数、流事件和调试日志

[回到正文](../04_completion.md) · [专题目录](../00_README.md) · [系列资料表](../../SERIES.md#sources)

先在 `notebook/nccl` 执行两条命令，只改变向接收 GPU 交付的进度。两个样例都假定每片 2 step。

```bash
python3 trace_nccl.py --progress 12 12 10 8
python3 trace_nccl.py --progress 12 12 12 8
```

第一组有一片等交付、一片等归还。第二组没有等交付的片，两片都在等归还。下一步到代码里核对计数更新条件。

## 1　从代理轮询追到 NET 请求

再读 [ncclProxyProgress](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/proxy.cc#L939-L978) 和 [progressOps](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/proxy.cc#L752-L766)。代理线程反复检查活动工作，调用对应的推进函数。一次检查发现网络请求还不满足条件，可以返回并在以后再次检查。数据由网卡移动时，主机线程若迟迟得不到调度，下一次提交、完成检查或发布也可能推迟。因此，看到 CPU 忙时，还要分清线程是在轮询请求，还是在搬运数据。

[rank 2 的发送顺序](../03_protocols.md#primitive)为块 0、3、2、1、0、3。块 1 是该方向第 4 次发送。前三次各推进 4 step，当前块的相对起点为 12。它的第一片有 16 B，第二片为空，两片各推进 2 step。

为区分相对和累计计数，假设发送侧本次任务的 `base=40`，接收侧 `base=80`。在同一边的两端，子任务各自按本地基准定位。当前第一片在发送侧对应 $[52,54)$，接收侧对应 $[92,94)$，两边的起始槽恰好都是 4。协议缓冲的这个槽号与用户矩阵的元素偏移 4 得自完全不同的计算。

### 2.1　接收端先留一个位置

看 [recvProxyProgress 的窗口检查](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/transport/net.cc#L1417-L1445)与[提交接收请求](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/transport/net.cc#L1476-L1495)。代理准备目的指针、容量、匹配信息和已注册内存的句柄。可用深度受连接资源和并发子任务约束。若先前的片尚未归还，不能无条件把新的接收挂到同一块内存里。

假设 `posted=12`，窗口还有空位。调用 `irecv` 后，普通路径只有拿到有效请求才把 `posted` 增到 14。它的含义是网络后端已经接下这项工作。数据可能还在发送方，接收 GPU 此时不能凭 `posted` 去读。

### 2.2　发送方看到的 posted 为何是另一回事

沿 [sendProxyProgress](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/transport/net.cc#L1217-L1282) 阅读。这里 `posted` 表示发送侧给 GPU 准备到哪里。发送代理还要查看 FIFO 的长度字段和 GPU 发布的进度。普通 Simple 分支里，长度初始哨兵为 $-1$，写成 0 表示一个已给出长度的空片。若把 0 也当成未就绪，就会在前面的空块停下。

假设发送 GPU 已发布到累计步 54，代理当前 `transmitted=12`，这片的起点是 $40+12=52$。对照代码，发送侧检查的是已发布的 tail 超过当前起点，并结合 FIFO 长度可用。这里每次按 2 step 发布，所以 54 表示整片可见。

1. 代理调用 [isend](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/transport/net.cc#L1318-L1332)。返回的请求指针有效，才将发送侧 `transmitted` 从 12 改为 14。若后端这次还不能接下请求，代理要继续尝试。
2. 代理在[发送完成检查](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/transport/net.cc#L1334-L1353)中调用 `test`。普通非共享缓冲下，完成后先把相应槽的长度恢复为 $-1$，按顺序推进 `done`，再把相应的 `head` 交还给本地生产方。
3. 假定此前的片均已完成，这次归还后发送端可以观察到累计边界 $40+14=54$。现在发送 GPU 可按窗口条件复用旧槽。远端 GPU 是否已经消费，还没有由此得到证明。

### 2.3　接收完成、对 GPU 可见、GPU 已消费

再回到接收端。为了便于核对，下表只跟踪这一片，假设本任务前 12 步已经完成，暂时没有后续请求抢先推进。

| 刚刚发生的动作 | `posted` | `received` | `transmitted` | `done` | 此时缺少什么 |
|---|---:|---:|---:|---:|---|
| 提交 `irecv` 后获得请求 | 14 | 12 | 12 | 12 | 接收完成 |
| 网络 `test` 确认数据已到 | 14 | 14 | 12 | 12 | 必要的可见性处理与发布 |
| 处理完成并通知 GPU | 14 | 14 | 14 | 12 | GPU 消费和归还 |
| 代理观察到 GPU 的 `head` | 14 | 14 | 14 | 14 | 这一片已收尾，仍可能有后续片 |

[接收完成处理](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/transport/net.cc#L1504-L1538)把实际长度与进度记下来。非空 Simple 数据、GDR 路径和平台的 `needFlush` 条件一起决定是否要进一步处理。具体分支可能走专门的读操作，也可能交给网络插件的 [iflush](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/transport/net.cc#L1542-L1567)。不能给所有接收统一加一次 flush，更不能用一次 CPU 轮询代替平台要求的可见性保证。

[向 GPU 发布](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/transport/net.cc#L1572-L1594)时，如果还有待完成的处理请求，先等它完成，再推进 `transmitted`，更新接收 `tail`。本例是 $80+14=94$。rank 1 的 `WaitRecv` 看到条件满足，才能处理该片。最后 GPU 更新归还进度，代理[检查接收 head](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/transport/net.cc#L1599-L1623)，推进 `done`。

至此可以给两个同名字段下不同注解。发送代理的 `transmitted` 表示有效发送请求已经提交。接收代理的 `transmitted` 对应向接收 GPU 交付的进度。它们不能直接相减来估算网络里的字节数。

用 `python3 trace_nccl.py --progress 12 12 10 8` 复算第二行。以上四个字段来自源码内部状态，常规 INFO 日志并不保证逐片输出。没有抓到这些状态时，表格只能用于设计下一次观察，不能当成设备实测证据。

## 2　从消费流反查事件记录位置

![图 4.2　生产流用 ready 通知通信流，通信流用 reduced 通知消费流，消费流用 consumed 允许下一轮覆写](../figures/04_streams.svg)

[流语义](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/streams.html)允许把本地依赖写成下面的程序。这里采用普通阻塞型通信器、一次独立调用、同一设备上的三条显式流。`CHECK_CUDA` 和 `CHECK_NCCL` 表示检查状态，失败时停止本路径并走错误处理。设备缓冲、流和事件已创建，生产和消费函数只表示调用位置。

```cpp
produce(P, producer);
CHECK_CUDA(cudaEventRecord(ready, producer));
CHECK_CUDA(cudaStreamWaitEvent(commStream, ready, 0));
CHECK_NCCL(ncclAllReduce(P, P, 8, ncclFloat32, ncclSum, comm, commStream));
CHECK_CUDA(cudaEventRecord(reduced, commStream));
CHECK_CUDA(cudaStreamWaitEvent(consumer, reduced, 0));
consume(P, consumer);
CHECK_CUDA(cudaEventRecord(consumed, consumer));
CHECK_CUDA(cudaStreamWaitEvent(producer, consumed, 0));
produce_next(P, producer);
```

### 错误程序里，事件确实可能成功

```cpp
ncclGroupStart();
ncclAllReduce(P, P, 8, ncclFloat32, ncclSum, comm, commStream);
cudaEventRecord(reduced, commStream);  // 记录太早
ncclGroupEnd();
cudaStreamWaitEvent(consumer, reduced, 0);
consume(P, consumer);
```

沿[组深度](../02_planning.md#enqueue)看，在 `cudaEventRecord` 执行时，通信任务可能只存在于主机规划器里。此时通信流上排好的顺序可能是 `ready → reduced → AllReduce`。事件查询成功，恰好证明它前面的工作完成了，覆盖不到之后才提交的集合通信。应把记录操作移到**最外层组成功完成提交之后**。多卡时还需回到每个事件所属的设备，在各自的通信流上记录。

**非阻塞型通信器。** [这版分组的后台分支](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/group.cc#L707-L744)可以在提交工作仍在进行时返回。按[分组指南](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/groups.html)，若最外层 `ncclGroupEnd` 返回 `ncclInProgress`，检查组内所有相关通信器。下面是控制逻辑，省略具体超时策略。

```text
取最外层 GroupEnd 的返回值
    success       可以开始给各通信流记录结果事件
    in-progress   建立待确认通信器集合
        反复查询每个待确认对象的 ncclCommGetAsyncError(comm, &state)
        查询调用失败                     走错误处理
        查询成功且 state 为 in-progress  保留该对象，继续观察并检查超时
        查询成功且 state 为 success      移出待确认集合
        查询成功但 state 为错误          走错误处理
        集合清空后才给各通信流记录事件
    其他错误      不让消费者使用本次结果
```

查询 API 自己的返回值和它写出的通信器状态是两件事。即使全部变成 success，也只解决了这里等待的提交问题。若应用在等长时间运行的设备工作，还应按异步错误处理规则监视通信器。不要把一次成功查询当成整个网络操作此后都不会出错的证明。

## 3　把假设带到真实服务里

先在应用记录组内序号、张量身份、输入就绪、提交返回、通信后事件与消费起点。跨主机时钟没校准时，先按序号和本地因果关系检查。主机函数用时、流上的设备区间、所有成员完成的跨度、用户观察到的等待各有不同的起止点。

在已有启动命令所在的环境中，可短时间启用以下调试记录。多机要确保相关环境变量传到每个进程，并让输出文件名互不覆盖。

```bash
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,BOOTSTRAP,GRAPH,TUNING,P2P,SHM,NET,PROXY,COLL
export NCCL_DEBUG_FILE=/tmp/nccl.%h.%p.log
```

[调试变量说明](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)中 `%h` 是主机名，`%p` 是进程号。跨容器共享目录时还要注意文件路径与进程号冲突。用临时作业环境或单独的 shell 保持范围清晰。日志能帮助辨认初始化、拓扑和传输，具体版本和编译选项会影响可见细节。逐操作的最终选择、每段代理计数和每条链路带宽可能需要额外跟踪、插桩或设备计数器。高开销调试与稳态计时分开做。

| 第一个不满足的条件 | 下一步要获取的证据 |
|---|---|
| 组内第 17 项只有三个成员出现 | 查缺席者的分支、进程存活、初始化结果与调用顺序 |
| 全部出现，某一端第 17 项对应了另一个张量 | 回到[同形错配](../01_communicator.md#match)，即使没有报错也核对数值 |
| 启动时建好了环，某条操作首次执行才卡住 | 查是否在本次才建立某类连接、哪一对 peer 的哪一方向、用了什么后端 |
| 本地输入齐全，代理进度停住 | 分开发送与接收，按上面的窗口、请求、可见性和归还逐层查 |
| 通信后事件完成，结果偶尔是旧值 | 核实记录在最外层提交之后、等待的是正确代次、所有复用前有消费完成依赖 |
| 正确但速度很低 | 分开冷启动与稳态，固定规模、节点布局与前置负载后再比较通道、协议和网络 |

若要排除上层调度，可用相同进程放置、消息大小、类型与节点数的独立集合通信测试作参照。对 [nccl-tests 的带宽口径](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)，AllReduce 的 `algbw` 以用户数据量除时间，`busbw` 再乘 $2(p-1)/p$。四人例子中系数为 1.5，这个折算无法告诉我们上一章里哪条边实际跨过网卡。稳态参照正常也不能排除真实服务中的通信顺序错误或计算争用。

每个临时调试环境用完后恢复原来的日志配置。先在同一进程内查因果次序，只有时钟已校准才比较跨主机绝对时间。

[回到章末测试](../04_completion.md#review) · [回到 NCCL 专题](../00_README.md)
