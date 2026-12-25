# 04　从一次跨机发送到下游真正读到结果

[上一章　设备协议](./03_protocols.md) · [专题目录](./00_README.md) · 50 分钟 · [系列总目录](../SERIES.md)

[数据与控制](#net) · [一次收发](#proxy) · [进度差](#gaps) · [流与事件](#events) · [分组提交](#groups) · [等待诊断](#diagnosis) · [退出与恢复](#lifecycle) · [综合题](#rewrite)

现在 rank 2 已经把块 1 归约成 `[1010,-2,-99,0]`，并要发给另一台机器的 rank 1。假定同事报告了三条消息。

- rank 2 的发送代理确认本次发送完成。
- rank 1 的接收代理确认网络接收完成。
- rank 1 的消费流已经等到了一个叫 `reduced` 的 CUDA 事件。

这些证据足够保证 rank 1 的下一层读到正确的两个数吗？前两条各自还缺一步甚至几步，第三条要先确认事件记录在哪里。本章把这几个“完成”放回同一段数据的生命周期。

<a id="net"></a>

## 1　跨过网卡，一对 head 和 tail 变成两套

上一章在可直接映射的普通缓冲上推导了生产与消费。现在选定 NCCL v2.28.3-1 的一条常见 NET 路径，使用主机代理、Simple 协议、非共享的协议缓冲，按普通请求检查完成。暂不展开直接注册用户缓冲、网络卸载和其他协议的特例。

先画有效载荷。若两端都能用 GPUDirect RDMA（GDR），网络设备可以访问已建立相应映射与注册的 GPU 内存。

```text
A1 上 rank 2 的 GPU                         B0 上 rank 1 的 GPU
用户矩阵 → 发送协议缓冲 → 网卡 A → 网络 → 网卡 B → 接收协议缓冲 → 用户输出
       局部归约与发送                                     读取与转发
```

再把控制关系单独画一遍。

```text
发送 GPU        发布发送 tail  ──→  发送代理        检查 isend 的完成
               重新获得空间  ←──  推进发送 head              │
                                                            │ 网络请求
接收 GPU        看见接收 tail  ←──  接收代理        irecv、test、必要的可见性处理
               消费后还空间  ──→  观察接收 head
```

发送端 `head` 前移，允许的是本地缓冲复用。接收端 `tail` 前移，允许的是远端 GPU 读新片。二者通过网络请求联系起来，没有一对跨越两台机器的公共计数器。控制图中的竖线也不表示接收请求一定晚于发送，实际常要先准备接收资源。

若某端无法使用 GDR，数据还可能经过主机缓冲。即使有 GDR，图中的设备缓冲也可以属于通信库。直接访问 GPU 内存、直接读写应用输入输出、是否还需主机维持进度，是三个独立问题。参考 [GPUDirect RDMA 的内存访问与顺序说明](https://docs.nvidia.com/cuda/gpudirect-rdma/index.html)。

再读 [ncclProxyProgress](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/proxy.cc#L939-L978) 和 [progressOps](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/proxy.cc#L752-L766)。代理线程反复检查活动工作，调用对应的推进函数。一次检查发现网络请求还不满足条件，可以返回并在以后再次检查。数据由网卡移动时，主机线程若迟迟得不到调度，下一次提交、完成检查或发布也可能推迟。看到 CPU 活跃就断言所有载荷都在 CPU 上复制，同样缺少证据。

<a id="proxy"></a>

## 2　把第 4 次发送的 16 字节跟到底

[rank 2 的发送顺序](./03_protocols.md#primitive)为块 0、3、2、1、0、3。块 1 是该方向第 4 次发送。前三次各推进 4 step，当前块的相对起点为 12。它的第一片有 16 B，第二片为空，两片各推进 2 step。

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

再回到接收端。为了便于核对，下面只画这一片，假设前面的相对 12 步已经完成，暂时没有后续请求抢先推进。

| 刚刚发生的动作 | `posted` | `received` | `transmitted` | `done` | 此时缺少什么 |
|---|---:|---:|---:|---:|---|
| 提交 `irecv` 后获得请求 | 14 | 12 | 12 | 12 | 接收完成 |
| 网络 `test` 确认数据已到 | 14 | 14 | 12 | 12 | 必要的可见性处理与发布 |
| 处理完成并通知 GPU | 14 | 14 | 14 | 12 | GPU 消费和归还 |
| 代理观察到 GPU 的 `head` | 14 | 14 | 14 | 14 | 这一片已收尾，仍可能有后续片 |

[接收完成处理](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/transport/net.cc#L1504-L1538)把实际长度与进度记下来。非空 Simple 数据、GDR 路径和平台的 `needFlush` 条件一起决定是否要进一步处理。具体分支可能走专门的读操作，也可能交给网络插件的 [iflush](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/transport/net.cc#L1542-L1567)。不能给所有接收统一加一次 flush，更不能用一次 CPU 轮询代替平台要求的可见性保证。

[向 GPU 发布](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/transport/net.cc#L1572-L1594)时，如果还有待完成的处理请求，先等它完成，再推进 `transmitted`，更新接收 `tail`。本例是 $80+14=94$。rank 1 的 `WaitRecv` 看到条件满足，才能处理该片。最后 GPU 更新归还进度，代理[检查接收 head](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/transport/net.cc#L1599-L1623)，推进 `done`。

至此可以给两个同名字段下不同注解。发送代理的 `transmitted` 表示有效发送请求已经提交。接收代理的 `transmitted` 对应向接收 GPU 交付的进度。它们不能直接相减来估算网络里的字节数。

<a id="gaps"></a>

## 3　连续三张快照，能把等待缩小到哪一步

只选同一个接收子任务，保持 rank、peer、通道、方向、操作代次和基准不变。普通路径满足

$$
0\le D\le T\le R\le P,
$$

其中 $P,R,T,D$ 分别简写 `posted, received, transmitted, done`。对于固定 `sliceSteps` 为 $d$ 的分支，相邻差除以 $d$ 才是对应的 slice 数。它们仍然不能直接换算成字节，前面的空块就是反例。

| 观察 | $P,R,T,D$ | 等接收确认 | 等交付 GPU | 等归还确认 |
|---|---|---:|---:|---:|
| 甲 | 12，8，8，8 | 2 片 | 0 | 0 |
| 乙 | 12，12，10，8 | 0 | 1 片 | 1 片 |
| 丙 | 12，12，12，8 | 0 | 0 | 2 片 |

这里 $d=2$。若另一条协议每片只占 1 step，第二行的两个差就各为 2 片。原始日志若未附上协议步长，“积压了两片”的判断缺少单位。

- 甲一直不动，查接收请求是否有匹配的发送、远端 GPU 是否已经发布、后端 `test` 的结果与错误状态。代理本身是否在运行也要确认。
- 从甲到乙说明先前挂出的接收已经确认。若停在乙，关注交付前的处理请求和代理调度，同时还有一片尚未确认消费。
- 从乙到丙说明交付在推进。若停在丙，下一条证据应是接收 GPU 在等什么、是否已有 `head` 更新，以及代理有没有看到它。

**反向追一次背压。** rank 1 已经看见来自 2 的块，但它还要转发给 3。如果 $1\to3$ 的发送窗口满，融合原语还可能等出边空间，不能完成入边消费。随后接收代理不能无限提交新请求，上游也会失去发送机会。最后在 rank 2 看到的可能只是“发送一直没完”。这时只检查 $2\to1$ 的网卡，就漏掉了更早的阻塞条件。

用 `python3 trace_nccl.py --progress 12 12 10 8` 复算第二行。以上四个字段来自源码内部状态，常规 INFO 日志并不保证逐片输出。没有抓到这些状态时，表格只能用于设计下一次观察，不能当成设备实测证据。

<a id="events"></a>

## 4　从最后一次设备写出，到下游第一次读取

一片接收完成时，别的片、别的通道、同一流上更早的工作都可能影响应用。回到本地缓冲的三个角色，生产流写入 $P$，通信流用 $P$ 得出 $Y$，消费流读取 $Y$。原地场景令 $Y=P$。

```text
时间向右 →

生产流      写 P ── 记录 ready ── 其他工作 ─────────────────── 等 consumed ── 下一轮覆写
                       ↓                                             ↑
通信流             等 ready ── AllReduce(P,P) ── 记录 reduced         │
                                                      ↓              │
消费流      之前的工作 ───────────────────────── 等 reduced ── 读 P ── 记录 consumed
```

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

从尾向前删一条边试试。

1. 去掉 `consumed`。即便本轮通信与消费严格有序，生产流也可能在消费结束前写入下一轮。原地复用时这类错误常随着预取或流水深度增加才出现。
2. 去掉 `reduced`。通信还在改写部分行，消费流就开始归一化。偶尔读到正确值不能证明建立了依赖。
3. 去掉 `ready`。某个成员在上游计算尚未写完时把旧值送进归约。其他成员即使都正确等到本地结果，得到的也可能是同一个错误答案。

若三个阶段都在同一条流，正常入流后的先后顺序已承担相应依赖。若输入和输出分离，输入 $P$ 在通信结束且其他读者也结束后就可以复用，输出 $Y$ 仍要等消费者。若分配器会把相同空间借给另一个张量，也要将这些流的使用期交给分配器管理。

[CUDA 的事件语义](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__EVENT.html)还有一个细节。记录事件捕获的是记录调用之前已经提交到该流的工作。重录会更新事件关联的状态，已经发出的等待依赖当时捕获的那一代，之后补录不会替旧等待增加工作。对多个同时在途的迭代，可给各缓冲槽单独配置事件，并保证每个等待都在对应记录之后提交。首次记录前的空事件也不能充当将来才会发出的通知。

<a id="groups"></a>

## 5　分组提交会怎样改变这张图

一个线程驱动多卡时，若先对第一张卡发出可能阻塞的调用，再轮到第二张卡，第一张可能一直等第二张进入。另一类例子是[需要并发推进的点对点收发](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/p2p.html)，一组互相依赖的 `ncclSend` 和 `ncclRecv` 要一起交给库。分组解决提交组织问题，也允许把相容的任务合在一起规划。它不会自动修复各成员的逻辑次序。

### 错误程序里，事件确实可能成功

```cpp
ncclGroupStart();
ncclAllReduce(P, P, 8, ncclFloat32, ncclSum, comm, commStream);
cudaEventRecord(reduced, commStream);  // 记录太早
ncclGroupEnd();
cudaStreamWaitEvent(consumer, reduced, 0);
consume(P, consumer);
```

沿[组深度](./02_planning.md#enqueue)看，在 `cudaEventRecord` 执行时，通信任务可能只存在于主机规划器里。此时通信流上排好的顺序可能是 `ready → reduced → AllReduce`。事件查询成功，恰好证明它前面的工作完成了，覆盖不到之后才提交的集合通信。应把记录操作移到**最外层组成功完成提交之后**。多卡时还需回到每个事件所属的设备，在各自的通信流上记录。

| 观察到的主机状态 | 能否据此把依赖事件排到通信之后 | 能否直接在 CPU 读取设备结果 |
|---|---|---|
| 组内一次调用返回成功 | 尚无提交保证 | 不能 |
| 阻塞型独立调用成功，或最外层组成功提交 | 可以在对应流上记录 | 不能 |
| 非阻塞组返回 `ncclInProgress` | 等所有相关通信器完成后台提交 | 不能 |
| 通信后的 CUDA 事件成功完成，且无相关错误 | 已确认本地记录点之前的设备工作完成 | 普通设备内存还需正确的主机拷贝与同步 |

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

**多流进入同一组。** 在[多流分组语义](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/streams.html)下，参与流在组工作前会合，组工作完成后才能各自继续。假设同一设备上流 A 的前置计算还要 7 ms，流 B 的只要 1 ms。若两条流的通信放在同一组，B 也可能被 A 的前置依赖挡到第 7 ms。合并减少的开销要和新引入的等待一起比较。核对多个通信器时也要按[组内发起顺序](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/groups.html)与[线程安全约束](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/threadsafety.html)检查，不能靠不同流名消除跨成员的发起冲突。

<a id="diagnosis"></a>

## 6　内核跑了 9 毫秒，如何找到真正的慢点

先做一个排障练习。假设下表已经用同一个参考时钟对齐，各时间为教学数据，单位 ms。四个 rank 的组、逻辑序号、张量、操作、计数和类型都核对过。

| rank | 本地输入可读 | 通信 kernel 开始 | 通信后事件完成 | 消费者开始 |
|---:|---:|---:|---:|---:|
| 0 | 1.0 | 1.1 | 10.1 | 10.2 |
| 1 | 1.1 | 1.2 | 10.2 | 10.3 |
| 2 | 1.1 | 1.2 | 10.2 | 14.0 |
| 3 | 8.0 | 8.1 | 10.1 | 10.2 |

rank 0 的 kernel 区间长 9 ms，rank 3 却只有 2 ms。若据此把 rank 0 判成最慢网卡，就忽略了它在 1.1 ms 时根本等不到 rank 3 的贡献。先查 rank 3 在 8 ms 之前做什么。看专家负载、数据准备和前置事件，试着固定输入工作量，观察各端通信结束是否一起提前。即使确有晚到，也不能把 8.1 ms 之前的时间全部算成空等，其他片可能已在推进。

还有一处独立问题。rank 2 在 10.2 ms 就有了本地完成事件，直到 14 ms 才进入消费。检查消费流里更早的工作、额外等待和 GPU 资源争用。若把通信本身优化 1 ms，但这个消费者仍被另一条工作挡到 14 ms，端到端路径可能没有缩短。

### 换到真实服务，证据从哪里来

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
| 全部出现，某一端第 17 项对应了另一个张量 | 回到[同形错配](./01_communicator.md#match)，即使没有报错也核对数值 |
| 启动时建好了环，某条操作首次执行才卡住 | 查是否在本次才建立某类连接、哪一对 peer 的哪一方向、用了什么后端 |
| 本地输入齐全，代理进度停住 | 分开发送与接收，按上面的窗口、请求、可见性和归还逐层查 |
| 通信后事件完成，结果偶尔是旧值 | 核实记录在最外层提交之后、等待的是正确代次、所有复用前有消费完成依赖 |
| 正确但速度很低 | 分开冷启动与稳态，固定规模、节点布局与前置负载后再比较通道、协议和网络 |

若要排除上层调度，可用相同进程放置、消息大小、类型与节点数的独立集合通信测试作参照。对 [nccl-tests 的带宽口径](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)，AllReduce 的 `algbw` 以用户数据量除时间，`busbw` 再乘 $2(p-1)/p$。四人例子中系数为 1.5，这个折算无法告诉我们上一章里哪条边实际跨过网卡。稳态参照正常也不能排除真实服务中的通信顺序错误或计算争用。

<a id="lifecycle"></a>

## 7　结束、失败和重新开始各需要什么条件

**正常退出。** 停止发新任务，处理尚在进行的提交，保护所有输入输出直到相应依赖满足。通信器不再使用时，可协调调用 `ncclCommFinalize`，使未完成的通信和网络相关资源收尾。按通信器模式确认收尾完成后，再调用 `ncclCommDestroy` 释放剩余本地资源。单线程管理多张卡时也要按[通信器管理指南](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/communicators.html)组织需要共同推进的收尾调用。对照[固定版头文件](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/nccl.h.in#L180-L195)，能看到 finalize 和最终释放各自的职责。下游还在使用的用户数组不能只根据通信器销毁来判断复用时机。

**设备工作长期无法完成。** 若主机一开始就阻塞在一次永远等不到的流同步上，可能失去观察异步错误的机会。可用 CUDA 事件或流查询检查工作，区分尚未完成和真正的 CUDA 错误，同时检查 `ncclCommGetAsyncError` 的两层返回。超时表明超过了应用等待预算，不能仅凭它把故障归给网络。

**致命通信错误。** 通过独立的控制路径通知仍然存活的成员，停止新提交，隔离本轮结果。按[异步错误与故障处理](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/communicators.html#asynchronous-errors-and-error-handling)协调停止使用受影响的通信器并调用 `ncclCommAbort`。若需要支持在途故障主动中止，应按相应版本的要求使用非阻塞模式，并保证中止时没有其他线程同时在该通信器上执行 NCCL 调用。组内动态错误可能影响整组通信器，要按组处理。不能假定只有最后一项结果失效。

应用若要继续，需要从一致的状态重新选择成员、建立可用通信环境并决定从哪一步重放。原地 AllReduce 可能早已覆盖了部分输入，拿同一块内存再求一次和可能重复累加。重试要能重建原始 $P_r$，同时确认哪些下游副作用已经发生。NCCL 的资源释放本身不会恢复模型或请求状态。

<a id="rewrite"></a>

## 8　综合题　把全归约改成每端只收自己的一行

上游仍是[四张部分矩阵](./01_communicator.md#count)。客户代码把操作包在显式组内，下一层只读自己的一行，下一轮还会覆写完整输入。试着先独立写出 rank 2 的调用、消费指针和三条依赖，再展开答案。

<details>
<summary>从数学关系重新走到本地完成</summary>

第一步，确认按用户 rank 分给下游的是完整、连续的行。每端提供 8 个 FP32，接收 2 个。rank 2 的接收起点为 `base+4`，相对偏移 16 B。调用是 `ncclReduceScatter(base, base+4, 2, ncclFloat32, ncclSum, comm, commStream)`。其余成员用各自的 `base+2*rank`。

第二步，原来成员与设备绑定仍有效时，可以复用通信器及拓扑。更换了集合操作，规划器要重新检查候选、协议与实际通道，必要时建立相应连接。不能假设沿用上次的 Ring。若仍走环，用户分片由 `userRanks` 映射决定，不能把位置 1 当成分片 1。

第三步，生产流记录 `ready`，通信流先等待再参与分组。最外层 `ncclGroupEnd` 提交成功，或非阻塞状态全部处理完毕后，才在各自通信流上记录 `reduced`。rank 2 的消费流等到它后，从 `base+4` 读取 $(1010,-2)$。消费结束记录 `consumed`，下一轮覆写整块输入前要等它。

第四步，逐端验证应得到 $(1111,0)$、$(4321,-2)$、$(1010,-2)$、$(-99,0)$。如果某一端从 `base` 而非自己的接收指针读数，检查一个非零值很可能漏报。若下游又改回每端都要全部行，还要补上 AllGather 或重新选择 AllReduce。

</details>

回看最初的三条消息。发送完成只解除了相应的本地发送约束，网络接收完成后还要检查交付与消费。只有当 `reduced` 记录在正确提交之后，等的是正确一代，数据布局、输入顺序与后续复用也都成立时，消费者才有理由信任这两个数。

[回到专题目录](./00_README.md) · [重做四卡推演](./trace_nccl.py) · [回到集合通信的关键路径](../gpu_collectives/04_topology.md#critical)
