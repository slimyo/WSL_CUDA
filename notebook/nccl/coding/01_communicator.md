# 第 1 章配套实验　从原地指针查到通道邻居

[回到正文](../01_communicator.md) · [专题目录](../00_README.md) · [系列资料表](../../SERIES.md#sources)

从 `notebook/nccl` 运行以下两次推演。只比较输出第一行的 `index`、`prev`、`next`、`userRanks`，再看第二行给出的接收偏移。脚本只依赖 Python 3，下面的 C++ 是接口片段。

```bash
python3 trace_nccl.py --rank 2
python3 trace_nccl.py --ring 0,1,2,3 --rank 2
```

第一次的内部位置是 1，第二次是 2。两次均应看到 `+16 B`。用这组差异检查下面三个位置。

## 1　沿调用参数查本地地址

两台机器各有两张 GPU。每个进程驱动一张卡，算出一张 $4\times2$ 的部分和矩阵，再执行同一行代码。

```cpp
ncclAllReduce(P, P, 8, ncclFloat32, ncclSum, comm, stream);
```

各进程的 `P` 都是本地地址。调用里没有指定对端，也没指定网卡。NCCL 怎样把四次调用配成一次求和？先看 rank 2 想读的两个数，再看 `comm` 如何把这张卡和其余三张卡联系起来。

令 $n$ 为每个用户分片的元素数。比较[固定版本头文件](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/nccl.h.in#L394-L437)和[原地操作约定](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/inplace.html)，假定 `base` 是 `float*`。

| 操作 | 每端发送缓冲范围 | 每端接收缓冲范围 | 本例的计数 | 合法原地关系 |
|---|---:|---:|---|---|
| AllReduce | $pn$ | $pn$ | `count=8` | 两个起点都是 `base` |
| ReduceScatter | $pn$ | $n$ | `recvcount=2` | 发送从 `base` 开始，接收从 `base+r*n` 开始 |
| AllGather | $n$ | $pn$ | `sendcount=2` | 发送从 `base+r*n` 开始，接收从 `base` 开始 |

这里 $p=4,n=2$。rank 2 的原地 ReduceScatter 输出起点为 `base+4`，即加 16 字节。输入仍是 8 个元素，前两行和最后一行还要送给其他成员参与归约。若把 AllReduce 的 8 简单改成 2，四个进程得到的只会是第 0 行的和。若把 ReduceScatter 的输出一律指向 `base`，除 rank 0 外都违背了原地约定。

可以把下列三行当成两种实现。上面一行单独做一次。下面两行从相同的初始输入重新开始，假定阻塞型通信器、同一 CUDA 流、独立调用都成功提交。示例省去错误检查。

```cpp
ncclAllReduce(base, base, 8, ncclFloat32, ncclSum, comm, stream);

// 恢复到原始 P_r 后，另一种写法
ncclReduceScatter(base, base + 2*r, 2, ncclFloat32, ncclSum, comm, stream);
ncclAllGather(base + 2*r, base, 2, ncclFloat32, comm, stream);
```

只要各端要的是完整结果，后两行在数学上等价于第一行。这并不保证一样的浮点相加顺序、一样的分块，也不保证同样的启动代价。若各端只要一行，第二种写法可以在第一步后结束。此时只承诺那一段有效，其他位置不能当作完整输出。

## 2　从共同标识开始核对成员

[正文的设备表](../01_communicator.md#bootstrap)中，rank 2 在主机 A 的第二张卡上。先核对进程可见的设备列表，再执行初始化。

本例使用一个共同标识。作业启动器、MPI 或框架协调服务已经有一条控制通道。让一位成员生成 `ncclUniqueId`，把完整的不透明字节分发给所有成员。下面的 `broadcast_bytes` 表示环境提供的带外操作。

```cpp
ncclUniqueId id;
if (rank == 0) ncclGetUniqueId(&id);
broadcast_bytes(&id, sizeof(id), 0);
cudaSetDevice(localDevice);
ncclComm_t comm;
ncclCommInitRank(&comm, nranks, id, rank);
```

全体使用相同的标识和成员数，各自提供唯一 rank。标识要按完整的二进制对象传递，不能用 `strlen` 决定复制量。每个进程都生成一份则缺少共同的会合入口。若一个线程依次驱动多张设备，第一项初始化可能等待后面的成员进入。此时应按[分组初始化的约定](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/groups.html)把本线程负责的初始化放在一组内，逐次设置正确的本地设备，结束这组后再提交通信。不要将初始化调用同通信调用混在一个组里。

[bootstrapGetUniqueId](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/bootstrap.cc#L399-L417)和 [bootstrapInit](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/bootstrap.cc#L617-L749)展示了这版的会合方式。各 rank 准备可联系的地址或句柄，上报自己的身份与联络信息，通过引导端获知后继，再建立朝向后继的发送连接和来自前驱的接收连接。这样，各成员就能先沿环交换控制信息。多标识初始化、网络接口与套接字路径还有其他分支，应用不该自己解析标识来猜数据通路。

在 $0\to1\to2\to3\to0$ 的引导环上，每位成员开始只有自己的记录。第 $i$ 次交换从零起算，rank $r$ 发出记录 $[r-i]_p$，收到记录 $[r-i-1]_p$，方括号表示模 $p$。从 rank 2 的视角跟一次。

| 交换 | 向 3 发送谁的记录 | 从 1 收到谁的记录 | 本地已知 |
|---:|---:|---:|---|
| 初始 | — | — | 2 |
| 0 | 2 | 1 | 2、1 |
| 1 | 1 | 0 | 2、1、0 |
| 2 | 0 | 3 | 2、1、0、3 |

这一轮可以发出的正是上一轮收到的。每轮多得到一条新记录，$p-1$ 轮后列表齐全。对照 [ringAllInfo](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/bootstrap.cc#L554-L585) 与 [bootstrapAllGather 的实现](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/bootstrap.cc#L985-L1054)。现在可以解释源码里反复出现 AllGather 却没有循环依赖的原因。早期依赖已经连通的控制路径，尚无需为模型张量选定设备端协议。

按时间再看三次不同用途的信息交换。

1. **谁能联系谁。** 引导阶段交换后续点对点控制、代理等联络信息。主机能够联系引导根，不保证其余端口和双向路径都通。
2. **谁在哪张卡上。** [初始化中的 peerInfo](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/init.cc#L784-L820) 帮助区分进程、主机和设备，包含重复设备检查。假如 A0 被两个成员绑定，先修成员表，换 Ring 或 Tree 解决不了。
3. **可供连接的局部结构。** 各端得到拓扑并执行候选搜索后，[预排并交换局部图信息](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/init.cc#L977-L1011)。不同节点再协调通道、入口和出口，[拼成全组的环和树](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/graph/connect.cc#L374-L441)。这一步依赖下一节的搜索结果。

这里的“已知成员”只说明控制信息已经足够。用于模型张量的数据连接还有自己的建立时机。

## 3　从拓扑搜索到实际传输

从硬件连通到选定这条环，源码里还有三步。

**物理资源与可达路径。** [初始化的系统构造](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/init.cc#L883-L898)要发现资源、计算路径、裁剪并重新计算。[路径检查](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/graph/paths.cc#L622-L738)进一步考虑 GPU 间 P2P 可行性、网卡位置和 GDR 等条件。经过一个 PCIe 交换机是物理关系，能否映射对端内存则还受平台和系统配置限制。GPU 到网卡和网卡到 GPU 的方向也要分别判断。

**在图上试着安排邻居。** [ncclTopoFollowPath](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/graph/search.cc#L120-L167)和[递归试探后的归还](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/graph/search.cc#L335-L347)展示了搜索中的资源约束。假想两条局部路径共用一段 30 GB/s 的上行，每条候选需要 18 GB/s。第一条试放后只剩 12，第二条不能照原样再放。回溯时还回 18，就能尝试另一条边或不同目标带宽。扣减发生在搜索模型里，没有向交换机真的预留带宽。

**比较并拼接完整结构。** [ncclTopoCompareGraphs](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/graph/search.cc#L419-L438) 的普通比较分支先看最小通道约束，再比较 `nChannels * bwIntra`，在模式和跨网卡条件等相同时还会比较跳数。NVLS 有自己的分支。搜索受候选顺序、条件与预算限制。随后 [connectRings 与 connectTrees](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/graph/connect.cc#L94-L166)把各个节点的局部结构连起来。第二条教学环里，A 的入口是 0、出口是 2，B 的入口是 1、出口是 3，把两个出口分别连到下一台的入口就闭合了。树需要确定父子，不能把同一组前后继直接改名。

本次先用[图 1.2 右侧的环](../01_communicator.md#topology)做推演。实际运行时，库会依据硬件、消息与配置选择方案。先看 [setupChannel](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/init.cc#L659-L674) 和 [ncclRing](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/include/device.h#L168-L179)。

![图 1.3　从 rank 0 数起，rank 2 在位置 1。从 rank 2 看，userRanks 依次为 2、1、3、0](../figures/01_rotation.svg)

把两组脚本输出分别代入[正文的环映射公式](../01_communicator.md#ring)。核对 `prev` 等于本地列表最后一个成员，`next` 等于下标 1 的成员。

一个通道有自己的环、树和对端连接信息，可并行处理分到的元素区间。对照 [ncclDevChannel](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/include/device.h#L384-L405)和 [selectTransport](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/transport.cc#L14-L42)。后者用通道号、peer、发送或接收方向以及连接下标找到连接器，逐一检查候选传输能否连接，再为可行者准备资源。两件事要分开记录。

最后查[运行时连接开关](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/init.cc#L1224-L1245)。这版会把 `cuMemSupport` 和运行时连接参数合起来判断。某一路径先设置通道信息，按需再做连接，另一路径初始化时直接连接环与树。所以观察启动时至少要留下三个时间，通信器初始化、某类操作的首次运行、同样形状的稳态运行。只有第一次慢时，先查延后建立的连接、内核加载与其他一次性工作。

### 合上源码，给三个现象找下一条证据

1. 所有进程都拿到了唯一标识，仍卡在初始化。查它们拿到的是否同一份字节，各 rank 是否都进入初始化，单线程管理多卡时是否正确分组，再核对主机和设备表。
2. 环日志里 rank 2 的后继是 1，用户分片顺序是否变了？后继只改变工作怎样走，用户分片仍按 rank 定位。用图 1.3 从 rank 2 重画本地次序。
3. 控制信息交换正常，第一次 AllReduce 失败。检查是否已有本次所需的数据连接，哪条边走哪种后端，以及各端是否提交同一项操作。引导环连通只证明了那条控制路径。

[回到章末测试](../01_communicator.md#review) · [下一章　一次调用怎样分给 GPU](../02_planning.md)
