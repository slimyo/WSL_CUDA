# 第 3 章配套实验　从设备原语核对协议步号与字节数

[回到正文](../03_protocols.md) · [专题目录](../00_README.md) · [系列资料表](../../SERIES.md#sources)

在 `notebook/nccl` 执行下面的命令，先把原语次序和该方向实际执行的收发分开记。

```bash
python3 trace_nccl.py --rank 2
python3 trace_nccl.py --check
```

## 1　从环位置找到首发块

块 1 覆盖用户元素 $[4,8)$，也就是第 2、3 行。先到 [runRing](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/device/all_reduce.h#L42-L82) 找到首发块号。设内部位置为 $i$，它先发 $[i-1]_p$。反过来，块 $b$ 最先由位置 $[b+1]_p$ 发出，最后由位置 $b$ 收齐。把 $b=1$ 代入，首发位置为 2，对应用户 rank 1。

![图 3.1　块 1 从 rank 1 出发，在 rank 2 收齐四份贡献，随后把结果传给 1、3、0](../figures/03_route.svg)

换个方向看同一次执行。rank 2 在环上是位置 $i=1$，前驱 0，后继 1。把源码五段控制流在 $p=4$ 下展开。下表中“接收”均来自 0，“发送”均指向 1。

| 本地次序 | 原语 | 块号 | 有效字节 | 对本地用户数组的作用 |
|---:|---|---:|---:|---|
| 0 | `directSend` | 0 | 16 | 读第 0、1 行原始值 |
| 1 | `directRecvReduceDirectSend` | 3 | 0 | 空块 |
| 2 | `directRecvReduceDirectSend` | 2 | 0 | 空块 |
| 3 | `directRecvReduceCopyDirectSend` | 1 | 16 | 加第 2、3 行原始值，写两行结果，继续发送 |
| 4 | `directRecvCopyDirectSend` | 0 | 16 | 写第 0、1 行结果并转发 |
| 5 | `directRecvCopyDirectSend` | 3 | 0 | 空块 |
| 6 | `directRecv` | 2 | 0 | 空块 |

原语调用 7 次，但发送 6 次，接收也 6 次。首项只发，末项只收，夹在中间的 5 项既收又发。对 $p\ge2$，普通单环每轮有 $1+(p-2)+1+(p-2)+1=2p-1$ 次这样的本地调用。表中序号只表示本地顺序。例如 rank 0 在序号 2 发出块 1，rank 2 在序号 3 接收它。

再向下读一层。[Simple 的这两种融合原语](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/device/prims_simple.h#L925-L938)都进入 `genericOp`。普通中继归约将本地 Input 作为源，没有本地 Output 目的。最终归约多了 Output，且上层传入 `postOp=true`。需要最后执行的归约后处理只应在最终值上应用。以求和为例，这个参数不会再给结果额外加一份贡献。名字里的 `direct` 也不能确定走了哪种物理传输，具体指针稍后再看。

## 2　把主机预计的 24 步与设备对齐

[AllReduce 的 Simple 特化](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/device/all_reduce.h#L232-L238)把[两个常量](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/include/collectives.h#L15-L18)传给 [ProtoSimple](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/device/primitives.h#L17-L31)。代入该版本 [NCCL_STEPS 的值](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/include/device.h#L20-L27)。

| 名称 | 主例数值 | 意义 |
|---|---:|---|
| `NCCL_STEPS` | 8 | 普通环形协议缓冲的 step 容量 |
| `ALLREDUCE_CHUNKSTEPS` | 4 | 一次块传递占用的逻辑步长 |
| `ALLREDUCE_SLICESTEPS` | 2 | 一次 slice 推进的 step 数 |
| `SlicePerChunk` | $4/2=2$ | 一次原语要处理的 slice 数 |

对默认的 4 MiB Simple 缓冲，名义上 1 step 可覆盖 512 KiB，2 step 可覆盖 1 MiB。这只给出容量。有效载荷还取决于当前原语的 `nelem` 和实际分片。下面用[普通 Simple 循环](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/device/prims_simple.h#L185-L240)算一次真实的分段边界。

[构造函数](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/device/prims_simple.h#L587-L598)中普通 `stepSize` 用元素计，FP32 下为 $4\times 2^{20}/8/4=131072$。令 $n$ 是本次有效元素数，$S$ 是每块的 slice 数，$d$ 是每个 slice 的步长。此例中预选的单段元素数为

$$
u=\max\left(16\left\lceil\frac{n}{16S}\right\rceil,
\left\lfloor\frac{\mathrm{stepSize}\cdot d}{32}\right\rfloor\right).
$$

每段实际再取不超过剩余项数的部分。取 $S=2,d=2$，第二项为 8192。对不同块试算。

| 本次 $n$ | 预选 $u$ | 第一个 slice 的有效项 | 第二个 slice 的有效项 | 该方向推进 |
|---:|---:|---:|---:|---:|
| 524288 | 262144 | 262144 | 262144 | 4 step |
| 12000 | 8192 | 8192 | 3808 | 4 step |
| 4 | 8192 | 4 | 0 | 4 step |
| 0 | 8192 | 0 | 0 | 4 step |

最后两行很容易漏读。工作线程先处理非空片，已经没有数据时进入[剩余 slice 的循环](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/device/prims_simple.h#L293-L318)，等待、线程协调和发布仍会发生。空片不会从用户缓冲读取有效数据。进度走了四步也不能据此推算网络发出了 2 MiB。

在 rank 2 的发出方向，把连接本次起点当成相对零点。头两个 slice 对应块 0，有效字节为 16、0，发布进度从 0 到 2 再到 4。接下来块 3 的两个空片把它推进到 8。块 2 从 8 开始，需要重新使用前面的槽位。现在问题就变成了谁有权重新写这块内存。

把[主机端准备的代理步数](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/enqueue.cc#L2095-L2119)和设备端核对一次。主机对普通 Ring AllReduce 使用每大循环 $2(p-1)$ 次传递。一次大循环、四个成员、每块 4 step，代理预期本方向总进度为 $6\times4=24$ step。设备端六次发送各有两个 slice，每片 2 step，同样是 24。运行 `python3 trace_nccl.py --rank 2`，会看到这 12 片的有效字节。

| 发出的块号 | 0 | 3 | 2 | 1 | 0 | 3 |
|---|---:|---:|---:|---:|---:|---:|
| 两片各有多少字节 | 16, 0 | 0, 0 | 0, 0 | 16, 0 | 16, 0 | 0, 0 |
| 逐片发布后的相对步号 | 2, 4 | 6, 8 | 10, 12 | 14, 16 | 18, 20 | 22, 24 |

如果只保留三个非空 slice 就结束，发送方向只发布到 6，和本次计划预期的 24 无法对齐。这里把空片也计入进度，既解释了前后两端为什么能匹配，也解释了为什么不能拿总步数乘缓冲容量来算有效带宽。

## 3　沿同一个连接观察等待和发布

记归还边界为 $h$，发布边界为 $t$，一片从 $s$ 开始，占 $d$ 步。容量为 8 时，发送者要求 $s+d\le h+8$，接收者要求 $s+d\le t$。

这两条不等式对应 [waitPeer 的同一个循环](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/device/prims_simple.h#L109-L125)。发送角色检查读到的进度加 `NCCL_STEPS`，接收角色只检查进度本身。已有缓存值足以满足条件就不用再读对端，否则重读并检查终止信号。

看 [Simple 的线程角色分配](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/device/prims_simple.h#L607-L627)。在普通一收一发的环形原语中，若参与线程数为 $T$，这一版把等待放到前面的线程，发布放到末尾的线程。把它们代回[接收连接](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/device/prims_simple.h#L495-L510)与[发送连接](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/device/prims_simple.h#L540-L559)。

| 本地角色 | 本例的 `tid` | 对哪条边 | 访问哪个进度 | 对应问题 |
|---|---:|---|---|---|
| `WaitRecv` | 0 | 从前驱进来 | 读接收 `tail` | 数据齐了吗 |
| `WaitSend` | 1 | 向后继出去 | 读发送 `head` | 有空间吗 |
| `PostRecv` | $T-2$ | 从前驱进来 | 写接收 `head` | 我已读完，允许上游复用 |
| `PostSend` | $T-1$ | 向后继出去 | 写发送 `tail` | 我已写完，允许下游读取 |

一位中间成员会同时接触入边和出边。表里同叫 `head` 或 `tail` 的字段来自两条连接。把 rank 2 的入边 `head` 和出边 `tail` 拿来做减法，不能推出任何一个 FIFO 的占用量。

对一个有数据的普通 slice，可以用两次屏障把工作分成三段。

1. **准备地址。** 等待线程确认入边可读、出边可写，安排源和目的指针。`subBarrier` 让工作线程拿到这些地址。
2. **处理数据。** 工作线程读取前驱与本地输入，归约后写到本地输出或出边缓冲。`barrier` 让发布线程等到整片处理完毕。
3. **交接缓冲。** 发布线程归还已读完的入边空间，并按条件发布出边进度。

为什么不能让最后一个线程自己算完就立刻更新 `tail`？假定一段由两个 warp 协作写入，warp 0 写完了前半段，warp 1 的后半段还没写完。若 warp 0 先发布，接收者可能把半新半旧的两部分拼在一起。线程组首先要完成本片的内部协作。

还有第二个问题。即使本线程组知道数据已经写入，另一个设备也必须按正确顺序观察载荷与通知。在 [postPeer](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/device/prims_simple.h#L172-L181) 中，当发送发布角色本次存了数据或使用相应 FIFO 元数据时，先执行系统作用域的 `fence_acq_rel_sys`，然后才写新步号。内核内屏障负责参与线程之间的会合，内存顺序约束负责发布的先后。还需配合正确的地址映射和接收侧访问规则。单独移植一条 fence 或一个 volatile 循环都不足以实现整套协议。

## 4　LL 和 LL128 为什么不能只看满行比例

### LL 每 8 字节数据配两处标志

看 [ncclLLFifoLine](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/include/device.h#L70-L83)，一行 16 字节按四个 32 位字段组织。

![图 3.3　LL 用两个标志保护两段 4 字节数据，LL128 用一个标志保护十五个 8 字节数据字](../figures/03_lines.svg)

[readLL](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/device/prims_ll.h#L89-L101)反复读这一行，两处标志都等于预期轮次才能拼出 64 位数据。试着遮住图中 LL 的右半行。如果 `data1` 和 `flag1` 已更新，第二对仍是上轮的值，只检查 `flag1` 就会拼出一半新、一半旧的数据。标志放在各自数据之后，也和源码注释里对连续到达或写入原子粒度的假设有关。不能把整个 16 字节加载想成跨所有路径的原子快照。

接收端看行内标志不等于发送端可以随意覆盖。[waitSend 与 postRecv](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/device/prims_ll.h#L56-L87)仍然限制发送窗口并归还容量。有限位宽的轮次最终会回绕，所以发送端还有清理剩余标志的条件。只画行内格式会漏掉这一半生命周期。

### LL128 用一组线程协作检查较大的行

[行常量](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/include/device.h#L105-L113)给出每行 16 个 64 位字，15 个数据字、1 个标志字。每行 128 B 可放 120 B 载荷。沿 [加载与重读循环](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/device/prims_ll128.h#L176-L201)看，每次加载一对 64 位字，[每八个线程中的最后一个](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/device/prims_ll128.h#L360-L374)检查相应的标志。如果 warp 中有人发现未就绪，`__any_sync` 会让这些线程继续重读。标志还占了原来可放数据的位置，所以[寄存器装入与重排](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/device/prims_ll128.h#L123-L162)也要配合。

**面试追问。** 发送 120 B 数据，能直接断言 LL 走 240 B、LL128 走 128 B 吗？

先按连续的满行格式算，LL 需要 15 行，共 240 B。LL128 一行恰好装完，128 B。再读该版实际原语，[LL 的长度处理](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/device/prims_ll.h#L225-L235)按行向上取整，还要注意清理分支。[LL128 的普通 GenericOp](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/device/prims_ll128.h#L288-L310)计算发送长度时用的是整个 warp 的 slice。

$$
\begin{aligned}
\mathrm{WireWordPerSlice}&=32\times8=256,\\
\text{表示字节数}&=256\times8=2048,\\
\text{其中有效容量}&=(256-256/16)\times8=1920\ \mathrm{B}.
\end{aligned}
$$

若一次原语只要传 30 个 FP32，按这里的取整仍需一个这样的 slice，传给 `waitSend` 的长度是 2048 B。若有发送 FIFO，[相应长度写入 FIFO](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/device/prims_ll128.h#L58-L70)。这解释了行内比例 $15/16$ 为什么无法单独预测小消息性能。这里也没有测出网卡字节计数，协议内的长度、底层传输请求以及物理链路开销要分别看。

## 5　从 direct 名字继续查实际指针

回到块 1，rank 0 把部分和交给同机的 rank 2。现在知道了 **什么时候读**，还要查 **从哪里读**。第 1 节的原语名带有 `direct`，只说明这种原语允许直接访问。实际指针还会经过 [waitPeer 的地址选择](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/device/prims_simple.h#L122-L166)，那里有连接 FIFO、直接读写和注册缓冲等不同分支。

**P2P 写路径。** 若两端能够映射对方资源，发送端可以写入接收端可见的缓冲，后者再本地读取。不同进程有独立的地址空间，光把 rank 2 的虚拟地址整数发给 rank 0，不能保证 rank 0 的 GPU 有合法映射。连接阶段需处理可跨进程使用的资源和访问权限。

**P2P 读路径。** 读 [p2pSendConnect](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/transport/p2p.cc#L485-L519)。在 Simple 的读模式，发送数据的缓冲可以留在发送端，由接收者读。把动作画成“发布可读地址 → 对端读取 → 归还”就能看到，为何发送者发完通知后还不能覆盖源缓冲。同一文件也有复制引擎分支，不能把所有 P2P 都画成同一段 SM 读写。

**SHM。** 两边也可以借共同可见的主机共享内存交换数据。[shmCanConnect](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/transport/shm.cc#L75-L96)检查是否禁用、拓扑是否倾向网络、主机标识及共享内存设备等。即便两个容器在同一台机器上，也未必共享所需的区域。这条路径要考虑 GPU 访问主机内存的互连与主机带宽。缓冲放在主机上，并不能说明 CPU 逐字节搬运。

[回到章末测试](../03_protocols.md#review) · [下一章　跨机发送与应用完成](../04_completion.md)
