# 第 2 章配套实验　从任务描述定位到 runRing 的下标

[回到正文](../02_planning.md) · [专题目录](../00_README.md) · [系列资料表](../../SERIES.md#sources)

在 `notebook/nccl` 运行。两次都固定为四成员单通道的 Ring + Simple，观察 `末轮起点` 和有效长度。

```bash
python3 trace_nccl.py --count 20
python3 trace_nccl.py --count 2097160
```

20 项得到 `[8,8,4,0]`。第二次第一轮恰好走完 2097152 项，最后 8 项又变成 `[4,4,0,0]`。脚本直接推演设备区间，下面从主机入口查代码如何提供这些参数。

## 1　哪些信息必须保存到最外层组结束

打开 [ncclAllReduce](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/collectives.cc#L107-L118)。入口接收本地地址、计数、类型、求和操作、通信器和流，把它们装进 `ncclInfo`，还附带 AllReduce 的分块参数，然后交给 [ncclEnqueueCheck](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/enqueue.cc#L2603-L2643)。如果在入口找负责向下一张 GPU 写数据的循环，会错过真正做决定的地方。

先看一个组内有 A、B 两项调用的例子。沿图中 A、B 两条路径分别读到 `ncclTaskColl`，再看它们在哪里汇合。

![图 2.1　A、B 分别登记为任务，最外层组结束后可编进同一启动计划，分别准备设备工作和代理工作](../figures/02_enqueue.svg)

[追加普通任务的代码](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/enqueue.cc#L2437-L2477)复制必要字段，并将任务插入规划器。复制的是地址和描述，用户缓冲里的 32 字节没有因此变成一份独立快照。调用结束后抢先覆写原地输入，通信依然可能读错。

### A 和 B 在哪里一起提交

`ncclEnqueueCheck` 自己包了一层内部组。设外部代码先开始一组，再提交 A 和 B，最后结束。跟踪当前主机线程的嵌套深度。

| 动作 | 组深度的变化 | 此时能下什么结论 |
|---|---|---|
| 外层 `ncclGroupStart` | $0\to1$ | 开始接收本组操作 |
| A 的内部开始与结束 | $1\to2\to1$ | A 已登记，外层尚未结束 |
| B 的内部开始与结束 | $1\to2\to1$ | B 也已登记 |
| 外层 `ncclGroupEnd` | $1\to0$ | 到达本组统一处理的边界，仍需检查返回状态 |

源码里[深度减一后仍大于零就先退出](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/group.cc#L646-L673)。没有外层组时，单独一次调用就会走到最外层。到达边界后，主机可以安排这组任务的执行。用户数据何时可读，还要看第 04 章的[流与事件](../04_completion.md#events)。

[准备任务与预连接](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/group.cc#L466-L501)时，运行时连接分支可以根据选出的算法补齐需要的连接。通信器保存可用的拓扑，新任务决定这次要用哪些连接。

## 2　查估时输入与任务权重

令 $p=4$，每个 FP32 长 4 字节。先只看单个任务。沿[收发元素数辅助函数](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/include/enqueue.h#L30-L38)、[调度权重系数](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/enqueue.cc#L74-L81)和 [getAlgoInfo](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/enqueue.cc#L1901-L1918)逐列计算。

| API 请求 | 本地输入 / 输出字节 | 选型用的 `nBytes` | 初始 `trafficBytes` | 单环每端平均发送的有效载荷 |
|---|---:|---:|---:|---:|
| AllReduce，8 个 FP32 | 32 / 32 | 32 | 64 | 48 B |
| ReduceScatter，接收 2 个 FP32 | 32 / 8 | 32 | 32 | 24 B |
| AllGather，发送 2 个 FP32 | 8 / 32 | 32 | 32 | 24 B |

**第一种是候选估时的规模。** `nBytes` 使用较大的收发元素数乘元素字节数。AllReduce 的规模是 $8\times4$。另两个接口的公开计数都是 2，其中较大的一侧要乘 $p$，得到 $2\times4\times4$。若把三个 API 的参数都填 8，实际规模就不再相同。

**第二种用于任务组织。** 这版 `ncclFuncTrafficPerByte` 对 AllReduce 返回 2，对另外两个返回 $p$。它乘的是任务自己的计数与元素大小。AllReduce 得到 $8\times4\times2=64$。还有一个容易误读的细节，普通 AllGather 任务在[这里](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/enqueue.cc#L2451-L2465)把 2 个 FP32 改写为 8 个单字节单位，不需要浮点算术就能复制同一串字节。选择 LL 后[还会调高调度权重](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/enqueue.cc#L397-L406)，不能把这个字段直接交给带宽计数器。

通信器建立时，[拓扑调优模型](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/graph/tuning.cc#L230-L266)准备不同集合、算法和协议的延迟与有效带宽。请求到来后，库才知道要处理多少数据、什么归约、哪些操作一起提交。这两个阶段在 [ncclPrepareTasks](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/enqueue.cc#L331-L405) 中汇合。

它先按函数、设备归约操作和数据类型等组织任务。在同一类中，还会用流量权重是否接近决定哪些任务可以合起来估算。该版本普通路径有一个严格小于首项四倍的比较。合并估算时计数可以相加，选出的配置再写回各任务。A 与 B 仍有各自的指针和结果，绝不能把两个张量的元素彼此相加。比较分组与独立调用的性能时，除了启动次数，选型的输入也可能发生变化。

### 先排除不能用的，再比较时间

[初始化并更新候选代价表](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/enqueue.cc#L1758-L1804)时，支持条件不足的 CollNet 或 NVLS 等组合会被略过。某些运算与类型另有限制。比如此版在数据类型是 FP8 E4M3 或 E5M2 且成员数超过 8 时，对 Ring 候选施加很大的代价惩罚。跳过候选与给它一个很大的代价会产生不同的备选行为。

对留下的组合，用 [ncclTopoGetAlgoTime](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/graph/tuning.cc#L584-L600) 末尾的结构做一次估算。

$$
\widehat T=L\,n_{\rm lat}+\frac{M}{1000 B}.
$$

$M$ 是上面的 `nBytes`，$B$ 为模型中的有效 GB/s，$L$ 用微秒计。1 GB/s 在 1 微秒内移动 1000 字节，所以分母里有 1000。带宽已按候选建模，若在这里再乘一遍环的 $2(p-1)/p$，很可能重复计算。函数还根据消息规模修正部分 Tree 代价，对某些跨节点 Ring + Simple 情况修正延迟。`numPipeOps` 进入两类算法的延迟计数方式也不同。

[普通选择分支](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/enqueue.cc#L1805-L1847)会忽略无效项并比较可用代价，没有合格组合时有明确的错误路径。若加载了调优插件，[插件还可以调整代价或通道上限](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/enqueue.cc#L1916-L1932)。所以源码能说明候选与规则，具体机器的选择需要对应运行记录。

### 算法定了，为什么还要调线程数

看 [Ring 与 Tree 的资源调整](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/enqueue.cc#L1848-L1894)。普通分支在消息量小于 `nc * nt * threadThreshold` 时先尝试减少通道数，再按条件缩小线程数。Simple 还有额外的同步线程，Tree、PAT 等有后续覆盖。拿到 `nMaxChannels` 与 `nWarps`，不能就把它们当成每次启动的网格尺寸。

以一次总共 32 B 的任务为例，假使分给 8 条通道，平均每条只剩一个 float。每条通道仍要装入工作、确定邻居并等待协议进度。仅仅因为通信器拥有 8 条通道就让所有通道同时工作，往往摊不掉这些开销。

## 3　从通道预算到启动掩码

接下来做一个可以按源码逐行核对的分配。假定普通 Ring + Simple，只有这一项任务，计划预算充足，所用类别有三个通道可用，本任务上限也是三条，从空的通道 0 开始。先看 [scheduleCollTasksToPlan 的预算与流量统计](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/enqueue.cc#L502-L547)，再看[单元划分与尾部修正](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/enqueue.cc#L580-L632)。

[正文算例](../02_planning.md#channels)中的三条通道分别拿到 14336、14336、11328 项。核对下面的设备偏移。

对照[设备端 ncclCollCbdPart](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/include/device.h#L308-L341)，令 $c_0,c_1$ 是首尾通道编号。对中间通道 $c$，起点是

$$
o_c=\mathrm{countLo}+(c-c_0-1)\,\mathrm{countMid}.
$$

最后一个通道的起点则加上所有中间通道的份额。代入正文三条通道的元素数，最后一条通道的 `gridOffset` 为 28672。它的下标从这里开始，绝不能再乘通道号。

[启动准备](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/enqueue.cc#L1400-L1469)会在预算内调度任务并完成计划。预算要容纳设备工作描述、批次等信息。大张量可以由一个小描述加循环遍历，许多小张量却各自需要地址与描述。两种情况下要分别核算用户载荷大小与启动参数占用。一个计划可以装多项工作，一组任务也可能分成多个计划。

普通路径还有两条交接。GPU 要读到工作批次，必要的主机代理要拿到本边的协议、步长和循环信息。前者沿 [finishPlan](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/enqueue.cc#L165-L210) 和 [ncclLaunchKernel](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/enqueue.cc#L1548-L1564) 读，后者在[构造代理工作](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/enqueue.cc#L2081-L2126)时再看。

在这里的普通 GPU 启动路径，网格的 x 维大小取计划的 `channelMask` 中置位的个数。假设某个计划置位的是 1、3、4，网格只有 3 个 CTA。设备在 [ncclKernelMain](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/device/common.h#L342-L350) 中数出每一位之前有多少个 1，将 `blockIdx.x` 为 0、1、2 的块对应到通道 1、3、4。不能把块号直接抄成通道号。这个掩码示例是计划层面的映射，与前面的单项连续划分分开看。

设备随后[取批次并分派](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/device/common.h#L376-L399)，能命中特化函数时直接运行，否则查设备函数表，若有下一个批次就继续。相同的 AllReduce 入口可以走向 [Ring 或 Tree 的特化](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/device/all_reduce.h#L232-L248)。

若走树，先找 `tree->up` 和 `tree->down`。叶子向父节点发本地贡献，中间节点合并孩子与自己的值再往上送，根形成最终值，广播沿相反方向展开。[runTreeUpDown](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/device/all_reduce.h#L86-L146)把两个方向分段写出。[runTreeSplit](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/device/all_reduce.h#L149-L215)在非根处分配不同线程承担上下行，根可以用接收、归约、写回、转发的融合原语。树上也有消息分块和流水，不宜把整个过程画成每一层都做一次主机同步。

## 4　手动核对最后一个大循环

现在固定 Ring + Simple，元素为 FP32。取本版[默认 Simple 缓冲大小](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/init.cc#L677-L694) 4 MiB，按[协议常量](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/include/collectives.h#L15-L25)和[普通分块路径](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/enqueue.cc#L2004-L2012)计算名义大小。这里假定没有额外覆盖。

| 单位 | 算式 | 结果 |
|---|---|---:|
| 一个 step 对应的缓冲容量 | $4\ \mathrm{MiB}/8$ | 512 KiB |
| 一个名义 chunk | 4 个 step | 2 MiB |
| 初始 `chunkCount` | $2\ \mathrm{MiB}/4$ | 524288 个 FP32 |
| 一个大循环的 `loopCount` | $p\times524288$ | 2097152 个 FP32 |

实际交给设备的描述里，chunk 大小用协议 grain 编码。[Simple 粒度](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/include/device.h#L308-L321)是 512 字节，本例为 4096 个 grain，每个 grain 128 个 FP32。cell、grain、step 都用到了对齐，所在层次和数值完全不同。

现在读 [runRing 的前半段](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/device/all_reduce.h#L13-L47)。若本轮通道还剩 $R$ 个元素，名义块长为 $C$，则最后一个不满的大循环对块长做如下调整。记 $\operatorname{up}(x,a)=a\lceil x/a\rceil$。

$$
C'=\begin{cases}
C,& R\ge pC,\\
\operatorname{up}(\lceil R/p\rceil,16/\mathrm{sizeof}(T)),& R<pC.
\end{cases}
$$

对块号 $b$，原语收到的元素偏移和**有效**长度是

$$
o=\mathrm{gridOffset}+\mathrm{elemOffset}+bC',
\qquad
n_b=\max(0,\min(C',R-bC')).
$$

其中 `elemOffset` 是大循环在本通道内的起点，按原来的 `loopCount` 前进。源码先算内层 `min`，普通 [Simple 原语收到负数再归零](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/device/prims_simple.h#L185-L198)。空块的算术偏移可能超过用户范围，不能把它画成发生了一次越界读取。

![图 2.4　下标 4 和 5 在 AllReduce 的块 1 中，ReduceScatter 则按用户分片把它们交给 rank 2](../figures/02_tail.svg)

**最后让一条通道恰好越过大循环。** 给它 2097160 项。第 0 轮覆盖 2097152 项，第 1 轮只剩 8 项，再次得到图 2.4 的分块，只需在全部偏移前加 2097152。可以用[脚本](../trace_nccl.py)的 `--count 2097160` 只算区间，无需分配整个用户数组。

把图 2.4 的第一行当成归约分散的结果，会让 rank 2 得到两行，还会有两个环位置拿到空块。怎样才能让每个成员恰好得到一行？真正的 [ReduceScatter 环形内核](https://github.com/NVIDIA/nccl/blob/v2.28.3-1/src/device/reduce_scatter.h#L13-L54) 一开始就使用另一种地址计算。

按[分片地址表](../02_planning.md#scatter)逐项核对 `userRanks`。观察最后写回采用接收指针的相对偏移，避免再加一次用户片段的起点。

[回到章末测试](../02_planning.md#review) · [下一章　块怎样在环上移动](../03_protocols.md)
