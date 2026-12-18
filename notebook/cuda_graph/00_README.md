# CUDA Graph 学习笔记系列

本系列面向 AI infra / 推理优化岗位面试准备，聚焦 **CUDA Graph 的核心原理、约束根源、可复算推演与推理框架工程权衡**。全系列不做实机编译与性能实测，所有代码均为表达逻辑的伪代码，所有定量分析均明确列出假设并标注估算口径。

## 学习目标

读完本系列后，应能独立完成三件事：
1. 用一句话说清每个机制**解决什么问题、代价是什么**（用什么静态约束换来什么性能收益）。
2. **不查资料现场推演**：给定模型层数、`kernel` 数量、单 `kernel` 耗时与 batch size 分布，能估算收益边界、设计 `bucket`、判断能否进 `graph`、算出 `memory pool` 显存占用。
3. 在面试中**讲透因果链**（开销模型 → 录制与回放 → 约束根源 → 框架落地），答上高频追问。

## 系列目录与学习路线

```mermaid
flowchart TD
    P1["01 为什么需要 CUDA Graph\nlaunch 开销模型与收益边界"] --> P2["02 Stream capture 与 replay\nDAG、instantiate 与完整流程"]
    P2 --> P3["03 静态地址与 memory pool\n显存生命周期与多 graph 共享"]
    P2 --> P4["04 动态 shape 处理\nbatch size 分桶与 padding"]
    P2 --> P5["05 Graph 更新与参数修改\n原位写值 vs update vs 重建"]
    P3 --> P6["06 capture 限制与调试\n显性报错 vs 静默错误"]
    P4 --> P7["07 推理框架中的应用\ndecode、piecewise 与启动开销"]
    P5 --> P7
    P6 --> P7
    P7 --> P8["08 面试串讲\n5 分钟完整回答骨架"]
```

| 篇目 | 主题 | 核心问题 |
|---|---|---|
| [01_launch_overhead_and_benefit_boundary.md](./01_launch_overhead_and_benefit_boundary.md) | 为什么需要 CUDA Graph：launch 开销模型与收益边界 | CPU 侧提交开销何时成为瓶颈？`graph` 省了什么、没省什么？ |
| [02_stream_capture_and_replay.md](./02_stream_capture_and_replay.md) | Stream capture 与 replay 的完整流程 | `warmup`、`capture`、`instantiate`、`replay` 各自做什么、何时回本？ |
| [03_static_address_and_memory_pool.md](./03_static_address_and_memory_pool.md) | 静态地址、memory pool 与显存管理 | 为什么必须原地写静态 buffer？多份 `graph` 如何共享 `memory pool`？ |
| [04_dynamic_shape_bucketing_padding.md](./04_dynamic_shape_bucketing_padding.md) | 动态 shape：batch size 分桶与 padding | 如何设计分段 `bucket` 在显存、冷启动与 `padding` 浪费之间权衡？ |
| [05_graph_update_and_param_modification.md](./05_graph_update_and_param_modification.md) | Graph 更新与参数修改（思路） | 改数据、改参数、改拓扑分别走哪条路径？如何把标量间接化？ |
| [06_capture_constraints_errors_debugging.md](./06_capture_constraints_errors_debugging.md) | capture 的限制、常见报错与调试思路 | 哪些操作会显性报错、哪些会静默出错？如何二分定位？ |
| [07_inference_frameworks_design.md](./07_inference_frameworks_design.md) | 推理框架中的设计：decode、piecewise 与启动开销 | 为什么 `decode` 适合而 `prefill` 常拆分？`piecewise graph` 怎么切？ |
| [08_interview_5min_walkthrough.md](./08_interview_5min_walkthrough.md) | 面试串讲：一套 5 分钟完整回答 | 如何在 5 分钟内把原理、推演与框架设计串成高分回答？ |

## 全局心智模型：录制与回放

全系列统一使用**“录制与回放”**比喻：

| 比喻元素 | 对应技术对象 |
|---|---|
| 逐首点歌 | `eager` 模式逐个提交 `kernel` |
| 录制母带 | `stream capture` |
| 录好的母带 | `graph`（描述 `node` 与 `edge` 依赖的 DAG 模板） |
| 压制好的可播放碟片 | `graphExec`（`instantiate` 生成的可执行实例） |
| 按下播放键 | `replay` / `graphLaunch` |
| 带子上写死的抽屉号 | `kernel` 参数里冻结的显存地址指针 |
| 固定原料/成品抽屉 | `static buffer` |
| 专属储物柜 | `memory pool` |
| S/M/L 固定尺码磁带 | `bucket` 与 `padding` |
| 固定伴奏乐段 + 即兴段 | `piecewise graph` |

> 录一次，放多次；地址写死，形状固定；省提交，不省算。
