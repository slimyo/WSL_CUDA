# 并行计算与长程推理｜独立专题总目录

**10 个专题，65 章。** 可以按问题各读一篇，也可以沿两条路线系统学习。时间包含画图、推导、少量源码阅读和章末自测，不含完整论文、完整仓库和实机实验。每个目录的 `00_README.md` 是正文入口，`PLAN.md` 保留分篇目标和预习题。

## 选一个起点

- 想先看清语言模型的整体结构，从[一段输入怎样变成下一词分数](./hybrid_models/01_decoder.md)开始。架构基础四章约 1 小时，接着用 2 小时 30 分钟研究记忆机制。
- 想从计算依赖理解分布式程序，从[工作量与关键路径](./parallelism/01_work_span.md)开始。已经能推导全归约，可以直接读 [NCCL 第 01 章](./nccl/01_contract.md)。
- 已读完 [Zero to SGLang 中文课程](https://github.com/datawhalechina/zero-to-sglang/tree/main/course-material/ch)，可从[重叠执行](./inference_runtime/02_overlap.md)开始。前一章仅用 10 分钟对齐消费、交付与复用。需要回查时看[课程与进阶问题的对应表](./inference_runtime/PLAN.md)。

## 路线一　值分散在不同执行者手中

从一条任意规模的矩阵乘出发，先推导谁需要哪些数据，再证明通信正确，最后检查通信库怎样组织执行。

| 进入正文 | 核心问题 | 章 | 分钟 |
|---|---|---:|---:|
| [并行计算与分布式数据布局](./parallelism/00_README.md) | 一份局部张量是完整分片、重复副本还是部分贡献？ | 7 | 180 |
| [集合通信的语义、算法与代价](./gpu_collectives/00_README.md) | 各坐标怎样不重不漏地到达目标，网络要付出多少代价？ | 7 | 165 |
| [NCCL 原理与源码](./nccl/00_README.md) | 通信环境如何建立，怎样选算法、推进一段数据并交给下游？ | 7 | 180 |

**串读同一个矩阵乘。** 从[一个点积的求和下标](./parallelism/03_tensor_layout.md)追到[环上的一行](./gpu_collectives/04_ring.md)，再看[设备协议的等待条件](./nccl/05_protocols.md)。最后把消费者的要求改成[每端只要自己的完整行](./nccl/07_completion.md)，重画提交和复用的依赖。全路线约 8 小时 45 分钟。

## 路线二　值来自过去的输入

续写一份很长的图文报告时，上轮可能有一个词已经发给用户，模型却没读过它。早先的图可能换了内容，递归层的旧状态可能已经被覆盖。要解释一次续写，先查下一步真正依赖哪一份历史。

```text
模型架构与更新规则 ──→ 接续所需的状态 ──→ KV 与共同恢复点
                         │                       │
                         └→ 选哪些旧位置 → 怎样取回这些字节
                                                 │
图文内容与位置 ───→ 哪些历史仍有效 ─────────────┤
执行与交接 ───────→ 哪些工作已完成 ─────────────┴→ 提交、撤销与恢复
```

| 进入正文 | 核心问题 | 章 | 分钟 |
|---|---|---:|---:|
| [混合模型的架构与记忆](./hybrid_models/00_README.md) | Transformer、状态空间与门控增量层怎样组合，下一行会读什么？ | 10 | 210 |
| [KV Cache 的所有权、容量与安全复用](./kv_cache/00_README.md) | 匹配、可读与可接续的边界何时分离？ | 6 | 165 |
| [稀疏注意力与 QSA](./sparse_attention/00_README.md) | 漏掉一个块怎样影响输出，怎样保持每行的因果约束？ | 5 | 135 |
| [HiSparse 与分层 KV 存储](./hisparse/00_README.md) | 同一份选择如何在有限空间中得到正确的字节？ | 6 | 165 |
| [推理引擎进阶](./inference_runtime/00_README.md) | 提前提交、排队、背压和跨执行端交接会改变哪些依赖？ | 6 | 150 |
| [多模态推理中的内容、位置与复用](./multimodal_inference/00_README.md) | 追加一张图要增加几行，换图后从哪里重算？ | 5 | 120 |
| [有状态推理的提交、撤销与恢复](./inference_sessions/00_README.md) | 用户按下停止或明天重新打开时，哪一份历史有效？ | 6 | 165 |

共约 18 小时 30 分钟。两条路线合计约 27 小时 15 分钟。若只关心一个具体问题，可以先沿下列三条短路线读，再按需补齐前置章节。

### 为什么同一轮追加会出现 33、95、159 行

先看[末词的消费边界](./kv_cache/01_boundaries.md)，再看[混合层的状态清单](./hybrid_models/09_state_inventory.md)和[共同恢复点](./kv_cache/05_recovery.md)。最后在[执行器对照](./inference_runtime/06_attribution.md)里检查能否把减少的行数换算成用户等待。四章 90 分钟。

### 一个块经过哪些选择与搬运

从[检索键和主 KV](./sparse_attention/03_indexer.md)走到[未满组](./sparse_attention/04_tails.md)，再沿[地址映射](./hisparse/02_addressing.md)分别进入[解码热区](./hisparse/03_decode.md)与[预填充去重](./hisparse/04_prefill.md)。五章 145 分钟。

### 换图后又在第 17 个词取消

对照[两轮位置表](./multimodal_inference/04_incremental.md)和[换图边界](./multimodal_inference/05_replacement.md)，再看[停止时的计数器](./inference_sessions/02_cancellation.md)、[回退表](./inference_sessions/03_rollback.md)和[相同前缀下的验证](./inference_sessions/06_evaluation.md)。五章 135 分钟。

## 纸笔之外的推演

在仓库根目录运行以下命令，仅使用 Python 标准库。

```bash
python3 notebook/gpu_collectives/trace_collectives.py --ranks 6 --block 2
python3 notebook/gpu_collectives/trace_collectives.py --check
python3 notebook/series_checks.py
```

[集合通信脚本](./gpu_collectives/trace_collectives.py)检查环与递归倍增的来源覆盖。[长程推理脚本](./series_checks.py)对照正文的教学输入与独立计算，适合先预测结果再运行。脚本不加载模型，不声称验证真实 GPU 路径、服务性能或恢复可靠性。

<a id="sources"></a>
## 本地资料表与阅读边界

正文包含推导和算例，即使没有本地模型文件也可以独立阅读。通用理论的论文、公开模型卡、框架文档与固定版源码链接放在相应章节。NCCL 源码固定在 [v2.28.3-1](https://github.com/NVIDIA/nccl/tree/v2.28.3-1/src)，调度循环对照 [mini-sglang 9a91cfa](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/scheduler.py)。

涉及本地项目的例子按 2026-12-24 阅读的 LongHaul 派生执行栈与模型配置整理。它们给出一种实现，层数、预算、打包格式、可用内核与失败策略都受版本影响。路径相对于下列根目录，供需要追代码时查找。

```text
配置    /home/hz/remote-projects/hz/.hf-cache/Qwen4-35B-A3B-NVFP4/config.json
运行时  /home/hz/remote-projects/hz/LongHaul/longhaul
模型栈  运行时/vendor/sglang/srt
QSA     模型栈/layers/attention/qsa
```

| 读到的问题 | 在哪里核对 | 先找什么 |
|---|---|---|
| 模型层如何组装 | 配置的 `text_config` 与模型栈 `models/qwen4_exp.py`、`models/qwen3_5.py` | `ALL_DECODER_LAYER_TYPES`、`_has_ple`、`Qwen3_5GatedDeltaNet`、注意力分支 |
| 状态池有哪些不同的形状 | 模型栈 `mem_cache/qsa_kv_pool.py`，运行时 `session_ops.py` | `QSATokenToKVPool`、待凑组环、`_capture_mem_ckpt` |
| 查询怎样找块 | QSA 下的 `qsa_indexer.py`、`mqa.py`、`metadata.py`、`kernel.py` | `project_qk`、`update_key_state_and_compress`、`torch_qsa_mqa_prefill`、`torch_expand_qsa_block_indices` |
| 字节怎样取回 | QSA 下的 `hisparse_tiered.py` | `store_prefill_dual`、`swap_decode`、`forward_prefill_fp4_request`、`rehydrate_gpu_hot_zone` |
| 图文位置 | 运行时 `vl.py` | `prepare_delta`、`_compute_image_only_mrope_positions` |
| 交付、回退与快照 | 运行时 `engine.py`、`session_ops.py`、`session_store.py` | `session_append_stream`、`handle_append`、`_restore_mem_ckpt`、`publish_staging_dir`、`_validate_restore_payload`、`session_restore` |

教学中的队列、交接、故障与耗时算例用来推导必要条件。实际性能、跨进程故障恢复和内容一致性须另以同一输入的运行结果验证。
