# 并行计算与长程推理｜独立专题总目录

**8 个专题，37 章。** 每个专题的 `00_README.md` 是阅读入口。三条路线可以独立学习。

## 选一个起点

- 准备算子或推理框架面试，可按[推理量化的 4.5 小时计划](./quantization/00_README.md)学习，或直接看 [NVFP4](./quantization/04_deployment.md#nvfp4) 与 [draft、MTP 量化](./quantization/04_deployment.md#mtp)。
- 想理解 Qwen4-35B-A3B 的混合架构，从[图像和文字如何走完 40 层](./hybrid_models/01_backbone.md)开始。
- 学过 [Zero to SGLang 中文课程](https://github.com/datawhalechina/zero-to-sglang/blob/main/README_zh.md)，从[一张图怎样进入同一次前向](./inference_runtime/01_image_text.md)开始。已有前缀匹配经验，可以先试[第二轮换图](./inference_runtime/02_reuse.md)。
- 想从计算依赖理解分布式程序，从[工作量与关键路径](./parallelism/01_work_span.md)开始。已经能推导全归约，可以直接读 [NCCL 第 01 章](./nccl/01_communicator.md#count)。

## 路线一　值分散在不同执行者手中

从一条任意规模的矩阵乘出发，先推导谁需要哪些数据，再证明通信正确，最后检查通信库怎样组织执行。

| 进入正文 | 核心问题 | 章 | 分钟 |
|---|---|---:|---:|
| [并行计算与分布式数据布局](./parallelism/00_README.md) | 一份局部张量是完整分片、重复副本还是部分贡献？ | 7 | 180 |
| [GPU 集合通信](./gpu_collectives/00_README.md) | 一行矩阵怎样汇合所有贡献，轮数更少的算法为什么可能更慢？ | 4 | 210 |
| [NCCL 原理与源码](./nccl/00_README.md) | 通信环境如何建立，怎样选算法、推进一段数据并交给下游？ | 4 | 180 |

**串读同一个矩阵乘。** 从[一个点积的求和下标](./parallelism/03_tensor_layout.md)追到[环上的一行](./gpu_collectives/02_ring.md#block)，再看[设备协议的等待条件](./nccl/03_protocols.md#credits)。最后把消费者的要求改成[每端只要自己的完整行](./nccl/04_completion.md#rewrite)，重画提交和复用的依赖。全路线约 9 小时 30 分钟。

## 路线二　图文历史如何参与下一次推理

第一轮把曲线图 A 发给模型，第二轮追加图 B，回答开始时才发现发错了图。关掉进程后再打开，怎样让替换后的 B′ 和原来的 A 共同参与推理？沿一条会话读完模型和引擎，再按需查 KV 与稀疏注意力的推导。

| 进入正文 | 核心问题 | 章 |
|---|---|---:|
| [Qwen4-35B-A3B 混合架构](./hybrid_models/00_README.md) | 一行从视觉编码或词嵌入出发，经过 GDN、QSA、PLE、四路残差与 MoE 后留下什么？ | 3 |
| [图文推理引擎](./inference_runtime/00_README.md) | 怎样处理图片与问题，复用前缀，按需取回历史，取消或重启后继续？ | 4 |
| [KV Cache 的所有权、容量与安全复用](./kv_cache/00_README.md) | 匹配、可读与可接续的边界何时分离？ | 6 |
| [稀疏注意力与 QSA](./sparse_attention/00_README.md) | 哪些位置进入主路分母，怎样区分漏选、未来泄漏和取数错误？ | 4 |

### 为什么第二轮从 107 开始前向，却从 108 开始追加

先读[首轮的末词](./inference_runtime/01_image_text.md)和[第二轮的三轴位置](./inference_runtime/02_reuse.md)。想理解为什么有时必须退得更远，可从 [GDN 的递推](./hybrid_models/02_gdn.md)追到[共同恢复点](./kv_cache/05_recovery.md)，复算另一个长前缀上的 33、95、159 行。

### 一条查询如何读到显存之外的图像行

先看[第四层的两套查询](./hybrid_models/03_qsa.md)，再追[索引打分](./sparse_attention/02_indexer.md#score)与[逐行因果掩码](./sparse_attention/03_causality.md#mask)。用[两行共用一份暂存区](./sparse_attention/04_diagnosis.md#union)的例子检查从逻辑位置到读槽的映射。[引擎第 03 章 HiSparse](./inference_runtime/03_hisparse.md) 从第 2488 块算起，分别跟踪解码换入、预填充的临时映射与回退后的重填。

### 停止后换图，第二天还能接着问吗

从[第二轮的换图边界](./inference_runtime/02_reuse.md)走到[内存回退与磁盘恢复](./inference_runtime/04_recovery.md)，检查哪些输入可以重建，哪些状态必须保留。

## 路线三　从四位权重到一次投机验证

[推理量化专题](./quantization/00_README.md)共 5 章，含实验约 270 分钟。先从[一个专家的权重字节数](./quantization/01_formats.md)算到[点积里的尺度](./quantization/02_math.md)，再用[同一组异常值](./quantization/03_ptq.md)比较四种算法。

部署时先追[FP8 KV 的在线反量化](./quantization/04_deployment.md#kv)，再核对 [Qwen4 专家的四个张量](./quantization/04_deployment.md#checkpoint)。最后从[草稿的接受概率](./quantization/04_deployment.md#accept)推到平均提交速度。用装有 PyTorch 的环境在仓库根目录运行 `python3 notebook/quantization/quant_lab.py`，对照 [CPU 实验与面试复盘](./quantization/05_lab.md)。

## 纸笔之外的推演

NCCL、混合模型、KV Cache、稀疏注意力和图文推理引擎每章都有配套实验。想先动手，可以试着[改变四卡的环顺序](./nccl/coding/01_communicator.md)、[改变九行输入的选块预算](./sparse_attention/coding/01_omission.md)，或[把同一张图的视觉向量分四次写入](./inference_runtime/coding/01_image_text.md)。每份实验开头都有返回正文的链接。

想验证混合模型如何影响缓存复用，先[逐行比较 GDN 的两种算法](./hybrid_models/coding/02_gdn.md)，再[移动快照，重算 33、95 和 159 行](./kv_cache/coding/05_recovery.md)。要判断满池时应该释放什么，可以[枚举有共享页的淘汰方案](./kv_cache/coding/06_retention.md)。

在仓库根目录运行以下命令，仅使用 Python 标准库。

```bash
python3 notebook/gpu_collectives/trace_collectives.py --ranks 6 --block 2
python3 notebook/gpu_collectives/trace_collectives.py --ranks 8 --rank 5
python3 notebook/gpu_collectives/trace_collectives.py --cost
python3 notebook/gpu_collectives/trace_collectives.py --check
python3 notebook/nccl/trace_nccl.py --rank 2
python3 notebook/nccl/trace_nccl.py --check
python3 notebook/sparse_attention/trace_sparse.py --faults
python3 notebook/sparse_attention/trace_sparse.py --check
python3 notebook/series_checks.py
```

[集合通信脚本](./gpu_collectives/trace_collectives.py)逐轮检查单环、二项树、递归倍增与折半收集的来源覆盖，并复算八卡两节点的流量和时间。[NCCL 脚本](./nccl/trace_nccl.py)把环位置换成设备端块号，推演有效载荷与协议进度。[稀疏注意力脚本](./sparse_attention/trace_sparse.py)逐行检查选块和归一化，可复现九行输入的四种故障。[长程推理脚本](./series_checks.py)对照正文的教学输入与独立计算，适合先预测结果再运行。脚本不加载模型，不声称验证真实 GPU 路径、服务性能或恢复可靠性。

<a id="sources"></a>
## 本地资料表与阅读边界

正文包含推导和算例，即使没有本地模型文件也可以独立阅读。通用理论的论文、公开模型卡、框架文档与固定版源码链接放在相应章节。NCCL 源码固定在 [v2.28.3-1](https://github.com/NVIDIA/nccl/tree/v2.28.3-1/src)。图文专题接续 [Zero to SGLang](https://github.com/datawhalechina/zero-to-sglang/blob/main/README_zh.md) 的请求、分页、前缀与分层缓存章节。模型结构以 [Qwen 官方模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B) 和配置为依据。

下列路径对应 2026-12-24 阅读的本地资料。LongHaul 是使用 SGLang 派生模型栈的具体执行器。`longhaul/PROVENANCE.json` 记录上游基线 `fc0c02b2be59cd54d3c06acbe54bc00d60b983bd`，本地的跨组处理、HiSparse 和会话代码还包含项目改动。

```text
配置    /home/hz/remote-projects/hz/.hf-cache/Qwen4-35B-A3B-NVFP4/config.json
项目    /home/hz/remote-projects/hz/LongHaul
运行时  项目/longhaul
模型栈  运行时/vendor/sglang/srt
QSA     模型栈/layers/attention/qsa
```

| 想核对的步骤 | 在哪里核对 | 先找什么 |
|---|---|---|
| 主干与残差 | 模型栈 `models/qwen4_exp.py`、`layers/hyperconnection.py` | `_widen_streams`、`_attn_mix`、`_ffn_combine`、`GatedResidual` |
| PLE 与 GDN | 模型栈 `configs/qwen4_exp.py`、`models/qwen4_exp.py`、`models/qwen3_5.py` 和模型栈上一级的 `kernels/ops/attention/linear/fused_gdn_gating.py` | `short_conv_state_shape`、`Qwen4ExpPLELayer`、`Qwen3_5GatedDeltaNet`、`_gdn_gating_values` |
| 检索与尾环 | QSA 下的 `qsa_indexer.py`、`mqa.py`、`metadata.py`、`kernel.py`，模型栈 `layers/attention/qwen_sparse_attn_backend.py` | `project_qk`、`update_key_state_and_compress`、`torch_qsa_mqa_prefill`、`torch_expand_qsa_block_indices`、`straddle_rope_source` |
| 图像展开与位置 | 运行时 `vl.py`、模型栈 `model_executor/forward_batch_info.py` | `prepare_delta`、`_compute_image_only_mrope_positions`、`_compute_mrope_positions_extend` |
| 嵌入和切片 | 模型栈 `managers/mm_utils.py`、`managers/mm_schedule.py`、`multimodal/cache/identity.py` | `embed_mm_inputs`、`_get_chunked_embedding_by_item`、`resolve_multimodal_item_identity` |
| 分层存储 | 模型栈 `mem_cache/qsa_kv_pool.py`、QSA 下的 `hisparse_tiered.py`、项目 `native_sources/qsa_hisparse_ops.cu` | `QSATokenToKVPool`、`store_prefill_dual`、`swap_decode`、`forward_prefill_fp4_request`、`rehydrate_gpu_hot_zone` |
| 追加与恢复 | 运行时 `worker.py`、`engine.py`、`session_ops.py`、`session_store.py` | `session_append_stream`、`handle_append`、`_capture_mem_ckpt`、`_restore_mem_ckpt`、`publish_staging_dir`、`_validate_restore_payload`、`session_restore` |

正文的行数、容量与传输量为推导或教学算例。实际性能、设备执行顺序和恢复后的回答需另做运行验证。
