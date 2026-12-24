# 本地资料地图｜每篇先看一张图和一段实现

打开一章前，先看它的 OUTLINE。写作时优先查下面的首选文件，遇到需要证据的具体分歧再读补充材料。旧笔记帮助定位概念，当前模型与框架行为以对应配置、源码及同版观测为准。

## 路径约定

以下位置按 hz 的本地 WSL 工作区给出。`N` 是原有笔记，`H` 是 c220 的只读参考挂载。请勿扫描模型权重或在服务器发起实验。

```bash
N="$HOME/code/cpp/notebook"
H="$HOME/remote-projects/hz"
L="$H/LongHaul"
V="$L/longhaul/vendor/sglang/srt"
Q="$V/layers/attention/qsa"
P="$H/agent_tasks/2026-12-20-sglang-final-sprint"
S="$P/sglang_repo/python/sglang/srt"
E="$H/evoengine-prefill/agent_tasks/2026-12-21-evoengine-qwen4-minimal-runtime"
D="$L/agent_tasks/2026-12-22-longhaul-runtime"
```

`N/source_reading` 中的本地 vLLM 和 SGLang 对照版本较早。`S` 表示前序完整服务适配版，`V` 表示 LongHaul 的派生执行栈。引用时写清来自哪一棵树。若 H 暂时离线，继续能写的通用内容，具体实现按未核实处理，不猜数值与行号。

<a id="s01"></a>
## 01　从一个 Decoder 层读到模型配置

- 首看 `N/08_transformer_architecture.md` 的层数据流。对照 `N/11_attention_variants.md` 和 `N/23_moe_inference.md`，只取 KV 表示、专家路由两条线。
- 本地模型字段查 `H/.hf-cache/Qwen4-35B-A3B-NVFP4/config.json` 中的 text_config。查实际组装用 `V/models/qwen4_exp.py` 的 `Qwen4ExpModel`、`Qwen4ExpForConditionalGeneration`。遇到配置名 full_attention_interval 要继续核实实际后端。
- 对照模型只选能确认具体版本的一两个代表。不对整个模型家族下统一结论。

<a id="s02"></a>
## 02　模型层与可变状态

- 在 `V/models/qwen4_exp.py` 对照 `Qwen4ExpLinearDecoderLayer`、`Qwen4ExpAttentionDecoderLayer`、`Qwen4ExpPLELayer`。从层工厂往回读，避免按类名推断该模型所有分支都启用。
- `L/longhaul/session_ops.py` 的 `_capture_mem_ckpt` 与 `_restore_mem_ckpt` 展示运行时要保护的状态。`V/mem_cache/qsa_kv_pool.py` 的 `QSATokenToKVPool` 帮助分清 pending、compressed 和 token KV。
- 查 GDN 的数学直觉时优先找原论文 Gated Delta Networks 的更新规则图。简化标量例应标为教学示意。

<a id="s03"></a>
## 03　从请求走到 Worker

- 先读 `N/09_inference_workload.md`、`N/13_scheduling.md`。想辨别 Graph 的责任，可回看 `N/cuda_graph/07_inference_frameworks_design.md`。
- 完整服务从 `S/managers/scheduler.py` 入手。对照 `E/src/minimal_runner.py` 的 `_minimal_worker_main`，再定位 `L/longhaul/worker.py` 的 `worker_main` 与 `L/longhaul/engine.py` 的 `generate_stream`、`session_append_stream`。
- 可选 `N/source_reading/01_vllm/README.md` 与 `N/source_reading/02_sglang/README.md`。只比较请求、调度、执行、状态四项职责。

<a id="s04"></a>
## 04　把工作分给两张卡

- 首看 `N/16_distributed.md`。本篇应补足原文弱化的 DP、DDP 与推理副本概念。若需引用训练语义，核对 PyTorch DistributedDataParallel 的公开文档，区分分数据的采样器与梯度同步。
- 在 `V/layers/linear.py` 查 `ColumnParallelLinear`、`RowParallelLinear` 与 `QKVParallelLinear`，尤其注意输出是否已在每个 rank 完整可用。补读 `V/distributed/parallel_state.py` 的进程组信息。
- 只在示意例里使用简化列切行切布局，项目实际 MoE 分布需另查配置和调用点。

<a id="s05"></a>
## 05　集合通信与链路

- `V/distributed/communication_op.py` 的 `tensor_model_parallel_all_reduce` 与 `L/longhaul/session_ops.py` 的 `_sync_token_tp2`、`_bcast_flag`、`_all_ok_tp2`。比较数据面和控制面，注意归约可以取 MIN。
- `N/06_roofline_and_flops.md` 用于估算。`N/20_cuda_streams_async.md` 用于分析等待。补读 `P/profile/NOTES.md` 和 `P/gates/G2_1.md` 时核对哪些总线结论已撤回。
- 需要标准定义时查 NVIDIA NCCL User Guide 的集合操作图。拓扑、调用大小和内核区间是不同层次的证据。

<a id="s06"></a>
## 06　页表、复用与内存

- `N/12_kv_cache_management.md`、`N/15_quantization.md`。与 `S/mem_cache/unified_radix_cache.py`、`V/mem_cache/qsa_kv_pool.py` 的 `qsa_bytes_per_token` 对照。
- 从 `L/longhaul/session_ops.py` 的 `pool_snapshot` 查资源所有权。分配页、压缩块和 Prefill chunk 必须分别标单位。
- `L/SCENARIO.md` 给出正常轨迹。`D/results/g4/g4_512k_D_T0_p2.raw` 的前三个事件可核对 524,288、31、32 三次输入如何形成案例。

<a id="s07"></a>
## 07　HiSparse 与 QSA

- 首看 `Q/hisparse_tiered.py`。按 `QSAHiSparseTieredKVManager`、`store_prefill_dual`、`swap_decode`、`forward_prefill_fp4_request`、`rehydrate_gpu_hot_zone` 的职责导航。先辨认显存、主机内存及其有效长度。
- `Q/qsa_indexer.py` 的 `QSAIndexer.project_qk` 和 `straddle_prefix_len` 分支帮助解释跨轮凑齐 4-token 压缩块。参考 `P/kernels/qsa_hisparse_ops.cu` 中 3-Zone 的分类注释，不逐行翻译 CUDA。
- 前序实现与消融查 `P/SGLang-Final/README.md`、`P/SGLang-Final/LIMITATIONS.md`，本项目改动查 `L/longhaul/PROVENANCE.json` 和 D15。标清项目内的层数、B、U、每位置字节和每 rank 单位，防止将其写成所有 HiSparse 实现的常数。

<a id="s08"></a>
## 08　图像位置与换图

- `L/longhaul/vl.py` 的 `_compute_image_only_mrope_positions`、`prepare_delta` 和 `L/longhaul/engine.py` 的 `session_append_stream`。按图像 bytes、特征、全局 offsets、位置偏移量逐个对应。
- `L/benchmark/workload.py` 中的图像构造和 T6 事件，`L/benchmark/reference.py` 的 `clean`。观察相同文本、相同尺寸、更换图片时哪些摘要必须变化。
- 图像展开为 192 个位置只对应已确认的开发素材与处理器。自己画的 2×2 图是坐标演示。

<a id="s09"></a>
## 09　取消、恢复和证据

- `L/longhaul/session_ops.py` 的 `handle_append`、`_restore_mem_ckpt`、`_validate_restore_payload`，`L/longhaul/session_store.py` 的 `publish_staging_dir`、`validate_snapshot_dir`，以及 `L/longhaul/engine.py` 的 `session_restore`。
- `D/EVALUATION.md` 负责统计口径。`D/DECISIONS.md` 优先读 D15、D17、D23 的决定与代价。`D/reviews/g4r1/independent.json` 中 historical_content 可用于讲解内容探针前缀错位。旧版六探针的命中不支持同前缀等价。
- 仅讲开发期的机制与失败边界。不要打开、枚举或生成 G5 留出及运行目录，不把教学任务变成对工作 Agent 的阶段验收。
