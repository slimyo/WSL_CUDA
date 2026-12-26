# 稀疏注意力与 QSA｜追踪一个查询实际读取的历史

[系列总目录](../SERIES.md) · [上接 Qwen4 的第四层](../hybrid_models/03_qsa.md) · [从第一章开始](./01_omission.md) · 4 章，约 135 分钟，含手算与实验

一份报告有几十万行，模型要回答的问题却可能只和图中几行有关。怎样先找到这些行？如果选错了一块，输出会差多少？如果一次送入多个问题，又怎样保证每个查询只用自己当时能看到的历史？

<a id="example"></a>

## 先用九行把整条路径走完

设最后一行是当前查询，位置从 0 开始编号。每四行组成一个检索块。为了让选择发生在纸上，先把完整块名额缩到一个。下图中蓝色表示主路概率，绿色表示入选完整块，橙色表示还没凑齐四行的尾部。

![图 0　可见九行，两个完整块竞争一个名额，块 1 胜出，主注意力另补位置 8，最后在五个位置上归一化](./figures/00_overview.svg)

- **从上往下读。** 0–3 和 4–7 两块分别得到 3 分和 5 分，后者入选。位置 8 没有完整块分数，直接补入。主路拿到 `[4,5,6,7,8]`。
- **从下往上查。** 若主路各分数都为零、值等于位置，结果应为 $30/5=6$。若程序给出 $30/9$，先查分母。若是 $14/5$，先查是否错误地选择了前四行。

这里使用合成的点积与值。**本地 Qwen4-35B-A3B 配置的实际名额是 512 个完整块。** 每块 4 行，末尾另补 0–3 行。实际输入只有九行时，两块都会入选。首次需要舍弃一个完整块是在第 2052 行。

## 按问题读四章

每章先跟一遍例子，再用节末自查和章末五道题检验理解。展开答案前，试着在纸上重画关键一步。配套实验可单独打开。

| 章节 | 按图复习 | 读完后动手验证 | 代码与实验 | 分钟 |
|---|---|---|---|---:|
| [01　少读四行，为什么答案从 4 变成 6](./01_omission.md) | [概率与误差](./01_omission.md#mass) · [窗口与选块](./01_omission.md#patterns) · [对齐代价](./01_omission.md#width) | 重算分母，解释保留更多概率却偏差更大的例子 | [在线合并](./coding/01_omission.md) | 30 |
| [02　QSA 如何为一个问题选出历史块](./02_indexer.md) | [两路投影](./02_indexer.md#paths) · [截负顺序](./02_indexer.md#score) · [算量交点](./02_indexer.md#cost) | 算出 3 分与 5 分，解释 512、2048、2051 三种宽度 | [评分顺序](./coding/02_indexer.md) | 40 |
| [03　同一批输入里，每一行能看到哪一块](./03_causality.md) | [逐行掩码](./03_causality.md#mask) · [相对列号](./03_causality.md#packed) · [跨轮原键](./03_causality.md#ring) | 复算第 7–9 行，构造一次只遮最终下标仍会泄漏的反例 | [分组切分](./coding/03_causality.md) | 35 |
| [04　答案错了，先查检索还是取数](./04_diagnosis.md) | [故障对照](./04_diagnosis.md#faults) · [选择间隔](./04_diagnosis.md#margin) · [搬运并集](./04_diagnosis.md#union) | 分别注入四个错误，固定选择后追踪到主 KV | [故障注入](./coding/04_diagnosis.md) | 30 |

## 用同一个脚本换三个条件

在 `notebook/sparse_attention` 目录下运行[逐行推演](./trace_sparse.py)，只需 Python 3 标准库。

```bash
python3 trace_sparse.py
python3 trace_sparse.py --length 9 --blocks 2
python3 trace_sparse.py --length 2052 --blocks 512
python3 trace_sparse.py --split 7 3
python3 trace_sparse.py --faults
python3 trace_sparse.py --check
```

先换块名额，看哪几行重新进入分母。再换可见长度，找出真实预算的第一次竞争。最后把输入切成 7 行和 3 行，检查上一轮留下的原键在什么时候被消费。脚本用块号生成可复算的分数，按较小块号处理并列。它检查分组、选择、掩码和归一化，不运行模型或测量 GPU 性能。

## 源码从哪里进入

模型与引擎的本地路径见[系列资料表](../SERIES.md#sources)。下表把行级问题对应到本地 LongHaul 的 QSA 实现，阅读时可从参考函数开始，再看快速分支。

| 要核对的量 | 文件 | 先读哪个函数 |
|---|---|---|
| 逐行投影和按组压缩的顺序 | `qsa_indexer.py`、`kernel.py` | `project_qk`、`average_pool_qsa_keys`、`normalize_compressed_keys` |
| 压缩键拼接后每行能看哪些列 | `metadata.py`、`mqa.py` | `build_qsa_row_ranges`、`torch_qsa_mqa_prefill`、`torch_qsa_mqa_prefill_relative` |
| 位置如何排到各主头 | `kernel.py` | `qsa_fast_topk`、`torch_expand_qsa_block_indices`、`qsa_sparse_attention_reference` |
| 能否延后展开，原键和组首坐标怎样跨轮保留 | `qwen_sparse_attn_backend.py`、`qsa_indexer.py`、`qsa_kv_pool.py` | `_can_defer_block_expansion`、`update_key_state_and_compress`、`qsa_pending_ring_size` |

本专题先固定一份可用的历史，推导每行的读取列表。要确认哪些状态可以随前缀恢复，读 [KV Cache 的共同恢复点](../kv_cache/05_recovery.md)。要把选中的块从主机取回显存，读[图文推理引擎的 HiSparse 章节](../inference_runtime/03_hisparse.md)。
