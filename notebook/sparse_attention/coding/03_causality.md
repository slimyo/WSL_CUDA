# 第 3 章配套实验　多请求列号与跨轮原键的两组对照

[回到正文](../03_causality.md) · [专题目录](../00_README.md) · [系列资料表](../../SERIES.md#sources)

在 `notebook/sparse_attention` 运行这两组实验。第一组保持请求不变，换分数表的布局。第二组保持输入顺序不变，换调用边界。

## 1　把本地块号换算一遍

![图 3.2　甲占整批列 0 到 2，乙占列 3 和 4。对乙的第七行，只有整批列 3 合法，换回本地编号得到块 0](../figures/03_packed.svg)

```python
from trace_sparse import row_range, select

for n in (7, 8, 9):
    lo, hi = row_range([12, 9], 1, n)
    scores = [100, 100, 100, 3, 5]
    print(n, lo, hi, select(n, scores[lo:hi]))
```

故意把甲的三个分数设成 100。乙的三个结果中，块号依次应为 0、1、1。如果出现甲的值，先查区间起点。

### 全表和相对列两条路径

读 `qsa_indexer.py` 的 `select_prefill_tokens`。同一批数据可以用两种形状计算分数。以下以乙第 9 行为例。

| 阶段 | 整批列布局 | 请求相对列布局 |
|---|---|---|
| 一行 logits 的示意 | $[-\infty,-\infty,-\infty,3,5]$ | $[3,5,-\infty]$ |
| 传给 Top-K 的有效范围 | $[3,5)$ | $[0,2)$ |
| 分数 5 在当前数组中的列 | 4 | 1 |
| `qsa_fast_topk` 返回的本地块号 | 1 | 1 |

表里仍略去共同缩放，右侧行宽取最长请求的完整块数 3。`mqa.py` 的 `torch_qsa_mqa_prefill_relative` 可以帮助核对列对应关系。`kernel.py` 的 `qsa_fast_topk` 已经按区间返回相对编号。**读到函数的返回值后再减一次 3，就是重复转换。**

在本地实现中，`metadata.py` 的 `build_qsa_row_ranges` 根据逐行位置计算合法完整块的终点。`kernel.py` 的 `torch_expand_qsa_block_indices` 对展开的完整块检查请求长度，另用查询位置构造尾部，再把无效项稳定地移到后面。一个 12 行请求里的位置 7 能通过请求长度检查。因果性依赖上游传入合法块号，不能把它推给展开函数补救。

## 2　先取旧键再覆盖环槽

```bash
python3 trace_sparse.py --split 6 4
python3 trace_sparse.py --split 7 3
python3 trace_sparse.py --split 7 1 2
```

三次合起来都应得到完整组 0–3 和 4–7，最后留下 8、9。脚本只推演原键来源，下面要核对哪一步保护了旧坐标。

### 顺着本地实现核对四次读写

1. 在 `mem_cache/qsa_kv_pool.py` 看 `qsa_pending_ring_size`。设每请求允许同时处理的最大行参数为 $m_{\max}$，环宽 $R$ 取不小于 $c+\max(m_{\max},1)-1$ 的最小二次幂。图中取 $c=4,m_{\max}=1$。请求槽 $u$ 的行 $j$ 对应 $uR+(j\bmod R)$。这里的参数不能直接换成这次预填充的总行数。
2. 在 `qwen_sparse_attn_backend.py` 查 `straddle_prefix_len`。本地分支检查单请求、非 decode-like、能取得主机长度、正前缀未四对齐等条件。在各层写入新尾部之前，保存共享位置环的快照 `straddle_rope_source`。否则较早一层写入的新坐标，可能被后面一层当成旧组首坐标。
3. 在 `qsa_indexer.py` 的 `update_key_state_and_compress` 中，令前缀长为 $p$，本次有 $m$ 行。若 $r=p\bmod c>0$，先写 $\min(m,c-r)$ 行。够一组时，读取本层原键与快照里的首行坐标，平均、归一化、旋转，再存压缩键。还不够时，保留已有的待凑组。
4. 本批内部完整的后续组可以直接从打包的输入取四条原键。`metadata.py` 的 `build_pending_ring_slots` 仅让末尾未满组进入本请求的环，其他位置用预留的无效区接收写入。图中的错误顺序用于解释风险，不能由图推断具体运行已发生覆盖。

## 3　从一次错误的候选范围反推

在 `trace_sparse.py` 的 `check_probes` 里，保持前七行不变，把块 1 的分数从 2 改到 5。故意用第八行的候选再给第七行补尾，即使删掉未来下标，结果仍从 3 变成 5。改回 `select(7, ...)` 后，两次都应选择块 0。

[回到章末测试](../03_causality.md#review) · [下一章　逐行排障](../04_diagnosis.md)
