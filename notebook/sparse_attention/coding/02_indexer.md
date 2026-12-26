# 第 2 章配套实验　从四个点积核对到后端的索引宽度

[回到正文](../02_indexer.md) · [专题目录](../00_README.md) · [系列资料表](../../SERIES.md#sources)

先在 `notebook/sparse_attention` 运行最小例子。后半部分用[本地资料表](../../SERIES.md#sources)中的 QSA 目录定位实际函数，无需加载模型即可对照形状。

## 1　检查打分顺序

![图 2.2　块 1 的四个点积为 4、负 9、0、1。逐头截负后它以 5 比 3 胜出，若先求和就变成块 0 胜出](../figures/02_score.svg)

```python
from trace_sparse import DOTS, block_score, select

correct = list(map(block_score, DOTS))
swapped = [max(0, sum(x)) for x in DOTS]
for scores in (correct, swapped):
    print(scores, select(9, scores))
```

正确实现得到 `[3,5]`，读位置 4–8。先相加的版本得到 `[3,0]`，读 0–3 和 8。这里故意省去所有块共有的缩放因子。

## 2　对照一次预填充

`kernel.py` 的 `average_pool_qsa_keys` 收到的分组形状是 $[G,4,1,128]$，沿第二维用 FP32 求均值，再转回输入类型。`normalize_compressed_keys` 给平均后的键做归一化、应用组首位置。查询走 `project_qk` 的查询归一化和旋转分支。融合实现可以合并读写，仍需对照这几个运算的顺序和数值精度。

参考路径把查询、压缩键转成 FP32 计算点积。若共有 $M$ 个查询、$C$ 条打包后的压缩键，`einsum` 从 $[M,4,128]$ 和 $[C,128]$ 得到 $[M,C,4]$，先逐头 ReLU，再沿最后一维求和。最后将本行合法区间以外的分数填为 $-\infty$。这是便于读懂的参考写法，优化内核可以省掉无效列和中间张量。

在 `kernel.py` 查 `qsa_sparse_attention_reference`。它先筛出非负的有效槽，按槽读取主 K、V，把 KV 头与对应的查询头配对，按头做 softmax 和加权求和。参考函数接收的是能直接索引缓存的槽，逻辑位置到槽的映射要由上游保证。这里看的是门控之前的值。

自己检查时先记录 `token_k`，再记录平均后的键及首行坐标。若压缩前后都一致，再比较各头点积与 ReLU 之后的分数。不要拿主路的概率去对索引器的打分。

## 3　看返回值的单位

**拿真实配置跑九行输入，应该全读九行。** 想测第一次竞争，至少要到第 2052 行。想用九行手算，就在教学程序里改成 $k=1$。本地 `_validate_config` 检查整除条件，并限制快速 Top-K 的块名额为 512 或 2048。

再追一次变量名 `topk_indices`。它在不同边界可能指两种东西。

| 返回形式 | 每行宽度 | 需要后续做什么 |
|---|---:|---|
| 完整块编号 | 512 | 按块宽展开，根据查询位置加尾部，或由取数内核一起完成 |
| 已展开的逻辑位置 | $2048+4-1=2051$ | 跳过无效项，按请求映射到可读的槽 |

`select_prefill_tokens` 返回展开后的位置。查 `select_decode_tokens` 的末尾，再到 `qwen_sparse_attn_backend.py` 搜 `_can_defer_block_expansion`。在符合条件的 HiSparse 解码等分支，后端可以先接收块号。后一种表示预留最长尾部，短行中多余的 `-1` 不能参加分母。把 512 个块号当成位置直接 gather，地址可能全在合法范围里，读出的内容却完全错误。

```bash
python3 trace_sparse.py --length 2051 --blocks 512
python3 trace_sparse.py --length 2052 --blocks 512
```

脚本分别输出 2051 和 2048 个有效位置。真实函数若返回固定宽度，另查有效计数和填充值。解码快速分支还可能在合法块数不超过名额时省去打分。此时逐项比较未使用的分数张量没有意义。

[回到章末测试](../02_indexer.md#review) · [下一章　逐行因果边界](../03_causality.md)
