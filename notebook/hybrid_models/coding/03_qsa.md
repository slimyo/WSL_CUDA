# 第 3 章配套实验　逐头截负、首次落选与跨层位置环

[回到正文](../03_qsa.md) · [专题目录](../00_README.md) · [系列资料表](../../SERIES.md#sources)

在 `notebook` 目录运行。前两段直接使用[稀疏注意力的 CPU 参考程序](../../sparse_attention/trace_sparse.py)，最后一段只记录槽位。三个实验都可独立执行。

## 1　把检索分和主路分数分开验证

```python
from math import log
from sparse_attention.trace_sparse import block_score, select, attend

dots = [(6, -9, 1, 0), (2, 2, 2, 0)]
scores = list(map(block_score, dots))
wrong = [max(0, sum(d)) for d in dots]
print(scores, wrong)
for ranking in (scores, wrong):
    chosen, indices = select(8, ranking, k=1)
    print(chosen, indices, attend(indices, [0, 0, 0, log(7)] + [0]*4,
                                  [0, 0, 0, 10] + [0]*4))
```

正确检索分省略共同正因子后为 `[7, 6]`，错误顺序得到 `[0, 6]`。正确路径取块 0，主路输出约 7。改错后取块 1，输出为 0。把 `k` 改成 2，两种检索都覆盖全部八行，输出约为 $70/14=5$。这说明短输入的最终输出相同，仍可能掩盖检索器错误。

## 2　让最新的完整块落选

```python
from sparse_attention.trace_sparse import select

for n in (107, 108, 2051, 2052):
    blocks = n // 4
    scores = [-j for j in range(blocks)]
    chosen, indices = select(n, scores, k=512)
    print(n, len(chosen), len(indices), indices[-4:])
    assert len(indices) == 4 * min(blocks, 512) + n % 4
    assert max(indices) < n
```

四行有效位置数应为 107、108、2051、2048。这里让早期块分数更高，最后一行的尾四项是 2044–2047。把评分改为正的 `j`，最后入选的集合会发生变化。此时程序按分数排列块，应用 `max(indices)` 或集合比较来判断最新位置是否存在。

## 3　模拟两个层先后使用同一个位置环

```python
ring = [104, 105, 106, None]
saved = ring.copy()
for layer in [4, 8]:
    print(layer, "live", ring[0], "saved", saved[0])
    assert saved[0] == 104
    ring[112 % 4] = 112
assert ring[0] != saved[0]
```

用组首行号代替三轴坐标的身份。第 4 层读到的两个来源都是 104，第 8 层活动槽已变为 112。将 `saved = ring.copy()` 改为 `saved = ring` 会在第二次断言失败。该实验没有执行旋转，也未复现真实设备故障。

沿以下顺序核对模型栈源码。

1. `layers/attention/qsa/qsa_indexer.py` 的 `project_qk` 产生检索投影。跟进 `update_key_state_and_compress`，区分补齐旧组、当前段完整组与末尾的新未满组。
2. `layers/attention/qwen_sparse_attn_backend.py` 的 `_metadata_from_forward_batch` 在单请求非对齐追加路径准备 `straddle_rope_source`。检查上一步用到旧组首的分支，它应在更新新尾前读到正确的坐标。代码实际的环容量由池配置决定。
3. 在 QSA 目录查 `mqa.py` 的 `torch_qsa_mqa_prefill`、`kernel.py` 的 `torch_expand_qsa_block_indices`。前者负责得分，后者把块展开为行。若位置正确而输出错误，再移到[逐行诊断](../../sparse_attention/04_diagnosis.md)检查主路和实际取数。

[回到章末测试](../03_qsa.md#review) · [转到图文推理引擎](../../inference_runtime/01_image_text.md)
