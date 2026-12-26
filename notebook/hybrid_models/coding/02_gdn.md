# 第 2 章配套实验　逐行递推和三角求解能否在每一行对齐

[回到正文](../02_gdn.md) · [专题目录](../00_README.md) · [系列资料表](../../SERIES.md#sources)

在 `notebook` 目录分别执行下面两段。它们复用 [series_checks.py](../../series_checks.py) 中的两个独立函数，使用标准库即可。每个函数只处理一个值通道，可以用不同行的初始状态和目标值拼出完整矩阵。

## 1　先对齐一个二维矩阵

```python
from series_checks import recurrence, triangular, dot

rows = []
for initial, target in [([4, 0], 6), ([0, 2], 4)]:
    args = initial, [[1, 0]], [target], [0.5], [0.5]
    left, right = recurrence(*args), triangular(*args)
    assert left == right
    rows.append(left[0])
print(rows)
for query in ([1, 0], [0, 1], [0.8, 0.6]):
    print([dot(row, query) for row in rows])
```

先看到 `[[4.0, 0.0], [2.0, 1.0]]`，再看到 `[4, 2]`、`[0, 1]`、`[3.2, 2.2]` 三个读数。把键切换为 `[0, 1]`，第一列只剩衰减，纠错全部进入第二列。若实现中键维和值维颠倒，比较两个基向量的读数通常比只看矩阵形状更容易发现。

## 2　人为漏掉本行读出，对比块末状态

```python
from series_checks import recurrence, triangular

for a in ([0.5, 0.5], [0.5, 0.0], [0.0, 1.0]):
    args = [4], [[1], [1]], [6, 10], a, [0.5, 0.5]
    direct = recurrence(*args)
    block = triangular(*args)
    assert direct == block
    right = [row[0] for row in block]  # 查询均为 1
    wrong = [a[0] * 4, a[1] * right[0]]
    print(a, right, wrong)
    assert right != wrong
```

| 保留率 | 写后正确读出 | 只读到写前 |
|---|---|---|
| 0.5、0.5 | 4、6 | 2、2 |
| 0.5、0 | 4、5 | 2、0 |
| 0、1 | 3、6.5 | 0、3 |

`wrong` 只改变输出，矩阵来自同一次正确计算。只验证块末状态时三组都会通过。保留率为零是人为的边界测试，若用两个前缀乘积相除表示区间衰减，必须考虑分母为零的情况。

```bash
python3 series_checks.py
```

脚本还对键宽 1、2、4 和长度 1–12 的组合逐行比较。这里是 Python 浮点推演，真实低精度内核需另定误差容限。

## 3　把三个门对应到不同算子

- 在模型栈 `models/qwen4_exp.py` 从 `Qwen4ExpLinearDecoderLayer` 追到 `models/qwen3_5.py` 的 `Qwen3_5GatedDeltaNet`。区分 `in_proj_qkvz` 的总宽度和进入卷积的通道数，最后找 `self.norm(core_attn_out, z)` 和输出投影。
- 在模型栈上一级的 `kernels/ops/attention/linear/fused_gdn_gating.py` 查 `_gdn_gating_values`。第一个返回量是对数保留率，第二个才是经 sigmoid 的纠错力度。函数参数中控制 softplus 的 `beta` 和论文里记作 $\beta_t$ 的写门有不同含义。
- 对照 `text_config.mamba_ssm_dtype` 和运行时 `worker.py`。本地配置写 float32，而执行器请求 bfloat16。以最终实际分配的 dtype 和本端值头数核算。若每端 16 个值头，30 层矩阵的 BF16 有效载荷是 15 MiB。

[回到章末测试](../02_gdn.md#review) · [下一章　索引与主注意力](../03_qsa.md)
