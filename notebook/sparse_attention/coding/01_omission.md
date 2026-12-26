# 第 1 章配套实验　把选项、分母和分块合并分开验证

[回到正文](../01_omission.md) · [专题目录](../00_README.md) · [系列资料表](../../SERIES.md#sources)

先在 `notebook/sparse_attention` 打开终端。以下代码只使用标准库和同目录的 [trace_sparse.py](../trace_sparse.py)。每段 Python 都可独立执行。

## 1　只换完整块名额

```bash
python3 trace_sparse.py --length 9 --blocks 1
python3 trace_sparse.py --length 9 --blocks 2
```

记录两次的有效位置、位置之和与输出。第一次是 5 行、30、6。第二次是 9 行、36、4。第二次先列出块 1 再列块 0，因为脚本按检索分从高到低排列。

## 2　复现保留概率与输出误差的反例

![图 1.1　只保留位置 0、1 得到 0，保留位置 0、2 得到 20/7，后者保留的概率更小，输出却更接近 2](../figures/01_mass.svg)

```python
from math import log
from trace_sparse import attend, stats, merge

z = [log(6), log(3), log(1)]
v = [0, 0, 20]
for ids in ([0, 1, 2], [0, 1], [0, 2], [1, 2]):
    print(ids, attend(ids, z, v))

a = stats([0], z, v)
b = stats([2], z, v)
m, den, num = merge(a, b)
print(den, num, num / den)
```

前三个参数分别表示读哪些位置、主路 logits 和值。`stats` 的返回顺序是最大值、指数和、加权分子。最后一行应接近 1.1667、3.3333、2.8571。若得到 10，检查是否把两块的局部结果直接平均了。

## 3　只改值，检查分母

把 `v` 改成 `[2, 2, 2]`。只要选择非空，程序应始终输出 2。若自己写的实现返回 1.4，先检查是不是把位置 1 从分子里删掉，却仍把它留在分母。再用[单位向量测试](../04_diagnosis.md#probe)检查重复项。

[回到章末测试](../01_omission.md#review) · [下一章　从投影到入选块](../02_indexer.md)
