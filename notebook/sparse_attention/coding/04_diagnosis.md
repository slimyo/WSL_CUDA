# 第 4 章配套实验　复现四种故障，再隔离读槽错误

[回到正文](../04_diagnosis.md) · [专题目录](../00_README.md) · [系列资料表](../../SERIES.md#sources)

## 1　十分钟复盘

在 `notebook/sparse_attention` 目录下执行。每次只换一个条件，先算出你预期的变化。

```bash
python3 trace_sparse.py --length 7
python3 trace_sparse.py --length 8
python3 trace_sparse.py --length 9
python3 trace_sparse.py --length 9 --blocks 2
python3 trace_sparse.py --split 7 3
python3 trace_sparse.py --faults
python3 trace_sparse.py --check
```

<details>
<summary>为什么增加了一份预算，输出反而从 6 降到 4</summary>

脚本让更新的完整块得分更高。前三次读取数是 7、4、5，均匀权重输出分别为 3、5.5、6。把名额增到两个后，块列表按分数排序为 $[1,0]$，有效位置是 $[4,5,6,7,0,1,2,3,8]$。九个位置全参与，恢复到稠密输出 4。新增的四条记录值更小，所以加权平均下降。

`--split 7 3` 应先留下原键 4、5、6，随后完成块 1 并留下 8、9。它验证源行如何分组，不能替代设备上的原键环和坐标快照测试。

</details>

## 2　手动改变出现次数

![图 4.1　正确的稀疏结果是 6。四种故障分别得到 2.8、5.5、38/6 与 30/9，注意它们与稠密结果 4 的相对距离](../figures/04_faults.svg)

```python
from trace_sparse import attend
for ids in ([4,5,6,7,8], [8,7,6,5,4], [4,5,6,7,8,8]):
    v = [0] * 8 + [1]
    print(ids, attend(ids, [0] * 9, v))
```

前两行都应是 0.2。第三行等于 2/6。要让某一项单独暴露，就把该位置设为 1，其余设为零。

### 一条很便宜的负例

将列表补成固定宽度，在末尾填 `-1`。合成缓存最后一行放一个极大的值，观察读到的结果是否变化。Python 中负下标可能读到最后一行，有的实现会先把负下标钳到 0 再取数。后一种情况下再改变第 0 行，确认被填充的列不会进入 softmax。两次都要固定检索结果，并确保改动的记录本来没有入选。

## 3　把暂存区换个顺序

```python
from trace_sparse import attend
pool = [8,4,5,6,7,0,1,2,3]
for ids in ([0,1,2,3], [4,5,6,7,8]):
    slots = [pool.index(i) for i in ids]
    assert [pool[j] for j in slots] == ids
    print(slots, attend(slots, [0]*9, pool))
```

第一次读槽 5–8，输出 1.5。第二次读槽 1、2、3、4、0，输出 6。把 `slots` 错换成 `ids`，下标可能全都合法，应用结果却已变化。这里只用一条请求和不重复的记录身份，真实后端要先区分请求和层。

[回到章末测试](../04_diagnosis.md#review) · [接着读　HiSparse](../../inference_runtime/03_hisparse.md)
