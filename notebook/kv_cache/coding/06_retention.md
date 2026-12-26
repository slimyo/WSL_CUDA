# 第 6 章配套实验　枚举删除集合，再加一名不可删除的持有者

[回到正文](../06_retention.md) · [专题目录](../00_README.md) · [系列资料表](../../SERIES.md#sources)

本实验只用 Python 标准库。每次决策都先计算立刻能归还的页，再比较期望损失。下面只有三条历史，七个非空集合可以全部检查。

## 1　枚举并改变条件

```python
from itertools import combinations

def choose(mark=False, p_c=0.5, busy=(), need=4):
    owners = [set("ABM" if mark else "AB") for _ in range(3)]
    owners += [set("A"), set("B")] + [set("C") for _ in range(4)]
    loss = {"A": 0.1 * 20, "B": 0.2 * 15, "C": p_c * 12}
    options = []
    for size in range(1, 4):
        for group in combinations("ABC", size):
            freed = [i for i, held in enumerate(owners)
                     if i not in busy and held <= set(group)]
            if len(freed) >= need:
                options.append((round(sum(loss[k] for k in group), 4),
                                "".join(group), freed))
    return min(options, default=None)

for answer in (choose(), choose(mark=True), choose(p_c=0.1),
               choose(mark=True, busy=(5, 6, 7))):
    print(answer)
assert choose()[1] == "AB"
assert choose(mark=True, busy=(5, 6, 7)) is None
```

| 条件 | 选择 | 原因 |
|---|---|---|
| 基线 | AB | 释放 0–4，期望损失 5 毫秒 |
| 标记 M 仍持有公共前缀 | C | AB 只释放 3、4 两页 |
| C 的概率为 0.1 | C | 损失降为 1.2 毫秒 |
| 标记在，页 5–7 正在被读 | 无可行集合 | 三者全删也只拿到 3、4、8 |

这里的“无可行集合”代表本时刻不能立刻准入。等读者完成后应再次评估。要验证在途条件，把 `busy` 换成 `(5, 6)`，此时同时删除 ABC 恰好可以释放四页。

## 2　让 A 仍可命中前三页

```python
def penalty_for_a(removed):
    if "A" not in removed:
        return 0
    return 0.1 * (20 if "B" in removed else 4)

print([penalty_for_a(d) for d in ["", "A", "B", "AB"]])
```

结果为 `[0, 0.4, 0, 2.0]`。在第一段中，若要保留这条后备路径，需要把 A 的固定损失替换成上面的函数，并在每个候选集合里重新调用。假设最后一名持有者离开后公共页也会被淘汰，B 的成本此处仍按原表计算。

## 3　对照真实缓存的删除顺序

在模型栈 `mem_cache/radix_cache.py` 找 `evict`。它从可淘汰叶节点建立优先队列，调用 `free_segment` 并移除叶子。父节点只有在没有其他孩子且未被锁定时，才有机会进入后续候选。对照 `inc_lock_ref` 与 `dec_lock_ref` 检查正在使用的路径何时重新具备淘汰资格。

这里枚举的是很小的离线问题，用来揭示共享关系。真实树上仍需遵守节点层次、引用、事件和策略配置，不能把枚举得到的集合直接当成调度器会执行的删除顺序。

[回到章末测试](../06_retention.md#review) · [转到稀疏注意力](../../sparse_attention/00_README.md)
