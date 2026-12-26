# 第 1 章配套实验　在页表与下一轮输入中各找一次 F

[回到正文](../01_boundaries.md) · [专题目录](../00_README.md) · [系列资料表](../../SERIES.md#sources)

以下两段都可以在 Python 3 里单独运行。先写下你预期的物理地址，再猜最后一次前向真正看到了哪个字母。

## 1　让同一份历史换一次页号

```python
def locate(i, length, table, page=4):
    if not 0 <= i < length:
        return None
    block, offset = divmod(i, page)
    return table[block] * page + offset

for table in ([9, 3], [9, 6]):
    print([locate(i, 6, table) for i in (3, 4, 5, 6)])
assert locate(5, 6, [9, 3]) == 13
assert locate(6, 6, [9, 3]) is None
```

预期第一行是 `[39, 12, 13, None]`，换页后是 `[39, 24, 25, None]`。这里假设新页已准备完成。函数只检查逻辑长度，没有验证所有权和写入事件。若请求被取消，调用方仍需保证映射有效。

## 2　只改变“F 有没有被读入”这个条件

```python
def suffix(history, consumed, delta, need_logits, saved_logits, align):
    target = history + delta
    limit = consumed
    if limit == len(target) and need_logits and not saved_logits:
        limit -= 1
    h = limit // align * align
    return h, target[h:]

for args in [(5, "G", False, 1), (6, "", False, 1),
             (6, "", False, 4), (6, "", True, 1)]:
    consumed, delta, saved, align = args
    print(suffix("ABCDEF", consumed, delta, True, saved, align))
```

应依次看到 `(5, 'FG')`、`(5, 'F')`、`(4, 'EF')`、`(6, '')`。这里假定提示非空、已消费长度合法、每个对齐点的完整状态都能找回。最后一项已保留末行分数，空切片意味着直接使用保存的输出。若改成离散检查点，向下取整要换成[求共同点](./05_recovery.md)。

## 3　沿两个实现各查一个长度

在仓库根目录打开 `third_party/vllm/vllm/v1/core/kv_cache_manager.py`，找到 `get_computed_blocks`。本地版本在缓存开启且允许读取时，把上限设为 `request.num_tokens - 1`，交给 `find_longest_cache_hit`。拿 8 个 token、4 个一块手算。即使两块都存在，上限 7 仍只接受第一整块，需要重算最后四行才能取分数。这个限制属于所读版本和调用方式。

再到 [LongHaul 运行时](../../SERIES.md#sources) 的 `session_ops.py` 查 `handle_append` 和 `_capture_mem_ckpt`。把 `len(sess.committed_padded_ids)` 与 `sess.consumed_len` 分两行记录。若前者是 108、后者是 107，差的那行并没有被前向消费。将它与刚才的“8 退到 4”放在一起，就能解释为什么不该给所有命中一律再减一。

[回到章末测试](../01_boundaries.md#review) · [下一章　容量和峰值](../02_capacity.md)
