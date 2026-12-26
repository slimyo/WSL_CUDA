# 第 5 章配套实验　给同一条报告换三套检查点

[回到正文](../05_recovery.md) · [专题目录](../00_README.md) · [系列资料表](../../SERIES.md#sources)

从 `notebook` 目录运行。第一段直接按集合求解，第二段用两个等差序列检查副本间距。都只需要 Python 3。

## 1　把错误算法也打印出来

```python
def resume(*candidates):
    wrong = min(map(max, candidates))
    common = set.intersection(*candidates)
    return wrong, max(common)

print(resume({0, 4, 8, 12}, {0, 8, 10, 14}, {0, 4, 8, 10, 12, 14, 16}))
consumed, committed, added = 524414, 524415, 32
pages = set(range(0, consumed + 1, 64))
snapshots = {0, 524288, 524384}
wrong, last = resume(pages, snapshots, pages)
print("missing", wrong, wrong not in snapshots)
for h in (consumed, max(pages), last):
    replay, pending = consumed - h, committed - consumed
    print(h, replay, pending, added, replay + pending + added)
assert last == 524288
```

开头应为 `(12, 8)` 和 `missing 524352 True`。最后三行的末列依次为 33、95、159。第三个参数也传入 `pages`，表示索引在每个整页处都能恢复。若把索引可用集合改成 `{0}`，最后一行会变成从头执行。

## 2　挪动检查点，观察相位

```python
pages = set(range(0, 385, 64))
for step, phase in [(96, 0), (128, 0), (96, 16)]:
    snapshots = set(range(phase, 385, step)) | {0}
    print(step, phase, sorted(pages & snapshots))
```

依次得到 `[0, 192, 384]`、`[0, 128, 256, 384]`、`[0]`。最后的 0 由重放兜底提供。改变周期或相位时先看交集，不能单凭副本数预测重算量。

## 3　恢复到哪里能让用户更早看到结果

两种方案都要完成一项 12 毫秒的独立工作。假设从 512 恢复时它与恢复完全串行，从 704 恢复时允许它与取回副本部分重叠。把公共工作显式写进总时长，避免重复扣除同一段时间。

```python
for overlap in (0, 9, 12):
    early = 12 + 1 + 12
    late = 12 + 18 + 4 - overlap
    print(overlap, early, late)
    assert (early - late) == overlap - 9
```

第一条路径固定为 25 毫秒，另一条依次是 34、25、22 毫秒。减去两边都要做的公共工作，便得到正文比较的额外等待。若恢复完成后才能开始这项工作，就不能假设存在重叠。

## 4　把抽象集合映射回检查点

在 LongHaul 的 `session_ops.py` 查 `_capture_mem_ckpt`，从活动请求非空的分支往下读。对照 `consumed_len`、`committed_padded_ids`、`mamba_cpu`、`qsa_pending_k_cpu` 与 `qsa_pending_rope_cpu`。逐层未满组键和共用坐标是两类数据，不能用尾长代替内容。

接着看 `_restore_mem_ckpt`。确认备份什么时候完成，哪些数据仍靠原请求保有的前缀，哪些要从副本写回。内存标记与可跨进程恢复的文件具有不同的依赖，后者还要对照 `_validate_restore_payload` 和[恢复后的页映射](../../inference_runtime/04_recovery.md#save)。

```bash
python3 series_checks.py
```

输出中 KV Cache 一行检查长报告的三种行数。会话恢复一行另用小例子检查重新映射后的逻辑数据。这里没有加载权重或启动服务。

[回到章末测试](../05_recovery.md#review) · [下一章　淘汰决策](../06_retention.md)
