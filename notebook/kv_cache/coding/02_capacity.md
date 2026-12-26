# 第 2 章配套实验　复算一条记录、两张页表与池外峰值

[回到正文](../02_capacity.md) · [专题目录](../00_README.md) · [系列资料表](../../SERIES.md#sources)

两段 Python 只用标准库，可独立运行。所有 MiB 都按 $2^{20}$ B 换算。先做单端账，再判断哪几项能相加。

## 1　把索引精度作为单独的变量

```python
rows, layers, width = 524288, 10, 256
bf16 = 2 * width * 2
packed = 2 * (width // 2 + width // 16)
for name, per, count in [
    ("BF16 KV", bf16, rows), ("4-bit KV", packed, rows),
    ("BF16 index", 128 * 2, rows // 4), ("FP8 index", 128, rows // 4)
]:
    print(name, per, count * layers * per / 2**20)
assert (bf16, packed) == (1024, 288)
```

四项依次为 5120、1440、320 和 160 MiB。前两行比较同一份主 KV 的两种格式，后两行比较完整索引。若主机保存打包主 KV，GPU 上只常驻索引和热区，应分别计算主机和设备的额度。

查模型栈 `mem_cache/qsa_kv_pool.py` 的 `QSATokenToKVPool.qsa_bytes_per_token`。给它的是索引键头数和维度，在这组 BF16 参数下每个完整组 256 B，摊到每行每层为 64 B。未满组按请求单独留空间。对短请求直接按均摊量估算，可能低估固定分配。

## 2　把共享页去重，把同时存活的分配相加

```python
requests = [(10, [7, 2, 9]), (11, [7, 2, 4])]
pages = {p for _, table in requests for p in table}
valid = {(table[j // 4], j % 4) for n, table in requests for j in range(n)}
print(sum(n for n, _ in requests), 4 * len(pages), len(valid))
base = 3000 + 1024
overlap = [(128, 0), (128, 256), (0, 0)]
serial = [(128, 0), (0, 256), (0, 0)]
for stages in (overlap, serial):
    peak = max(base + copy + unpack for copy, unpack in stages)
    print(peak, 4300 - peak)
assert len(valid) == 13
```

第一行应为 `21 16 13`。后两行应为 `4408 -108` 和 `4280 20`，第二个数字是给定上限下的理论余量。把乙的页 2 改成独占页 8，逻辑长度仍是 21，已分配槽变为 20，有效物理槽变为 17。末尾断言也要改成 17。

## 3　在分配器上找单位

模型栈的 `mem_cache/allocator/paged.py` 定义 `PagedTokenToKVPoolAllocator`。从 `available_size` 读到 `alloc`，标出哪个量是槽数、哪个量是页数。页长为 64、请求再要 128 个对齐槽时，实际要从空闲表取两页。再读 `alloc_extend`，找上一次末页的偏移，解释为什么已有未满页时不能按“新增行数向上取整”估计新增页数。

例如原来 63 行，新增 2 行，只有第二个新增行跨入下一页。若只新增 1 行，新增页数为零。这里假设末页属于本请求且可写。需要写时复制时，另计为新尾申请的页。

[回到章末测试](../02_capacity.md#review) · [下一章　分叉与取消](../03_ownership.md)
