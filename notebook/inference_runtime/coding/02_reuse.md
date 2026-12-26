# 第 2 章配套实验　复算坐标偏移、旧尾与视觉缓存命中

[回到正文](../02_reuse.md) · [专题目录](../00_README.md) · [系列资料表](../../SERIES.md#sources)

从 `notebook` 运行。先用整段坐标验证增量，再查实际调用传入的图像偏移量。

## 1　用完整序列做对照

![同一次追加的三个不同边界](../figures/02_ranges.svg)

```python
from series_checks import positions, spans, image_slices
old = [4, (1, 8, 12), 5, 3]
new = [3, (1, 8, 8), 4]
all_pos = positions(old + new)
for p in (107, 108, 111, 174, 175, 178):
    print(p, all_pos[p])
chunks = list(spans(107, 108, 179, 32))
print(chunks, image_slices(chunks, 111, 175))
print(positions(old + [6])[107:])
```

检查旧末词为 `(23,23,23)`，图 B 左上角为 `(27,27,27)`。四次交集长度分别为 0、29、32、3。无图追问最后一行的三个分量都应是 29。

## 2　分清绝对下标和本轮范围

读 `handle_append` 时会看到完整的 `full_padded_ids`。它提供绝对下标和请求上下文。真正的模型计算范围由每一块的 `prefix_len` 和 `extend_end` 决定。主机拼过全长列表不等于设备重算了整条序列。

第一次平移作用于**行号**。图 B 在新增段中的半开区间为 $[3,67)$。局部 `offsets` 存 `(3,66)`，供填充新段使用。发给 worker 的全局 `offsets` 为 `(111,174)`，由局部值加 $C=108$ 得到。若错加 $P$，会把一行模板换成视觉向量，同时在图末漏掉一行。

**对照一个无图追问。** 从 A 另开一条推演，只追加 6 个文本 ID。需要前向 $[107,114)$ 共 7 行，坐标依次为 23…29。`prepare_delta` 在没有新图、旧偏移非零时仍构造带位置数据的 `MultimodalInputs`，其中 `mm_items=[]`。若以「本轮没有图片」为由清空位置，第一行就会错误地使用 107。

## 3　查图像身份与缓存顺序

`vl.py` 为图像记录完整 `png_sha`，另取摘要的一部分作为条目提示。`managers/req_types.py` 中的 `set_pad_value`、`cache_key` 与 `multimodal/cache/identity.py` 中的 `resolve_multimodal_item_identity` 用途不同。默认条目身份会结合模态、实际特征、元数据等。填充值适合在一串 ID 中定位图像，不能单凭它证明两张图相同。

沿 `managers/mm_schedule.py` 的 `_get_chunked_embedding_by_item` 走一遍。先求哪些图片和当前块相交，再查预取结果或嵌入缓存，并核对整图 token 数。未命中的图片一起进入视觉网络，分拆后放回缓存。最后按**原条目顺序**切片。若 B 查中、A 未查中，直接按完成顺序拼接会把两张图对调。检查相同形状的双图尤其容易漏掉这个问题。

长期跨模型共享时，要在键或缓存作用域中隔离不同权重和处理设置。实际部署可以通过换模型时重建整个缓存来保证这一点。不能从某个局部的 `item.cache_key` 推定整个服务已经隔离所有配置。

将两个同尺寸图像条目的命中状态交换。核对 `_slice_item_chunk` 写入前的顺序仍与输入一致，检查图像边界两侧的 ID。只看最终张量形状不会发现两图颠倒。

在 `notebook` 下运行 `python3 series_checks.py`。其中 `multimodal()` 遍历从 1 到 179 的分块上限，逐项比较逻辑行与图内下标。

[回到章末测试](../02_reuse.md#review) · [下一章　HiSparse 怎样找到旧图](../03_hisparse.md)
