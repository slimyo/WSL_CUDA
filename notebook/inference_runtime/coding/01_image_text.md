# 第 1 章配套实验　从十个原始 ID 查到分块写入

[回到正文](../01_image_text.md) · [专题目录](../00_README.md) · [系列资料表](../../SERIES.md#sources)

在 `notebook` 下执行下面的 Python 片段，用 [series_checks.py](../../series_checks.py) 的标准库函数核对坐标与切片。源码文件名相对[资料表里的本地运行时和模型栈](../../SERIES.md#sources)。

## 1　核对输入到底有没有展开

```text
原始 ID 下标      0   1   2      3        4        5       6   7   8   9
内容              t0  t1  t2   <开始>    <图A>    <结束>   t6  t7  t8  t9
随请求到达的图片                       images[0]
```

在 `engine.py` 的 `session_append_stream` 里，调用方直接给 `delta_raw_ids` 和按顺序排好的 PNG 字节。这里每图只留一个占位。若换用会自动展开图像标记的模型处理器，必须查清它的输出处在哪一步，避免把已经展开的 96 行再次当成 96 张图。

`vl.py` 的 `prepare_delta` 先解码 RGB，调用图像处理器，得到 `pixel_values` 和 `image_grid_thw`。图像可能已经等比调整并对齐到 patch 与合并尺寸，计算长度要用处理结果。给定每图网格 $(T,H,W)$、空间合并因子 $m=2$，

$$
N_{\rm patch}=THW,\qquad N_{\rm vis}=T(H/m)(W/m),\qquad
N_{\rm expanded}=N_{\rm raw}+\sum_i(N_{{\rm vis},i}-1).
$$

最后一式要求每图原有一个占位，且网格满足合并要求。图 A 的网格为 $(1,16,24)$，对应 384 个 patch 和 96 个视觉行。原有 10 个 ID，展开后是 $10-1+96=105$ 行。两枚边界符原来已经存在，不能再加一次。

## 2　计算整图坐标，再切四次

图 A 前面的 4 行使 $s=b=4$，合并网格为 $(1,8,12)$。把几个相邻位置写出来。

![切片前先确认视觉网格的顺序](../figures/01_rope.svg)

```python
from series_checks import positions, spans, image_slices
coords = positions([4, (1, 8, 12), 5])
chunks = list(spans(0, 0, len(coords), 32))
print(len(coords), coords[15], coords[16], coords[100])
print(chunks, image_slices(chunks, 4, 100))
```

输出的坐标应依次为 `(4,4,15)`、`(4,5,4)`、`(16,16,16)`，四段各写入 28、32、32、4 行视觉向量。`positions` 接收合并后的网格，不能再传原始的 16×24。

## 3　找出真正发生写入的地方

查 `managers/mm_utils.py` 的 `embed_mm_inputs`。它按模态收集条目，调用 `get_embedding_and_mask` 拿到当前分块需要的嵌入和目标位置。在 `_fill_mm_placeholder_token_ids` 之后才做词嵌入，最后 `_scatter_mm_embedding` 将视觉输出写到指定行。此处的模型输入 ID 张量和会话保存的 padded ID 列表要分开看。第 2 层的 [PLE](../../hybrid_models/01_backbone.md) 还会读取 ID，所以只把越界填充值夹进词表范围，可能使视觉向量看似正确、词组查表却取错地址。

视觉编码器从 `models/qwen3_vl.py` 的 `get_image_feature` 进入。临时 `item.feature` 存的可以是预处理后的像素，缓存的嵌入则已经走完视觉网络与合并投影。两者即使都叫 feature，命中后省掉的工作也不同。

假设把教学用 chunk 上限设成 32。实际示例引擎缺省值为 2048。对一个分块 $[a,b)$ 和图像段 $[s,e)$，先取 $l=\max(a,s),r=\min(b,e)$。当 $l<r$ 时，

```python
input_embeds[l-a:r-a] = image_embeds[l-s:r-s]
```

左边是本块的行号，右边是图像嵌入里的行号。批内有多个请求时，还要在左边加该请求在打包张量里的起点。按图缓存路径可以用整图算出 96 行，再分块取用。

检验方法是把右边四段按序拼起来，必须精确得到原来的 $[0,96)$，没有重复或缺口。只核对总数会漏掉「中间一段被写了两次、另一段没写」的错误。若直接把每段对应的原像素裁下来分别跑 ViT，图内上下文和空间位置都会变化，通常得不到整图嵌入的切片。`managers/mm_schedule.py` 中按图处理的分支会检查嵌入条数、处理未命中的整图，再由 `_slice_item_chunk` 取片。跨块能否一直避免重算取决于缓存是否保留。

`session_ops.py` 的 `handle_append` 为每一块设置 `prefix_len=a`、`extend_end=b`，用 `prepare_for_extend` 准备本段输入与 KV 写槽，再构造 `ForwardBatch`。前几块的结果用来推进 GDN、PLE 和 QSA 状态。最后一块的末行才用来采样第一个回答 ID。假设本轮正好返回 $a_0,a_1,a_2$ 三个普通文本 ID。把每次前向的输入也记下来。生成 $a_1$ 时读入 $a_0$，生成 $a_2$ 时读入 $a_1$。到这里停止，$a_2$ 就是下一轮必须补算的那一行。

最后对照 `vl.py` 中的 `_compute_image_only_mrope_positions` 与 `ForwardBatch` 使用的位置。记录每块的源、目标和第一行坐标，防止只用合计行数验证。

[回到章末测试](../01_image_text.md#review) · [下一章　第二轮从哪里接着算](../02_reuse.md)
