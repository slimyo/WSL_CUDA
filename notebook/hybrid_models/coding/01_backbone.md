# 第 1 章配套实验　把 105 行、四路残差和 840 次路由分派对起来

[回到正文](../01_backbone.md) · [专题目录](../00_README.md) · [系列资料表](../../SERIES.md#sources)

以下两段 Python 3 都能独立运行，参数从[公开配置](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json)摘出。读源码时，路径相对[本地模型栈](../../SERIES.md#sources)。只做形状和数值推演，不需要下载权重。

## 1　先画出视觉与文字的接口

```python
def rows(t, h, w, merge=2):
    assert h % merge == w % merge == 0
    vision = t * (h // merge) * (w // merge)
    return vision, 4 + vision + 5

n_img, n = rows(1, 16, 24)
qsa = [layer for layer in range(1, 41) if layer % 4 == 0]
print(n_img, n, qsa, n * 8)
params = 3 * 2048 * 512
print(params, 40 * 256 * params, 40 * 9 * params)
assert (n_img, n, len(qsa), n * 8) == (96, 105, 10, 840)
assert rows(1, 16, 20) == (80, 89)
```

第一行开头为 96、105，层号从 4 到 40。第二行依次是单个专家 3145728、全主干路由专家 32212254720、每行使用的路由和共享专家 1132462080。最后一项没有包含注意力与词表投影。

在 `models/qwen4_exp.py` 找 `Qwen4ExpLinearDecoderLayer` 与 `Qwen4ExpAttentionDecoderLayer`。用 `layer_types[3]` 命中后者，再沿 `is_qwen_qsa(config)` 找 `topk_indices`。这解释了为什么 `full_attention` 的分支还能执行选块。图像向量怎样按分块写到文本张量，继续看[视觉切片实验](../../inference_runtime/coding/01_image_text.md)。

## 2　将一个通道的读门和写门分开算

```python
normalized = [1.0] * 4
a = [0.5] * 4
raw = [3.0] * 4
b = [0.25, 0.5, 1.0, 1.5]
x = sum(w * v for w, v in zip(a, normalized)) / 4
# 假设子层在这一通道输出 2
updated = [v + w * 2 for v, w in zip(raw, b)]
print(x, updated)
assert x == 0.5 and updated == [3.5, 4.0, 5.0, 6.0]
for t in (9, 10, 11):
    print(t, [t - 3 * j for j in (3, 2, 1)])
```

最后三行读到 `[0,3,6]`、`[1,4,7]`、`[2,5,8]`。这就是只看本次卷积的三个旧位置不够的原因。把两个历史 ID 也单独记在纸上，尝试从它们恢复那九行向量。缺少当时的残差与门，无法重建。

## 3　沿第 2 层检查一次读写顺序

1. 在 `models/qwen4_exp.py` 查 `_has_ple`。代码比较 `layer_id + 1` 与 `ple_layer_ids`，下标 1 对应第 2 层。查看 `_prepare_ple_batch` 对历史 ID 和请求边界的处理。上个请求的末词不应影响新请求第一个词组。
2. 找 `Qwen4ExpPLELayer.forward`。沿非融合路径从投影的键和值，追到门、`gated_value_normed`、`_short_conv` 与残差加法。`configs/qwen4_exp.py` 的 `short_conv_state_shape` 用 $(4-1)\times3$ 确定窗口长度。
3. 在 `_widen_streams`、`_attn_mix` 和 `_ffn_mix` 附近记录形状。再去 `layers/hyperconnection.py` 看 `GatedResidual` 中的 `_mix_compute` 和 `_combine_compute`。前者有 `mean`，后者把一个子层输出按四个标量注入原流。若看到融合路径一次合并多个步骤，仍可用这两个参考计算核对输入和输出。

复查时把 `updated` 的输入从 `raw` 改成 `normalized`。新结果会变为 1.5、2、3、4，能暴露把归一化副本当成原残差的错误。

[回到章末测试](../01_backbone.md#review) · [下一章　矩阵记忆](../02_gdn.md)
