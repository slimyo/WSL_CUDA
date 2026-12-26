# 第 4 章配套实验　只改上文、图片或温度，观察第一个失效块

[回到正文](../04_identity.md) · [专题目录](../00_README.md) · [系列资料表](../../SERIES.md#sources)

下面只用 Python 元组表达“两个输入是否相同”。先运行第一段，再独立运行第二段。对象都很小，刻意保留完整前驱，方便肉眼检查。

## 1　把独立块接回它的父路径

```python
def keys(budget, version, temperature):
    parent = (version,)
    result = []
    for block in (budget, "请汇总", "上面的数字"):
        parent = (parent, block)
        result.append(parent)
    return result

a = keys(30, "v1", 0.8)
for b in (keys(90, "v1", 0.8), keys(30, "v2", 0.8), keys(30, "v1", 0.2)):
    print(a[-1][-1] == b[-1][-1], [x == y for x, y in zip(a, b)])
```

第一列三次都是 `True`。包含前驱后，前两次三个位置全都失效，第三次全部保持一致。参数 `temperature` 故意不写入键，限定它只用于本次前向之后的采样。若重新采样得到不同 ID，新增的那一行随后也会进入前缀身份。

## 2　给图像占位行补上媒体身份

```python
def sequence(media):
    return [(j, "image", media) if 9 <= j < 15 else (j, "text", j)
            for j in range(24)]

def common(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                min(len(a), len(b)))

a, b = sequence("A"), sequence("B")
plain = common([x[:2] for x in a], [x[:2] for x in b])
real = common(a, b)
aligned = real // 4 * 4
ready = max(h for h in (0, 4, 12) if h <= aligned)
print(plain, real, aligned, ready, len(b) - ready)
assert (plain, real, aligned, ready) == (24, 9, 8, 4)
```

预期 `24 9 8 4 20`。把最后一项候选列表改成 `(0, 4, 8, 12)`，输出最后两项会变为 8 和 16。图像身份仍然不同，新增的快照只减少了整页边界之前的重放。

## 3　对照两种真实的字段组织

- 在模型栈 `mem_cache/radix_cache.py` 查 `RadixKey` 与 `match_prefix`。从根向下的匹配保留了前驱关系，`extra_key` 和 `cache_salt` 还可以区分命名空间。页长大于 1 时留意匹配前对长度的截断。
- 在仓库根目录的 `third_party/vllm/vllm/v1/core/kv_cache_utils.py` 查 `generate_block_hash_extra_keys` 与 `hash_block_tokens`。前者会考虑多模态条目、LoRA、缓存隔离字段及提示嵌入，后者把上一块标识和当前块一起传下去。可对照 [vLLM 的前缀缓存设计](https://docs.vllm.ai/en/latest/design/prefix_caching/)。
- 在模型栈 `multimodal/cache/identity.py` 查 `resolve_multimodal_item_identity`。试着区分“视觉编码结果能沿用”和“图后所有语言层 KV 都能沿用”。如果只改图前的问题，前者可能成立，后者要检查整个前驱。

[回到章末测试](../04_identity.md#review) · [下一章　共同恢复点](../05_recovery.md)
