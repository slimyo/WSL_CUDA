# 第 3 章配套实验　从主机记录、热区到预填充暂存区

[回到正文](../03_hisparse.md) · [专题目录](../00_README.md) · [系列资料表](../../SERIES.md#sources)

在 `notebook` 运行。脚本使用逻辑编号代替 KV 内容，先复算地址和搬运量，再到真实实现里检查读写顺序。

## 1　把一条主机记录定位到字节

1. **逻辑位置。** $p=4b+2=9954$。它属于会话序列，和图片使用的 M-RoPE 坐标无关。

```python
p = 4 * 2488 + 2
page, offset = divmod(p, 64)
host_slot = 37 * 64 + offset
gpu_slot = 256 + 2048 + 4 * 5 + p % 4
print(p, page, offset, host_slot, host_slot * 288, gpu_slot)
```

预期依次得到 9954、155、34、2402、691776、2326。主机页 37 和动态槽 5 是本次给定的映射。要读 K 的第一个尺度，再从记录起点向后移动 256 B。

`mem_cache/qsa_kv_pool.py` 中的 `QSATokenToKVPool` 在热区容量为正、量化方法为 `fp4_e4m3_block16` 且存在相应层时才构造管理器。案例中管理器支持 16384 或 32768 行热区，暂存至少 4096 行且四对齐。不要从权重名 NVFP4 推断 KV 存储方案。`engine.py`、`worker.py` 的选择还可能覆盖底层默认值。

## 2　核对两条流和一个逐层事件

前向对当前输入也允许看见自己。若正在处理一个新图分块，最后一个问题 token 还可能选中同一块里刚算出的视觉行。只把新值写进 GPU、等请求空闲再备份，会让从主机取数的 prefill 读到旧记录。

本地 `store_prefill_dual` 将本段主 K、V 打包，写主机槽，并写入应保留的开头区和最近区。`store_decode_dual` 负责逐步追加。主机页使用 pinned memory 和 UVA，让设备内核可以按映射地址读取主机内存。地址可见只说明如何发出加载，数据依然要过互连。

```text
计算流     产生 K、V ─┬─→ 索引查询、压缩、选块 ─→ 等这一层备份事件 → gather
                     │                                   ↑
备份流                └─→ 等输入生产完 → 打包并写主机和热区 → 记录事件
```

可走异步预存时，备份流先等生产流，输入张量通过 `record_stream` 延长分配器可见的使用期，最后记录本层事件。`wait_backup(layer_id)` 让消费流等待。仅延长生命周期无法证明写入已经完成，仅等待输入生产完成也无法阻止内存被提前回收。切换会话版本、保存或回退时，还要等相关层的全部备份，案例的 `wait_all_backups` 会同步流。

为什么要精确到层？第 4 层和第 8 层都可能读第 9954 行，数据来自各自不同的隐藏状态。把第 4 层的完成事件作为第 8 层的可读凭据，或让两层共用一份热区内容，都破坏了这个对应关系。

沿 `qwen_sparse_attn_backend.py` 到 `qsa/hisparse_tiered.py` 搜 `store_prefill_dual`、`wait_backup`。只追踪同一个层号。设备上还需确认输入张量归属的流和分配器生命周期。

## 3　从最近窗口到替换顺序

![最近环中的原位置和现值](../figures/03_recent.svg)

`fused_qsa_lru_swap_uva_kernel` 先识别直接命中，把动态候选按标签组织起来，再扫描驻留槽找命中。为什么要先查完再选受害槽？假设第 7 槽最久未用，先为第一个缺失块淘汰它，稍后会发现同一查询还要用块 100。批量处理必须保护本步已命中的块，给每个缺失块安排独立槽。再按请求行表取得四条主机记录，写入 K、V 及两份尺度，输出按选择次序排列的槽和有效计数。案例的 `swap_decode` 接入特定稀疏 decode 后端，看到别的 fallback 时需重新追它的输入布局。

在 `native_sources/qsa_hisparse_ops.cu` 找 `recent_blk_start`。让测试数据跨过 9955 这条边界，同时观察 2488、2489 的来源。固定选择和存储格式，逐项核对 K、V 和两组尺度。

## 4　只换暂存容量

```python
from series_checks import gather, hisparse
rows = [[0, i] for i in range(1, 5)]
print([gather(rows, cap) for cap in (5, 3, 2)])
hisparse()
```

结果应为 `[5,6,8]`。另一个只含两行的例子节省 2304 B。这里统计搬运次数，尚未建立 GPU 带宽或延迟模型。

`forward_prefill_fp4_request` 用栈管理子区间。每次去重后读 `unique_count.item()` 以决定是否拆分，这引入主机等待。`bounded_bf16` 把每个能装下的子范围反量化到 BF16 再计算，`online_fp4` 走另一条计算路径。前者还沿用原查询规模的内核配置，减少拆分时归约路径变化。子区间的查询基点要包含 $a$ 的偏移，否则后半段会错误地沿用前半段的可见长度。

最后沿 `rehydrate_gpu_hot_zone` 检查回退后的高水位。专门比较相差 2048 的位置 9956 与 12004，确保重填后能读到旧分支。

[回到章末测试](../03_hisparse.md#review) · [下一章　取消、回退和重启](../04_recovery.md)
