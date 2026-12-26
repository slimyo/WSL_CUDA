# 图文推理引擎｜一张图被读入、复用和恢复的全过程

[专题总目录](../SERIES.md) · [Qwen4-35B-A3B 架构](../hybrid_models/00_README.md) · [直接看第一轮](./01_image_text.md)

第一天发一张曲线图 A，问「哪条线先下降？」再发图 B，问「这次顺序变了吗？」回答刚开始，发现传错了 B，按下停止。第二天重开会话，换成 B′ 再问一次。

如果你已经写过 [Zero to SGLang](https://github.com/datawhalechina/zero-to-sglang/blob/main/README_zh.md) 里的分页 KV 和前缀匹配，可以先想三件事。两张同尺寸的图产生了同样长的占位序列，匹配到哪里才算数？第一次回答的最后一个 token 还没写入 KV，第二张图应该从哪个位置开始？关掉进程之前，手里只有 KV 页够不够？

每章先跟一遍例子，再用节末自查和章末五道题检验理解。展开答案前，试着在纸上重画关键一步。配套实验可单独打开。

| 按会话顺序进入正文 | 按图复习 | 配套实验 |
|---|---|---|
| [01　一张图和一个问题怎样进入同一次前向](./01_image_text.md) | [输入行](./01_image_text.md#rows) · [图像坐标](./01_image_text.md#rope) · [生成循环](./01_image_text.md#decode) · [首轮全程](./01_image_text.md#flow) | [视觉切片](./coding/01_image_text.md) |
| [02　第二轮从 108 追加，为什么从 107 开始算](./02_reuse.md) | [三个边界](./02_reuse.md#ranges) · [坐标平移](./02_reuse.md#shift) · [复用代价](./02_reuse.md#cost) | [前缀与坐标](./coding/02_reuse.md) |
| [03　HiSparse 怎样把选中的历史 KV 送到 GPU](./03_hisparse.md) | [主机地址](./03_hisparse.md#address) · [最近区](./03_hisparse.md#recent) · [合并搬运](./03_hisparse.md#union) | [换入和并集](./coding/03_hisparse.md) |
| [04　发错了图，怎样退回上一轮再接着问](./04_recovery.md) | [取消时序](./04_recovery.md#cancel) · [页面归还](./04_recovery.md#pages) · [恢复映射](./04_recovery.md#save) | [快照与换页](./coding/04_recovery.md) |

## 同一条会话的记录

![图 0　提交 A 后试加图 B，取消后仍回到 A。保存并重启，恢复 A 后追加 B′](./figures/00_session.svg)

沿主线只记三个数。$C$ 是已提交的展开行数，$P$ 是其中已完成前向的行数，$\delta$ 是下一段文本坐标相对逻辑行号的偏移。区间统一用 $[s,e)$，源码中含终点的字段单独标明。所有输入长度都是教学设定，包含模板与边界符，图像网格指处理器输出。图 B 与 B′ 的网格相同。第 03 章把历史加长到能触发稀疏筛选和显存换入，再回到这条会话。

**区分两种复用。** 通用服务可以按内容查多个请求的公共前缀。这里走读的 [LongHaul 本地实现](../SERIES.md#sources) 使用 SGLang 派生的模型栈，单活动会话、TP2，关闭通用 Radix 缓存、重叠调度和推测解码，直接持有上一轮状态。跨请求缓存的设计条件会单独标出。本文只跟踪静态图片与文本。HiSparse 章里的 288 字节布局、分区和内核条件属于该实现。

先在纸上填写第一轮和第二轮的 $(C,P,\delta)$，再从 `notebook` 目录执行 `python3 series_checks.py`。脚本复算教学数据，恢复章节给出了真实后端还需检查的内容。
