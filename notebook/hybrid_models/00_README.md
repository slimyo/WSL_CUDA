# 用 Qwen4-35B-A3B 读懂混合架构

[专题总目录](../SERIES.md) · [从第一章开始](./01_backbone.md) · [图文推理引擎](../inference_runtime/00_README.md)

在一段已经读过的报告后追加「图中哪条曲线先下降？」取问题的最后一行，进入第 3 层时，它读的是一组矩阵和一小段卷积历史。到第 4 层，它却能选中几万行以前的某个图块，直接读取那里的向量。两层的输入输出宽度都是 2048。**为什么相同的接口，背后的缓存和回退方式差这么多？**

![图 0　一行走过四层，哪些东西要留给下一行？](./figures/00_map.svg)

沿这一行穿过模型。默认已熟悉普通 Transformer、因果注意力和自回归生成。下文「行」指送进语言模型的一行，既可以来自文字，也可以来自一组视觉 patch。层号从 1 起，代码下标和行号从 0 起。

## 跟一行走过三章

| 章节 | 按图复习 | 配套实验 |
|---|---|---|
| [01　沿一行走完 Qwen4-35B-A3B 的 40 层](./01_backbone.md) | [视觉合并](./01_backbone.md#merge) · [40 层](./01_backbone.md#layers) · [四路残差](./01_backbone.md#gates) · [PLE 窗口](./01_backbone.md#ple) | [核算形状与路由](./coding/01_backbone.md) |
| [02　Gated DeltaNet 怎样写入、分块和回退](./02_gdn.md) | [一次纠错](./02_gdn.md#update) · [投影与门](./02_gdn.md#heads) · [两个三角形](./02_gdn.md#triangle) · [回退](./02_gdn.md#checkpoint) | [逐行和分块对拍](./coding/02_gdn.md) |
| [03　QSA 怎样找回原来的图像行](./03_qsa.md) | [两套查询](./03_qsa.md#paths) · [选块预算](./03_qsa.md#budget) · [跨层位置环](./03_qsa.md#ring) · [点积开销](./03_qsa.md#cost) | [观察首次落选](./coding/03_qsa.md) |

前两章用同一张图和问题组成 105 行输入。第三章把它延长到足以发生选块，再回到首轮的末词。每章有五道自测题和折叠答案。实验只依赖 Python 3 标准库。

读到最后，把下标 107 对应的词当作上轮已经输出、尚未送入模型的末词。接着读[引擎的两轮图文算例](../inference_runtime/01_image_text.md)，会看到它怎样决定下一轮第一块从哪里开始。

如果想先理解“为什么有 KV 也不能随意退一行”，直接看[两类跨行状态的清单](./03_qsa.md#state)，再读 [KV Cache 的共同恢复点](../kv_cache/05_recovery.md#sets)。

## 数字从哪里来

- 架构与参数口径按 [Qwen 官方模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B) 和 [配置](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json)。[Hugging Face 的架构图解](https://huggingface.co/blog/qwen4) 可对照 PLE 和混合层。
- 张量形状对照本地 [RadixArk NVFP4 派生版](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) 的 `config.json`。其路由专家采用 NVFP4，PLE 大表采用 FP8。推理时的 KV 格式、状态精度和设备分配另由执行器决定。
- 源码符号相对[本地模型栈](../SERIES.md#sources)。公式采用未分片的数学视图，涉及单卡时明确写出 TP 度。文中算例可用 [series_checks.py](../series_checks.py) 复算，未加载权重。
