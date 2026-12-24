# 用 Qwen4-35B-A3B 读懂混合架构

[专题总目录](../SERIES.md) · [从第一章开始](./01_backbone.md) · [图文推理引擎](../inference_runtime/00_README.md)

在一段已经读过的报告后追加「图中哪条曲线先下降？」。取问题的最后一行，进入第 3 层时，它读的是一组矩阵和一小段卷积历史。到第 4 层，它却能选中几万行以前的某个图块，直接读取那里的向量。两层的输入输出宽度都是 2048。**为什么相同的接口，背后的缓存和回退方式差这么多？**

沿这一行穿过模型。默认已熟悉普通 Transformer、因果注意力和自回归生成。下文「行」指送进语言模型的一行，既可以来自文字，也可以来自一组视觉 patch。层号从 1 起，代码下标和行号从 0 起。

| 章节 | 读完能亲手推出来的结果 |
|---|---|
| [01　沿一行走完 40 层](./01_backbone.md) | 画出图像与文字汇合的位置。解释 4 条残差流、16 次词组查表、8 个路由专家分别在哪一步出现 |
| [02　前三层如何写入 Gated DeltaNet](./02_gdn.md) | 从一次有误差的读取推出更新式，再从逐行更新推出分块预填充，算清 30 层要保存多少状态 |
| [03　第四层如何用 QSA 查回原行](./03_qsa.md) | 分开计算检索与主注意力，跟踪第 107 行怎样封闭一个组，列出完整续写所需的状态 |

读到最后，把第 107 行当作上轮已经输出、尚未送入模型的末词。接着读[引擎的两轮图文算例](../inference_runtime/01_image_text.md)，会看到它怎样决定下一轮第一块从哪里开始。

## 数字从哪里来

- 架构与参数口径按 [Qwen 官方模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B) 和 [配置](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json)。[Hugging Face 的架构图解](https://huggingface.co/blog/qwen4) 可对照 PLE 和混合层。
- 张量形状对照本地 [RadixArk NVFP4 派生版](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) 的 `config.json`。其路由专家采用 NVFP4，PLE 大表采用 FP8。推理时的 KV 格式、状态精度和设备分配另由执行器决定。
- 源码符号相对[本地模型栈](../SERIES.md#sources)。公式采用未分片的数学视图，涉及单卡时明确写出 TP 度。文中算例可用 [series_checks.py](../series_checks.py) 复算，未加载权重。
