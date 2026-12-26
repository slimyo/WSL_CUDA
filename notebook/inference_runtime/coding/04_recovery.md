# 第 4 章配套实验　从一次 TOKEN 暂停查到换页后的第一行

[回到正文](../04_recovery.md) · [专题目录](../00_README.md) · [系列资料表](../../SERIES.md#sources)

下面先用本地模拟检验状态，再走读调用链。涉及取消、回退和装入的环节按源码分析，不会向正在运行的会话发控制命令。

## 1　从一次暂停找提交边界

![一次取消需要两个 TP 成员确认](../figures/04_cancel.svg)

`session_append_stream` 在非末 prefill 块后可以报告进度，输出阶段每个 token 都要等待决定，包括最后一项和 EOS。控制消息携带 `rid`、`phase` 和 `step`，由 rank 0 核对后广播。否则旧请求迟到的「继续」可能恰好放行了新请求的第一步。两个 TP rank 若分别决定继续和退出，下一个集合通信就可能有一端缺席。

这里有一个容易在 API 层观察到的间隙。生成器 `yield` 出 token 后会暂停，下一次推进时才发送继续或取消。调用方只拿到了最后一个 token 仍可能尚未提交。正常耗尽后看最终 `done` 和 `committed`。需要取消时用决策回调或在暂停处显式关闭。已经显示的字不会从屏幕自动消失，应用若要保留中断文本，应另行决定是否把它当成新输入。

从 `engine.py` 的 `session_append_stream` 搜 `pending_ack_meta`、`yield ev` 和 `_send_ack`。核对发出决定的阶段和步号。再到 `session_ops.py` 的 `handle_append` 看 worker 怎么处理取消。首词、末词和 EOS 各自都要核对最终 `committed`。

## 2　查检查点包含哪些短状态

源代码把 GDN 状态放进通用 `mamba_pool`，PLE 的附属状态也跟随状态槽的 `get_cpu_copy` / `load_cpu_copy` 走。不能按容器名字推断模型里另有一组 Mamba 层。`_capture_mem_ckpt` 对空会话有单独处理，回到空会话时要归还整条请求行及状态槽。

`_restore_mem_ckpt` 在回退前等待备份，处理多余页、写回短状态和尾环，按[上一章的重填步骤](../03_hisparse.md)重建热区，最后同步。命名回退还会丢弃比目标更深的标记。若 B 已经提交，现在要替换它，显式 `session_rollback("A")` 后追加 B′。若 B 是被成功取消的候选，收尾时已经回到了 A。

## 3　先做一次物理页置换

```python
from series_checks import recovery

old, new = (3, 7), (8, 2)
for p in (0, 63, 64, 106):
    page, d = divmod(p, 64)
    print(p, old[page] * 64 + d, new[page] * 64 + d)
recovery()
```

在 `notebook` 目录下执行。位置 64 的物理槽从 448 变到 128。`recovery()` 还会检查漏读旧末词和误用候选状态两条负例，核对逻辑顺序恢复的 107 行和 26 个完整索引。

## 4　按资源所有权读失败分支

在 `engine.py` 找 `session_save`、`session_restore`，在 `session_store.py` 找 `validate_snapshot_dir`，在 `session_ops.py` 找 `_validate_restore_payload` 和 `handle_restore`。先找两端何时汇总预检，再找何时释放旧状态、谁负责归还新页。

手算一个文件大小。每端 10 个层、107 行、每行 288 B，共 308160 B。再核对候选媒体关系和提交版本，文件长度相同仍可能装错图片。只有在可信状态下，才能用首个新查询的 logits 与从头重放逐项比较。

[回到章末测试](../04_recovery.md#review) · [回到图文引擎专题](../00_README.md)
