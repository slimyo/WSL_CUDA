# 仍待核实事项清单（UNVERIFIED）

本文件集中记录调研与写作过程中未能从原始 PDF 全文、GitHub 固定 commit 源码或本机实测中直接核实的条目，严禁编造，供后续精读或本机实验时逐项消解。

## 1. 开源仓库精确 Commit SHA / Release Tag
- `SWE-agent/mini-swe-agent`（`src/minisweagent/agents/default.py`）：已核实文件路径与核心函数，未本地 clone 核实精确 commit SHA。
- `SWE-agent/SWE-agent`（`sweagent/agent/agents.py`）：已核实文件路径与核心函数，精确 commit SHA 待本地 clone 核实。

## 2. 本机硬件与环境实测项（2 × RTX 5070 Ti 16 GB）
- RTX 5070 Ti（消费级 Blackwell 架构）在本机远程 Linux 与 WSL2 Ubuntu 下对应的 `nvcc -arch=sm_xxx` 确切支持版本、CUDA Toolkit 版本、`nvidia-smi --lock-gpu-clocks` 权限、`ncu` 硬件计数器权限及 `compute-sanitizer` 兼容行为。

## 3. 2026 新预印本原文细粒度表格/公式待回读
- `Beyond Speedups`（Nayak et al., 2026.12）：arXiv ID 尚未检索到官方索引，待核实正式链接。
- `Lachesis`（`arXiv:2611.04447`）与 `TensorLean`（`arXiv:2612.05654`）：两者在作者团队与 Lean 4 代码库上的确切继承关系待核实原文致谢与源码 `lakefile.lean`。
- `KernelMutate`（`arXiv:2611.15441`）、`KernelOPT`（`arXiv:2609.30059`）、`KForge`/`Auto-KForge`（`arXiv:2606.02963`）：具体算法细节与超参表待下载原文 PDF 逐行精读。
