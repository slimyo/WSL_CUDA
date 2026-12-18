# 开源项目及关键源码索引

本索引仅收录经过实际检索核实的真实开源仓库与源码路径；尚未本地 `git clone` 校验精确 Git commit SHA 的条目统一标注 `[待核实]`，绝不编造版本号。

| 项目名称 | 官方仓库 | 核实源码路径 | 核心类 / 入口函数 | 本书分析章节 | 精确 Commit / Tag |
|---|---|---|---|---|---|
| **mini-swe-agent** | [github.com/SWE-agent/mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) | `src/minisweagent/agents/default.py` | `AgentConfig`, `DefaultAgent.run()`, `DefaultAgent.step()`, `query()`, `execute_actions()` | Ch01 | `[待核实]` |
| **SWE-agent** | [github.com/SWE-agent/SWE-agent](https://github.com/SWE-agent/SWE-agent) | `sweagent/agent/agents.py`; `sweagent/tools/bundle.py`; `sweagent/tools/tools.py` | `run()`, `step()`, `forward_with_handling()`, `BundleConfig`, `Bundle` | Ch01 / Ch02 | `[待核实]` |
| **OpenHands** | [github.com/All-Hands-AI/OpenHands](https://github.com/All-Hands-AI/OpenHands) | `openhands/events/stream.py`; `openhands/controller/agent_controller.py`; `openhands/runtime/base.py`; `openhands/runtime/action_execution_server.py`; `openhands/core/main.py` | `EventStream`, Agent Controller 主循环, Runtime 隔离客户端/服务端 | Ch02 | `[待核实]` |
| **KernelBench** | [github.com/ScalingIntelligence/KernelBench](https://github.com/ScalingIntelligence/KernelBench) | `src/eval.py` | `eval_kernel_against_ref(...) -> KernelExecResult` | Ch03 / Ch08 | `[待核实]` |
| **robust-kbench** | [github.com/SakanaAI/robust-kbench](https://github.com/SakanaAI/robust-kbench) | `robust_kbench/primitives/execute.py`; `robust_kbench/primitives/timing.py`; `robust_kbench/checks.py`; `run_kernel.py`; `run_filter.py` | 隔离子进程编译执行、方差/范围退化检查、多后端计时 | Ch02 / Ch08 | `[待核实]` |
| **Triton** | [github.com/triton-lang/triton](https://github.com/triton-lang/triton) | `python/triton/testing.py`; `third_party/nvidia/backend/driver.py` | `do_bench()`, `get_empty_cache_for_benchmark()` (256 MB), `clear_cache()` (`cache.zero_()`) | Ch10 | `[待核实]` |
| **TileLang** | [github.com/tile-ai/tilelang](https://github.com/tile-ai/tilelang) | 可组合分块编程 DSL 与编译器仓库（内部细粒度路径 `[待核实]`） | Tile 原语、数据流/调度解耦与自动推断 | Ch03 / Ch11 | `[待核实]` |
| **TensorLean** | [github.com/TensorLean/TensorLean](https://github.com/TensorLean/TensorLean) | Lean 4 `lakefile`、PTX 操作语义、FlashAttention/DeepGEMM/Liger Kernel 规约与机器可检查证明（精确 `.lean` 子文件路径 `[待核实]`） | 符号 happens-before、实数重写 + 归纳舍入误差界证明库 | Ch09-B | `[待核实]` |
