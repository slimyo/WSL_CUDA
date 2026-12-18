# 第 10 章：【性能测量专章】可信 GPU 基准计时、强基线与统计方法

> **写作位次**：第 6 篇（第二阶段收官：可信验证与性能评估）
> **连续案例演进（Ch07–Ch08 → Ch10）**：为已经通过 Kernel Contract 与防作弊审计的 **RMSNorm CUDA Kernel** 建立论文级可信计时协议——在 **2 × RTX 5070 Ti（16 GB）** 上消除热 L2 cache、异步发射、频率漂移与弱基线偏见，用交错 A/B 采样与 Bootstrap 置信区间严谨判定 3%–5% 的真实提速。
> **证据标签**：`[论文方法]`、`[作者报告]`、`[第三方复现]`、`[本项目实测]`、`[教学示例]`、`[研究推断]`、`[待核实]`。

---

## 1. 本章解决什么问题

当你把 Ch07 的正确性契约和 Ch08 的防作弊验证器都建好后，如果性能测量本身充满噪声和偏见，你的 Agent 搜索依然会彻底跑偏——它可能只是把一个因为 GPU 恰好处于最高 boost 频率或命中热 L2 cache 而“碰巧快了 15%”的平庸 kernel 错当成突破，淘汰掉了真正更优的实现。

GPU 微基准测量存在五类隐蔽失真源：
1. **CPU 异步计时错把 launch 时间当 kernel 执行时间**；
2. **热 L2 cache 假象**（重复测同一个 16 MB 张量，数据全留在 L2 里，测出虚高带宽）；
3. **频率与热节流漂移**（RTX 5070 Ti 这类消费级显卡 boost 频率随温度动态爬升与回落，先测基线时卡凉、后测候选时卡热，或反之）；
4. **选错汇总指标与弱基线**（用算术平均夸大跨算子加速比、拿未开 TF32 的 PyTorch Eager 当靶子、忽略峰值显存）；
5. **混淆微基准与端到端研究问题**（用冷缓存 CUDA Graph 测出的微基准收益直接外推到真实连续批处理推理）。

**本章解决的核心问题**：建立一套覆盖**计时原语、缓存态控制、锁频与交错采样、强基线选择、多维统计检验与等预算（Equal-Budget）对照**的完整 GPU 性能评测方法论，并明确指出每种测量方式分别适用于哪类研究问题。

---

## 2. 前置知识与学习目标

- **前置知识**：已掌握 Ch08（全设备同步防作弊计时）；熟悉 CUDA Event、CUDA Stream、CUDA Graph 与 GPU 显存层级（L2 Cache / HBM-GDDR 带宽）。
- **核心学习目标（学完后可独立运用的能力）**：
  1. 能精准区分 **CUDA Event 计时**、**Host 计时** 与 **CUDA Graph 计时** 各自测的到底是什么物理时间，以及适用场景。
  2. 能剖析 `triton-lang/triton` 中 `do_bench` 的 L2 cache flush 真实源码机制及其 `zero_()` dirty lines 副作用。
  3. 能从数学上证明为什么跨算子汇总 speedup 必须用**几何平均**或**加权总耗时**而非算术平均，并会计算 **Bootstrap 置信区间**与 **Wilcoxon 配对检验**。
  4. **核心实战能力**：能在 2 × RTX 5070 Ti（优先远程原生 Linux）上写出抗抖动、防弱基线、带统计显著性判定的微基准评测脚本。

---

## 3. 技术背景与演进

1. **微基准工程标准化（Triton `do_bench` 与 NVIDIA NVML/Nsight）**：Triton 社区确立了“warmup + L2 cache flush + CUDA Event + 分位数返回”的工业界默认微基准范式；NVIDIA 官方性能调优文档强调固定频率（`nvidia-smi --lock-gpu-clocks`）与功耗上限控制。
2. **AI Kernel Benchmark 的基线与指标觉醒（2025–2026）**：`[论文方法]` 早期 `KernelBench`（2025.02）因默认关闭 TF32、未强制统计峰值显存而产生虚高加速比；2026 年 `KernelBench-Verified`（`2607.16241`）补齐 TF32 强基线与峰值显存追踪；`Beyond Speedups`（2026.12）进一步提出以 **Capability（相对硬件 SOL 上限占比）** 替代易被弱基线操纵的单纯 speedup；`FastKernels`（`2605.23215`）则系统区分了孤立微基准与端到端推理吞吐的断层。

---

## 4. 核心概念与底层机制

### 4.1 三种计时机制的物理含义与适用研究问题

| 计时方式 | 测量区间（物理含义） | 优点 | 缺陷与陷阱 | 适用研究问题 |
|---|---|---|---|---|
| **Host Timing**（`sync → time.perf_counter() → fn() → sync`） | CPU 调度 + Python/C++ dispatch + kernel launch + GPU 执行 + 同步开销 | 反映真实端到端单步主机延迟 | 包含主机侧抖动与 `sync` 延迟，对微秒级小 kernel 噪声极大 | 评估 **Python/C++ 包装层开销**、CPU-bound 端到端小算子延迟 |
| **CUDA Event Timing**（`start.record() → fn() → end.record() → device_sync`） | GPU 时间轴上从首条指令发射到末条指令完成（含多 kernel 间设备侧间隙） | 剥离主机端同步与 Python 计时开销，亚微秒级精度 | 若未全设备同步易被辅助 stream 作弊；受单次 launch 间隙影响 | **单/融合 GPU Kernel 性能对比的主力标准方法** |
| **CUDA Graph Timing**（录制 $K$ 次调用进图 → `graphLaunch` 计时除以 $K$） | 纯 GPU 侧连续执行时间，几乎完全剥离 CPU launch 开销 | 极度适合测 5–20 $\mu\text{s}$ 极短 kernel 的纯设备算力/带宽 | **不反映无图场景的 launch 开销**；且若未在图内穿插 L2 flush 会测成热缓存 | 评估 **LLM Decode（开启 CUDA Graph）** 场景下的纯 kernel 收益 |

### 4.2 冷缓存（Cold Cache）vs 热缓存（Warm Cache）

- **热缓存测量（不清空 L2）**：连续运行 100 次同一个 `[1024, 4096]` FP16 RMSNorm（输入仅 8 MB，远小于现代 GPU 数十 MB 的 L2 cache）。从第 2 次开始数据全命中 L2，测出的是 **L2 带宽**而非真实 GDDR/HBM 显存带宽，导致 memory-bound 算子速度被严重高估。
- **冷缓存测量（L2 Cache Flush）**：每次计时间隔向一块大于 L2 容量的独立缓冲写入数据（如 256 MB `zero_()`），强行把旧张量逐出 L2，模拟真实推理中前一层输出尚未驻留或已被大权重冲刷的场景。
- **关键细微点（Dirty Lines 副作用）**：`cache.zero_()` 在 L2 中写满了“值为 0 的脏缓存行（dirty lines）”；紧接着运行你的 RMSNorm 时，GPU 必须一边把这些脏行写回显存、一边把 `x` 读进 L2，测得的耗时略高于纯“干净冷缓存（clean cold cache）”。因此**论文必须明确声明采用冷缓存（`zero_()` flush）还是热缓存，且基线与候选必须用完全一致的缓存协议**。

### 4.3 频率、功耗、温度波动与交错 A/B 测量（Interleaved A/B）

消费级显卡（如 **RTX 5070 Ti**）出厂自带激进的动态 Boost 频率策略：刚启动时温度低，核心频率可能飙高；连续跑 3 分钟搜索后温度上升至功耗/温度墙，频率自动下调 5%–10%。
- **第一选择（原生 Linux 锁频）**：在远程原生 Linux 下，如有权限，实验前执行 `nvidia-smi --lock-gpu-clocks=<freq>,<freq>` 锁定核心与显存频率（具体可锁频段视本机 5070 Ti 驱动支持 `[待核实]`）。
- **第二选择（无锁频权限或受限环境下的交错 A/B）**：切忌“先连跑 50 次基线，再连跑 50 次候选”！必须采用 **Interleaved A/B**：`[flush → Base → flush → Cand] × R 轮`（且每轮随机决定谁先跑），把温度/频率漂移均匀抵消在配对差值 $d_r = T_{\text{base}, r} - T_{\text{cand}, r}$ 中！

### 4.4 强基线选择与多维指标

1. **强基线四阶梯（缺一不可）**：
   - `PyTorch Eager（必须开启 TF32，匹配真实生产默认）`；
   - `torch.compile（TorchInductor 默认与 max-autotune 模式）`；
   - 适用时的厂商/专家库（GEMM 对照 `cuBLAS`，Attention 对照 `FlashAttention` / `SDPA`，Norm 对照 `Liger-Kernel` 或 `apex`/`Triton` 专家实现）；
   - 若研究搜索算法（Ch04），还必须包含 `Triton autotune` 或无反馈 Best-of-N 强基线。
2. **Equal-Budget（等预算）铁律**：对比两个 Agent 方法时，必须把 **总 LLM Token/API 费用** 或 **总 GPU 墙钟评测时间** 对齐到同一预算红线，禁止拿跑了 500 次评估的进化方法去打只跑了 10 次的基线。
3. **峰值显存与 Roofline Capability**：除耗时外，强制记录 `torch.cuda.max_memory_allocated()`（拦截显存暴涨换速度），并参照 `Beyond Speedups` `[B23]` 报告相对硬件理论上限（SOL）的百分比（详见 Ch05 Roofline 推导）。

---

## 5. 数学公式、必要推导与复杂度分析

### 5.1 为什么跨算子汇总 Speedup 必须用几何平均（而非算术平均）？

设在 $M$ 个算子上测得加速比 $s_i = T_{\text{base}, i} / T_{\text{cand}, i}$。
- **算术平均的悖论（可手算反例）**：假设只有 $M = 2$ 个算子：算子 1 加速 $2.0\times$（从 10 ms → 5 ms），算子 2 变慢一半 $0.5\times$（从 10 ms → 20 ms）。
  - 算术平均：$\frac{2.0 + 0.5}{2} = 1.25\times$（错误地告诉你“整体快了 25%”，但实际上总耗时从 20 ms 涨到了 25 ms，**整体变慢了！**）
  - **几何平均（Geomean）**：
    $$\text{Geomean}(s) = \left(\prod_{i=1}^{M} s_i\right)^{1/M} = \exp\!\left(\frac{1}{M}\sum_{i=1}^{M}\ln s_i\right) = \sqrt{2.0 \times 0.5} = 1.00\times$$
    几何平均满足**基准不变性（参考基准互换时倒数对称）**：$\text{Geomean}(T_{\text{base}}/T_{\text{cand}}) = 1 / \text{Geomean}(T_{\text{cand}}/T_{\text{base}})$。
- **面向端到端系统的补充指标——加权总耗时加速比（Weighted Total Time Speedup）**：如果 $M$ 个算子共同构成一个真实 Transformer 层（各自调用频次为 $w_i$），真实端到端加速比不是几何平均，而是**总耗时比**：
  $$S_{\text{total}} = \frac{\sum_{i=1}^{M} w_i T_{\text{base}, i}}{\sum_{i=1}^{M} w_i T_{\text{cand}, i}}$$
  **结论**：跨独立算子基准对比能力用 **Geomean Speedup + $\text{fast}_p$**；评估同一模型内部端到端收益用 **Weighted Total Time Speedup**（受 Amdahl 定律约束）。

### 5.2 统计误差、Bootstrap 置信区间与配对检验

单次均值极易被单次 OS 调度抖动（如 1 次 5 ms 离群毛刺）拉偏。设交错 A/B 测得 $R$ 组配对耗时 $\{(b_r, c_r)\}_{r=1}^{R}$，定义对数加速比样本 $y_r = \ln(b_r / c_r)$：
1. **点估计**：样本中位数 $\hat{s} = \exp(\text{median}(y_1, \dots, y_R))$；
2. **非参数 Bootstrap 95% 置信区间**：有放回重采样 $B = 2000$ 次，每次计算中位数 $\hat{s}^{(b)}$，取第 2.5% 与 97.5% 分位数 $[\hat{s}_{0.025}, \hat{s}_{0.975}]$。**判定准则**：仅当置信区间下界 $\hat{s}_{0.025} > 1.0$ 时，才能宣称候选在统计学上显著快于基线。
3. **Wilcoxon 符号秩检验（配对非参数检验）**：不依赖正态分布假设，检验配对差值 $d_r = b_r - c_r$ 的中位数是否显著大于 0（通常要求 $p < 0.01$）。

**小型手算示例**（`[教学示例]`）：若测得候选相对基线提速点估计为 $1.04\times$，但 95% Bootstrap CI 为 $[0.98\times,\ 1.11\times]$（跨过 $1.0$），则该 4% 差异完全在硬件抖动噪声内，**严禁在论文或搜索决策中宣称提速有效**！

---

## 6. 系统架构、数据流与伪代码

### 6.1 交错 A/B + L2 Flush + Bootstrap 统计计时实现（`[教学示例]`，未实机运行）

```python
import math, random, torch

def interleaved_benchmark_ab(
    base_fn, cand_fn, rotating_inputs, eps: float,
    warmup: int = 10, reps: int = 50, flush_l2: bool = True
) -> dict:
    """
    可信交错 A/B 微基准（需在独立子进程、关闭 CUDA_LAUNCH_BLOCKING 且优先锁频下执行）
    """
    K = len(rotating_inputs)
    outs_b = [torch.empty_like(x) for x, _ in rotating_inputs]
    outs_c = [torch.empty_like(x) for x, _ in rotating_inputs]
    cache = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device="cuda") if flush_l2 else None

    # 1. 充分 Warmup（拉起 GPU Boost 时钟并消化 JIT/workspace 懒初始化）
    for i in range(warmup):
        x, w = rotating_inputs[i % K]
        base_fn(x, w, outs_b[i % K], eps)
        cand_fn(x, w, outs_c[i % K], eps)
    torch.cuda.synchronize()

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)

    def measure_once(fn, x, w, out):
        if cache is not None:
            cache.zero_()
        torch.cuda.synchronize()
        ev_s.record()
        fn(x, w, out, eps)
        ev_e.record()
        torch.cuda.synchronize()  # 全设备同步，防辅助 stream 偷跑
        return ev_s.elapsed_time(ev_e)

    # 2. 随机序交错配对采样（抵消温度与时钟慢漂移）
    base_ms, cand_ms, log_ratios = [], [], []
    rng = random.Random(42)
    for r in range(reps):
        x, w = rotating_inputs[r % K]
        if rng.random() < 0.5:
            tb = measure_once(base_fn, x, w, outs_b[r % K])
            tc = measure_once(cand_fn, x, w, outs_c[r % K])
        else:
            tc = measure_once(cand_fn, x, w, outs_c[r % K])
            tb = measure_once(base_fn, x, w, outs_b[r % K])
        base_ms.append(tb); cand_ms.append(tc)
        log_ratios.append(math.log(tb / tc))

    # 3. 非参数 Bootstrap 95% 置信区间
    boot = []
    for _ in range(2000):
        sample = sorted(rng.choice(log_ratios) for _ in range(reps))
        boot.append(math.exp(sample[reps // 2]))
    boot.sort()
    med_b = sorted(base_ms)[reps // 2]
    med_c = sorted(cand_ms)[reps // 2]
    return {
        "base_median_ms": med_b,
        "cand_median_ms": med_c,
        "speedup_median": math.exp(sorted(log_ratios)[reps // 2]),
        "ci95_low": boot[int(0.025 * len(boot))],
        "ci95_high": boot[int(0.975 * len(boot))],
        "significant_faster": boot[int(0.025 * len(boot))] > 1.0,
    }
```

---

## 7. 代表论文与真实开源源码分析

### 7.1 `triton-lang/triton`：`do_bench` 真实源码路径与机制
- **官方仓库**：`https://github.com/triton-lang/triton`（commit SHA `[待核实]`）
- **核实源码路径与关键函数**：
  - `python/triton/testing.py`：`do_bench(fn, warmup=25, rep=100, grad_to_none=None, quantiles=None, return_mode="mean")`；
  - `third_party/nvidia/backend/driver.py`：`get_empty_cache_for_benchmark()`（分配 `256 * 1024 * 1024` 字节的 int 张量）与 `clear_cache(cache)`（执行 `cache.zero_()`）。
- **设计动机与可复用点**：动态根据单次试跑时间自动决定重复次数（以凑足 `rep=100 ms` 窗口），避免小算子测太少次噪声大、大算子测太多次耗光时间；支持 `quantiles=[0.2, 0.5, 0.8]` 直观暴露方差。
- **已知局限与改造点**：`do_bench` 默认面向友好开发者而非对抗 Agent，需外包 Ch08 的独立子进程、全设备同步与轮换输入才能直接用于 Agent 评测。

---

## 8. 具体案例推演：RMSNorm 在 RTX 5070 Ti 上的冷/热缓存与微基准对比（`[教学示例]`）

设我们评测 `[4096, 4096]` FP16 RMSNorm（输入 `x` 占 32 MB，输出 `y` 占 32 MB，权重 `w` 忽略不计，一读一写共 64 MB 有效流量）：
1. **错误测法（热缓存 + 无交错 + 算术平均）**：不清空 L2 cache，先跑 PyTorch Eager 10 次，再跑候选 CUDA 10 次。由于部分数据残留在 L2 中且卡温变化，测出候选比 Eager 快 `1.62×`，看似大胜。
2. **正确测法（冷缓存 L2 flush + 交错 A/B + 强基线 + Bootstrap CI）**：
   - 加入 `256 MB zero_()` L2 flush，同时对比 **PyTorch Eager**、**`torch.compile`** 与 **候选 `float4` RMSNorm**；
   - 交错跑 50 轮得到：相对 PyTorch Eager 中位加速 `1.48×`（95% CI `[1.45×, 1.51×]`，统计显著），相对 `torch.compile` 中位加速 `1.06×`（95% CI `[1.04×, 1.08×]`，小幅但显著胜出），峰值显存增量 `< 1%`。
3. **微基准 vs 端到端辨析**：当该 RMSNorm 放入真实 7B 模型 decode 时，单步只占整层耗时约 5%–8%（`[教学示例]` 估算）；按 Amdahl 定律，即便单算子快 `1.48×`，端到端整模型提速上限也仅约 2%–3%——这清晰界定了微基准收益与系统端到端收益的物理界限（Ch12 深化）。

---

## 9. 失败条件、适用边界与常见误区

1. **误区 1：在 WSL2 里直接跑正式论文计时对比**
   - *风险*：WSL2 的 GPU 驱动桥接层引入额外主机延迟，且 `nvidia-smi --lock-gpu-clocks` 与 NCU 计数器权限通常受限；正式计时数据必须在远程原生 Linux 上采集。
2. **误区 2：用 `min` 耗时做唯一上报指标**
   - *风险*：在有背景抖动时 `min` 能反映无干扰下限，但在多候选搜索（selection）中取 `min` 会放大正向噪声偏差；科研报告应以 **中位数（Median）+ 95% Bootstrap CI / 四分位距（IQR）** 为主。
3. **误区 3：冷缓存测试却把 `cache.zero_()` 放进 `start.record()` 内部**
   - *后果*：把 256 MB 清零的耗时算进了被测 kernel，所有算子耗时被抹平，彻底失去区分度。

---

## 10. 与 Agent Kernel 研究方向的联系

- **对 Ch04（进化搜索）**：高噪声的测速会导致搜索器把噪声当信号，浪费大量进化代数；交错 A/B 与锁频是高信噪比 fitness 函数的基石。
- **对 Ch11（泛化与选择偏差）**：多候选择优天然产生“赢家诅咒”，本章的 Bootstrap CI 与独立复测协议将在 Ch11 中用于校正选择偏差。

---

## 11. Takeaways

- **选对计时原语**：单算子看 CUDA Event（配全设备 sync），带 launch 端到端看 Host Timing，纯设备微算子看 CUDA Graph 计时。
- **明确冷/热缓存协议**：`triton.testing.do_bench` 用 256 MB `zero_()` 刷冷 L2，注意其 dirty lines 写回效应，保证基线与候选同条件对比。
- **防时钟漂移铁律**：能锁频就锁频（原生 Linux），不能锁频必做随机序 **Interleaved A/B**。
- **汇总用几何平均，系统用加权总耗时，显著性看 Bootstrap CI**：拒绝算术平均 speedup 与无置信区间的单次跑分。

---

## 12. 面试问题、参考答案与进一步追问

### Q1：为什么测量 GPU kernel 耗时不能用 Python `time.time()` 包裹函数直接相减？
- **参考答案**：CUDA kernel 启动是异步的，`fn()` 在 CPU 侧几乎瞬间返回，此时 GPU 甚至还没开始算，`time.time()` 测到的只是 CPU launch 耗时。正确做法是用 CUDA Event 在 GPU stream 上打点（或前后加 `torch.cuda.synchronize()` 测含主机开销的端到端时间），并在防作弊场景下确保全设备同步。
- **进一步追问**：为什么 `triton.testing.do_bench` 要分配 256 MB 张量做 `zero_()`？有没有替代方案？→ *思路*：256 MB 远超主流 GPU L2 容量，通过流式写操作逐出上次迭代残留的输入数据，避免测出虚假热 L2 带宽；缺点是会留下 dirty lines 增加写回开销，替代方案是用只读遍历大数组驱逐或维护多份超大轮换输入池（总量 > 2× L2）。

### Q2：为什么跨算子汇总 speedup 必须用几何平均，而同一模型内部端到端优化要看加权总耗时？
- **参考答案**：算术平均不满足基准互换对称性（2× 和 0.5× 的算术平均是 1.25×，但总耗时其实变慢了），几何平均 $\exp(\frac{1}{M}\sum \ln s_i)$ 才具备乘法尺度一致性；而在同一模型内各算子串行执行且耗时占比不同，端到端加速比由总耗时之比 $\sum w_i T_{\text{base}, i} / \sum w_i T_{\text{cand}, i}$ 决定。

---

## 13. 思考题及参考分析（无需实机运行）

### 思考题 1：Amdahl 定律与单算子微基准选型
某 7B LLM decode 单步总耗时 12 ms，其中线性层 GEMM 占 8.4 ms（70%），Attention 占 2.4 ms（20%），RMSNorm 占 0.6 ms（5%），其余算子占 0.6 ms（5%）。如果 Agent 把 RMSNorm 优化了 3.0×，端到端 decode 最高能提速多少？这对科研选题与论文叙事有何启示？
- **参考分析**：RMSNorm 从 0.6 ms 降到 0.2 ms，省下 0.4 ms，整步从 12.0 ms 降至 11.6 ms，端到端提速仅 $12.0 / 11.6 \approx 1.034\times$（3.4%）。**启示**：RMSNorm 极适合作为研究**验证方法、搜索效率、形状泛化**的清晰可控载体（因为算子干净、边界丰富），但若研究目标是**端到端系统加速（Ch12）**，就必须把视角扩展到占比最高的算子融合（如 RMSNorm+Residual+Linear 或 Attention/GEMM）。

---

## 14. 原始参考文献

### 核心必读（精选 3 篇）
1. **Triton `do_bench` 源码与文档**: OpenAI / Triton Contributors, [github.com/triton-lang/triton](https://github.com/triton-lang/triton) (`python/triton/testing.py`, `third_party/nvidia/backend/driver.py`), [triton-lang.org](https://triton-lang.org/). `[D1]`
2. **KernelBench-Verified**: Meta / FAIR / Stanford, *KernelBench-Verified: Do LLM-Generated Kernels Actually Beat PyTorch?*, 2026.07 (`arXiv:2607.16241`). `[B2]`
3. **Beyond Speedups**: Nayak et al., *Beyond Speedups: Capability, Correctness, and Coverage in Agentic Kernel Generation*, 2026.12 (`[待核实]` arXiv ID). `[B23]`

### 扩展阅读
4. **PyTorch 2 / TorchInductor**: Jason Ansel et al., *PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation*, ASPLOS 2024. `[D2]`
5. **FastKernels**: Gabriele Oliaro et al., *FastKernels: Benchmarking GPU Kernel Generation in Production*, 2026.05/10 (`arXiv:2605.23215`). `[B6]`
