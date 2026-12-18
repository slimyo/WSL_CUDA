# 第 7 章：【正确性验证专章】Kernel Contract、数值对拍、未定义行为与测试充分性

> **写作位次**：第 4 篇（第二阶段：可信验证与性能评估）
> **连续案例演进（Ch01–Ch03 → Ch07）**：为 FP16/FP32 **RMSNorm CUDA Kernel** 建立完整的 **Kernel Contract**，系统揪出 Ch01 埋下的两个隐蔽缺陷（`row * D` 的 `int32` 索引溢出、非 32 倍数 `blockDim.x` 下的 `__shfl_down_sync` 掩码 UB）与 Ch03 向量化边界问题，并用变异注入验证 Oracle 本身的检出能力。
> **证据标签**：`[论文方法]`、`[作者报告]`、`[第三方复现]`、`[本项目实测]`、`[教学示例]`、`[研究推断]`、`[待核实]`。

---

## 1. 本章解决什么问题

在 Ch03 中，我们的最小可行 Kernel Agent 已经能生成并通过“随机正态输入 + `torch.allclose`”测试的 RMSNorm kernel。但如果你直接相信这个“通过”，就会掉进 2026 年学术界反复揭露的**“正确性幻觉（The Correctness Illusion）”**（`[论文方法]` Sarkar, `arXiv:2606.20128`）：

1. **容差选错的两难**：FP16 累加和并行归约不满足结合律，容差设太紧会误杀合法优化（False Positive），设太松又会放过公式写错、漏加 `eps`、甚至全零输出的致命 bug（False Negative）。
2. **输入分布与形状盲区**：只用 1–5 组标准正态分布 $\mathcal{N}(0, 1)$ 与 2 的幂次 shape（如 `4096 × 4096`）测试，几乎永远抓不到非整除尾块越界、大张量 `int32` 乘法溢出、non-contiguous stride 错位、以及极大/极小值触发的 FP16 溢出（`Inf`/`NaN`）。
3. **静默未定义行为（UB）与并发竞态**：GPU 越界读写掉进 allocator 的 padding 区域时不会立刻崩溃，shared memory 缺少 `__syncthreads()` 在单次执行中可能恰好碰巧读到正确值，普通数值对拍完全不可见。
4. **验证器自身缺乏度量**：你写了一套测试脚本，你怎么知道这套脚本是“铁壁”还是“筛子”？

**本章解决的核心问题**：从显式 **Kernel Contract（算子契约）** 出发，系统推导浮点误差传播模型，厘清 `compute-sanitizer` 的能力边界与盲区，引入 **Property-Based Testing**、**Mutation Testing（变异测试）** 与 **固定预算下的分层验证漏斗**，使你能够独立设计高检出率、可量化充分性的 GPU Kernel 动态验证框架。

---

## 2. 前置知识与学习目标

- **前置知识**：已掌握 Ch01–Ch03；熟悉 IEEE-754 浮点格式（FP32/FP16/BF16/FP8）与 CUDA 内存层级/warp 执行模型。
- **核心学习目标（学完后可独立运用的能力）**：
  1. 能为任意 GPU 算子编写无歧义的 **Kernel Contract**（输入合法域、数值契约、状态与显存副作用、并发与终止保证）。
  2. 能基于机器精度 $\epsilon_{\text{mach}}$ 与归约深度推导不同精度下的合理误差界，区分“合法浮点重排误差”与“真实逻辑缺陷”。
  3. 掌握 NVIDIA `compute-sanitizer` 四件套（`memcheck` / `racecheck` / `initcheck` / `synccheck`）的底层原理、减速代价与三大覆盖盲区。
  4. 能用 **变异测试（Mutation Score）** 量化并改进自己验证器（Oracle）的真实缺陷检出率，并设计固定预算下的分层动态验证流水线。

---

## 3. 技术背景与演进

1. **传统软件测试的经典基石**：Claessen & Hughes（ICFP 2000）提出 **QuickCheck（Property-Based Testing）**，不再手工枚举孤立输入，而是声明输入域生成器与必须恒成立的数学性质（如缩放不变性、置换不变性）；Jia & Harman（IEEE TSE 2011）系统总结了 **Mutation Testing（变异测试）**——向程序故意注入微小语法/语义故障（mutants），用“测试集能杀死多少变异体”来反过来评测测试集本身的质量。
2. **LLM GPU Kernel 暴露出的“正确性幻觉”（2025–2026）**：早期 benchmark 沿用单 shape、小样本 `torch.allclose` 校验。2026 年中起，多篇一手工作集中揭露这一盲区：
   - `The Correctness Illusion`（`arXiv:2606.20128`, 2026.06）实证固定 shape 小样本 `allclose` 存在系统性乐观偏差；
   - `Measuring the Checker`（`arXiv:2609.22220`, 2026.09）将变异分析引入 KernelBench/TritonBench 审计 oracle 弱点；
   - `KernelMutate`（`arXiv:2611.15441`, 2026.11）系统评估了受控故障与替换测试下的验证可靠性，实证常规 5-draw 锚点测试放过了 548/838 CUDA 候选中的大量 `dtype`-only 限制与原生 FP32 失败 witness，并对比了 source-guided 与 independent testing 的成本-覆盖率权衡；
   - `cuFuzz`（NVIDIA Research, 2026.03）与 `GPU-Fuzz`（2026.02）把覆盖率引导与张量约束求解引入 GPU kernel 缺陷挖掘。

---

## 4. 核心概念与底层机制

### 4.1 Kernel Contract（算子契约）的四维定义

仅仅给出一段 `def ref(x, w): ...` 并不是完整的正确性规格。工程级验证必须把隐含假设全部显式化为 **Kernel Contract**：

1. **输入合法域（Preconditions / Valid Domain）**：
   - *Shape 域*：允许的维度范围（如 `rows >= 1, D >= 1`；是否允许 `D` 为素数、奇数、大于 `blockDim.x`、或 `rows * D > 2^31 - 1`）；是否允许零维/空张量（`rows == 0`）。
   - *Layout 与对齐*：是否要求最后一维连续（`stride(-1) == 1`）、基地址 16 字节对齐，还是必须支持任意非连续切片（non-contiguous stride）。
   - *Dtype 与特殊值*：输入/权重/输出 dtype 组合（如 FP16/BF16 输入输出 + FP32 内部累加）；遇到极大值（接近 FP16 上限 `65504`）、次正规数（subnormal）、全零行、`NaN`/`Inf` 时的预期行为。
2. **数值契约（Numerical Specification）**：
   - 明确以更高精度参考（如 FP32/FP64 数学参考 cast 回目标 dtype）为真值基准，还是以 PyTorch 原生同精度算子为基准；
   - 定义按输入规模与精度参数化的误差界（`atol`, `rtol`, ULP 或相对 $L_2$ 误差），避免全算子一刀切写死 `1e-2`。
3. **状态与内存副作用契约（State & Side-Effect Contract）**：
   - **只读输入不可变**：调用后输入张量 `x`、`w` 的哈希/比特内容必须与调用前逐比特一致（拦截原地篡改输入的 bug 或作弊）；
   - **输出独立性**：不得依赖输出 buffer 调用前的旧值（通过内存投毒检查，Ch08 深化）；
   - **全局状态洁净**：不得残留未完成异步 stream 工作，不得篡改 PyTorch/CUDA 全局状态（如 `torch.backends.cuda.matmul.allow_tf32`、默认 stream、RNG 状态）；
   - **显存与图捕获约束**：峰值临时显存不超预算，若用于推理 decode 路径需满足 CUDA Graph 可捕获性。
4. **并发与终止契约**：对合法域内任意输入，保证无越界、无数据竞争（DRF）、无未初始化读取、无屏障分歧与死锁。

### 4.2 浮点非结合律与数值容差设计

**实际问题**：并行 GPU 归约（如树形 warp shuffle + block 归约）把求和顺序从串行的 `(((a+b)+c)+d)` 变成了并行树 `(a+b)+(c+d)`。由于 IEEE-754 浮点加法不满足结合律，即使两个实现数学上完全等价，输出也会存在微小差异。

**常见浮点格式关键参数**：

| 格式 | 指数位 | 尾数位 | 机器精度 $u = 2^{-(p)}$（half-ULP） | 最大有限值 | 典型风险 |
|---|---|---|---|---|---|
| FP32 | 8 | 23 | $2^{-24} \approx 5.96 \times 10^{-8}$ | $3.4 \times 10^{38}$ | 大规模归约大数吃小数 |
| FP16 | 5 | 10 | $2^{-11} \approx 4.88 \times 10^{-4}$ | $65{,}504$ | **极易平方溢出（$|x| > 256 \Rightarrow x^2 > 65504 \to \text{Inf}$）** |
| BF16 | 8 | 7 | $2^{-8} \approx 3.91 \times 10^{-3}$ | $3.4 \times 10^{38}$ | 尾数极短，直接累加精度严重退化 |
| FP8 (E4M3) | 4 | 3 | $2^{-4} = 6.25 \times 10^{-2}$ | $448$ | 动态范围极窄，高度依赖 scaling factor |

**关键结论**：在 RMSNorm 中，若 `x` 为 FP16 且含数值 `300.0`，直接在 FP16 下算 `v * v` 会立刻溢出成 `Inf`，必须先 `__half2float` 升到 FP32 累加。因此测试集**必须包含大幅值分布（如 $[-500, 500]$）**，否则永远抓不出“偷懒在 FP16 里直接求平方和”的致命 bug！

### 4.3 `compute-sanitizer` 四件套机理、开销与盲区

NVIDIA 官方工具 `compute-sanitizer`（取代旧版 `cuda-memcheck`）是动态捕获 GPU 未定义行为的主力工具（`[论文方法/官方文档]` NVIDIA Compute Sanitizer User Manual `[C12]`）：

| 子工具 | 检测对象 | 核心盲区与局限（面试与科研必知） |
|---|---|---|
| **`memcheck`** | Global / Local / Shared 内存越界与未对齐访问、设备堆溢出、CUDA API 错误、内存泄露 | **盲区 1（Padding 吸收）**：小幅越界若落入 allocator 预留的对齐 padding 区可能漏报（可用 `--padding=n` 缓解）；**盲区 2（路径覆盖）**：只检查实际执行到的分支 |
| **`racecheck`** | 同一 Thread Block 内 **Shared Memory** 的 RAW / WAR / WAW 数据竞争 | **核心盲区：完全不检查 Global Memory 数据竞争！**（例如多个 block 通过全局内存通信或未同步写入同一地址，或同一 block 经 global memory 竞态，`racecheck` 全部沉默） |
| **`initcheck`** | 读取未初始化的 **Device Global Memory** | **核心盲区：主要针对 Global Memory**，不能以同等机制全面覆盖未初始化寄存器/局部栈变量与所有共享内存复杂模式 |
| **`synccheck`** | 非法同步原语用法（如屏障分歧、部分线程跳过 `__syncthreads()`、非法 `mbarrier`/`cuda::barrier`） | 仅能捕获**当前运行输入所触发的执行路径**上的分歧；若分歧只发生在 `D % 32 != 0` 而测试只跑了 `D = 4096`，`synccheck` 报告 0 错误 |

- **开销特征**：运行时二进制插桩通常带来**数倍至数十倍减速**及额外设备显存占用（追踪元数据位图）；虽然新版 CUDA 提供编译期插桩（如 `-fdevice-sanitize=memcheck`）降低部分运行开销，仍会增加编译耗时。因此在 2×RTX 5070 Ti 上，**绝不能对搜索中的每个候选盲目跑全套四件套**，而必须放入分层验证漏斗中按条件触发。

### 4.4 Property-Based Testing、Mutation Testing 与分层验证漏斗

- **Property-Based Testing（属性测试）**：对 RMSNorm 而言，无需只靠单点随机数，可以直接测试数学不变性：
  - *正缩放不变性*：当 `eps = 0` 且 `c > 0` 时，$\text{RMSNorm}(c \cdot x, w) = \text{RMSNorm}(x, w)$；
  - *全常数行性质*：当某行全为常数 $a \neq 0$ 时，输出应恒等于 $\frac{a}{\sqrt{a^2 + \epsilon}} \cdot w$；
  - *行独立性*：修改第 $r$ 行输入，绝不应影响任何 $r' \neq r$ 行的输出（瞬间抓住跨行越界写脏数据或错误的 `blockIdx.x` 偏移）。
- **Mutation Testing（变异测试）**：把 Oracle 自己当成被测对象。人为向参考正确 kernel 注入 $K$ 类典型 GPU 变异体（如：去掉尾部边界 `if (col < D)`、删掉一个 `__syncthreads()`、把 FP32 累加改成 FP16、改错 stride 步长、把 `rsqrtf(x + eps)` 的 `eps` 去掉），计算**变异杀死率（Mutation Score）**：
  $$\text{Mutation Score} = \frac{\text{被 Oracle 拦截的等价外变异体数}}{\text{总非等价变异体总数}}$$
  `[论文方法]` `Measuring the Checker` (`2609.22220`) 与 `KernelMutate` (`2611.15441`) 均证明：常规小样本正态对拍的 Mutation Score 远低于预期，只有结合多分布、边界 shape 与 sanitizer 才能拉高检出率。
- **固定预算下的四层动态验证漏斗（Tiered Verification Funnel）**：
  - **L0 静态契约与反退化预检（毫秒级）**：检查入口签名、禁用 API、PTX 非空检查、提取候选代码中的常量/tile 尺寸（用于代码感知边界输入生成）。
  - **L1 快速核心对拍（~0.1–0.3s）**：少量核心 shape + 1 组素数边界 shape + 只读输入不变性检查 + 内存投毒，迅速淘汰 80%+ 明显错误候选。
  - **L2 深度多分布与契约压力测试（~0.5–1.5s）**：仅对通过 L1 的候选触发——覆盖 4 种数值分布（标准正态、大幅值/极小值、全零/常数、稀疏/病态）、非整除/素数 shape、non-contiguous stride 与数学属性检验。
  - **L3 `compute-sanitizer` 深度 UB 体检（数秒–数十秒）**：仅对**刷新当前最优 speedup 或进入 Top-K** 的高价值候选在 GPU 1 独立子进程触发 `memcheck` + `racecheck` + `synccheck` + `initcheck`（配合边界 shape 输入确保走到尾块分支！）。

---

## 5. 数学公式、必要推导与复杂度分析

### 5.1 浮点累加误差传播与容差推导（Higham 模型）

在 IEEE-754 浮点算术中，单次基本运算满足 $\text{fl}(a \circ b) = (a \circ b)(1 + \delta)$，其中 $|\delta| \le u$（$u$ 为单位舍入误差：FP32 下 $u \approx 5.96 \times 10^{-8}$，FP16 下 $u \approx 4.88 \times 10^{-4}$）。

对于长度为 $D$ 的向量求平方和 $S = \sum_{j=1}^{D} x_j^2$：
- **串行累加（深度 $D$）**：最坏情况误差界满足 $|\hat{S} - S| \le \gamma_D \sum_{j=1}^{D} x_j^2$，其中 $\gamma_n = \frac{n u}{1 - n u} \approx n u$；
- **并行二叉树归约（深度 $\lceil \log_2 D \rceil$）**：每层最多引入 1 次舍入误差，最坏相对误差界大幅收紧为：
  $$|\hat{S}_{\text{tree}} - S| \le \gamma_{\lceil \log_2 D \rceil + 1} \sum_{j=1}^{D} x_j^2 \approx (\lceil \log_2 D \rceil + 1) u \cdot S$$
- **高概率（统计）误差界**：当舍入误差近似独立零均值时，标准差按 $\sqrt{D} u$（串行）或 $\sqrt{\log_2 D} u$（树归约）增长。

**小型可手算数值示例（FP16 输入、FP32 累加 RMSNorm，$D = 4096$）**（`[教学示例]`）：
- FP32 内部累加的树归约相对误差：$(\log_2 4096 + 1) \cdot u_{\text{fp32}} = 13 \times 5.96 \times 10^{-8} \approx 7.75 \times 10^{-7}$；
- 但最终结果写回 FP16 输出时，**最后一次 FP32 → FP16 量化舍入**会引入高达 $u_{\text{fp16}} = 4.88 \times 10^{-4}$ 的相对误差（比内部 FP32 累加误差大近 3 个数量级！）；
- 因此，FP16 输出的合法相对误差主要受限于输出量化本身：合理容差应设在 `rtol` $\approx 2\times 10^{-3} \sim 5\times 10^{-3}$（约 4–10 个 FP16 half-ULP）、`atol` $\approx 10^{-3}$ 级别；若盲目放宽到 `atol = 0.05`，则允许把输出数值改错 5% 以上，极易放过真实 bug。
- **失效边界**：当输入存在剧烈抵消（catastrophic cancellation，如 Softmax 未减最大值前指数爆炸、或 LayerNorm 求均值方差用单遍 $\mathbb{E}[x^2] - (\mathbb{E}[x])^2$ 在大均值小方差输入上）时，相对误差会按条件数 $\kappa$ 急剧放大——此时误差超标**不是容差太紧，而是算法本身数值不稳定**！

### 5.2 分层验证漏斗的期望时间节省推导

设搜索共评估 $N$ 个候选，L1 拦截率 $r_1$（耗时 $t_1$），L2 拦截率 $r_2$（耗时 $t_2$），最终只有占比 $\alpha \ll 1$ 的候选进入昂贵的 L3 `compute-sanitizer`（耗时 $t_3$）。
- **无漏斗全检耗时**：$T_{\text{flat}} = N (t_1 + t_2 + t_3)$；
- **分层漏斗期望耗时**：
  $$T_{\text{funnel}} = N \left[ t_1 + (1 - r_1) t_2 + \alpha t_3 \right]$$

**小型数值示例**（`[教学示例]`）：设 $N = 200$ 候选，$t_1 = 0.2\,\text{s}$，$t_2 = 1.0\,\text{s}$，$t_3 = 15.0\,\text{s}$，$r_1 = 0.70$，仅 $\alpha = 0.08$（16 个刷新最优的候选）进 L3：
- 全检耗时：$200 \times 16.2 = 3240\,\text{s}$（54 分钟）；
- 漏斗耗时：$200 \times (0.2 + 0.3 \times 1.0 + 0.08 \times 15.0) = 200 \times 1.7 = 340\,\text{s}$（5.7 分钟）——**验证时间缩短约 89.5%**，且所有进入最终交付集的候选都完整经过了 L3 体检。

---

## 6. 系统架构、数据流与伪代码

### 6.1 分层验证漏斗数据流

```mermaid
flowchart LR
    Cand["候选 Kernel\n(已通过编译)"] --> L0["L0 静态契约预检\n签名 / 禁用 API / 常量提取"]
    L0 -->|失败| Fail["结构化失败诊断\n回传 Agent"]
    L0 -->|通过| L1["L1 快速核心对拍\n基础+素数 shape / 投毒 / 只读检查"]
    L1 -->|失败| Fail
    L1 -->|通过| L2["L2 多分布与属性压测\n4 分布 / 非连续 stride / 缩放不变性"]
    L2 -->|失败| Fail
    L2 -->|通过| Gate{"是否刷新最优\n或进入 Top-K?"}
    Gate -->|否| PassFast["标记 L2 通过\n记录初测耗时"]
    Gate -->|是| L3["L3 compute-sanitizer\nmemcheck + racecheck + synccheck + initcheck\n(边界 shape 触发尾块路径)"]
    L3 -->|发现 UB| Fail
    L3 -->|0 错误| Certified["认证候选\n准入精准计时"]
```

### 6.2 Kernel Contract 验证器核心骨架（`[教学示例]`，未实机运行）

```python
import torch

def generate_contract_cases_rmsnorm(dtype=torch.float16, device="cuda"):
    """为 RMSNorm 生成覆盖合法域、边界与病态分布的契约测试套件"""
    cases = []
    # 1) 核心与非整除/素数 shape（专抓向量化尾块与 warp mask bug）
    shapes = [(1, 1), (1, 31), (7, 129), (16, 4096), (32, 4100), (128, 3073)]
    for rows, D in shapes:
        # 多分布：标准正态 + 大幅值(抓 FP16 平方溢出) + 极小值(抓 eps 丢失) + 全零行
        x_norm  = torch.randn(rows, D, dtype=dtype, device=device)
        x_large = torch.empty(rows, D, dtype=dtype, device=device).uniform_(-400.0, 400.0)
        x_small = torch.randn(rows, D, dtype=dtype, device=device) * 1e-3
        x_zero  = torch.zeros(rows, D, dtype=dtype, device=device)
        w = torch.randn(D, dtype=dtype, device=device)
        for name, x in [("normal", x_norm), ("large_val", x_large), ("small_val", x_small), ("zeros", x_zero)]:
            cases.append((f"{rows}x{D}_{name}", x, w, 1e-5))

    # 2) 非连续内存布局测试（sliced view，stride != contiguous）
    big = torch.randn(64, 512, dtype=dtype, device=device)
    cases.append(("non_contiguous_slice", big[::2, ::2], torch.randn(256, dtype=dtype, device=device), 1e-5))
    return cases

def check_rmsnorm_contract(cand_fn, cases) -> dict:
    """检查数值契约 + 只读输入不可变 + 输出投毒隔离 + 行独立性"""
    for name, x, w, eps in cases:
        x_clone = x.clone()
        w_clone = w.clone()
        # 高精度 FP32 数学参考真值
        x_f32, w_f32 = x.float(), w.float()
        ref = (x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps) * w_f32).to(x.dtype)

        # 预填 NaN 投毒输出 buffer（拦截跳过写入/复用旧内存）
        out = torch.full_like(x, float("nan"))
        cand_fn(x, w, out, eps)
        torch.cuda.synchronize()

        # 契约 1：输入只读不可变
        if not (torch.equal(x, x_clone) and torch.equal(w, w_clone)):
            return {"ok": False, "case": name, "error_type": "CONTRACT_INPUT_MUTATED"}
        # 契约 2：无意外 NaN/Inf
        if torch.isnan(out).any() or torch.isinf(out).any():
            return {"ok": False, "case": name, "error_type": "NUMERICAL_NAN_OR_INF"}
        # 契约 3：精度匹配容差（FP16 输出量化界主导）
        if not torch.allclose(out, ref, rtol=3e-3, atol=1e-3):
            diff = (out.float() - ref.float()).abs()
            idx = torch.unravel_index(diff.argmax(), diff.shape)
            return {
                "ok": False, "case": name, "error_type": "NUMERICAL_MISMATCH",
                "max_abs_err": float(diff.max()), "worst_coord": [int(i) for i in idx],
                "cand_val": float(out[idx]), "ref_val": float(ref[idx]),
            }
    return {"ok": True}
```

---

## 7. 代表论文与真实开源源码分析

1. **`The Correctness Illusion in LLM-Generated GPU Kernels`**（Dipankar Sarkar, ASU, `arXiv:2606.20128`, 2026.06/07）：
   - `[论文方法]` 系统审计了 KernelBench、TritonBench 与 GEAK 的验证协议，指出固定 shape、小样本 `allclose` 存在系统性乐观偏差，大量含边界和逻辑缺陷的 LLM kernel 被误认证为正确。
2. **`KernelMutate: Mutation-Guided Validation of Generated GPU Kernels`**（Li et al., `arXiv:2611.15441`, 2026.11）：
   - `[论文方法]` 与 `[作者报告]` 利用受控故障与替换测试评估验证可靠性，发现在常规 5-draw 锚点测试下 838 个 CUDA 候选中虽有 548 个通过，但深入审查暴露出大量未标明的 `dtype`-only 限制与原生 FP32 失败 witness；同时系统对比了 source-guided testing 与 independent testing 的成本-覆盖率权衡，提出报告 **witness domains** 与 **observation coverage**。
3. **`Measuring the Checker: Mutation Analysis for GPU-Kernel Benchmark Oracles`**（Du et al., `arXiv:2609.22220`, 2026.09）：
   - `[论文方法]` 对 GPU kernel benchmark 自身的校验器做变异分析，量化宽松浮点容差与弱测试集对语法/语义变异体的漏检率。
4. **`cuFuzz`**（NVIDIA Research, 2026.03）与 **NVIDIA Compute Sanitizer**：
   - `[论文方法]` `cuFuzz` 结合 NVBit 实现设备侧覆盖率引导与 host-device 净化解耦，解决传统 GPU fuzzing 缺少设备覆盖反馈与高误报的难题。

---

## 8. 具体案例推演：揪出 Ch01/Ch03 RMSNorm 里的 4 个隐蔽缺陷（`[教学示例]`）

回看 Ch01 编译通过的 `rmsnorm_fp16_kernel`（v1）与 Ch03 的向量化版本，逐一演示我们的 Kernel Contract 与分层漏斗如何抓出常规测试漏掉的 4 个真实 bug：

1. **缺陷 1（大张量 `int32` 索引溢出）**：`x[row * D + col]` 中 `row` 和 `D` 都是 `int32`。当测试 shape 放大到 `rows = 1_048_576, D = 4096` 时，`row * D = 4.29 \times 10^9 > 2^{31}-1`，发生有符号整数溢出变负数，直接触发越界读/写！**修复**：改用 `int64_t offset = static_cast<int64_t>(row) * D + col`。
2. **缺陷 2（非 32 倍数 `blockDim.x` 下的 warp 掩码 UB）**：Ch01 中写死 `__shfl_down_sync(0xffffffff, sum_sq, offset)`。若启动配置 `blockDim.x = 100`（最后 1 个 warp 只有 4 个活跃线程），传 `0xffffffff` 意味着承诺 32 个线程全参与同步，在独立线程调度（Volta+ 架构）下构成未定义行为！**修复**：保证 `blockDim.x` 为 32 的倍数，或使用 `__activemask()` 并在归约前清零非活跃通道。
3. **缺陷 3（FP16 大幅值平方溢出）**：若某个 Agent 优化版本为了“省转换指令”把 `v * v` 直接在 `half` 上算，普通 $\mathcal{N}(0, 1)$ 测试完全通过；但一进 L2 的 `large_val`（$[-400, 400]$），`300^2 = 90000 > 65504` 瞬间变 `Inf`，被 `NUMERICAL_NAN_OR_INF` 精准拦截！
4. **缺陷 4（`float4` 向量化对非对齐/素数维度越界）**：Ch03 若未处理 `D = 3073` 或 `non_contiguous_slice`，L1 的素数 shape 与 L3 的 `compute-sanitizer --tool memcheck` 立刻报出 `Invalid __global__ read of size 16` 及精确源行号。

---

## 9. 失败条件、适用边界与常见误区

1. **误区 1：把 `compute-sanitizer` 报告 0 错误当成“绝对无并发 bug”**
   - *真相*：`racecheck` 不查 global memory 竞态，且所有动态 sanitizer 只能检查**被当前输入执行到的代码路径**。如果测试集没覆盖 `D % 8 != 0` 的尾部分支，`memcheck` 和 `synccheck` 永远不会发现尾块里的越界与死锁。
2. **误区 2：对所有算子硬编码同一组 `atol=1e-2, rtol=1e-2`**
   - *真相*：对于输出本身量级在 $10^{-3}$ 的小值张量（如 Softmax 长序列概率分布 $1/4096 \approx 2.4\times 10^{-4}$），`atol=1e-2` 意味着**整个输出全填 0 都能通过 `allclose`**！必须按算子与输出量级动态校核容差，并叠加方差/非退化检查。
3. **误区 3：忘记检验非连续（non-contiguous）输入**
   - *真相*：PyTorch 中切片和转置张量极常见，若 Kernel Contract 明确“仅支持最后一维连续”，必须在入口做 `assert x.is_contiguous()` 或 `.contiguous()` 显式校验，绝不能静默按连续内存错读。

---

## 10. 与 Agent Kernel 研究方向的联系

- **直接衔接 Ch08（Reward Hacking）**：Kernel Contract 中的只读输入检查、输出 `NaN` 投毒、大幅值/全零分布测试，本身就是阻断精度偷换与空跑作弊的基础设施。
- **直接衔接 Ch09（形式化验证）**：本章划清了动态测试的物理天花板（无法穷举所有输入与线程交错、无法检测 global memory 隐蔽竞态），这正是引入 Ch09 形式化验证的根本动机。
- **关联待验证假设 1**：本章的分层验证漏斗（L0–L3）与 `KernelMutate` 变异审计指标，是开展“固定预算下在线验证调度”MVP 实验的直接起点。

---

## 11. Takeaways

- **没有显式 Kernel Contract 就没有严谨验证**：必须同时定义输入合法域、数值契约、状态与显存副作用、并发与终止四维边界。
- **浮点容差必须有数学依据**：FP16 输出的合法误差由最终量化（$u_{\text{fp16}} \approx 4.88\times 10^{-4}$）主导，而内部累加必须走 FP32 防平方溢出。
- **牢记 `compute-sanitizer` 三大盲区**：`racecheck` 只查 shared memory、`initcheck` 限于 global memory、动态工具只覆盖被执行路径。
- **用变异测试（Mutation Score）给验证器本身打分**：先注入已知 bug 测你的 Oracle 能不能全抓出来，再拿它去评测 Agent。
- **用分层验证漏斗平衡精度与速度**：快速 L1/L2 挡掉绝大多数错解，高开销 L3 `compute-sanitizer` 仅对高价值候选触发。

---

## 12. 面试问题、参考答案与进一步追问

### Q1：为什么只用正态分布随机输入和 `torch.allclose(atol=1e-2)` 验证 LLM 生成的 GPU Kernel 非常不可靠？
- **参考答案**：至少存在四重漏洞：① 窄正态分布（值集中在 $[-3, 3]$）测不出 FP16 平方溢出（需大幅值 $>256$）和除零/丢 `eps`（需全零或极小值）；② 对于长序列 Softmax 等小量级输出，`atol=1e-2` 甚至允许全零输出蒙混过关；③ 固定 2 的幂次 shape 测不出非整除尾块越界与 `int32` 溢出；④ 无法发现只读输入篡改、隐蔽越界（落入 padding）和共享内存竞态。
- **进一步追问**：如果两个正确的并行 Softmax 实现因为求和顺序不同，在某个极端元素上出现微小差异，怎么区分这是“合法浮点重排”还是“真实 bug”？→ *思路*：对照高精度（FP64/FP32）数学真值结合 Higham 误差界与条件数检查；若误差远超 $(\log_2 D + 1) u$ 加上输出量化界，或换一组无大数抵消的输入依然超差，即可判定为真实逻辑 bug。

### Q2：`compute-sanitizer` 有哪四个工具？它们各自抓不到什么？
- **参考答案**：`memcheck`（越界/对齐/泄露）、`racecheck`（shared memory 竞态）、`initcheck`（未初始化 global memory 读）、`synccheck`（屏障分歧与非法同步）。三大核心盲区：① `racecheck` 不查 global memory 竞态；② `initcheck` 限于 global memory；③ 全部属于动态分析，只覆盖实际执行到的分支，且小越界落入内存 padding 区可能被掩盖。
- **进一步追问**：怎么在搜索预算有限的前提下用好 `compute-sanitizer`？→ *思路*：放进分层验证漏斗的 L3，只对通过快速多分布对拍且刷新最优/进入 Top-K 的候选触发，并且触发时故意传入**素数/非整除边界 shape**，强迫程序走入尾块与特殊分支。

---

## 13. 思考题及参考分析（无需实机运行）

### 思考题 1：为 Softmax 设计 5 个“高杀伤力”变异体来审计你的 Oracle
假设你写了一套 Softmax 验证脚本，请构造 5 个微小代码变异（每次只改 1–2 行），用来检验你的脚本是否存在漏检。
- **参考分析**：① 删掉 `max_val` 平移（改为直接 `expf(x)`）→ 检验测试集是否包含大幅值（如 $x > 90$）暴露 FP32/FP16 `exp` 溢出；② 删掉行尾 `if (col < D)` 掩码 → 检验是否包含素数维度与 `memcheck`；③ 把 `float sum` 累加改为 `half sum` → 检验是否包含大 `D` 下的精度退化；④ 在 block 归约中删掉一个 `__syncthreads()` → 检验是否运行了 `racecheck`；⑤ 把输出行偏移误写为 `row * blockDim.x + col` → 检验 `D > blockDim.x` 的多步迭代场景。若你的 Oracle 无法 100% 杀死这 5 个变异体，说明验证集尚不充分。

---

## 14. 原始参考文献

### 核心必读（精选 3 篇）
1. **The Correctness Illusion**: Dipankar Sarkar, *The Correctness Illusion in LLM-Generated GPU Kernels*, 2026.06/07 (`arXiv:2606.20128`). `[C9]`
2. **KernelMutate**: Ziyuan Li et al., *KernelMutate: Mutation-Guided Validation of Generated GPU Kernels*, 2026.11 (`arXiv:2611.15441`). `[C11]`
3. **NVIDIA Compute Sanitizer**: NVIDIA Corporation, *Compute Sanitizer User Manual* (Memcheck, Racecheck, Initcheck, Synccheck), [docs.nvidia.com/compute-sanitizer](https://docs.nvidia.com/compute-sanitizer/). `[C12]`

### 扩展阅读
4. **Measuring the Checker**: Mingzhe Du et al., *Measuring the Checker: Mutation Analysis for GPU-Kernel Benchmark Oracles*, 2026.09 (`arXiv:2609.22220`). `[C10]`
5. **cuFuzz**: NVIDIA Research, *cuFuzz: Hunting CUDA Bugs at Scale*, 2026.03. `[C12]`
6. **QuickCheck & Mutation Testing 经典**: Koen Claessen & John Hughes, *QuickCheck*, ICFP 2000; Yue Jia & Mark Harman, *An Analysis and Survey of the Development of Mutation Testing*, IEEE TSE 2011. `[C12]`
