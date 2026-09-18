# CuTe C++ 03 · CUTLASS GEMM 分层架构与 Epilogue Fusion

> 目标：能按"五层拆解"讲清 CUTLASS GEMM，实例化 2.x device GEMM（sm_120 可跑），
> 改 epilogue 不改 mainloop；读懂 3.x collective（sm_120 的生产路径，只读源码）
> 时长：2-3 天 ｜ 前置：02 篇（TiledMMA）、14 章 §3
> 本地材料：`include/cutlass/gemm/`、`examples/00_basic_gemm`（2.x 风格）、
> `examples/cute/tutorial/hopper/`（只读）、`media/docs/efficient_gemm.md`（必读分层图）、
> `include/cutlass/gemm/collective/sm120_mma_tma.hpp`（sm_120 生产路径）

---

## 1. 为什么 CUTLASS 要分层：一句话动机

GEMM 的优化空间 = tile 形状 × 指令选择 × 流水线组织 × 数据类型 × epilogue 操作，
组合爆炸。CUTLASS 的应对：**把每个决策固定成一层模板参数，层间接口标准化**——
换指令不动分块逻辑，换 epilogue 不动 mainloop。14 章 §3.3 的 epilogue fusion
之所以"不改 mainloop 一行代码"，靠的就是这个分层。

## 2. CUTLASS 2.x 五层拆解

```
device    cutlass::gemm::device::Gemm         ← 你调用的入口：分配、launch、参数检查
  │                                            （02 篇你手写的 kernel 主体 = 下面三层的合体）
  kernel    GemmUniversal / Gemm              ← grid/block 组织、主循环骨架
    threadblock  MmaPipelined + Epilogue      ← block tile、smem 分配、k_tile 流水
      warp      MmaTensorOp                   ← warp tile、fragment 管理
        instruction  mma.sync 16x8x16 (sm_120) ← 单条 PTX 指令 = 02 篇的 MMA_Atom
```

对照你已有的手写经验（P2 的 v1-v4）：

| 你手写的代码段 | CUTLASS 层 |
|------|------|
| `main.cu` 里算 grid/block、launch | device 层 |
| kernel 里 `for (k...)` 主循环 + `__syncthreads()` | kernel + threadblock 层 |
| 每 warp 算 64×32 子块的 fragment 循环 | warp 层 |
| `wmma::mma_sync` / `mma.sync.aligned.m16n8k16` | instruction 层（= CuTe MMA_Atom） |
| 结果乘 alpha 加 beta 写回 | epilogue 层 |

**所以 CUTLASS 没有魔法**——它把你 P2 里每个手工决策做成了可替换的模板参数。

### 实例化（对接 P2 Step 4，可直接跑）

```cpp
#include <cutlass/gemm/device/gemm.h>
using namespace cutlass;

using Gemm = gemm::device::Gemm<
    half_t, layout::RowMajor,          // A: half, row-major
    half_t, layout::RowMajor,          // B
    half_t, layout::RowMajor,          // C
    float,                             // 累加器
    arch::OpClassTensorOp, arch::Sm120,
    gemm::GemmShape<128, 128, 32>,     // threadblock tile ← 和你 P2 v2 的选择对照
    gemm::GemmShape<64, 64, 32>,       // warp tile
    gemm::GemmShape<16, 8, 16>>;       // instruction tile = sm_120 mma.sync (m16n8k16)

Gemm gemm_op;
Gemm::Arguments args({M, N, K}, {A, K}, {B, N}, {C, N}, {C, N}, {1.0f, 0.0f});
gemm_op(args);   // 正确性对 cuBLAS，性能应 ≥ 你的 P2 v4
```

> **sm_120 的两个注意**：① 官方 2.x device GEMM 对 sm_120 的测试集中在 f4/f6/f8
> 窄精度（`test/unit/gemm/device/sm120_tensorop_gemm/`，走 block-scaled mma）；
> fp16/bf16 的 dense GEMM 生产路径是 **3.x collective**（§4 的 `sm120_mma_tma.hpp`）。
> ② 所以上面这段 2.x 实例化主要用来**学五层概念 + 换 tile 做实验**，真上生产的
> fp16 GEMM 在 sm_120 上应看 3.x collective（或直接用 DSL 的 blackwell_geforce 示例）。

**关键实验（P2 Step 5 的素材）**：把三层 tile 改几组（如 256×128×32 / 64×64×64），
跑 `plot_gflops.py` 看 GFLOPS 变化——你会亲手验证"为什么没有万能 tile"
（大 tile 省访存但掉 occupancy，小 tile 反之；sm_120 的 smem 上限 ~100KB/SM——
比 SM75 的 64KB 大，但远小于数据中心 Blackwell 的 228KB，GeForce 又缩了一档）。

## 3. Epilogue Fusion：最后一层的可替换性

mainloop 算完，累加器在寄存器里。epilogue = "写回之前还要做什么"：

```cpp
// 默认：C = alpha*acc + beta*C
using EpilogueOp = epilogue::thread::LinearCombination<half_t, 8, float, float>;

// 换成融合 ReLU（14 章 §3.3 的例子，不改 mainloop 一行）：
using EpilogueOp = epilogue::thread::LinearCombinationRelu<half_t, 8, float, float>;

// 库内还有：LinearCombinationClamp / GELU / Sigmoid / 逐通道 bias / 量化 scale
```

为什么省（用 roofline 语言回答面试）：不融合 = GEMM 写回 C 到 HBM、下一个 kernel
再读回来做激活——**多一趟 HBM 往返**；融合后中间结果根本不出 SM。
对 memory-bound 的 elementwise 部分，省的是纯带宽。

**练习**：给 P2 的 CUTLASS GEMM 换 `LinearCombinationRelu`，验证结果 = relu(cublas)，
并对比"GEMM + 单独 relu kernel"的总耗时。

## 4. CUTLASS 3.x：collective 与 sm_120 的生产路径

3.x 把 threadblock/warp 两层重组为 **CollectiveMma**：

```
2.x: device → kernel → threadblock(MmaPipelined) → warp(MmaTensorOp) → mma
3.x: device → kernel(GemmUniversal) → CollectiveMma = TiledMMA + TMA TiledCopy
                                       ↑ mainloop 流水线由 collective 内部封装
```

变化的原因（面试答法）：
- 3.x 的 mainloop 变成"**producer（TMA 搬数）/ consumer（mma 计算）的 warp specialization
  流水**"，collective 把这套编排封装成可替换组件；
- **GeForce sm_120 没有 wgmma 也没有 tcgen05**，它的性能上限靠 TMA + warp spec 逼近
  （collective 源码在 `sm120_mma_tma.hpp`，fp16/bf16 dense；FP4 走
  `sm120_blockscaled_mma_array_tma.hpp`）；
- **数据中心 sm_100a 更进一步**：tcgen05.mma + TMEM（累加器根本不在寄存器里），
  collective 源码在 `sm90/100` 系列（`70_blackwell_gemm` 示例，你的 5070 Ti 跑不了）；
- 代价：**绑定硬件**——collective 模板参数带 arch tag（`Sm120` / `Sm100`），跨代编译不过。
  这就是"sm_120 用不了 tcgen05 collective"的根因：不是软件版本问题，是 TMEM 硬件不存在。

**只读材料**（为面试攒"我见过"）：
- `examples/cute/tutorial/hopper/`：wgmma + TMA 的最小 CuTe 例子（SM90）
- `examples/70_blackwell_gemm`：3.x tcgen05 collective 完整 GEMM（sm_100a，读思路）
- `include/cutlass/gemm/collective/sm120_mma_tma.hpp`：**你的 5070 Ti 的 dense GEMM 生产路径**
- FlashMLA / FlashInfer（`third_party/`）的 SM90/100 mainloop：工业界同款写法

## 5. FA4 / FlashInfer 用的是哪层？（串起全局）

- **FlashAttention-4**：不用 CUTLASS GEMM 成品，直接用 **CuTe（DSL）** 写
  attention 的 custom mainloop——因为 attention ≠ GEMM（中间夹 online softmax），
  分层模型里没有这一层，但 Layout/Atom/TMA 抽象全部复用。FA4 面向**数据中心 Blackwell
  （tcgen05 + TMEM）**；你的 sm_120 上跑的是 mma.sync 版（cute_dsl 06 篇）。
- **FlashInfer**：C++ CuTe 写 attention/GEMM kernel，同样只用 CuTe 层 + 自写 mainloop。
- **vLLM 的量化 GEMM**：不少是 CUTLASS 2.x/3.x 实例化 + 自定义 epilogue（dequant 融合）。

**结论**：CUTLASS 的 GEMM 成品解决"标准 GEMM + 简单 epilogue"；
attention/反量化这类"GEMM 中间插私货"的场景，业界一致选择**站在 CuTe 层自己写
mainloop**——这就是 cute_dsl + 本系列 01/02 篇值得学到 L3 的原因。

## 6. 本篇练习

1. 实例化上文的 `arch::Sm120` device GEMM（fp16），对 cuBLAS 验正确性、比性能（应 ≥ P2 v4）。
2. 换 3 组 threadblock/warp tile，出 GFLOPS 对比表，解释每组的得失。
3. 换 `LinearCombinationRelu` epilogue，量化"融合省的一趟 HBM 往返"。
4. （只读）画 3.x collective 的 producer/consumer 流水图，标注 TMA / mma.sync /
   warp spec 的位置；再对照 sm100a 版标 tcgen05/TMEM 在哪。
5. 口述题（录音自测 2 分钟）："CUTLASS 把 GEMM 拆成哪几层？sm_120 和 sm_100a 的
   MMA 路径分别是什么？你手写的每段对应哪层？"

**验收**：练习 1-3 的数据进 P2 实验报告；练习 5 能不打磕绊讲完。

## 7. 本篇要点回顾

- 2.x 五层：device → kernel → threadblock → warp → instruction + epilogue；
  每层 = 你手写代码的一段 → 换参数不改结构
- epilogue fusion：累加器写出前插入激活/量化，省一趟 HBM 往返
- 3.x collective = TiledMMA + TMA 的 producer/consumer 封装；sm_120 走
  `sm120_mma_tma.hpp`（mma.sync），sm_100a 走 tcgen05 + TMEM
- attention/反量化场景业界不用 GEMM 成品，站在 CuTe 层自写 mainloop——
  这是学 CuTe 的终极理由
