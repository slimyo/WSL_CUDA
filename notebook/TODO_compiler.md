# AI 编译器学习大纲（面向秋招：AI Infra 算子 / 推理框架方向）

> **定位**：掌握 AI 编译器的整体概念，能读懂主流编译栈的设计、会用、会调试，能在面试中讲清楚原理。不要求能写一个工业级编译器。
> **读者背景**：熟悉 CUDA / CuTe 算子开发和 PyTorch 扩展注册，没有接触过编译器。
> **用法**：每章对应一到两个 notebook，交给 agent 按文末的"Notebook 编写规范"生成，再自己学。

---

## 总览

### 学习路线

```mermaid
flowchart LR
  C0["0 全景"] --> C1["1 编译原理最小集"]
  C1 --> C2["2 计算图与图优化"]
  C2 --> C3["3 PyTorch 2 编译栈 ★"]
  C1 --> C4["4 张量程序与调度原语 ★"]
  C4 --> C5["5 Triton ★"]
  C3 --> C5
  C4 --> C6["6 TVM"]
  C1 --> C7["7 MLIR"]
  C7 --> C8["8 XLA / JAX"]
  C5 --> C9["9 自动调优与代价模型"]
  C3 --> C10["10 动态形状"]
  C3 --> C11["11 量化与低精度"]
  C5 --> C12["12 推理部署编译栈 ★"]
  C11 --> C12
  C10 --> C12
  C8 --> C13["13 分布式编译（选学）"]
  C12 --> C14["14 综合项目与面试"]
```

### 章节优先级与建议用时

| 章 | 主题 | 优先级 | 建议用时 | 对秋招的价值 |
|---|---|---|---|---|
| 0 | 全景与岗位地图 | ★ | 0.5 天 | 建立坐标系 |
| 1 | 编译原理最小集 | ★ | 1.5 天 | 听懂 IR / Pass / Lowering |
| 2 | 计算图与图级优化 | ★ | 2 天 | 面试高频：算子融合 |
| 3 | PyTorch 2 编译栈 | ★★ | 3 天 | 推理框架岗必问 |
| 4 | 张量程序与调度原语 | ★★ | 2 天 | 连接算子开发与编译器 |
| 5 | Triton | ★★ | 3 天 | 算子岗加分项，很多公司在用 |
| 6 | TVM | ☆ | 1.5 天 | 了解思想：TE / TensorIR / 自动调度 |
| 7 | MLIR | ★ | 2 天 | 编译器岗基础设施 |
| 8 | XLA / JAX | ☆ | 1 天 | 了解 HLO 和融合策略 |
| 9 | 自动调优与代价模型 | ★ | 1 天 | 面试常问"怎么选 tile" |
| 10 | 动态形状 | ★ | 1 天 | 推理场景的核心难点 |
| 11 | 量化与低精度编译 | ★ | 1.5 天 | 推理岗高频 |
| 12 | 推理部署编译栈 | ★★ | 2.5 天 | TensorRT / vLLM / CUDA Graph |
| 13 | 分布式与大模型编译 | ☆ | 1 天 | 选学 |
| 14 | 综合项目与面试题 | ★★ | 3 天 | 简历项目 |

合计约 4～5 周。时间紧时按 ★★ → ★ → ☆ 的顺序取舍。

### 环境建议

- **Linux 或 WSL2**：torch.compile 的 Inductor、Triton、TVM 在原生 Windows 上支持都不完整。
- **RTX 50 系（sm_120）**：需要 PyTorch ≥ 2.7（CUDA 12.8 版本）和配套的 Triton 3.x。
- **版本**：在每个 notebook 开头固定版本号，例如 `torch==2.x`、`triton==3.x`、`mlc-ai / tvm`（选学章节）。

---

## 第 0 章 全景：AI 编译器是什么、在哪里

**目标**：画出"模型 → 硬件"的完整技术栈，知道编译器解决什么问题，以及它和手写算子库是什么关系。

**核心知识点**
- 为什么需要 AI 编译器：
  - 算子数量 × 硬件种类 × dtype × shape，组合爆炸。
  - 手写算子之间存在融合机会，单个算子库发现不了。
  - 框架开销：Python、算子调度、kernel launch。
- 分层结构：
  - 前端：图捕获。
  - 中端：图级 IR 和图优化。
  - 后端：算子级 IR、调度、代码生成。
  - 运行时：内存、stream、CUDA Graph。
- 主流系统一览：
  - PyTorch 2（Dynamo + Inductor）、XLA / JAX、TVM、MLIR 系（IREE、torch-mlir、Triton）、TensorRT、ONNX Runtime。
- 编译器 vs 算子库：cuBLAS、CUTLASS、FlashAttention、FlashInfer 在编译栈中的位置。编译器通常"调用库处理 GEMM 和注意力，自己生成其余融合 kernel"。
- 岗位地图：算子开发、推理框架、AI 编译器、图优化、模型部署，各自做什么、技术栈有什么交集。

**Notebook 实践**
- 用同一个小模型（MLP 或单层 Transformer）分别跑 eager、`torch.compile`、ONNX Runtime（可选），对比时间，并用 profiler 看 kernel 数量的变化。

**自检题**
1. 编译器融合 kernel 能带来什么收益？瓶颈在访存还是在计算？
2. 为什么大部分编译栈仍然调用 cuBLAS 或 CUTLASS 计算 GEMM？

---

## 第 1 章 编译原理最小集

**目标**：掌握读懂 AI 编译器所需的最少编译原理词汇。

**核心知识点**
- IR（中间表示）：
  - 图 IR 和线性 IR。
  - SSA 形式：每个值只赋值一次。
  - 基本块、控制流图（CFG）。
- Pass 和 Pass Manager：分析型 Pass（不改 IR）和变换型 Pass（改写 IR）。
- 经典优化：
  - 常量折叠、死代码消除（DCE）、公共子表达式消除（CSE）、代数化简。
  - 强度削弱、循环不变量外提。
- Lowering（逐层下降）：高层语义逐步翻译成低层表示，最终到 LLVM IR 或 PTX。
- 后端概念：指令选择、寄存器分配、指令调度。只需知道它们存在，以及和 GPU 寄存器 spill、占用率的关系。
- NVIDIA 工具链：CUDA C++ → NVVM / LLVM IR → PTX → SASS（ptxas）。理解 `-Xptxas=-v` 的输出。

**Notebook 实践**
- 用 Python 写一个玩具表达式 IR（Node、Graph），实现常量折叠、CSE、DCE 三个 Pass，打印每个 Pass 前后的 IR。
- 编译一个小的 CUDA kernel，导出 PTX 和 SASS（`cuobjdump -sass`），对照源码找出 load、FMA 和循环。

**自检题**
1. SSA 有什么好处？
2. Pass 的执行顺序为什么重要？举一个顺序不同导致优化效果不同的例子。
3. PTX 和 SASS 有什么区别？

---

## 第 2 章 计算图与图级优化

**目标**：理解深度学习模型怎样表示成计算图，以及图级优化的主要手段。

**核心知识点**
- 图的表示：ONNX、torch.fx Graph、ATen IR。节点即算子，边即张量。
- 图捕获方式及优缺点：
  - tracing（追踪执行）
  - scripting（解析源码）
  - 字节码捕获（Dynamo）
- 图级优化：
  - **算子融合**：
    - 逐元素融合（elementwise）
    - 规约融合（reduction）
    - GEMM / Conv 的 epilogue 融合（bias + 激活 + 残差）
    - 纵向融合（producer–consumer）与横向融合（同一输入的多个分支）
  - 常量折叠、算子替换（例如 Conv + BN 合并）、冗余转置消除。
  - 布局变换：NCHW ↔ NHWC，选择对 Tensor Core 友好的布局。
  - 算子分解（decomposition）：把复杂算子拆成基础算子，便于统一融合。
  - 内存规划：活跃区间（liveness）分析、buffer 复用、原地操作。
- 融合的代价和边界：寄存器压力、重计算、并行度下降，以及什么时候不该融合。
- 用 Roofline 判断融合收益：arithmetic intensity 怎么计算，为什么逐元素算子一定是访存瓶颈。

**Notebook 实践**
- 用 `torch.fx.symbolic_trace` 捕获模型，打印图，写一个把 `Conv2d + BatchNorm2d` 合并的 FX Pass，验证数值一致。
- 写一个"逐元素链路融合"的识别 Pass：找出可以融合的最大连续逐元素子图，并标注出来。
- 手算一个 LayerNorm + GELU 融合前后的访存字节数，估算加速比。

**自检题**
1. 列出三种融合类型，各举一例。
2. 为什么 Softmax 不容易和前面的 GEMM 融合？FlashAttention 是怎样做到的？
3. 内存规划怎样减少峰值显存？

---

## 第 3 章 PyTorch 2 编译栈（重点）

**目标**：搞清楚 `torch.compile` 从 Python 代码到 Triton kernel 的完整流程，会调试 graph break 和重编译，会让自定义算子接入 torch.compile。

**核心知识点**
- **TorchDynamo**：
  - 通过 PEP 523 拦截 Python 帧，分析字节码，捕获 FX 图。
  - Guard：编译结果在什么条件下可以复用（shape、dtype、Python 值）。
  - Graph break：遇到无法追踪的代码时切图，例如数据相关控制流、`print`、不支持的库调用。
  - 重编译与缓存。
- **AOTAutograd**：
  - 前向和反向图联合追踪。
  - 函数化（functionalization）：把原地修改改写成纯函数形式。
  - 算子分解。
  - 和 schema 里 `Tensor(a!)` 的关系。
- **IR 层次**：Torch IR → ATen IR → Core ATen / Prims IR。
- **TorchInductor**：
  - lowering：把 ATen 算子降到 Inductor IR（Pointwise、Reduction、Template）。
  - 调度和融合：决定哪些节点放进同一个 kernel。
  - 代码生成：GPU 上生成 Triton，CPU 上生成 C++ / OpenMP。
  - GEMM 的处理：调用 cuBLAS，或在 max-autotune 下生成 Triton / CUTLASS 模板。
- **编译模式**：`default`、`reduce-overhead`（CUDA Graphs）、`max-autotune`。
- **自定义算子接入**：
  - `torch.library.custom_op` / `TORCH_LIBRARY`。
  - `register_fake`（Meta / Fake 实现）是 torch.compile 追踪自定义算子的前提，也是避免 graph break 的关键。
  - 对照之前 flash-decoding 扩展里的 Meta 注册来理解。
- **调试工具**：
  - `TORCH_LOGS="graph_breaks,recompiles,output_code"`、`torch._dynamo.explain`。
  - `TORCH_COMPILE_DEBUG=1`、depyf、tlparse。
- 导出路径：`torch.export`、AOTInductor（编译成 `.so` 部署）。

**Notebook 实践**
- 编译一个小 Transformer block，用 `TORCH_LOGS=output_code` 导出 Inductor 生成的 Triton 代码，逐段标注每个 kernel 融合了哪些算子。
- 故意写出 graph break（数据相关的 `if`、`.item()`），用 `explain` 定位，再改写消除。
- 改变输入 shape，观察重编译和动态形状（`dynamic=True`）的行为。
- 把一个 CUDA 扩展算子用 `torch.library` 注册，补上 `register_fake`，验证 `torch.compile(fullgraph=True)` 可以通过。
- 对比 `default`、`reduce-overhead`、`max-autotune` 三种模式的延迟。

**自检题**
1. Dynamo 的 guard 检查哪些东西？什么情况会触发重编译？
2. AOTAutograd 为什么要做函数化？
3. Inductor 怎样决定两个节点能否融合？
4. 自定义算子在 torch.compile 下为什么需要 fake 实现？
5. `reduce-overhead` 模式为什么能降低延迟，又有什么限制？

---

## 第 4 章 张量程序与调度原语（重点）

**目标**：理解"算法与调度分离"的思想，能把手写 CUDA 优化（分块、共享内存、向量化）对应到编译器的调度原语上。

**核心知识点**
- Halide 思想：计算（compute）描述"算什么"，调度（schedule）描述"怎么算"。
- 循环变换原语：split、tile、reorder、fuse、unroll、vectorize、parallel、bind（绑定到 blockIdx / threadIdx）。
- 存储原语：cache_read / cache_write（对应共享内存和寄存器分块）、compute_at / compute_inline（对应融合）。
- 张量化（tensorize）：把内层循环替换成硬件指令，例如 MMA / WMMA。
- 依赖分析入门：什么样的循环变换是合法的。多面体模型只需知道名字和思想。
- 从 naive GEMM 到高性能 GEMM：每一步优化对应哪个调度原语。和 CUTLASS / CuTe 的分层分块对照。
- 性能分析：Roofline、占用率、共享内存 bank conflict、访存合并。

**Notebook 实践**
- 用纯 Python / NumPy 写 GEMM 的循环嵌套，手动做 tile 和 reorder，用缓存命中模拟或实测时间观察差异。
- 用 TVM TensorIR 或 Halide（二选一）给 GEMM 写调度：split → reorder → cache_read → bind，打印每一步变换后的循环代码。
- 写一张对照表：手写 CUDA 优化技巧 ↔ 调度原语 ↔ CuTe 概念（local_tile、partition、copy、mma）。

**自检题**
1. 为什么要把计算和调度分开？
2. tile 尺寸受哪些因素约束？
3. compute_at 和算子融合是什么关系？

---

## 第 5 章 Triton（重点）

**目标**：能用 Triton 写常见算子，理解它的编程模型和编译流程，读懂 Inductor 生成的 Triton 代码。

**核心知识点**
- 编程模型：以 block（program）为单位编程，不需要管线程。`tl.program_id`、`tl.arange`、`tl.load` / `tl.store` 加 mask。
- 和 CUDA / CuTe 对比：Triton 自动处理哪些事（线程映射、共享内存、合并访存、流水线），把哪些交给用户（block 尺寸、分块策略）。
- 常用算子写法：
  - vector add
  - fused softmax
  - LayerNorm
  - GEMM（分块 + `tl.dot`）
  - FlashAttention（前向）
- `@triton.autotune`：配置空间（BLOCK_M / N / K、num_warps、num_stages），以及 key 的选择。
- 编译流程：Python AST → Triton IR（TTIR）→ TritonGPU IR（TTGIR，带布局：blocked、mma、shared）→ LLVM IR → PTX → cubin。
- TTGIR 里的关键 Pass：coalesce、流水线（software pipelining）、布局转换的消除。
- 和 PyTorch 的关系：Inductor 生成 Triton；用户写的 Triton kernel 可以通过 `torch.library.triton_op` 接入 torch.compile。

**Notebook 实践**
- 依次实现 vector add、fused softmax、GEMM，和 torch 对比正确性与性能（`triton.testing.do_bench`）。
- 导出一个 kernel 的 TTIR、TTGIR、PTX（`kernel.asm`），标注 layout 和 `tl.dot` 对应的 MMA 指令。
- 对 GEMM 做 autotune，画出不同配置下的性能分布。
- 拿第 3 章 Inductor 生成的 Triton 代码，对照理解其中的 mask、规约和融合。

**自检题**
1. Triton 的 block 级编程相比 CUDA 的线程级编程，牺牲了什么、换来了什么？
2. `num_stages` 控制的是什么？
3. TTGIR 的 layout 解决什么问题？

---

## 第 6 章 TVM（选学，重在思想）

**目标**：了解第二代开源 AI 编译器的代表设计，尤其是自动调度。

**核心知识点**
- 架构演进：
  - Relay（图 IR）+ TE（张量表达式）
  - Relax + TensorIR（统一 IR，原生支持动态形状）
- TensorIR 的 block 抽象和调度原语，可复用第 4 章。
- 自动调度：AutoTVM（模板 + 搜索）→ Ansor（自动生成搜索空间）→ MetaSchedule。
- BYOC（Bring Your Own Codegen）：把子图交给 TensorRT、CUTLASS 等外部后端。
- MLC-LLM：TVM 在 LLM 部署中的应用。

**Notebook 实践**
- 用 TensorIR 写 GEMM，跑一次 MetaSchedule 自动调优，和手写调度对比。
- （可选）把一个 ONNX 模型导入 Relax，查看图 IR，编译后运行。

**自检题**
1. Ansor 相比 AutoTVM 改进了什么？
2. BYOC 解决什么问题？

---

## 第 7 章 MLIR

**目标**：理解 MLIR 的核心概念，能读懂 MLIR 文本 IR，知道哪些项目建立在 MLIR 之上。

**核心知识点**
- 为什么需要 MLIR：多层 IR 的重复造轮子问题，用"可扩展的方言"解决。
- 核心概念：Operation、Region、Block、Value、Type、Attribute、Dialect。
- 常用方言及其层次：
  - 高层：`linalg`（结构化张量运算）、`tensor` / `memref`（值语义 / 内存语义）
  - 中层：`affine` / `scf`（循环）、`vector`、`arith`
  - 底层：`gpu`、`nvvm`、`llvm`
- 逐层下降（progressive lowering）；bufferization（从 tensor 到 memref）。
- 模式重写（Pattern Rewrite）、DRR / PDLL、Transform Dialect（用 IR 描述调度）。
- 生态：Triton（TTIR / TTGIR 都是 MLIR 方言）、IREE、torch-mlir、StableHLO、CUTLASS 的 CuTe DSL。

**Notebook 实践**
- 通过 MLIR Python bindings 或 `mlir-opt` 命令行，把一个 `linalg.matmul` 逐步 lower 到 `scf` 循环，再到 `llvm` 方言，打印每一级的 IR。
- 读懂第 5 章导出的 TTGIR，指出其中的方言、op 和布局属性。
- （可选）通读 MLIR 官方 Toy 教程第 1～3 章的要点。

**自检题**
1. Dialect 是什么？为什么说 MLIR 是"编译器的编译器"？
2. tensor 和 memref 有什么区别？bufferization 做了什么？
3. 为什么 Triton 要基于 MLIR 实现？

---

## 第 8 章 XLA / JAX（选学）

**目标**：了解 Google 系编译栈的设计，用来和 PyTorch 2 对比。

**核心知识点**
- JAX 的追踪：`jit`、jaxpr、函数式变换（`grad`、`vmap`）。
- HLO / StableHLO：静态形状、函数式的算子集合。
- XLA 的优化：融合策略（loop fusion、input fusion）、布局分配、buffer 分配。
- GSPMD：基于分片标注自动做并行切分，衔接第 13 章。
- 和 PyTorch 2 的对比：静态图 vs 动态捕获；PyTorch/XLA。

**Notebook 实践**
- 用 `jax.jit` 编译一个函数，打印 jaxpr、StableHLO 和优化后的 HLO，找出融合结果。

**自检题**
1. XLA 为什么偏好静态形状？
2. HLO 融合和 Inductor 融合在思路上有什么异同？

---

## 第 9 章 自动调优与代价模型

**目标**：理解编译器"怎么选参数"，能回答"tile 尺寸怎么确定"这类面试问题。

**核心知识点**
- 搜索空间：tile 尺寸、流水线级数、warp 数、展开因子、布局。
- 搜索方法：网格搜索、随机搜索、遗传算法、模拟退火、贝叶斯优化。
- 代价模型：
  - 解析模型（Roofline 加占用率估计）
  - 学习型模型（XGBoost / GNN，Ansor、MetaSchedule 中使用）
- 实测调优：Triton autotune、Inductor max-autotune、cuBLASLt heuristics、TensorRT tactic 选择。
- 实践问题：调优时间开销、结果缓存、shape 泛化、测量噪声（warmup、L2 清空）。

**Notebook 实践**
- 对一个 Triton GEMM 写随机搜索加简单解析模型，对比"模型预测排名"和"实测排名"的相关性。
- 写一个正确的 benchmark 函数：warmup、CUDA event 计时、清 L2、取中位数。

**自检题**
1. 解析代价模型和学习型代价模型各有什么优缺点？
2. 为什么 benchmark 要清 L2 缓存？

---

## 第 10 章 动态形状

**目标**：理解推理场景里 batch size 和序列长度变化给编译器带来的问题，以及常见解法。

**核心知识点**
- 问题来源：可变的 batch 和序列长度、KV cache 不断增长、MoE 的路由结果。
- 方案谱系：
  - 每种 shape 单独编译（缓存爆炸）
  - 分桶（bucketing）+ padding
  - 符号形状（symbolic shape）编译
- PyTorch 2 中的实现：SymInt、shape guard、`mark_dynamic`、0/1 特化问题。
- 其他系统：TensorRT optimization profile（min / opt / max）、TVM Relax 的符号形状。
- 动态形状和 CUDA Graph 的矛盾：vLLM 的做法是按 batch size 分档捕获 CUDA Graph，再补齐到最近的档位。

**Notebook 实践**
- 用 `torch.compile(dynamic=True)` 编译一个函数，查看生成代码里的符号形状（`s0`、`s1`），对比静态编译的 kernel。
- 模拟 vLLM 的分桶加 padding 策略，统计不同分桶粒度下的 padding 浪费。

**自检题**
1. 符号形状编译相比分桶有什么优劣？
2. 为什么 CUDA Graph 要求形状固定？

---

## 第 11 章 量化与低精度编译

**目标**：理解量化在编译栈中怎样表示、怎样融合，以及低精度 kernel 的生成。

**核心知识点**
- 量化基础：对称 / 非对称、per-tensor / per-channel / per-group、scale 和 zero point；INT8、FP8（E4M3 / E5M2）、INT4。
- 量化方案：
  - 训练后量化（PTQ）和量化感知训练（QAT）
  - 只量化权重（W4A16）和权重激活都量化（W8A8）
- 图上的表示：QDQ（Quantize-DeQuantize）模式，编译器怎样识别"DQ → GEMM → Q"并替换成低精度 kernel。
- 融合要点：
  - 反量化融合进 GEMM 的主循环（例如 FP8 KV 的在线解包）。
  - scale 折进 epilogue。
- 框架支持：PT2E 量化流程（`torch.ao`）、TensorRT 的 INT8 / FP8 校准、TorchAO。
- 与硬件的关系：Tensor Core 支持哪些低精度类型；sm_89 / sm_90 / sm_120 的 FP8 指令。

**Notebook 实践**
- 手写 per-channel INT8 对称量化和反量化，测量误差。
- 用 PT2E 或 TorchAO 量化一个小模型，查看图上的 QDQ 节点，以及编译后是否被融合。
- 用 Triton 写一个 W8A16 GEMM，把反量化放进 K 循环；对照之前 FP8 flash-decoding kernel 里的做法。

**自检题**
1. 为什么 LLM 推理常用"只量化权重"？
2. QDQ 模式是怎样让编译器识别量化融合机会的？
3. FP8 E4M3 和 E5M2 分别适合什么场景？

---

## 第 12 章 推理部署编译栈（重点）

**目标**：搞清楚工业推理系统怎样组合编译器、算子库和运行时；能讲清楚 TensorRT 和 vLLM 的关键设计。

**核心知识点**
- **TensorRT**：
  - 构建期：解析 ONNX → 层融合 → 精度选择 → tactic（kernel）选择 → 序列化 engine。
  - 运行期：执行上下文、optimization profile。
  - 插件（Plugin）机制：接入自定义算子。
- **ONNX Runtime**：图优化级别、Execution Provider（CUDA EP、TensorRT EP）的分图机制。
- **LLM 推理框架中的编译技术**：
  - vLLM / SGLang：PagedAttention、continuous batching、CUDA Graph 捕获、`torch.compile` 分段编译（piecewise compilation，注意力算子之外的部分交给 Inductor）。
  - TensorRT-LLM：插件化的注意力和 GEMM，配合 in-flight batching。
- 算子库在推理栈中的位置：FlashAttention、FlashInfer、CUTLASS、cuBLASLt、DeepGEMM。什么时候用库，什么时候让编译器生成。
- 运行时优化：CUDA Graph、显存池、stream 和事件、算子 launch 开销。
- 自定义算子接入路径汇总：
  - torch 扩展 + `torch.library`
  - Triton kernel + `triton_op`
  - TensorRT plugin
  - ONNX 自定义算子

**Notebook 实践**
- 把一个小模型导出为 ONNX，用 TensorRT（或 ONNX Runtime 的 TensorRT EP）构建 engine，查看层融合信息，对比延迟。
- 对一个 decode 步骤分别测量 eager、CUDA Graph、`torch.compile(mode="reduce-overhead")` 的延迟，分析 launch 开销占比。
- 阅读 vLLM 的编译相关代码（编译配置、CUDA Graph 捕获部分），画出流程图。
- 把之前的 paged flash-decoding 扩展接入一个最小的 decode 循环，用 `torch.compile(fullgraph=True)` 包住外围代码。

**自检题**
1. TensorRT 的构建期做了哪些事？为什么 engine 和 GPU 型号绑定？
2. vLLM 为什么要分段编译，而不是整图编译？
3. CUDA Graph 在 LLM decode 阶段能省下什么？有什么限制？

---

## 第 13 章 分布式与大模型编译（选学）

**目标**：知道编译器在多卡场景下做什么。

**核心知识点**
- 并行方式：数据并行、张量并行、流水线并行、序列并行、专家并行。
- 自动分片：GSPMD、sharding 传播、DTensor。
- 通信与计算重叠：编译器怎样调度 all-reduce / all-gather；计算通信融合（例如 GEMM + reduce-scatter）。
- torch.compile 和 FSDP2 / TP 的配合；SimpleFSDP 这类编译友好的设计。

**Notebook 实践**
- 在单机两卡（或用模拟设备）上用 DTensor 做一次张量并行的 GEMM，查看通信算子在图中的位置。

**自检题**
1. sharding 传播要解决什么问题？
2. 编译器怎样实现通信与计算重叠？

---

## 第 14 章 综合项目与面试准备

**目标**：做出一个能写进简历的小项目，并整理面试题库。

**项目选题（任选一个，2～3 天可完成）**

| 项目 | 内容 | 体现能力 |
|---|---|---|
| A. 迷你融合编译器 | 用 torch.fx 捕获图 → 识别逐元素 / 规约融合组 → 为每组生成 Triton kernel → 替换回图中运行，和 eager / Inductor 对比 | 图优化、代码生成、Triton |
| B. 自定义 Inductor Pass | 用 Inductor 的 pattern matcher 写一个融合规则（例如 RMSNorm + 量化），验证生成代码和性能 | PyTorch 2 内部机制 |
| C. 自定义算子全链路接入 | 一个 CUDA / Triton 算子：`torch.library` 注册 → fake 实现 → torch.compile 无 graph break → CUDA Graph → 导出 AOTInductor | 推理框架工程能力 |
| D. Triton 算子调优报告 | 对 GEMM / Attention 做 autotune 和代价模型分析，和 cuBLAS / FlashAttention 对比，写成报告 | 算子性能分析 |

**面试题库整理（按章节汇总前面各章的自检题，再补充）**
- 概念类：
  - AI 编译器分哪几层？
  - 算子融合有哪些类型和限制？
  - Dynamo、AOTAutograd、Inductor 各做什么？
  - Triton 和 CUDA 怎么选？
- 设计类：
  - 让你为新硬件接入 PyTorch，你会怎么做？
  - 动态形状怎么处理？
  - 怎样决定一个算子用编译器生成还是手写？
- 调试类：
  - torch.compile 后变慢了，怎么排查？
  - 遇到 graph break 和频繁重编译怎么办？
  - 数值和 eager 不一致怎么排查？

---

## 附录 A：Notebook 编写规范（给 agent 的指令）

把下面这段连同章节内容一起交给 agent：

1. **每章一个主 notebook**，命名为 `chXX_<主题>.ipynb`。内容较多的章节可以拆成 `chXXa`、`chXXb`。
2. **固定结构**：
   1. 学习目标：3 条以内。
   2. 概念讲解：配图，可用 mermaid 或 matplotlib。
   3. 最小可运行示例。
   4. 观察编译产物：IR dump、生成的代码、profiler 输出。
   5. 动手练习：2～3 题，附参考答案，默认折叠。
   6. 小结和面试自检题。
3. **可运行**：
   - 开头一个 cell 打印环境信息（torch、triton、CUDA、GPU 型号）。
   - 所有代码在 Linux / WSL2 + 单卡 GPU 上能直接运行。
   - 依赖 GPU 的 cell 要检查 `torch.cuda.is_available()`。
4. **控制深度**：以理解概念和会用工具为准。源码阅读只摘关键片段，并附带文件路径和版本号。
5. **正确性优先**：
   - 涉及性能对比时，必须先验证数值正确（`torch.testing.assert_close`）。
   - 计时要有 warmup，用 CUDA event 或 `do_bench`。
6. **连接已有知识**：涉及 GPU kernel 时，对照 CUDA / CuTe 的概念（分块、共享内存、MMA、流水线）讲解。
7. **不确定的内容要标注**："待核实"或给出官方文档链接，不能编造 API。

---

## 附录 B：参考资料

| 类别 | 资料 |
|---|---|
| 综述 | Li et al., *The Deep Learning Compiler: A Comprehensive Survey*（2020） |
| 课程 | 陈天奇 *Machine Learning Compilation*（mlc.ai，中英文） |
| PyTorch 2 | *PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation*（ASPLOS 2024）；torch.compile 官方文档与教程；depyf |
| Triton | 官方教程（tutorials 01～06）；Tillet et al., *Triton*（MAPL 2019） |
| 调度思想 | Halide 论文（PLDI 2013）；TVM（OSDI 2018）；Ansor（OSDI 2020） |
| MLIR | MLIR 论文（CGO 2021）；官方 Toy 教程 |
| XLA | OpenXLA 文档；GSPMD 论文 |
| 推理 | TensorRT 开发者指南；vLLM 论文（PagedAttention，SOSP 2023）及源码；FlashAttention 1/2/3 论文 |
