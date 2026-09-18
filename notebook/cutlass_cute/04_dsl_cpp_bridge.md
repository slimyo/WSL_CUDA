# CuTe C++ 04 · DSL ↔ C++ 对照与项目衔接

> 目标：一份"双语词典" + 选型决策树 + 把 CuTe 两条线收进 projects/ 和源码精读
> 时长：1 天 ｜ 前置：cute_dsl 01-06、cutlass_cute 01-03
> 本篇性质：收口篇，面试前可单独刷

---

## 1. 双语对照总表（面试白板卡壳时的检索表）

| 概念 | CuTe DSL (Python) | CuTe C++ |
|------|------|------|
| Layout | `cute.make_layout(cute.make_shape(4,8), cute.make_stride(8,1))` | `make_layout(make_shape(4,8), make_stride(8,1))` |
| 静态形状 | `cute.constexpr` | `Int<4>{}` / `_4{}` |
| gmem Tensor | `cute.make_tensor(ptr, layout)` | `make_tensor(make_gmem_ptr(p), layout)` |
| smem 分配 | `cutlass.utils.SmemAllocator`（host 侧分配传入） | `extern __shared__` + `make_tensor(make_smem_ptr(s), layout)` |
| 切 tile | `cute.local_tile(T, tiler)[i, j]` | `local_tile(T, tiler, make_coord(i,j))` |
| 线程切片 | （编译器隐式） | `tiled.get_thread_slice(tid)` |
| Copy atom | `cute.make_copy_atom(op, T, ...)` / `cute.copy` | `Copy_Atom<UniversalCopy<uint128_t>, T>` / `copy(...)` |
| MMA atom | `cute.make_mma_atom(MmaF16BF16Op(...))` / `cute.gemm`（5 参） | `MMA_Atom<SM80_16x8x16_F32F16F16F32_TN>` / `gemm(...)` |
| Swizzle | layout 参数 | `composition(Swizzle<3,3,3>{}, layout)` |
| 同步 | `cute.syncthreads()` | `__syncthreads()` / `cp_async_wait<N>()` |
| kernel 定义 | `@cute.kernel` + `kernel[grid](...)` | `__global__ void` + `<<<grid, block>>>` |
| 编译 | JIT（首次调用）/ `cute.compile` (AOT) | nvcc `-std=c++17 -arch=sm_XX` |
| 调试 | 编译期 `print` / `cute.compile` 选项 | `print` / `print_layout` / ncu |
| 宿主语言 | Python（接 PyTorch 容易，09 篇） | C++（接推理引擎/vLLM 容易） |

**一句话**：语法全变、概念零变。背不下 C++ 写法时，先写 DSL 伪代码再逐行翻译。

## 2. 四条工具链的选型决策树（14 章 §1 的实证版）

```
要写 kernel 了
│
├─ 面试现场 / 快速验证想法 / torch.compile 生态
│     → Triton（triton/ 系列，默写件在这）
│
├─ 需要 Hopper/Blackwell 新硬件特性 + Python 开发效率 + NVIDIA 最新范式
│     → CuTe DSL（cute_dsl/ 系列；FA4 的选择）
│
├─ 存量 C++ 推理引擎（vLLM/TRT-LLM/FlashInfer）里加/改 kernel
│     → C++ CuTe（本系列 01-02）或 CUTLASS 实例化（03）
│
└─ 极致性能验证 / 硬件原语实验 / 教材级理解
      → 手写 CUDA（你的 P1-P5 手写版）
```

被追问"为什么"时的标准弹药：
- Triton vs CuTe DSL：抽象层级——Triton 藏线程映射（省心），CuTe 暴露 Layout（可控）。
  OpenAI/字节用 Triton 是因生态和迭代速度；FA4 用 CuTe DSL 是因**数据中心 Blackwell
  的 TMEM/tcgen05 需要显式 layout 控制**（你的 GeForce sm_120 没 TMEM，跑的是
  mma.sync + TMA 版，见 cute_dsl 03/05 篇）。
- DSL vs C++：部署场景——Python 宿主选 DSL；C++ 引擎（vLLM kernel 层）选 C++。
- CuTe vs 手写 CUDA：PTX 级别两者等价（CuTe 编译后就是那些指令），
  差别在**可维护性**：layout 代数把寻址错误消灭在编译期。

## 3. 与 projects/ 的衔接（每个项目里的"CuTe 动作"）

### P2 HGEMM（主衔接点）
| P2 步骤 | CuTe 动作 |
|------|------|
| Step 3 v4 双缓冲 | 读 `sgemm_2.cu`，画结构对应图（02 篇练习 2） |
| Step 3 对照 `hgemm_wmma_stage.cu` | 读 `sgemm_sm80.cu`，口述 cp.async 差异 |
| Step 4 CUTLASS 实例化 | 03 篇 §2 代码直接用；换 tile 做实验 |
| Step 4 CuTe 概念落地 | 01 篇练习 3/4：print swizzled smem layout |

### P3 FlashAttention
- 用 CuTe 语言复述你的 CUDA/Triton flash kernel：
  "Q 的 block tile 是 `local_tile(Q, (BM, d), (bidm, 0))`，K/V 沿 N 循环切 (BN, d)，
  S=QKᵀ 是 TiledMMA 的第一个 gemm，online softmax 在两轮 gemm 之间"——
  **能把同一件事用三种语言（CUDA/Triton/CuTe）讲，面试就稳了**。
- 进阶（选做）：读 FA4 论文的 CuTe-DSL 实现思路（18 章 §5.1），
  对照 cute_dsl 06 篇的骨架。

### P5 W4A16 Dequant-GEMM
- dequant 融合在 CUTLASS 里是"自定义 epilogue / mixed-input GEMM"问题：
  读 vLLM/FlashInfer 的 W4A16 kernel（source_reading/03），看它站在哪一层。

## 4. 源码精读路线图（CuTe 视角）

```
入门：examples/cute/tutorial/（本系列 02 篇已跑通）
  ↓
进阶：FlashInfer（third_party/flashinfer）
      - 找 include/flashinfer/ 里的 attention kernel：看它的 Layout 怎么定义、
        online softmax 插在两轮 gemm 之间的哪里
  ↓
工业：vLLM csrc/（third_party/vllm）
      - paged attention kernel：block table 如何用 layout/索引表达非连续访存
      - 量化 GEMM：CUTLASS 实例化 + dequant epilogue
  ↓
前沿：FlashMLA（third_party/FlashMLA，SM90）+ FA4 论文（CuTe-DSL）
      - 只看 mainloop 结构图，不纠结 SM90 细节
```

读源码时的三个固定问题（每读一个 kernel 都问）：
1. 它的 A/B/C 的 Layout 是什么？（打印或从注释推）
2. TiledMMA/TiledCopy 用的什么 atom、什么 warp 排布？
3. 私货（softmax/dequant/paged 索引）插在第几层？

## 5. 面试白板自检清单（全过即本系列毕业）

- [ ] 手写 `make_layout` / `zipped_divide` / `local_tile` 并算出一个坐标的偏移
- [ ] 画 TiledCopy 的三层构成，解释 `partition_S` 返回的 shape 含义
- [ ] 说出 SM75/80/90/120/100a 各代 MMA 指令名和一条原子形状（16x8x8 HMMA / 16x8x16 mma.sync / 64xNx16 wgmma / 16x8x16 mma.sync+MXF4 / tcgen05）
- [ ] 按五层拆解 CUTLASS 2.x GEMM，指出 epilogue 插在哪
- [ ] 解释 swizzle 为什么是 Layout 的 composition
- [ ] "FA4 为什么用 CuTe DSL 而不是 Triton/手写 PTX" 30 秒版
- [ ] "同一个 flash attention，Triton / CuTe DSL / C++ CuTe 三版代码的结构对应" 2 分钟版

## 6. 本篇要点回顾

- DSL 与 C++ 是同一套 Layout 代数的两个前端；概念迁移零成本，语法有对照表
- 选型看宿主语言和硬件代际：Python/新硬件→DSL，C++ 引擎/存量代码→C++ CuTe
- CuTe 两条线的终点是 projects/：P2 用 CUTLASS 实例化收口，P3 用 CuTe 语言复述
- 读源码固定三问：Layout 是什么、atom 是什么、私货插在哪层
