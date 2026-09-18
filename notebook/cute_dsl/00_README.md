# NVIDIA CuTe DSL 完整教程 · 总览

> 为什么单开目录：ROUTE.md M6 把 CUTLASS/CuTe 定为 🟡L2（能讲清），但 2025 年
> NVIDIA 推出 **CuTe DSL**（Python 版 CuTe）后格局变了——**FlashAttention-4 用它写
> （18 章 §5.1）、NVIDIA 官方把它作为 Hopper/Blackwell kernel 的一等开发方式**。
> 它和 Triton 同属"Python 写 kernel"阵营，但抽象层级更低（贴着 CuTe 的 Layout/Tensor/
> Atom），学会了它，C++ CuTe 和 CUTLASS 源码（FlashInfer、vLLM 的 kernel 层）就都能读了。
> 本教程目标：**3 周内吃透 Layout 代数，能用 DSL 写出 vectorized kernel / GEMM / flash attention。**

---

## 0. CuTe DSL 是什么（一段话版本）

CUTLASS CuTe 的 Python 前端：你在 Python 里用 **Layout（逻辑坐标→物理偏移的函数）**、
**Tensor（指针 + Layout）**、**Copy/MMA Atom（硬件指令的封装）** 描述 kernel，
经 MLIR 编译成 PTX/cubin。与 Triton 的区别：Triton 帮你管线程映射和 SMEM（抽象高、省心），
CuTe DSL 把这些暴露给你（抽象低、控制力接近 C++ CUDA/CUTLASS）。
**学它的真正收益不是"多会一个 DSL"，而是掌握 CuTe 的 Layout 代数——这是读懂一切
现代 kernel（FA3/FA4、FlashInfer、CUTLASS 3.x collective）的通用语言。**

## 1. 环境安装（本机 RTX 2060 + 远程 RTX 5070 Ti 双机）

```bash
pip install nvidia-cutlass-dsl          # 官方 PyPI 包
python -c "import cutlass; import cutlass.cute as cute; print(cutlass.__version__)"
```

需要 CUDA toolkit（nvcc 在 PATH）。DSL 走 JIT：kernel 首次调用时编译，
也可用 AOT 预编译（07 篇）。远程跑 MMA 前先确认目标架构：

```bash
export CUTE_DSL_ARCH=sm_120   # 5070 Ti = Blackwell GeForce；报错提示会指向这个 env
```

**双机分工（贯穿全教程）：**

| 机器 | 架构 | 分工 |
|------|------|------|
| 本机 RTX 2060 | SM75 (Turing), 6GB | 01-02 篇 Layout 代数（纯 host）、04 篇 elementwise |
| 远程 RTX 5070 Ti | **SM120 (Blackwell GeForce)**, 16GB | **03 篇起的 MMA / GEMM / flash attention 实战** |

**SM120 (Blackwell GeForce) 关键事实（更新自 SM75 时代）：**
```
✓ Layout 代数 / Tensor 切分（纯 host 概念，任何机器都能 print 验证）
✓ elementwise / 向量化 copy kernel（04 篇）
✓ warp 级 mma.sync（MmaF16BF16Op，m16n8k16）—— sm_120 的 tensor core 指令
✓ cp.async（SM80+）、TMA bulk copy（SM90+）、ldmatrix.x4、thread block cluster、warp specialization
✗ tcgen05.mma / TMEM —— 数据中心 Blackwell (sm_100a/103a/110a) 专属，
  GeForce sm_120 没有 TMEM，跑不了（官方 blackwell/ 目录那些示例）
✗ wgmma / warpgroup MMA —— SM90 Hopper 专属，sm_120 没有
```

> **sm_120 的 MMA 到底走哪条路？**（面试高频，务必分清）Blackwell 分两派——
> 数据中心版（B100/B200/GB200，sm_100a/103a/110a）用 **tcgen05.mma + TMEM**；
> GeForce 版（RTX 50 系，sm_120）**没有 TMEM**，仍用 **warp 级 mma.sync**（与 Ampere
> 同款 m16n8k16），叠加 **TMA + warp specialization** 提性能；FP4 走块缩放 `MmaMXF4Op`。
> 官方对应可跑示例是 `examples/python/CuTeDSL/blackwell_geforce/dense_gemm.py`
> （不是 `blackwell/` 目录里那些 tcgen05 示例）。本教程 03+ 篇按这条 sm_120 路径写。

> **本机/远程学习策略**：01-04 篇本机 2060 即可；05-06 篇（GEMM/flash）在远程 5070 Ti 上
> 实跑（blackwell_geforce / ampere 示例）；tcgen05（SM100）只读概念，面试能讲清
> "GeForce 用 mma.sync、数据中心用 tcgen05" 这条分界即可。
> 整体时间安排见 [../cute_cutlass_study_plan.md](../cute_cutlass_study_plan.md)。

## 2. 课程结构（每篇 1-3 天，练习在 10 篇）

| 篇 | 内容 | 你将会写/会算 | 对接 |
|----|------|------|------|
| [01 Layout 代数](01_layout_algebra.md) | Layout=(Shape,Stride) 是函数；composition/coalesce | 手算任意 layout 的坐标→偏移 | cutlass_cute 01 |
| [02 Tensor 与切分](02_tensor_slicing.md) | make_tensor、local_tile、zipped_divide | 把大 tensor 切成 tile 并索引 | triton 03 |
| [03 Copy/MMA Atom](03_atom_mma.md) | Atom=硬件指令封装；TiledCopy/TiledMMA 概念 | 选对 atom 拼出拷贝/计算 | tensor_cores_intro |
| [04 向量化 kernel](04_vectorized_kernel.md) | LDG.128 向量化、mask、完整 kernel 流程 | axpby / RMSNorm（可跑） | triton 02 |
| [05 GEMM 分块](05_gemm_warpgroup.md) | block tile、double buffering、warpgroup 概念 | tiled GEMM（sm_120 可跑） | hgemm_optimization |
| [06 Flash Attention](06_flash_attention.md) | 在线 softmax 的 CuTe 表达 | flash fwd 骨架 | triton 04、10 章 |
| [07 Autotuning 与 AOT](07_autotuning_aot.md) | 配置搜索、提前编译 | autotune GEMM tile | triton 03 |
| [08 调试与 Profiling](08_debug_profiling.md) | IR dump、ncu 指标对照 | 定位慢因 | 17 章、P1 |
| [09 框架集成](09_framework_integration.md) | torch.library / torch.compile 接入 | custom op 注册 | 21 章 |
| [10 练习题集](10_exercises.md) | 12 道阶梯练习（带验收标准） | 全部篇章的动手验收 | P2/P3 |

**学习路径：01→02→03 是灵魂（Layout 代数不过关后面全是背 API）；04 是第一个能跑的
kernel；05→06 是目标；07-09 随用随查；10 穿插练。**

## 3. 与 Triton 的心智对照（学完 triton/ 系列再来会非常快）

```
Triton:  你管 block/tile，编译器管 thread/SMEM/流水
CuTe DSL: 你管 tile + Layout 变换，Atom 管指令，线程映射经 TiledCopy/TiledMMA 显式表达

对应关系:
  tl.arange / tl.load(tl.view)   ↔ from_dlpack(t) + local_tile / local_partition
  tl.dot                         ↔ cute.gemm(mma_atom, D, A, B, C)（5 参原地累加）
  tl.constexpr                   ↔ 编译期普通参数 / cutlass.Constexpr（进 Layout 的形状）
  triton.autotune                ↔ 手动穷举 + cute.compile 缓存（无 autotune 装饰器）
  triton.compile (AOT)           ↔ cute.compile(...).export_to_c(...)
  "SMEM 编译器推导"              ↔ SmemAllocator 分配 + 你自己选 Layout（可带 Swizzle）
```

一句话：**Triton 答案里"编译器帮你做的"那部分，在 CuTe 里全部变成你能看见、
能控制的 Layout 代数**。这就是为什么读懂 CuTe 后看 CUTLASS 源码不再晕。

## 4. 全程通用的验证 / benchmark 模板

与 triton/00_README.md §4 相同：先 `torch.allclose` 验证（fp16 容差 atol=rtol=1e-2），
再用 `triton.testing.do_bench` 计时（或 cudaEvent + 中位数），报告**带宽/算力利用率**
（RTX 2060: 336 GB/s、FP16 TC ~26 TFLOPS；RTX 5070 Ti: 896 GB/s、FP16 TC ~176 TFLOPS）
而非裸毫秒。

## 5. 学完去哪

```
cute_dsl/ (本系列, Python)
      │  Layout 代数是同一种语言
      v
cutlass_cute/ (C++ 系列, 4 篇)     ← C++ CuTe/CUTLASS 源码的桥（读 FlashInfer/vLLM kernel 靠它）
      │  概念一一对应，语法换成 C++ 模板
      v
projects/P2 (HGEMM+CUTLASS) → P3 (FlashAttention)
      │
      v
源码精读: FlashInfer / vLLM kernel 层 / FA4（source_reading/03）
```

- **下一阶段**：[cutlass_cute/00_README.md](../cutlass_cute/00_README.md)
- **总时间表**：[../cute_cutlass_study_plan.md](../cute_cutlass_study_plan.md)
- **面试对照**：ROUTE.md M6 白板题 7（"选 Triton 还是手写 CUDA 还是 CUTLASS"）

## 6. 参考资料指引

- 官方文档：CUTLASS repo `media/docs/pythonDSL/`（Programming Model / JIT Arguments /
  Autotuning / AOT 各节与本教程 01-09 篇对应）
- 官方示例：CUTLASS repo `examples/python/CuTeDSL/`（hopper/blackwell 为主，读思路即可）
- 本地源码：`third_party/LeetCUDA/third-party/cutlass/`（4.x 完整树）
- LeetCUDA 对照：`kernels/cutlass/cute_dsl/sgemm`（DSL 版 SGEMM 示例）
- **本教程做了 sm_120 (GeForce Blackwell) 适配 + 面试导向重组，先学这里再回看官方**
