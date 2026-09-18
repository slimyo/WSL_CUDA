# CUTLASS / CuTe C++ 专题 · 总览

> 为什么有这个系列：cute_dsl/ 教你 CuTe 的**思想**（Layout 代数），但三件事必须在
> C++ 里做——① 面试白板让你"写 CUTLASS"默认指 C++ 模板；② 源码精读目标
> （FlashInfer、vLLM kernel 层、FA3/FA4）全是 C++ CuTe；③ 生产推理引擎
> （vLLM/TRT-LLM）的 kernel 层是 C++。**你有了远程 5070 Ti (sm_120) 后，
> C++ CuTe 不再是"唯一能跑 MMA 的地方"，但它仍是读源码、面白板、进生产的钥匙。**
> 本系列目标：**2 周内把 cute_dsl/ 的概念逐个翻译成 C++，跑通本地 CuTe tutorial，
> 并接住 projects/P2 的 CUTLASS 部分。**

---

## 0. 定位：一条线，两种语法

```
思想（Layout 代数 / Tensor / Atom / Tiled 抽象）
   ├── Python 语法: cute_dsl/ 系列      —— 快速迭代、FA4 同款开发方式
   └── C++ 语法:   cutlass_cute/ 本系列 —— 面试白板、读源码、生产引擎的钥匙
                          │
                          v
              CUTLASS GEMM 分层架构（03 篇）──→ projects/P2 Step 4
```

如果你 cute_dsl/ 01-03 篇的 Layout 代数已经会手算，本系列 01 篇可以 1 天过完——
**概念零新增，只有语法映射**。

## 1. 本地资源（不用下载任何东西）

```
third_party/LeetCUDA/third-party/cutlass/          # CUTLASS 4.x 完整源码树
  ├── include/cute/                                # CuTe 头文件（header-only）
  ├── include/cutlass/                             # CUTLASS 2.x/3.x API
  └── examples/cute/tutorial/                      # ★ 本系列的精读材料
      ├── tiled_copy.cu        # TiledCopy 最小例子        → 02 篇
      ├── tiled_copy_if.cu     # 带 predication 的拷贝      → 02 篇
      ├── sgemm_1.cu           # CuTe 版 SIMT GEMM          → 02 篇
      ├── sgemm_2.cu           # + smem 分块/流水           → 02 篇
      ├── sgemm_sm70.cu        # Volta tensor core GEMM     → 02 篇（历史，只读）
      ├── sgemm_sm80.cu        # Ampere cp.async + mma.sync  → 02 篇（sm_120 可跑）
      ├── hopper/              # SM90 TMA/wgmma             → 03 篇（只读）
      └── blackwell/           # SM100 tcgen05              → 03 篇（只读）
third_party/LeetCUDA/kernels/cutlass/cute/         # vector_add.cu / mma_tile_tex.cc
third_party/LeetCUDA/kernels/cutlass/cutlass-3.x/  # 3.x 示例
```

## 2. 编译环境（双机：本机 2060 / 远程 5070 Ti）

CuTe 是 header-only，不需要编译 CUTLASS 库本体：

```bash
CUTLASS=/home/hz/code/cpp/third_party/LeetCUDA/third-party/cutlass
# host 端 layout 演练（01 篇）：不需要 -arch
nvcc -std=c++17 -I$CUTLASS/include layout_playground.cu -o layout_playground

# tensor-core GEMM（02-03 篇，远程 5070 Ti）：
nvcc -std=c++17 -arch=sm_120 -O3 -lineinfo -I$CUTLASS/include your_kernel.cu -o your_kernel
# （本机 2060 想跑就 -arch=sm_75，但 02 篇的 SM80 mma.sync atom 只在远程 sm_120 上跑）
```

注意：`-std=c++17` 是硬要求（CuTe 大量使用 constexpr/if constexpr）；
`-lineinfo` 保留给 ncu 源码行定位（P0 规范）。

## 3. sm_120 可行性表（写代码前背下来）

| 能做 ✓（本系列重点） | 不能做 ✗（只读代码、面试口述） |
|------|------|
| Layout 代数全部（host 端 print_layout 验证，不需要 GPU） | tcgen05 / TMEM（数据中心 Blackwell sm_100a/103a/110a；`blackwell/` 只读） |
| TiledCopy（UniversalCopy / LDG.128 / cp.async / ldmatrix.x4） | wgmma / warpgroup MMA（SM90 Hopper 专属；`hopper/` 只读） |
| **SM80 mma.sync atom** `SM80_16x8x16_F32F16F16F32_TN`（= sm_120 的 MMA 路径） | CUTLASS 3.x tcgen05 collective（sm_100a） |
| smem Swizzle（`composition(Swizzle<3,3,3>{}, ...)`） | |
| CUTLASS **2.x** device GEMM（`arch::Sm120`，官方有 sm120 测试）+ **3.x sm120 collective**（`sm120_mma_tma.hpp`，TMA+warp spec） | |

这张表的关键（也是面试高频）：**Blackwell 分两派**——GeForce (sm_120) 用 mma.sync +
TMA + warp spec，数据中心 (sm_100a+) 用 tcgen05 + TMEM。本系列"能用"那列全部跑通，
"不能用"那列读到能口述这条分界。

## 4. 课程结构（每篇 1-3 天）

| 篇 | 内容 | 你将会做 | 对接 |
|----|------|------|------|
| [01 Layout 与 Tensor (C++)](01_layout_and_tensor_cpp.md) | make_layout/composition/local_tile 的 C++ 写法；gmem/smem Tensor；print 工具 | host 端打印验证一切 layout 变换 | cute_dsl 01-02 |
| [02 TiledCopy 与 TiledMMA](02_tiled_copy_and_mma.md) | 线程→数据的映射抽象；SM80 mma.sync atom；Swizzle 消 bank conflict | 跑通 tutorial 的 sm120 可行例子；写 CuTe 版 tensor-core GEMM | cute_dsl 03/05、P2 |
| [03 CUTLASS GEMM 分层与 Epilogue](03_cutlass_gemm_layers.md) | 2.x 五层拆解、epilogue fusion、3.x collective（sm120 生产路径） | 实例化 CUTLASS 2.x `arch::Sm120` GEMM 并改 epilogue | 14 章 §3、P2 Step 4 |
| [04 DSL ↔ C++ 对照与项目衔接](04_dsl_cpp_bridge.md) | 双语对照总表、选型决策树、读源码路线图 | 用 CuTe 语言复述 P2/P3 的 kernel 结构 | projects 全部 |

**学习路径：01 快过（概念已会）→ 02 是主战场（占一半时间）→ 03 接 P2 → 04 收口。**

## 5. 面试锚点（学完应能脱口而出）

- "CuTe 的 Layout 是什么？" → 01 篇：逻辑坐标→物理偏移的**函数**，swizzle 也是它
- "CUTLASS 把 GEMM 拆成哪几层？" → 03 篇：device/kernel/threadblock/warp/instruction + epilogue
- "epilogue fusion 为什么不用改 mainloop？" → 03 篇：visitor 模式，累加器写完才进 epilogue
- "GeForce sm_120 和数据中心 sm_100a 的 MMA 差在哪？" → 03 篇：前者 mma.sync+TMA+warp spec、后者 tcgen05+TMEM
- "CuTe DSL 和 C++ CuTe 什么关系？" → 04 篇：同一套 IR/概念，两个前端

## 6. 参考

- 本地：`third_party/LeetCUDA/third-party/cutlass/media/docs/`（`efficient_gemm.md` 的
  GEMM 分层图必读；`cute/` 下的 00-04 篇 quickstart）
- LeetCUDA：`kernels/cutlass/`（cute / cute_dsl / cutlass-3.x 三组例子）
- 上层理论：[../14_kernel_routes.md](../14_kernel_routes.md) §3（CUTLASS/CuTe 在选型轴上的位置）
- 时间表：[../cute_cutlass_study_plan.md](../cute_cutlass_study_plan.md)
