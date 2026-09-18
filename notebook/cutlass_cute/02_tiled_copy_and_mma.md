# CuTe C++ 02 · TiledCopy 与 TiledMMA：线程如何映射到数据

> 目标：掌握"线程 ↔ 数据"的映射抽象（TiledCopy / TiledMMA），跑通本地 tutorial，
> 写出 sm_120 (Blackwell GeForce) 的 tensor-core GEMM
> 时长：3 天 ｜ 前置：01 篇（Layout/Tensor）、tensor_cores_intro.md
> 本地材料：`examples/cute/tutorial/tiled_copy.cu`、`sgemm_1.cu`、`sgemm_2.cu`、
> `sgemm_sm80.cu`（sm_120 可跑）、`sgemm_sm70.cu`（Volta 历史，只读）

---

## 1. 核心问题：tile 切好了，128 个线程谁搬哪块、谁算哪块？

01 篇解决了"数据怎么切"（Layout 代数）。本篇解决"**线程怎么铺上去**"：
- **TiledCopy**：一次拷贝任务 = 一批线程 × 每个线程几个元素 × 什么指令
- **TiledMMA**：一次 MMA 计算 = 一批 warp × 每 warp 什么指令 × 重复几次

这正是 CUDA 里你手写 `int tid = threadIdx.x; int row = tid / 8; ...` 的抽象化——
也是 Triton 里"编译器帮你做的"那部分，在 CuTe 里全部显式可见。

## 2. TiledCopy：拷贝的三层构成

```cpp
// 一次 TiledCopy = CopyAtom(指令级) × ThrLayout(线程怎么排) × ValLayout(每线程几个值)

// 例：128 线程按 16×8 排，每线程沿列方向拷 4 个 float（共 16×32 的 tile）
using Atom = Copy_Atom<UniversalCopy<uint128_t>, float>;  // LDG.128 = 4 个 float
auto tiled_copy = make_tiled_copy(
    Atom{},
    make_layout(make_shape(Int<16>{}, Int<8>{}), make_stride(Int<8>{}, Int<1>{})),  // 线程排布
    make_layout(make_shape(Int<1>{},  Int<4>{})));                                   // 值排布

// kernel 内：取当前线程的"切片视图"
auto thr_copy = tiled_copy.get_thread_slice(threadIdx.x);
Tensor tAgA = thr_copy.partition_S(gA);   // 我这个线程负责的 gmem 源
Tensor tAsA = thr_copy.partition_D(sA);   // 我这个线程负责的 smem 目标
copy(tiled_copy, tAgA, tAsA);             // 一条语句完成整个 tile 的 gmem→smem
```

**读法**：`partition_S/D` 返回的 tensor shape 是 `(CPY, CPY_M, CPY_N)`——
第一个 mode 是 atom 内的值，后两个是"M 方向重复几次、N 方向重复几次"。
print 出来看一眼就懂：

```cpp
if (thread0()) {
    print(tAgA);   // 例: (_4,_1,_2) —— 每线程 1 个 atom(4 float)，N 方向重复 2 次
}
```

其他常用 atom：
```cpp
Copy_Atom<UniversalCopy<float>, float>          // 标量拷贝（调试用）
Copy_Atom<SM75_U32x4_LDSM_N, half_t>            // ldmatrix.x2（tensor core 喂数据，sm_120 可用）
Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS<uint128_t>, half_t>  // cp.async（SM80+，sm_120 可跑）
```

> sm_120 还支持 ldmatrix.x4（一次 4 个 8x8 矩阵，`sgemm_sm80` 和 DSL 的
> `LdMatrix8x8x16bOp(...,4)` 都用它），比 x2 更省指令。

## 3. TiledMMA：MMA 指令的三层构成

```cpp
// 一次 TiledMMA = MMAAtom(指令) × AtomLayout(warp 怎么排) × Permutation(可选扩展)

// sm_120 (GeForce Blackwell) 的 tensor core 指令 = SM80 的 mma.sync：16x8x16，
// F32 累加 F16 输入，TN 排布（数据中心 Blackwell 才用 tcgen05，sm_120 用这个）
using MMA_Atom_ = MMA_Atom<SM80_16x8x16_F32F16F16F32_TN>;

// 例：2×2 个 warp 拼成 tiled_mma → 逻辑上一次算 (2*16) x (2*8) = 32x16
auto tiled_mma = make_tiled_mma(MMA_Atom_{},
                                make_layout(make_shape(Int<2>{}, Int<2>{})));

// kernel 内：
auto thr_mma = tiled_mma.get_thread_slice(threadIdx.x);
Tensor tCrA = thr_mma.partition_fragment_A(sA);   // 寄存器 fragment（A 操作数）
Tensor tCrB = thr_mma.partition_fragment_B(sB);
Tensor tCrC = thr_mma.partition_fragment_C(sC);   // 累加器 fragment
clear(tCrC);

// K 维循环
for (int k = 0; k < K_TILE; ++k) {
    copy(smem_tiled_copy_A, tCsA(_,_,k), tCrA);  // smem → 寄存器 fragment
    copy(smem_tiled_copy_B, tCsB(_,_,k), tCrB);
    gemm(tiled_mma, tCrA(_,_,k), tCrB(_,_,k), tCrC);   // 一次调用 = 全部 warp 的 mma
}
```

**fragment 的本质**（tensor_cores_intro.md 的 CuTe 版表达）：MMA 的每个操作数
按指令规定的 layout **分散在 warp 内 32 个线程的寄存器**里。`partition_fragment_*`
就是按 `SM80_16x8x16_F32F16F16F32_TN` 这条指令的线程-数据对应关系给你分好。
你不再需要手算"我这个 lane 该拿 A 的第几行第几列"——WMMA API 帮你藏、
CuTe 帮你算且**可见**（print(tCrC) 就能看）。

m16n8k16 的 fragment 大小（每线程）：A 16x16→8 个 fp16（4×.b32）、B 16x8→4 个 fp16
（2×.b32）、C 16x8→4 个 fp32（4×.b32）。

### TN 是什么意思

`SM80_16x8x16_F32F16F16F32_TN`：M=16, N=8, K=16；F32 累加、F16 输入；
**TN = A 列主序、B 行主序**（BLAS 传统记法，指 K 维在内存里连续）。
选 atom 时 TN 必须与 smem 里 A/B 的 layout 匹配，否则编译期报错——
**CuTe 的模板系统会在编译期抓布局错误，这是它比手写 PTX 安全的根本原因。**

## 4. tutorial 精读路线（本系列的主战场，逐个跑通）

| 例子 | 学什么 | sm_120 | 时间 |
|------|------|:---:|------|
| `tiled_copy.cu` | TiledCopy 全流程：make_tiled_copy → partition_S/D → copy | ✓ | 半天 |
| `tiled_copy_if.cu` | predication（边界 mask），对比 Triton 的 `mask=` | ✓ | 半天 |
| `sgemm_1.cu` | CuTe 版 SIMT GEMM：TiledMMA 用 UniversalFMA atom | ✓ | 半天 |
| `sgemm_2.cu` | + smem 分块、K 维流水、寄存器复用——**结构 = 你 P2 的 v2-v4** | ✓ | 1 天 |
| `sgemm_sm80.cu` | cp.async 多 stage 流水 + mma.sync（**sm_120 直接跑**） | ✓ | 1 天 |
| `sgemm_sm70.cu` | Volta tensor core（SM70_8x8x4 atom），结构同 sm80 但更老 | 只读 | 半天 |

**读 sgemm_2.cu 时带着 P2 对照**：它的 mainloop 结构（gmem→smem 的 tiled_copy、
smem→rmem 的 partition、gemm 调用、k_tile 循环）与你手写 v4 双缓冲一一对应。
读完应能回答："我 v4 里的 `__syncthreads()` 在这个 CuTe 版里插在哪、为什么"。

`sgemm_sm80.cu` **现在能跑了**（sm_120 支持 cp.async + mma.sync，改 `-arch=sm_120`）：
cp.async 把"寄存器中转"省掉（gmem→smem 直连），所以 stage 数可以 >2 而不占寄存器——
这就是 P2 Step 3 让你口述的"我的双缓冲 vs cp.async 多 stage 差在哪"的标准答案的代码形态。
sm_120 的生产级 GEMM 更进一步，用 TMA + warp spec（对应 DSL 的 blackwell_geforce 示例，
C++ 侧看 03 篇的 `sm120_mma_tma.hpp`）。

## 5. 完整骨架：sm_120 HGEMM（本篇章节目标）

```cpp
template <class ProblemShape>
__global__ void hgemm_sm120(half_t const* A, half_t const* B, float* C,
                            int M, int N, int K) {
    // ① gmem tensor（01 篇）
    Tensor mA = make_tensor(make_gmem_ptr(A), make_shape(M, K), make_stride(K, _1{}));
    Tensor mB = make_tensor(make_gmem_ptr(B), make_shape(N, K), make_stride(K, _1{}));  // TN
    Tensor mC = make_tensor(make_gmem_ptr(C), make_shape(M, N), make_stride(N, _1{}));

    // ② block tile（zipped_divide）
    auto cta_tiler = make_shape(Int<128>{}, Int<128>{}, Int<32>{});   // BM×BN×BK
    // local_tile 取本 block 的一片 ...

    // ③ smem tensor + swizzle（01 篇 Swizzle）
    // ④ TiledCopy: gmem→smem（cp.async 或 LDG.128）、smem→rmem（ldmatrix）
    // ⑤ TiledMMA: SM80_16x8x16_F32F16F16F32_TN × 2×2 warp 排布
    // ⑥ K 维循环 + 多 stage 流水（cp.async / TMA）
    // ⑦ 累加器 fragment → gmem（epilogue，03 篇展开）
}
```

写不出来时：先抄 `sgemm_sm80.cu` 改成自己的 tile 参数，或参考
`examples/python/CuTeDSL/blackwell_geforce/dense_gemm.py` 的 DSL 版逆推 C++。

## 6. 本篇练习

1. 跑通 `tiled_copy.cu`，把 thr/val layout 改成 (32,4)×(1,4)，print partition 结果验证。
2. 跑通 `sgemm_1.cu` / `sgemm_2.cu`，对照 P2 v2/v4 画出两边的 mainloop 结构对应图。
3. 用 `SM80_16x8x16_F32F16F16F32_TN` + `make_tiled_mma(_, Shape<_2,_2>{})` 写 HGEMM
   （128×128×32 tile），正确性对 cuBLAS（相对误差 <1e-2）。
4. ncu 对比你的 CuTe HGEMM 与 P2 v4：`sm__pipe_tensor_cycles_active`、
   `stall_long_scoreboard`、GFLOPS——应相当；若差 >20%，用 P1 方法论归因。
5. 读 `sgemm_sm80.cu`，用一句话写出 cp.async 相对双缓冲省了什么；再对照
   `sm120_mma_tma.hpp`（03 篇）说 TMA + warp spec 又省了什么。

**验收**：练习 3 的 kernel 达到 cuBLAS 的 ≥60%（M=N=K=2048）；练习 4 有 ncu 截图。

## 7. 本篇要点回顾

- TiledCopy = atom(指令) × thr(线程排布) × val(每线程值数)；partition_S/D 给每线程切片
- TiledMMA = atom(指令) × warp 排布；partition_fragment_* 按指令约定分寄存器数据
- sm_120 atom：`SM80_16x8x16_F32F16F16F32_TN`（TN=A 列主序 B 行主序，K 维连续）
- fragment = 分散在 32 lane 寄存器上的分布式 tile，CuTe 让它**可见可打印**
- tutorial 路线：tiled_copy → sgemm_1 → sgemm_2 → sgemm_sm80(可跑) → sm70(只读)，
  每个例子都对应 P2 的一个版本——两边互相注解是最快的学法
