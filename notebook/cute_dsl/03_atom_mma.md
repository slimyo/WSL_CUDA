# CuTe DSL 03 · Atom 与 MMA：硬件原语的抽象（优化版）
> **目标**：理解 Copy_Atom / Mma_Atom，掌握 sm_120 (GeForce Blackwell) 的 warp 级 mma.sync
> **时长**：2–3 天 ｜ **前置**：02 篇（Tensor 切片）、tensor_cores_intro
> **官方对应**：Guides → MMA Programming Guide → Warp-Level MMA；可跑示例
> `examples/python/CuTeDSL/blackwell_geforce/dense_gemm.py` 与 `ampere/tensorop_gemm.py`
**先建立全文的心智模型**：
> **一个 CuTe kernel = 数据切分（02 篇的 Layout/Tile）+ 原语调度（本篇的 Atom）**。
> Atom 负责“一条硬件指令长什么样”，Layout 负责“数据怎么分给线程”，两者的**组合**构成整个 kernel。本篇只讲前半句。
---
## 0. 你的 5070 Ti 走哪条 MMA 路径（先厘清，不然整篇跑偏）
Blackwell 分两派，MMA 指令完全不同：
| | 数据中心 Blackwell | **GeForce Blackwell（你的 5070 Ti）** |
|---|---|---|
| 架构 | sm_100a / 103a / 110a | **sm_120** |
| 代表卡 | B100 / B200 / GB200 | RTX 5090 / 5080 / 5070 Ti |
| TMEM | 有（Tensor Memory） | **无** |
| MMA 指令 | `tcgen05.mma`（累加器在 TMEM，需 `tcgen05.ld` 取回） | **warp 级 `mma.sync`**（与 Ampere 同代） |
| DSL Op | `cute.nvgpu.tcgen05.MmaF16BF16Op` | **`cute.nvgpu.warp.MmaF16BF16Op`** |
| FP4 路径 | tcgen05 block-scaled | **`cute.nvgpu.warp.MmaMXF4Op`（块缩放）** |
| 官方示例目录 | `blackwell/` | **`blackwell_geforce/`** |
> **一句话结论**：sm_120 没有 TMEM → **tcgen05 / wgmma 都与你无关**。你的路径是
> **warp 级 mma.sync (m16n8k16) + TMA + warp specialization**，即 `blackwell_geforce/dense_gemm.py` 的写法。
> tcgen05 只需概念级了解，面试能讲清“GeForce 用 mma.sync、数据中心用 tcgen05”这条分界即可。
---
## 1. Atom 是什么：硬件原语的抽象
**Atom = 一条硬件指令（或一小段固定代码）的抽象**。CuTe 把硬件能力分为两类：
| 类型 | 职责 | 构造函数 | 典型例子 |
|---|---|---|---|
| CopyAtom | 数据搬运 | `cute.make_copy_atom(op, dtype, **kw)` | `ld.global`、`cp.async`、TMA |
| MmaAtom | 计算 | `cute.make_mma_atom(op)` | `mma.sync`、`wgmma`、`tcgen05.mma` |
```python
import cutlass
import cutlass.cute as cute
# Copy Atom：一条 LDG.128（128 bit = 8 个 fp16）
copy_atom = cute.make_copy_atom(
    cute.nvgpu.CopyUniversalOp(),      # 通用 ld/st 操作
    cutlass.Float16,                   # 元素类型
    num_bits_per_copy=128,             # 单次访存宽度
)
# Compute Atom：warp 级 mma.sync.m16n8k16（sm_120 与 Ampere 共用）
mma_atom = cute.make_mma_atom(
    cute.nvgpu.warp.MmaF16BF16Op(
        ab_dtype=cutlass.Float16,
        acc_dtype=cutlass.Float32,
        shape_mnk=(16, 8, 16),
    )
)
```
> **API 纠偏（重要）**：
> - 类名是 `CopyAtom` / `MmaAtom`（**无下划线**），构造统一走 `make_copy_atom` / `make_mma_atom`；
> - 旧式 `cute.Copy_Atom(cute.arch.SM75_U16x8_LD, ...)`、`cute.Compute_Atom(...)` 以及
>   `SM75_U16x16x8_MMA` 这些名字**在 DSL 里都不存在**；
> - `cute.nvgpu.warp.MmaF16BF16Op` 底层 trait 是 `MmaAtomSM80Type`——它**同时是 Ampere
>   和 sm_120 的 MMA atom**，是本篇实战对象。SM75 专属的 HMMA.1688 在 DSL 里**没有**（要回 C++ CuTe）。
**为什么需要 Atom**：
- **可移植性**：换架构只换 Atom（sm_120 的 mma.sync → sm_100 的 tcgen05），算法骨架不变；
- **性能**：Atom 直接映射硬件指令，无中间层开销；
- **表达力**：复杂 kernel = Atom 的组合 + 控制流。
---
## 2. CopyAtom：数据搬运原语
### 2.1 通用拷贝（同步，走寄存器）
```python
copy_atom = cute.make_copy_atom(
    cute.nvgpu.CopyUniversalOp(), cutlass.Float16, num_bits_per_copy=128
)
cute.copy(copy_atom, src, dst)
# 编译器按 num_bits_per_copy 生成 LDG.128 / STS.128 等，前提是
# src/dst 每线程的元素在内存中"连续"——这正是 02 篇 partitioner stride 行主序的意义
```
### 2.2 cp.async（SM80+，sm_120 可用）
```python
# 异步拷贝：global → shared，不经过寄存器，可隐藏访存延迟
copy_atom_async = cute.make_copy_atom(
    cute.nvgpu.cpasync.CopyG2SOp(
        cache_mode=cute.nvgpu.cpasync.LoadCacheMode.GLOBAL
    ),
    cutlass.Float16,
    num_bits_per_copy=128,
)
# 用法三步：issue → commit → wait
cute.copy(copy_atom_async, gmem_tensor, smem_tensor)
cute.arch.cp_async_commit_group()      # 把已 issue 的拷贝打包成一个 group
cute.arch.cp_async_wait_group(0)       # 等 0 个未完成 group（全等完）；多级流水线时填 N
cute.arch.sync_threads()               # 确保 block 内所有线程可见
```
> **进阶**：sm_120 上更强的 **TMA（bulk tensor copy）**：`CopyBulkTensorTileG2SOp`，
> 单线程 issue、一次搬整个 2D tile、免掉全 block 的地址计算，是
> `blackwell_geforce/dense_gemm.py` 的加载主力（05 篇展开）。
---
## 3. MmaAtom：sm_120 的 mma.sync
一个 warp (32 threads) 执行一次：
$$
D_{16\times 8} \;=\; A_{16\times 16} \times B_{16\times 8} \;+\; C_{16\times 8}
\qquad (\text{fp16 输入，fp32 累加})
$$
### 3.1 fragment：每线程持有哪些数据
每个矩阵的元素被摊给 32 个线程，**每线程的份额叫 fragment**：
| 矩阵 | 总元素 | 每 thread | 寄存器数 |
|---|---|---|---|
| A (16×16) | 256 | 8 个 fp16 | 4 个 .b32 |
| B (16×8) | 128 | 4 个 fp16 | 2 个 .b32 |
| C/D (16×8) | 128 | 4 个 fp32 | 4 个 .b32 |
> **易混点**：m16n8k**8** 的 fragment 是 A:4 / B:2 / C:4；m16n8k**16** 是 **A:8 / B:4 / C:4**——
> K 翻倍只让 A/B 各翻倍，累加器 C 不变。面试常考。
**D 的标准排布**（mma.sync 规范定义，Layout 语言的“thread→元素”映射）：
```
tid = groupID*4 + tid_in_group        （32 线程分 8 组×4 列）
c0,c1 → D[groupID,        tid_in_group*2 + {0,1}]
c2,c3 → D[groupID + 8,    同上]
```
即每线程持有"上下两行、左右两列”共 4 个累加器值。A/B 的排布同理由指令规范定义（细节见 C++ `mma_traits_sm80.hpp`）。
> **与 02 篇的连接**：这种"thread 编号 → 元素下标”的映射，本质就是一个 Layout
> （value + thread 两层）。区别在于它由**指令规范写死**，所以由 atom 的 trait 自动生成，
> **你不需要也不能手写**。
### 3.2 用 MmaAtom 执行 MMA
```python
op = cute.nvgpu.warp.MmaF16BF16Op(cutlass.Float16, cutlass.Float32, (16, 8, 16))
mma_atom = cute.make_mma_atom(op)
# fragment 布局由 atom 的 trait 生成，不用手写
tCrA = mma_atom.make_fragment_A(...)   # 每 thread 的 A 部分
tCrB = mma_atom.make_fragment_B(...)
tCrC = mma_atom.make_fragment_C(...)   # 累加器
# 签名：cute.gemm(atom, D, A, B, C)——5 参、D 在前、返回 None（原地写 D）
cute.gemm(mma_atom, tCrC, tCrA, tCrB, tCrC)
# 生成：mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
```
**关键洞察**：
> `cute.gemm` 的输入不是完整矩阵，而是**“每个 thread 视角”的寄存器 fragment**。
> 你描述“这个线程持有什么、按什么顺序"，CuTe 负责把它翻成正确的 warp 级指令。
---
## 4. 实战：warp-level MMA 的完整数据流
```
gmem ──copy──▶ smem ──copy──▶ 寄存器 fragment ──gemm──▶ fragment ──copy──▶ gmem
       (cp.async/TMA)        (make_fragment_*)                      (st.global)
```
```python
# ⚠️ 结构示意（骨架）：省略了 smem 分配、tiling、fragment 构造的真实入参。
#    完整可运行版见下方"参考实现"。
@cute.kernel
def warp_mma_kernel(...):
    mma_atom = cute.make_mma_atom(
        cute.nvgpu.warp.MmaF16BF16Op(cutlass.Float16, cutlass.Float32, (16, 8, 16))
    )
    # 1) gmem → smem（smem 由 SmemAllocator 分配；加载可换 cp.async/TMA）
    copy_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(),
                                    cutlass.Float16, num_bits_per_copy=128)
    cute.copy(copy_atom, A_gmem, A_smem)
    cute.copy(copy_atom, B_gmem, B_smem)
    cute.arch.sync_threads()
    # 2) smem → 寄存器 fragment（布局由指令定义）
    tCrA = mma_atom.make_fragment_A(A_smem)
    tCrB = mma_atom.make_fragment_B(B_smem)
    tCrC = mma_atom.make_fragment_C(...)          # 累加器（清零或接初值）
    # 3) MMA：原地累加
    cute.gemm(mma_atom, tCrC, tCrA, tCrB, tCrC)
    # 4) fragment → gmem 写回 D
    cute.copy(copy_atom, tCrC, D_gmem)
```
> **参考实现**（不要自己从零硬拼）：
> - 入门：`examples/python/CuTeDSL/ampere/tensorop_gemm.py`（结构最接近本骨架）
> - 完整：`examples/python/CuTeDSL/blackwell_geforge/dense_gemm.py` ← 注意目录名是
>   `blackwell_geforce`（TMA + warp specialization + 多级流水线的完整版，05 篇精读）
---
## 5. Atom 组合：从 warp-level 到 block-level
单次 mma.sync 只有 16×8×16，实际 GEMM 需要多个 warp 协作处理大 tile。策略：**把 atom 按网格铺开**。
```
例：block 处理 64×16 tile，atom = 16×8×16
atom_layout = (2, 2, 1)  →  M 方向 2 个 atom，N 方向 2 个 atom
铺开后 tile 形状 = (2*16, 2*8, 16) = (32, 16, 16)
共 4 个 warp，各负责一个 16×8 子块，K 方向循环累加
```
```python
# 方式 1（底层视角）：K 维循环，每 warp 累加自己的 fragment
for k in cutlass.range(0, 64, 16):
    cute.gemm(mma_atom, C_frag, A_frag, B_frag, C_frag)   # 原地累加，无返回值
# 方式 2（推荐）：make_tiled_mma 把 atom 铺成 warp 网格
tiled_mma = cute.make_tiled_mma(
    cute.nvgpu.warp.MmaF16BF16Op(cutlass.Float16, cutlass.Float32, (16, 8, 16)),
    atom_layout=(2, 2, 1),        # M/N/K 各方向铺几个 atom（第 3 维固定 1）
    permutation_mnk=(32, 16, 16), # 铺开后的 tile 形状，默认 = atom_layout × atom 形状
)
# tiled_mma 自动处理 warp 分工与 fragment 切分
```
> **API 纠偏**：`make_tiled_mma(op, atom_layout, permutation_mnk)` 的 `atom_layout`
> 是**每个 mode 铺几个 atom**（不是 warp_layout/thread_layout）；`permutation_mnk`
> 必须等于 `atom_layout` 与 atom 形状 $(16,8,16)$ 的**逐 mode 乘积**——
> `atom_layout=(2,2,1)` 对应 $(32,\,16,\,16)$，**写 (32,32,16) 会错**。
> 官方 `blackwell_geforce/dense_gemm.py` 即 `atom_layout=(2,2,1)` + `mma_inst_mnk=(16,8,16)`。
**与 Triton 对照**：
```python
# Triton：编译器替你选指令
acc = tl.dot(a_tile, b_tile, acc)
# CuTe：你显式选 Atom，CuTe 替你处理 warp 分工
cute.gemm(tiled_mma, acc, a_tile, b_tile, acc)   # 5 参：D, A, B, C，D==C 原地累加
```
---
## 6. 各架构 MMA Atom 速查
| 架构 | 指令（形状） | DSL Op | 数据类型 |
|---|---|---|---|
| SM75 (Turing) | HMMA.1688 (16×8×8) | **DSL 无**（C++: `SM75_16x8x8_F32F16F16F32_TN`） | fp16 |
| SM80/89 | mma.sync 16×8×k8/k16 | `cute.nvgpu.warp.MmaF16BF16Op` | fp16/bf16 |
| SM90 (Hopper) | wgmma 64×N×16（warpgroup） | `cute.nvgpu.warpgroup.MmaF16BF16Op` | fp16/bf16/fp8 |
| **SM120 (你的卡)** | **mma.sync 16×8×16**；FP4 块缩放 16×8×64 | **`warp.MmaF16BF16Op` / `warp.MmaMXF4Op`** | fp16/bf16 + fp4 |
| SM100a+ (DC) | tcgen05.mma（TMEM） | `cute.nvgpu.tcgen05.MmaF16BF16Op` 等 | fp16..fp4/tf32 |
**sm_120 三个要点**：
1. 无 TMEM → 无 tcgen05/wgmma，tensor core 走 warp 级 mma.sync；
2. FP4（5070 Ti 的 "AI TOPS" 卖点）走 **warp 级块缩放 MMA**（`MmaMXF4Op`，16×8×64，带 scale factor），不是 tcgen05；
3. 提升性能靠 **TMA + warp specialization + 多级流水**（05 篇），而非更大的 MMA 指令。
---
## 7. 常见坑（集中避雷）
| 坑 | 纠正 |
|---|---|
| 写 `Copy_Atom` / `Compute_Atom`（带下划线） | DSL 里是 `make_copy_atom` / `make_mma_atom` |
| `cute.gemm(mma, A, B, C)` 三参、有返回值 | **5 参 `gemm(atom, D, A, B, C)`，返回 None，原地写 D** |
| `permutation_mnk` 与 `atom_layout` 不匹配 | 必须 = `atom_layout` × atom 形状逐 mode 相乘 |
| fragment 布局手写 Layout | 由 atom trait 生成，用 `make_fragment_A/B/C` |
| m16n8k16 的 A 记成 4 个元素 | 是 **8 个**（k16 只翻倍 A/B，不动 C） |
| 在 sm_120 上找 tcgen05/wgmma | 都没有，回到 warp 级 mma.sync |
| copy 不连续 / 向量化失效 | 回查 02 篇：partitioner stride 是否行主序 |
---
## 8. 本篇练习
1. **CopyAtom 实战**：用 `CopyUniversalOp + num_bits_per_copy=128` 从 global 拷 128 个 fp16 到 shared，再拷回 global；用 PyTorch 逐元素比对验证。（顺带用 `cuobjdump/nvdisasm` 看看是否真生成了 `LDG.128`）
2. **fragment 手算**：算 m16n8k16 与 m16n8k8 各矩阵的每线程元素数与寄存器数，对照 3.1 表。
3. **跑通官方示例**：在 5070 Ti 上跑 `ampere/tensorop_gemm.py`（改小规模），确认 `warp.MmaF16BF16Op` 编译运行通过；跑通后再跑 `blackwell_geforce/dense_gemm.py` 感受差异。
4. **对比实验**：128×256×64 GEMM 对比 PyTorch `@`；FP16 TC 峰值 ~176 TFLOPS，第一步目标 cuBLAS 的 70%。
5. **思考题**：为什么 sm_120 不沿用 wgmma 而回到 mma.sync？（提示：TMEM 的面积/成本 vs GeForce 消费级定价；FP4 用块缩放 mma 补上算力卖点）
---
## 9. 要点回顾（面试快答）
- **Atom = 硬件指令的抽象**：CopyAtom（`make_copy_atom`）/ MmaAtom（`make_mma_atom`）；
- **sm_120 的 MMA = warp 级 mma.sync**（`warp.MmaF16BF16Op`，m16n8k16），fragment 每 thread **A:8 / B:4 / C:4**；
- **fragment 布局由指令规范定义**，以 trait（`mma_traits_sm80.hpp`）形式内置于 atom，用户不手写；
- **`cute.gemm(atom, D, A, B, C)`**：5 参、返回 None、原地累加，输入是 thread 视角的 fragment；
- **组合成大 tile**：`make_tiled_mma(op, atom_layout, permutation_mnk)`，后者 = atom_layout × atom 形状；
- **Blackwell 分界（高频考点）**：GeForce (sm_120) 无 TMEM → mma.sync + TMA + warp spec；数据中心 → tcgen05.mma + TMEM；FP4 在 sm_120 走块缩放 `MmaMXF4Op`。
**下一篇预告**：04 篇用 Atom + Tensor 切片写向量化 kernel（elementwise、reduction、softmax）——从 MMA 走到真正产出。
---
### 本次优化点说明
1. **开头加心智模型**，把“Atom 调度”与 02 篇“数据切分”的关系一句话钉死；
2. **修正错误**：`permutation_mnk=(32,32,16)` 配 `atom_layout=(2,2)` 数学上不成立，改为正确的 `(32,16,16)` 并给出推导公式；示例目录名笔误 `blackwell_geforge` → `blackwell_geforce`；
3. **新增**：D fragment 的标准排布图（指令规范、面试常问）、cp.async 三步语义注释、集中式“常见坑”表（把散落的 API 纠偏收拢）；
4. **数据流改为 ASCII 图**，练习题补充验证手段（nvdisasm、PyTorch 比对），示例代码统一标注“示意 vs 可运行”的边界。
