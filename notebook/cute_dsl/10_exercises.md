# CuTe DSL 10 · 练习题集

> 12 道阶梯练习，带验收标准。穿插在 01-09 篇中完成。

---

## Level 1：Layout 与 Tensor（01-02 篇）

### 练习 1：Layout 手算
给定 `L = make_layout((4, 8), stride=(8, 1))`，计算 `L(2, 5)`、`L(3, 7)`。
**验收**：手算结果与代码验证一致。

### 练习 2：Tensor 创建
从 PyTorch tensor 创建 CuTe Tensor，分别用 row-major 和 column-major Layout。
**验收**：打印 shape 和 stride，验证物理偏移正确。

### 练习 3：local_tile 切分
给定 1024 元素的 1D Tensor，BLOCK=128，用 `local_tile` 切出所有 tile。
**验收**：打印每个 tile 的起始偏移，验证覆盖所有元素。

## Level 2：向量化 kernel（04 篇）

### 练习 4：axpby
实现 `out = a*x + b*y`。
**验收**：与 PyTorch 结果一致，带宽 > 250 GB/s（本机 2060）/ > 600 GB/s（远程 5070 Ti）。

### 练习 5：RMSNorm
实现 `out = x / rms(x) * weight`。
**验收**：与 PyTorch 结果一致，带宽 > 200 GB/s。

### 练习 6：RoPE
实现旋转位置编码。
**验收**：与 transformers 库的 RoPE 结果一致。

## Level 3：GEMM 与 Attention（05-06 篇）

### 练习 7：Tiled GEMM
实现 sm_120 (Blackwell GeForce) 的 tiled GEMM（warp 级 mma.sync + TMA 或 cp.async）。
**验收**：达到 cuBLAS 70%+ 性能。

### 练习 8：Double Buffering
在 GEMM 中实现 double buffering。
**验收**：相比无流水，性能提升 > 10%。

### 练习 9：Flash Attention Forward
实现 flash attention forward（CuTe 版）。
**验收**：与 PyTorch 的 `F.scaled_dot_product_attention` 结果一致。

## Level 4：进阶（07-09 篇）

### 练习 10：Autotuning
用 `cute.compile` + `cute.testing.benchmark` 手动穷举搜索 GEMM 的最优配置。
**验收**：自动选择比手动配置性能提升 > 5%。

### 练习 11：PyTorch 集成
把 softmax kernel 注册为 PyTorch custom op。
**验收**：`torch.ops.myops.softmax(x)` 可用。

### 练习 12：性能分析
用 ncu 分析你的 GEMM kernel，找出瓶颈并优化。
**验收**：写出分析报告，说明瓶颈和优化手段。

---

## 验收标准汇总

| 练习 | 正确性 | 性能 |
|------|--------|------|
| 1-3 | 手算与代码一致 | N/A |
| 4-6 | 与 PyTorch 一致 | > 200 GB/s |
| 7-9 | 与参考实现一致 | > 70% cuBLAS |
| 10-12 | 功能正确 | 有提升 |

---

## 完成后的能力

- 用 CuTe Layout 代数描述任意数据排布
- 用 CuTe 写出 elementwise / reduction / GEMM / Attention kernel
- 用 autotuning 搜索最优配置
- 用 ncu 分析性能瓶颈
- 把 CuTe kernel 接入 PyTorch

**对标 triton 06 篇的练习集，但更侧重硬件原语和 Layout 代数。**
