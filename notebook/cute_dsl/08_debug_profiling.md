# CuTe DSL 08 · 调试与性能分析

> 目标：掌握 CuTe kernel 的调试方法和性能分析工具
> 时长：1 天 ｜ 前置：04 篇（向量化 kernel）
> 官方对应：Guides → Debugging → IKET Profiling

---

## 1. 调试方法

### 1.1 打印 / 观察编译期信息

> **纠偏**：没有 `CUTE_DUMP_IR` 这个环境变量。DSL 的 kernel 是在**编译期 trace**
> （meta-programming）的，最实用的调试手段是：

```python
# 1) kernel 里的 print 会在 trace 期输出类型/形状信息（类似编译期日志）
@cute.kernel
def my_kernel(x: cute.Tensor):
    print("[DSL INFO] x =", x.type)   # 编译期打印，不是运行时

# 2) 编译选项：生成带行号信息的 IR（便于把报错对应回源码）
compiled_fn = cute.compile[cute.GenerateLineInfo(True)](my_jit, ...)
```

**真正的环境变量**（前缀 `CUTE_DSL_*`，见源码里的 `CUTE_DSL` 相关定义）：
`CUTE_DSL_CACHE_DIR`（JIT 缓存目录）、`CUTE_DSL_LOG_AUTOTUNE`、`CUTE_DSL_CUDA_ERROR_CHECK`、
`CUTE_DSL_ARCH`（指定目标架构）等。没有 `CUTE_DUMP_IR` / `CUTE_INTERPRET`。

### 1.2 Python 侧调试

```python
# DSL 的 @cute.kernel 是 trace 后再编译的，pdb.set_trace() 停在 trace 期
# （host 侧），能看到"正在展开哪段代码"，但不是 device 上的断点——
# 和 Triton 一样，真正的 kernel 内部调试靠编译期 print + 数值比对。
```

### 1.3 数值校验

```python
# 最可靠：小规模输入 + 与 PyTorch 参考实现 assert_close（fp16 用 atol=rtol=1e-2）
torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)
```

## 2. 性能分析

### 2.1 nsys 整体分析

```bash
nsys profile -o report python my_script.py
nsys stats report.nsys-rep
```

### 2.2 ncu kernel 分析

```bash
ncu --set full -o kernel_report python my_script.py
ncu --import kernel_report.ncu-rep
```

> **远程 5070 Ti 的 ncu**：比本机 WSL2 省事——Linux 原生，不需要 Windows 侧开性能计数器
> 权限，直接 `ncu --set full python ...` 即可。注意先 `export CUTE_DSL_ARCH=sm_120`，
> 否则 DSL 可能按错误架构编译或直接报 arch 不匹配（tcgen05 报错就来自这）。

### 2.3 常见慢因

| 慢因 | 症状 | 解决 |
|------|------|------|
| 访存未合并 | ncu: l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum 高 | 检查 stride，用 swizzle |
| shared memory bank conflict | ncu: l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum 高 | 调整 Layout |
| occupancy 低 | ncu: sm__warps_active.avg.pct_of_peak_sustained_active 低 | 减少寄存器使用 |
| 指令瓶颈 | ncu: sm__pipe_alu_cycles_active 高 | 减少计算量，用 Tensor Core |

## 3. 与 Triton 的调试对照

| 工具 | Triton | CuTe |
|------|--------|------|
| IR dump | `TRITON_PRINT_AUTOTUNING=1` 等 | 编译期 print / `cute.compile` 选项（无 `CUTE_DUMP_IR`） |
| 解释模式 | `TRITON_INTERPRET=1` | **无**（无解释模式） |
| nsys/ncu | 通用 | 通用 |

## 4. 本篇练习

1. 用 kernel 里的编译期 `print` 打印 GEMM kernel 各 tensor 的 shape/type
2. 用 ncu 分析你的 GEMM kernel，找出瓶颈
3. 思考：为什么 shared memory bank conflict 会降低性能？

## 5. 本篇要点回顾

- 调试：编译期 print（trace 期）、编译选项、数值比对——**没有**解释模式
- 性能分析：nsys（整体）、ncu（kernel 级）
- 常见慢因：访存未合并、bank conflict、occupancy 低、指令瓶颈
