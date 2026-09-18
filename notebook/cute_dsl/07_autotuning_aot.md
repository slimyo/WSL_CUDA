# CuTe DSL 07 · Autotuning 与 AOT 编译

> 目标：用 CuTe 的 autotuning 搜索最优 tile 配置，了解 AOT 编译
> 时长：1-2 天 ｜ 前置：05 篇（GEMM）
> 官方对应：Guides → Autotuning with the DSL → AOT Compilation

---

## 1. Autotuning：搜索最优配置

> **纠偏**：CuTe DSL **没有** `@cute.autotune` 装饰器（那是 Triton 的 API）。官方
> 推荐的是**手动穷举搜索**：对每个配置 `cute.compile` 一次、用
> `cute.testing.benchmark` 计时、缓存已编译结果（见官方文档
> `media/docs/pythonDSL/cute_dsl_general/autotuning_gemm.rst`）。

```python
import cutlass
import cutlass.cute as cute
import cutlass.cute.testing as testing

config_space = {
    'BM': [64, 128, 256],
    'BN': [64, 128, 256],
    'BK': [16, 32, 64],
    'num_stages': [1, 2, 3],
}

config_kernel_dict = {}   # 缓存编译结果，避免重复 JIT

def autotune_gemm(a, b, c, stream):
    best, best_time = None, float('inf')
    for cfg in itertools.product(*config_space.values()):
        BM, BN, BK, stages = cfg
        key = (BM, BN, BK, stages)
        if key not in config_kernel_dict:
            config_kernel_dict[key] = cute.compile(
                gemm_kernel, BM, BN, BK, stages   # 编译期常量在编译时固化
            )
        compiled = config_kernel_dict[key]
        t = testing.benchmark(compiled, (a, b, c, stream), warmup_iterations=2, iterations=10)
        if t < best_time:
            best, best_time = compiled, t
    return best
```

> 常量参数（BM/BN/...）的固化和 Triton 不同：不是 `BM: cute.constexpr` 注解，
> 而是编译时直接以普通参数传进去（或标 `cutlass.Constexpr` 类型）。同一份
> kernel 逻辑用不同常量各编译一次，就是一次搜索的候选。

> **sm_120 的 tile 约束**：`blackwell_geforce/dense_gemm.py` 的 TMA 版 GEMM 里，
> CTA tile 只允许 `M∈{64,128}`、`N∈{64,128,256}`、`K=64`（TMA 要求，且 16B 对齐）。
> 所以 sm_120 上 autotune 的搜索空间其实更小——更多时间花在调 `num_stages`
> 和 warp spec 上，而不是穷举 tile 形状。

## 2. AOT 编译

> **纠偏**：`cute.compile_and_save` / `cute.load_kernel` 都不存在。真实 AOT 流程是：
> `cute.compile(host_fn)` 得到 `JitCompiledFunction`，再 `.export_to_c(...)` 导出
> `.o` + `.h`（可链进 C/C++ 或打成 `.so`），加载用 `cute.runtime.load_module(...)`。

```python
# 方式 1：编译一个 @cute.jit 函数（注意：compile 的对象是 host 函数，不是 kernel）
compiled_fn = cute.compile(my_gemm_jit)       # 返回 JitCompiledFunction
compiled_fn(a, b, c, stream)                  # 直接调用

# 方式 2：AOT 导出为 .o/.h，生产环境用
compiled_fn = cute.compile(my_gemm_jit)
compiled_fn.export_to_c(
    file_path="./artifacts",
    file_name="my_gemm",
    function_prefix="my_gemm",   # 导出符号前缀，需全局唯一
)

# 方式 3：加载预编译产物（.o 或 .so）
module = cute.runtime.load_module("./artifacts/my_gemm.o")
```

> 详见官方 `media/docs/pythonDSL/cute_dsl_general/dsl_ahead_of_time_compilation.rst`。

## 3. 与 Triton 的 autotune 对照

| 维度 | Triton | CuTe |
|------|--------|------|
| autotune | `triton.autotune` 装饰器 | 手动穷举 + `cute.compile` 缓存（无装饰器） |
| constexpr | `tl.constexpr` | 编译期普通参数 / `cutlass.Constexpr` 类型 |
| AOT | `triton.compile` | `cute.compile(...).export_to_c(...)` + `load_module` |
| JIT 缓存 | 自动 | 自动（`CUTE_DSL_CACHE_DIR` 控制缓存目录） |

## 4. 本篇练习

1. 用 `cute.compile` + `testing.benchmark` 手动搜索 GEMM 的最优 BM/BN/BK
2. 用 `cute.compile(...).export_to_c(...)` 提前编译 kernel，对比 JIT 启动时间
3. 思考：为什么 autotuning 对 GEMM 特别重要？

## 5. 本篇要点回顾

- autotuning：搜索 tile size / pipeline stages 的最优组合
- AOT：提前编译，避免 JIT 开销（适合生产部署）
- 与 Triton 的 autotune/AOT 机制几乎一致
