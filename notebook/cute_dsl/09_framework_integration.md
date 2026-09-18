# CuTe DSL 09 · 与框架集成：PyTorch custom op

> 目标：把 CuTe kernel 接入 PyTorch，作为 custom op 或 torch.compile 后端
> 时长：1 天 ｜ 前置：04 篇（向量化 kernel）
> 官方对应：Guides → Integration with Frameworks → TVM FFI Compilation

---

## 1. PyTorch custom op

```python
import torch
import cutlass.cute as cute
from torch.utils.cpp_extension import load_inline
from cutlass.cute.runtime import from_dlpack

# 方式 1：torch.autograd.Function
class CuTeSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        out = torch.empty_like(x)
        M, N = x.shape
        x_c = from_dlpack(x).mark_layout_dynamic()
        o_c = from_dlpack(out).mark_layout_dynamic()
        softmax_kernel(x_c, o_c, M, N).launch(grid=(M,), block=(32,))
        return out

    @staticmethod
    def backward(ctx, grad_output):
        # 实现反向（或交给 PyTorch 自动微分）
        ...

# 使用
y = CuTeSoftmax.apply(x)
```

## 2. torch.library 注册

```python
@torch.library.custom_op("myops::softmax", mutates_args=())
def cuTe_softmax(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    M, N = x.shape
    x_c = from_dlpack(x).mark_layout_dynamic()
    o_c = from_dlpack(out).mark_layout_dynamic()
    softmax_kernel(x_c, o_c, M, N).launch(grid=(M,), block=(32,))
    return out

@cuTe_softmax.register_fake
def _(x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)

# 使用
y = torch.ops.myops.softmax(x)
```

## 3. 与框架的深度集成：DLPack + AOT

> **纠偏**：CuTe DSL **没有** `torch.compile(backend="cute")` 这种后端（那是编造）。
> 官方的"框架集成"指的是两条现实路径：

1. **DLPack 互操作**：`from_dlpack(torch_tensor)` 直接把 torch/jax/numpy 的 tensor
   转成 `cute.Tensor` 喂给 `@cute.jit` 函数（零拷贝），这是日常用法。
2. **AOT 导出给 C/C++ 或 TVM FFI**：用 `cute.compile(...).export_to_c(...)` 把编译产物
   导出成 `.o/.h`（CuTe ABI），或用 TVM FFI 编译（`compile_with_tvm_ffi.rst`），
   供生产框架直接链接——不是 torch.compile 的动态后端。

```python
# 实际的"集成"长这样：
from cutlass.cute.runtime import from_dlpack
x = torch.randn(4, 8, device="cuda")
x_cute = from_dlpack(x).mark_layout_dynamic()   # torch tensor → cute.Tensor
```

## 4. 与 Triton 的集成对照

| 维度 | Triton | CuTe |
|------|--------|------|
| custom op | `torch.library` | `torch.library` |
| torch.compile | 默认后端之一 | 无（用 DLPack 互操作 + AOT 导出替代） |
| autograd | 手动实现 | 手动实现 |

## 5. 本篇练习

1. 把 softmax kernel 注册为 PyTorch custom op
2. 用 `export_to_c` 把 kernel 导出成 `.o/.h`，理解 AOT 集成路径
3. 思考：为什么 CuTe DSL 适合作为高性能 kernel 的 AOT 编译源（而非 torch.compile 后端）？

## 6. 本篇要点回顾

- PyTorch 集成：`torch.autograd.Function` 或 `torch.library`（内部用 `from_dlpack` 传 tensor）
- 深度集成：DLPack 互操作 + `export_to_c` AOT 导出（不是 torch.compile 后端）
- 与 Triton 的 custom-op 集成方式基本一致，但 AOT 路径更贴近 CUTLASS 生产部署
