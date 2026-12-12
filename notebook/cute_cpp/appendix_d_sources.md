---
title: "附录 D · 官方资料索引"
tags: [cute, cute-cpp, cutlass]
cutlass_version: "v4.9.0"
status: "reviewed"
sources: ["media/docs/cpp/cute/00_quickstart.md"]
---

# 附录 D · 官方资料索引

以下链接均指向本仓库固定的 CUTLASS v4.9.0。先打开每组的教程或示例理解调用上下文，再读实现；文件内按标识符定位。

## 01 · 读 Shape/Stride、坐标与 NT/TN 实例

- [media/docs/cpp/cute/01_layout.md](../../third_party/cutlass/media/docs/cpp/cute/01_layout.md)
- [include/cute/stride.hpp](../../third_party/cutlass/include/cute/stride.hpp)
- [include/cute/numeric/integral_constant.hpp](../../third_party/cutlass/include/cute/numeric/integral_constant.hpp)
- [media/docs/cpp/cute/0x_gemm_tutorial.md](../../third_party/cutlass/media/docs/cpp/cute/0x_gemm_tutorial.md)

## 02 · 查复合、补布局与地址位的定义

- [media/docs/cpp/cute/02_layout_algebra.md](../../third_party/cutlass/media/docs/cpp/cute/02_layout_algebra.md)
- [include/cute/layout.hpp](../../third_party/cutlass/include/cute/layout.hpp)
- [include/cute/swizzle.hpp](../../third_party/cutlass/include/cute/swizzle.hpp)
- [examples/cute/tutorial/sgemm_sm80.cu](../../third_party/cutlass/examples/cute/tutorial/sgemm_sm80.cu)

## 03 · 并排读数据视图和身份坐标视图

- [media/docs/cpp/cute/03_tensor.md](../../third_party/cutlass/media/docs/cpp/cute/03_tensor.md)
- [media/docs/cpp/cute/0y_predication.md](../../third_party/cutlass/media/docs/cpp/cute/0y_predication.md)
- [include/cute/tensor_impl.hpp](../../third_party/cutlass/include/cute/tensor_impl.hpp)
- [include/cute/container/array_aligned.hpp](../../third_party/cutlass/include/cute/container/array_aligned.hpp)
- [examples/cute/tutorial/hopper/wgmma_tma_sm90.cu](../../third_party/cutlass/examples/cute/tutorial/hopper/wgmma_tma_sm90.cu)

## 04 · 先查 CLayout 的 Shape/Stride，再查 retile 和 gemm 的使用方

- [media/docs/cpp/cute/0t_mma_atom.md](../../third_party/cutlass/media/docs/cpp/cute/0t_mma_atom.md)
- [include/cute/atom/mma_traits_sm80.hpp](../../third_party/cutlass/include/cute/atom/mma_traits_sm80.hpp)
- [include/cute/atom/copy_traits_sm75.hpp](../../third_party/cutlass/include/cute/atom/copy_traits_sm75.hpp)
- [include/cute/atom/copy_atom.hpp](../../third_party/cutlass/include/cute/atom/copy_atom.hpp)
- [include/cute/atom/mma_atom.hpp](../../third_party/cutlass/include/cute/atom/mma_atom.hpp)
- [include/cute/algorithm/gemm.hpp](../../third_party/cutlass/include/cute/algorithm/gemm.hpp)
- [examples/cute/tutorial/sgemm_sm80.cu](../../third_party/cutlass/examples/cute/tutorial/sgemm_sm80.cu)

## 05A · 从提交组、等待组跟到 CTA 汇合点

- [examples/cute/tutorial/sgemm_sm80.cu](../../third_party/cutlass/examples/cute/tutorial/sgemm_sm80.cu)
- [include/cute/arch/copy_sm80.hpp](../../third_party/cutlass/include/cute/arch/copy_sm80.hpp)
- [include/cute/atom/copy_traits_sm80.hpp](../../third_party/cutlass/include/cute/atom/copy_traits_sm80.hpp)

## 05B · 追踪描述符、登记字节、等待相位和目标架构条件

- [media/docs/cpp/cute/0z_tma_tensors.md](../../third_party/cutlass/media/docs/cpp/cute/0z_tma_tensors.md)
- [include/cute/atom/copy_traits_sm90_tma.hpp](../../third_party/cutlass/include/cute/atom/copy_traits_sm90_tma.hpp)
- [include/cute/arch/copy_sm90_desc.hpp](../../third_party/cutlass/include/cute/arch/copy_sm90_desc.hpp)
- [include/cute/arch/copy_sm90_tma.hpp](../../third_party/cutlass/include/cute/arch/copy_sm90_tma.hpp)
- [include/cute/arch/config.hpp](../../third_party/cutlass/include/cute/arch/config.hpp)
- [examples/cute/tutorial/blackwell/02_mma_tma_sm100.cu](../../third_party/cutlass/examples/cute/tutorial/blackwell/02_mma_tma_sm100.cu)
- [include/cutlass/arch/config.h](../../third_party/cutlass/include/cutlass/arch/config.h)

## 06 · 沿计算输入、完成通知、累加器读回三条线读示例

- [include/cute/arch/mma_sm120.hpp](../../third_party/cutlass/include/cute/arch/mma_sm120.hpp)
- [examples/79_blackwell_geforce_gemm/79a_blackwell_geforce_nvfp4_bf16_gemm.cu](../../third_party/cutlass/examples/79_blackwell_geforce_gemm/79a_blackwell_geforce_nvfp4_bf16_gemm.cu)
- [examples/cute/tutorial/hopper/wgmma_tma_sm90.cu](../../third_party/cutlass/examples/cute/tutorial/hopper/wgmma_tma_sm90.cu)
- [examples/cute/tutorial/blackwell/02_mma_tma_sm100.cu](../../third_party/cutlass/examples/cute/tutorial/blackwell/02_mma_tma_sm100.cu)
- [examples/cute/tutorial/blackwell/04_mma_tma_2sm_sm100.cu](../../third_party/cutlass/examples/cute/tutorial/blackwell/04_mma_tma_2sm_sm100.cu)
- [include/cute/arch/tmem_allocator_sm100.hpp](../../third_party/cutlass/include/cute/arch/tmem_allocator_sm100.hpp)

## 沿调用链补读实现

- [[01_static_integers_and_layout]]　[int_tuple.hpp](../../third_party/cutlass/include/cute/int_tuple.hpp) · [layout.hpp](../../third_party/cutlass/include/cute/layout.hpp) · [print.hpp](../../third_party/cutlass/include/cute/util/print.hpp) · [debug.hpp](../../third_party/cutlass/include/cute/util/debug.hpp)
- [[02_layout_algebra_and_swizzle]]　[layout_composed.hpp](../../third_party/cutlass/include/cute/layout_composed.hpp) · [copy_atom.hpp](../../third_party/cutlass/include/cute/atom/copy_atom.hpp)
- [[03_tensor_and_predication]]　[pointer.hpp](../../third_party/cutlass/include/cute/pointer.hpp) · [copy.hpp](../../third_party/cutlass/include/cute/algorithm/copy.hpp) · [tiled_copy_if.cu](../../third_party/cutlass/examples/cute/tutorial/tiled_copy_if.cu) · [04_algorithms.md](../../third_party/cutlass/media/docs/cpp/cute/04_algorithms.md)
- [[04_atoms_and_retile]]　[swizzle_layout.hpp](../../third_party/cutlass/include/cute/swizzle_layout.hpp) · [layout.hpp](../../third_party/cutlass/include/cute/layout.hpp) · [copy_traits_sm90.hpp](../../third_party/cutlass/include/cute/atom/copy_traits_sm90.hpp) · [cooperative_gemm.hpp](../../third_party/cutlass/include/cute/algorithm/cooperative_gemm.hpp)
- [[05a_cp_async_pipeline]]　[sgemm_1.cu](../../third_party/cutlass/examples/cute/tutorial/sgemm_1.cu) · [sgemm_2.cu](../../third_party/cutlass/examples/cute/tutorial/sgemm_2.cu) · [gemm.hpp](../../third_party/cutlass/include/cute/algorithm/gemm.hpp)
- [[05b_tma_barrier]]　[config.h](../../third_party/cutlass/include/cutlass/arch/config.h) · [cluster_sm90.hpp](../../third_party/cutlass/include/cute/arch/cluster_sm90.hpp) · [wgmma_tma_sm90.cu](../../third_party/cutlass/examples/cute/tutorial/hopper/wgmma_tma_sm90.cu)
- [[06_architecture_comparison]]　[mma_traits_sm120.hpp](../../third_party/cutlass/include/cute/atom/mma_traits_sm120.hpp) · [mma_sm90_gmma.hpp](../../third_party/cutlass/include/cute/arch/mma_sm90_gmma.hpp) · [mma_sm100_umma.hpp](../../third_party/cutlass/include/cute/arch/mma_sm100_umma.hpp) · [copy_sm100.hpp](../../third_party/cutlass/include/cute/arch/copy_sm100.hpp) · [01_mma_sm100.cu](../../third_party/cutlass/examples/cute/tutorial/blackwell/01_mma_sm100.cu) · [blackwell_functionality.md](../../third_party/cutlass/media/docs/cpp/blackwell_functionality.md)

## 数学推导索引

从 [[M00_mathematical_map]] 进入各篇末尾的官方实现。按 composition_impl → complement_prefix → logical_divide / logical_product → right_inverse 读取 [layout.hpp](../../third_party/cutlass/include/cute/layout.hpp)，再读 [TiledCopy::retile](../../third_party/cutlass/include/cute/atom/copy_atom.hpp)。

## 按推导查实现

从 [stride.hpp](../../third_party/cutlass/include/cute/stride.hpp) 读标量与元组的递归，再在 [layout.hpp](../../third_party/cutlass/include/cute/layout.hpp) 搜索 composition_impl、complement_prefix、left_inverse。最后用 [copy_atom.hpp](../../third_party/cutlass/include/cute/atom/copy_atom.hpp) 中的 retile 对照 M13 的分块步骤。

## 一般式与特例

一般式与模板对应关系从 [[M00_mathematical_map]] 进入。M01～09 先读数学域和限制，再查各篇末尾的官方实现；M10～17 的硬件例子沿用各自注明的指令与协议。
