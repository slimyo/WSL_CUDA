"""推理量化实验。只用 PyTorch CPU，浮点模拟量化再反量化，不计硬件用时。"""

import argparse

import torch
import torch.nn.functional as F


def int8_rows(x, group=None):
    """最后一维是 K。整行或连续 group 个数共享尺度，尾组补零。"""
    k = x.size(-1)
    group = group or k
    blocks = F.pad(x, (0, -k % group)).reshape(*x.shape[:-1], -1, group)
    scale = blocks.abs().amax(-1, keepdim=True) / 127
    scale = torch.where(scale == 0, 1.0, scale)
    q = (blocks / scale).round().clamp(-127, 127)
    return (q * scale).flatten(-2)[..., :k]


def tensor_int8(x):
    return int8_rows(x.flatten()).reshape_as(x)


def nearest_even(x, grid):
    """grid 从 0 递增，相邻中点选择最低位为 0 的码，超范围饱和。"""
    mid = (grid[:-1] + grid[1:]) * 0.5
    mag = x.abs().contiguous()
    lower = torch.bucketize(mag, mid)
    tie = mag == mid[lower.clamp_max(mid.numel() - 1)]
    code = lower + (tie & (lower % 2 == 1)).long()
    return x.sign() * grid[code]


def nvfp4_rows(x):
    """一种 absmax 编码方案。返回还原值、张量尺度、块尺度和解码后的 E2M1。"""
    e2m1 = x.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    # E4M3FN 正半轴。编码 0..7 是零与非规格化数，127 保留给 NaN。
    e4m3 = x.new_tensor([c * 2.0**-9 if c < 8 else
                         (1 + (c % 8) / 8) * 2.0**(c // 8 - 7)
                         for c in range(127)])
    k = x.size(-1)
    blocks = F.pad(x, (0, -k % 16)).reshape(*x.shape[:-1], -1, 16)
    tensor_scale = x.abs().max() / (448 * 6)
    if tensor_scale == 0:
        tensor_scale = x.new_tensor(1.0)
    raw = blocks.abs().amax(-1, keepdim=True) / (6 * tensor_scale)
    sf = nearest_even(raw, e4m3)
    step = sf * tensor_scale
    normalized = blocks / torch.where(step > 0, step, 1.0)
    values = nearest_even(normalized, e2m1)
    values = torch.where(step == 0, 0.0, values)
    result = (values * step).flatten(-2)[..., :k]
    return result, tensor_scale, sf.squeeze(-1), values


def errors(y, ref):
    diff = y - ref
    return (diff.norm() / ref.norm()).item(), diff.abs().max().item()


def matmul_experiment(generator, outlier, alpha):
    # 每一行是一个 token，每一列是输入特征。独立采样校准集和测试集。
    k, n = 512, 64
    x_cal = torch.randn(128, k, generator=generator)
    x = torch.randn(64, k, generator=generator)
    w = torch.randn(k, n, generator=generator) / k**0.5
    for a in (x_cal, x):
        a[:, [3, 141, 358, 509]] *= outlier
    ref = x @ w
    sx = x_cal.abs().amax(0).clamp_min(1e-12)
    sw = w.abs().amax(1).clamp_min(1e-12)
    s = sx.pow(alpha) / sw.pow(1 - alpha)
    xs, ws = x / s, w * s[:, None]
    torch.testing.assert_close(xs @ ws, ref)
    # W 按输出通道分组，先转成 [N,K]，再把结果转回来。
    cases = {
        "INT8 tensor/tensor": tensor_int8(x) @ tensor_int8(w),
        "INT8 token/out": int8_rows(x) @ int8_rows(w.T).T,
        "INT8 group128/group128": int8_rows(x, 128) @ int8_rows(w.T, 128).T,
        "SmoothQuant token/out": int8_rows(xs) @ int8_rows(ws.T).T,
        "INT8 token/W exact": int8_rows(x) @ w,
        "X exact/INT8 out": x @ int8_rows(w.T).T,
        "NVFP4 simulated W4A4": nvfp4_rows(x)[0] @ nvfp4_rows(w.T)[0].T,
    }
    print(f"{'X / W':27s} {'relative L2':>13s} {'max abs':>13s}")
    for name, y in cases.items():
        rel, peak = errors(y, ref)
        print(f"{name:27s} {rel:13.6f} {peak:13.6f}")
    print(f"\noutlier={outlier:g}  alpha={alpha:g}  K={k}  N={n}")
    print("比较第 2、4 行可隔离平滑的影响。第 5、6 行分别只量化一侧。")


def block_example():
    x = torch.tensor([[168., 84., 42., 14., 7.] + [0.] * 11
                      + [10.2, 4.375, -1.75, 0.4375] + [0.] * 12])
    y, scale, sf, q = nvfp4_rows(x)
    print(f"\nNVFP4  t={scale.item()}  b={sf[0].tolist()}")
    print("第 2 块前四项的 E2M1 值", q[0, 1, :4].tolist())
    print("第 2 块前四项的还原值", y[0, 16:20].tolist())
    torch.testing.assert_close(sf, torch.tensor([[448., 28.]]))
    torch.testing.assert_close(y[0, 16:20], torch.tensor([10.5, 3.5, -1.75, 0.]))
    # 检查全零、尾组与极小的块尺度下溢。
    for fn in (int8_rows, lambda t: nvfp4_rows(t)[0]):
        z = torch.zeros(2, 17)
        torch.testing.assert_close(fn(z), z)
    tiny = torch.tensor([[168.] * 16 + [1e-7]])
    assert nvfp4_rows(tiny)[0][0, -1] == 0
    assert int8_rows(tiny, 16)[0, -1] > 0


def accepted_mass(p, q):
    """第一个候选的平均接受概率，按每个上下文的词表求和。"""
    return torch.minimum(p, q).sum(-1)


def draft_experiment(generator):
    # 固定 target 和草稿隐藏态。只改草稿输出投影的权重，激活保留浮点。
    w = torch.randn(128, 256, generator=generator) / 128**0.5
    h = torch.randn(64, 128, generator=generator)
    hd = h + 0.1 * torch.randn(h.shape, generator=generator)
    p = (h @ w).softmax(-1)
    print("\n固定 target，合成草稿投影，64 个上下文")
    for mode, wd in [("float", w), ("INT8", int8_rows(w.T).T),
                     ("NVFP4 weight only", nvfp4_rows(w.T)[0].T)]:
        q = (hd @ wd).softmax(-1)
        mass = accepted_mass(p, q)
        torch.testing.assert_close(mass, 1 - 0.5 * (p - q).abs().sum(-1))
        top1 = (p.argmax(-1) == q.argmax(-1)).double().mean()
        print(f"{mode:19s} greedy={top1:.5f}  sampling={mass.mean():.5f}")
    # 拒绝后只对正的剩余概率质量采样，包含 q=0 的情况。
    p = torch.tensor([0.6, 0.3, 0.1, 0.0])
    q = torch.tensor([0.5, 0.3, 0.2, 0.0])
    kept = torch.minimum(p, q)
    residual = (p - q).clamp_min(0)
    corrected = kept + (1 - kept.sum()) * residual / residual.sum()
    torch.testing.assert_close(corrected, p)
    print("\n三步提议，以下接受概率与毫秒数均为独立的教学假设")
    for name, probs, draft_ms in [("base", [0.9, 0.8, 0.7], 3.0),
                                  ("fast", [0.8, 0.65, 0.5], 1.5)]:
        length = 1 + torch.tensor(probs).cumprod(0).sum().item()
        print(f"{name:5s} E[L]={length:.3f}  ms/token={(draft_ms + 6) / length:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--outlier", type=float, default=64.0)
    parser.add_argument("--alpha", type=float, default=0.5)
    args = parser.parse_args()
    if not (0 <= args.alpha <= 1 and 0 <= args.outlier < float("inf")):
        parser.error("alpha 须在 [0,1]，outlier 须为非负有限数")
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    matmul_experiment(torch.Generator().manual_seed(args.seed), args.outlier, args.alpha)
    block_example()
    draft_experiment(torch.Generator().manual_seed(args.seed + 1))


if __name__ == "__main__":
    main()
