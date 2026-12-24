"""在 CPU 上逐轮追踪来源。这里只模拟数据依赖，不调用通信库，也不计时。"""

import argparse


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def compact(sources):
    return "{" + ",".join(map(str, sorted(sources))) + "}"


def ring(p, trace_block=None):
    """每个单元格是来源编号的元组。保留重复项，避免集合去重掩盖错误。"""
    z = [[(r,) for _ in range(p)] for r in range(p)]
    all_sources = list(range(p))
    sent = [0] * p
    for stage in ("归约", "收集"):
        for t in range(1, p):
            # 全体先抓取本轮发送的旧值，再交付，防止读到同轮刚收到的值。
            packets = []
            for r in range(p):
                b = (r - t + (stage == "收集")) % p
                packets.append((r, (r + 1) % p, b, z[r][b]))
                sent[r] += 1
            require(sorted(b for _, _, b, _ in packets) == all_sources, "本轮块号有重复")
            for r, dest, b, packet in packets:
                if stage == "归约":
                    z[dest][b] = packet + (dest,)
                    expected = tuple((b + 1 + j) % p for j in range(t + 1))
                    require(z[dest][b] == expected, "贡献次序出错")
                else:
                    z[dest][b] = packet
                    require(sorted(packet) == all_sources, "收集时转发了未完成块")
                if b == trace_block:
                    print(f"{stage} {t:2}   {r} → {dest}   块 {b} 到达后 {compact(z[dest][b])}")
        for r in range(p):
            checked = [r] if stage == "归约" else range(p)
            for b in checked:
                require(sorted(z[r][b]) == all_sources, f"{stage}错误 r={r} b={b}")
    require(all(n == 2 * (p - 1) for n in sent), "每端发送次数不对")


def double(groups):
    """翻位交换。伙伴越界时跳过，专门保留这一分支用于反例。"""
    stride = 1
    while stride < len(groups):
        previous = groups[:]
        for i, source in enumerate(previous):
            peer = i ^ stride
            if peer < len(previous):
                groups[i] = source + previous[peer]
        stride *= 2
    return groups


def recursive_doubling(p, show=False):
    target = list(range(p))
    naive = double([(r,) for r in target])
    missed = {r: sorted(set(target) - set(values)) for r, values in enumerate(naive)
              if sorted(values) != target}
    q = 1 << (p.bit_length() - 1)
    extra = p - q
    require(bool(missed) == (extra > 0), "越界伙伴反例不符")
    owners = [(2 * i, 2 * i + 1) for i in range(extra)]
    owners.extend((i,) for i in range(2 * extra, p))
    merged = double(owners[:])
    results = [()] * p
    for group, values in zip(owners, merged):
        for r in group:
            results[r] = values
    require(all(sorted(values) == target for values in results), "归并后仍有漏项或重复")
    if show:
        print("直接跳过越界伙伴时，各成员缺少的来源", missed)
        print("先合并得到的虚拟来源", owners)
        print("在虚拟组内翻位，再发回原成员，全部贡献恰好一次。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks", type=int, default=6, help="成员数，教学规模 1 至 64")
    parser.add_argument("--block", type=int, default=0, help="跟踪的逻辑块编号")
    parser.add_argument("--check", action="store_true", help="检查所有 1 至 64 的规模")
    args = parser.parse_args()
    if args.check:
        for p in range(1, 65):
            ring(p)
            recursive_doubling(p)
        print("1 至 64 位成员的环形与递归倍增推演通过。")
    else:
        if not 1 <= args.ranks <= 64 or not 0 <= args.block < args.ranks:
            parser.error("请输入 1 至 64 的规模和范围内的块编号")
        ring(args.ranks, args.block)
        recursive_doubling(args.ranks, show=True)


if __name__ == "__main__":
    main()
