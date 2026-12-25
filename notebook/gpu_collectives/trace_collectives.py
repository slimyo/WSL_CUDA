"""用标准库逐轮追踪逻辑来源，按教学假设计算流量与时间。不调用通信库或 GPU。"""

import argparse


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def matrix_row(block, sources):
    """第 01 章，按来源顺序相加各 rank 的外积贡献。"""
    x = ((1, 1, 1, 1), (1, 2, 3, 4), (0, 1, 0, 1), (1, 0, -1, 0))
    a = ((1, 1), (10, -1), (100, 1), (1000, -1))
    return tuple(sum(x[block][r] * a[r][j] for r in sources) for j in range(2))


def ring(p, trace_block=None, trace_rank=None):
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
                    values = z[dest][b]
                    row = f"  行值 {matrix_row(b, values)}" if p == 4 else ""
                    print(f"{stage} {t:2}   {r} → {dest}   块 {b}   来源 {list(values)}{row}")
                if dest == trace_rank:
                    outgoing = packets[dest][2]
                    row = f"  写入值 {matrix_row(b, z[dest][b])}" if p == 4 else ""
                    print(f"{stage} {t:2}   rank {dest} 发块 {outgoing}，收块 {b}{row}")
        for r in range(p):
            checked = [r] if stage == "归约" else range(p)
            for b in checked:
                require(sorted(z[r][b]) == all_sources, f"{stage}错误 r={r} b={b}")
    require(all(n == 2 * (p - 1) for n in sent), "每端发送次数不对")
    if p == 4:
        expected = [(1111, 0), (4321, -2), (1010, -2), (-99, 0)]
        for row in z:
            require([matrix_row(b, values) for b, values in enumerate(row)] == expected,
                    "矩阵乘结果错误")


def tree(p):
    """二项树允许最后一组只有左半边，广播必须沿实际归约边逆行。"""
    values = [(r,) for r in range(p)]
    rounds = []
    stride = 1
    while stride < p:
        edges = [(i, i + stride) for i in range(0, p - stride, 2 * stride)]
        for left, right in edges:
            values[left] += values[right]
        rounds.append(edges)
        stride *= 2
    require(sum(map(len, rounds)) == p - 1, "树的归约消息数")
    for edges in reversed(rounds):
        for left, right in edges:
            values[right] = values[left]
    require(all(v == tuple(range(p)) for v in values), "树的有序来源覆盖")


def double(groups, trace_rank=None):
    """翻位交换。伙伴越界时跳过，专门保留这一分支用于反例。"""
    stride = 1
    while stride < len(groups):
        previous = groups[:]
        for i in range(len(previous)):
            peer = i ^ stride
            if peer < len(previous):
                # 低编号区间在前，两端采用相同的合并次序。
                left, right = sorted((i, peer))
                groups[i] = previous[left] + previous[right]
                if i == trace_rank:
                    print(f"倍增   伙伴 {peer}，发送整个向量，合并后来源 {list(groups[i])}")
        stride *= 2
    return groups


def recursive_doubling(p, show=False, trace_rank=None):
    target = list(range(p))
    naive = double([(r,) for r in target])
    missed = {r: sorted(set(target) - set(values)) for r, values in enumerate(naive)
              if sorted(values) != target}
    q = 1 << (p.bit_length() - 1)
    extra = p - q
    require(bool(missed) == (extra > 0), "越界伙伴反例不符")
    owners = [(2 * i, 2 * i + 1) for i in range(extra)]
    owners.extend((i,) for i in range(2 * extra, p))
    # 虚拟组数小于 p 时，避免把真实编号当作虚拟编号打印。
    merged = double(owners[:], trace_rank if not extra else None)
    results = [()] * p
    for group, values in zip(owners, merged):
        for r in group:
            results[r] = values
    require(all(list(values) == target for values in results), "归并后的贡献次序错误")
    if show:
        print("直接跳过越界伙伴时，各成员缺少的来源", missed)
        print("先合并得到的虚拟来源", owners)
        print("在虚拟组内翻位，再发回原成员，全部贡献恰好一次。")


def halving(p, trace_rank=None):
    """第 03 章的高位先翻方案。每个字典把块号映射到来源元组。"""
    require(p >= 1 and p & (p - 1) == 0, "折半示例要求二的幂")
    state = [{b: (r,) for b in range(p)} for r in range(p)]
    masks = [1 << j for j in range(p.bit_length() - 2, -1, -1)]
    sent = [0] * p
    for mask in masks:
        new = []
        for r, local in enumerate(state):
            peer = r ^ mask
            other = state[peer]
            require(local.keys() == other.keys(), "伙伴负责的块范围不一致")
            kept = {b: local[b] + other[b] for b in local if (r & mask) == (b & mask)}
            expected = list(range(r % mask, p, mask))
            require(len(kept) == mask and all(sorted(v) == expected for v in kept.values()),
                    ("折半覆盖", r, mask))
            sent[r] += len(local) - len(kept)
            if r == trace_rank:
                outgoing = sorted(local.keys() - kept.keys())
                print(f"折半   伙伴 {peer}，发 {outgoing}，保留 {list(kept)}，"
                      f"每块来源 {sorted(next(iter(kept.values())))}")
            new.append(kept)
        state = new
    require(all(list(data) == [r] for r, data in enumerate(state)), "最终块所有者")
    for mask in reversed(masks):
        new = []
        for r, local in enumerate(state):
            peer = r ^ mask
            incoming = state[peer]
            require(local.keys().isdisjoint(incoming), "全收集覆盖了已有块")
            sent[r] += len(local)
            new.append({**local, **incoming})
            if r == trace_rank:
                print(f"收集   伙伴 {peer}，发 {sorted(local)}，收 {sorted(incoming)}")
        state = new
    for r, blocks in enumerate(state):
        require(sorted(blocks) == list(range(p)) and sent[r] == 2 * (p - 1), "收集与发送量")
        require(all(sorted(v) == list(range(p)) for v in blocks.values()), "折半后来源覆盖")


def topology(local_gbps=25, show=False):
    """第 04 章，八卡两节点。每条边记录源、目的地、占完整向量的比例。"""
    def ring_round(order):
        return [(r, order[(i + 1) % len(order)], 1 / len(order))
                for i, r in enumerate(order)]

    def exchange(mask, fraction):
        return [(r, r ^ mask, fraction) for r in range(8)]

    local = ring_round([0, 1, 2, 3]) + ring_round([4, 5, 6, 7])
    plans = {
        "连续环": [ring_round(list(range(8)))] * 14,
        "折半收集": [exchange(mask, mask / 8) for mask in (4, 2, 1, 1, 2, 4)],
        "交错环": [ring_round([0, 4, 1, 5, 2, 6, 3, 7])] * 14,
        "分层": [local] * 3 + [exchange(4, 1 / 4)] + [local] * 3,
    }
    # 完整向量 1,500,000 B。十进制 GB/s 换为 B/μs 后计算耗时。
    cross_us = 1_500_000 / (25 * 1000)
    local_us = 1_500_000 / (local_gbps * 1000)
    times = []
    for name, rounds in plans.items():
        sent = [0.] * 8
        cross = 0.
        elapsed = 0.
        for edges in rounds:
            exits = [0., 0.]
            longest_local = 0.
            for src, dst, fraction in edges:
                sent[src] += fraction
                if src // 4 == dst // 4:
                    longest_local = max(longest_local, fraction)
                else:
                    exits[src // 4] += fraction
            cross += exits[0]
            elapsed += 3 + max(longest_local * local_us, max(exits) * cross_us)
        require(sent == [1.75] * 8, (name, "各端发送量", sent))
        times.append(elapsed)
        if show:
            print(f"{name}  {len(rounds):2} 轮  A→B 共 {cross:g} M  估计 {elapsed:g} μs")
    return times


def check_examples():
    require(topology() == [147, 303, 462, 171], "共享出口的分轮时间")
    require(topology(100)[-1] == 103.5, "节点内提速后的分层时间")
    counts = [[0, 1, 6, 1], [1, 0, 6, 1], [2, 2, 0, 4], [1, 1, 6, 0]]
    require(list(map(sum, zip(*counts))) == [4, 4, 18, 6], "各目的地接收行数")
    ab = sum(sum(row[2:]) for row in counts[:2])
    ba = sum(sum(row[:2]) for row in counts[2:])
    require((ab * 4, ba * 4) == (56, 24), "跨节点 KiB")
    savings = [max(80, k) - max(50, k) for k in (100, 65, 35)]
    require(savings == [0, 15, 30], "关键路径")
    times = [(3 + q) * (3 + 64 / q) for q in (1, 8, 64)]
    require(times == [268, 121, 268], "链式分段")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks", type=int, default=6, help="成员数，教学规模 1 至 64")
    view = parser.add_mutually_exclusive_group()
    view.add_argument("--block", type=int, help="沿环跟踪的块号，默认 0")
    view.add_argument("--rank", type=int, help="跟踪某个 rank，二的幂规模还演示倍增与折半")
    view.add_argument("--cost", action="store_true", help="复算第 04 章固定的八卡网络")
    parser.add_argument("--check", action="store_true", help="检查所有 1 至 64 的规模")
    args = parser.parse_args()
    if args.check:
        for p in range(1, 65):
            ring(p)
            tree(p)
            recursive_doubling(p)
            if p & (p - 1) == 0:
                halving(p)
        check_examples()
        print("1…64 个成员的单环、二项树与递归倍增通过。"
              "二的幂规模的折半收集与各章代价算例通过。")
    elif args.cost:
        for speed in (25, 100):
            print(f"节点内独立链路 {speed} GB/s，节点间每方向共享 25 GB/s")
            topology(speed, show=True)
    else:
        p = args.ranks
        index = args.rank if args.rank is not None else (args.block or 0)
        if not 1 <= p <= 64 or not 0 <= index < p:
            parser.error("请输入 1 至 64 的规模和范围内的编号")
        ring(p, index if args.rank is None else None, args.rank)
        power_of_two = p & (p - 1) == 0
        recursive_doubling(p, show=not power_of_two, trace_rank=args.rank)
        if power_of_two and args.rank is not None:
            halving(p, args.rank)
        if p == 1:
            print("单个成员已拥有结果，无须通信。")


if __name__ == "__main__":
    main()
