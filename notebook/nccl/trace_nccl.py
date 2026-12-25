"""NCCL v2.28.3-1 读码练习。只推演普通单通道 Ring + Simple，不调用 NCCL。"""

import argparse
from itertools import permutations

ELEM = 4  # FP32
STEPS = 8
CHUNK_STEPS = 4
SLICE_STEPS = 2
CHUNK = (4 * 1024**2 // STEPS) * CHUNK_STEPS // ELEM

# 各端的局部外积，按行展开。整数只是为了能精确检查这组输入。
INPUTS = (
    (1, 1, 1, 1, 0, 0, 1, 1),
    (10, -1, 20, -2, 10, -1, 0, 0),
    (100, 1, 300, 3, 0, 0, -100, -1),
    (1000, -1, 4000, -4, 1000, -1, 0, 0),
)


def ceil_div(a, b):
    return (a + b - 1) // b


def rotate(ring, rank):
    i = ring.index(rank)
    return ring[i:] + ring[:i]


def partition(remaining, p):
    """runRing 尾块对齐与 Simple 的有效长度，单位都是元素。"""
    width = CHUNK
    if remaining < p * CHUNK:
        alignment = 16 // ELEM
        width = ceil_div(ceil_div(remaining, p), alignment) * alignment
    raw = [min(width, remaining - b * width) for b in range(p)]
    return width, raw, [max(0, n) for n in raw]


def simple_slices(n):
    """沿 Simple 普通分支切一个 chunk，返回各片有效的 FP32 元素数。"""
    slices = CHUNK_STEPS // SLICE_STEPS
    floor = (CHUNK // CHUNK_STEPS) * SLICE_STEPS // 32
    size = max(ceil_div(n, 16 * slices) * 16, floor)
    return [min(size, max(0, n - j * size)) for j in range(slices)]


def actions(index, p):
    """一个大循环内的本地原语顺序。第三种原语同时归约、写回和转发。"""
    yield "发本地值", (index - 1) % p
    for j in range(2, p):
        yield "收加转发", (index - j) % p
    yield "收加存发", index
    for j in range(1, p - 1):
        yield "收存转发", (index - j) % p
    yield "最后接收", (index + 1) % p


def route(order, b):
    """从第一次发送，到完成归约的成员，再到最后一次接收。"""
    p = len(order)
    return [order[(b + j) % p] for j in range(1, 2 * p)]


def sent_bytes(order, sizes):
    result = {}
    for index, rank in enumerate(order):
        sent = list(actions(index, len(order)))[:-1]
        result[rank] = ELEM * sum(sizes[b] for _, b in sent)
    return result


def trace_matrix(order, show=False):
    width, _, sizes = partition(8, len(order))
    outputs = [[None] * 8 for _ in order]
    for b, n in enumerate(sizes):
        if n == 0:
            continue
        offset = b * width
        values = [0] * n
        path = route(order, b)
        for i, rank in enumerate(path):
            if i < len(order):
                values = [v + INPUTS[rank][offset + j] for j, v in enumerate(values)]
            if i >= len(order) - 1:
                outputs[rank][offset:offset+n] = values
            if show:
                print(f"块 {b}  rank {rank}  {values}")
    return outputs


def display(ring, rank, count):
    order = rotate(ring, 0)  # setupChannel 的 index 从用户 rank 0 起算
    users = rotate(order, rank)
    index = order.index(rank)
    p = len(order)
    print(f"rank={rank} index={index} prev={users[-1]} next={users[1]} userRanks={users}")
    if count % p == 0:
        n = count // p
        print(f"若改为原地 ReduceScatter，recvcount={n}，接收起点 +{rank*n*ELEM} B")
    loops = ceil_div(count, p * CHUNK)
    print(f"大循环 {loops}，每个方向共 {loops*2*(p-1)*CHUNK_STEPS} step")
    # 满轮重复结构相同，只展开最后一轮，累计流量包含之前的满轮。
    start = (loops - 1) * p * CHUNK
    width, raw, sizes = partition(count - start, p)
    print(f"末轮起点 {start}，块长 {width}，原始 nelem={raw}，有效长度={sizes}")
    for j, (action, b) in enumerate(actions(index, p)):
        print(f"{j}  {action}  块 {b}  偏移 {start+b*width}  有效 {sizes[b]*ELEM} B")
    outgoing = list(actions(index, p))[:-1]
    slices = [n*ELEM for _, b in outgoing for n in simple_slices(sizes[b])]
    print(f"末轮出边各 slice 的有效字节（每片 {SLICE_STEPS} step）", slices)
    sent = sent_bytes(order, sizes)
    full = (loops - 1) * 2 * (p - 1) * CHUNK * ELEM
    print("全程各 rank 向后继发送的有效字节", [sent[r] + full for r in range(p)])
    if p == 4 and count == 8:
        trace_matrix(order, show=True)


def receive_gaps(progress):
    """非共享普通接收路径。参数均为同一代理子任务的相对 step 计数。"""
    posted, received, transmitted, done = progress
    if not (0 <= done <= transmitted <= received <= posted):
        raise ValueError("四个进度必须满足 0 ≤ done ≤ transmitted ≤ received ≤ posted")
    if any(x % SLICE_STEPS for x in progress) or posted - done > STEPS:
        raise ValueError("本例每个 slice 占 2 step，窗口最多 8 step")
    return tuple((a - b) // SLICE_STEPS for a, b in zip(progress, progress[1:]))


def check():
    expected = [1111, 0, 4321, -2, 1010, -2, -99, 0]
    for ring in permutations(range(4)):
        order = rotate(ring, 0)
        assert trace_matrix(order) == [expected] * 4
        for rank in order:
            users = rotate(ring, rank)
            assert users[0] == rank
            assert (ring.index(rank) - ring.index(0)) % 4 == order.index(rank)
            # ReduceScatter 在下游第一次接收的目的编号，应和上游首发的一致。
            destinations = users[::-1]
            peer_destinations = rotate(order, users[1])[::-1]
            assert destinations[:-1] == peer_destinations[1:]
            assert destinations[-1] == rank
    assert simple_slices(4) == [4, 0]
    assert simple_slices(12000) == [8192, 3808]
    assert simple_slices(CHUNK) == [262144, 262144]
    for p in range(2, 17):
        order = list(range(p))
        for i in order:
            local = list(actions(i, p))
            peer = list(actions((i + 1) % p, p))
            assert [b for _, b in local[:-1]] == [b for _, b in peer[1:]]
            path = route(order, i)
            assert path[p-1] == i and sorted(path[:p]) == sorted(path[p-1:]) == order
        for n in [*range(1, 4*p+2), p*CHUNK-1, p*CHUNK, p*CHUNK+1, p*CHUNK+8]:
            remaining = (n - 1) % (p*CHUNK) + 1
            width, _, sizes = partition(remaining, p)
            assert width % 4 == 0 and sum(sizes) == remaining
            assert all(b*width + size <= remaining for b, size in enumerate(sizes) if size)
            for size in sizes:
                pieces = simple_slices(size)
                assert sum(pieces) == size and len(pieces)*SLICE_STEPS == CHUNK_STEPS
            sent = sent_bytes(order, sizes)
            assert sum(sent.values()) == 2*(p-1)*remaining*ELEM
    assert sent_bytes([0, 2, 1, 3], [4, 4, 0, 0]) == {0: 32, 1: 64, 2: 48, 3: 48}
    assert receive_gaps((12, 12, 10, 8)) == (0, 1, 1)
    assert receive_gaps((12, 12, 12, 8)) == (0, 0, 2)
    # 四个 slice 填满缓冲。一次归还释放两个 step。
    tail, head = 8, 0
    assert tail + SLICE_STEPS > head + STEPS
    head += SLICE_STEPS
    assert tail + SLICE_STEPS <= head + STEPS
    print("通过四人环的 24 种排列、2～16 人的收发与尾块、Simple 进度检查。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ring", default="0,2,1,3", help="按环顺序列出 0 到 p-1")
    parser.add_argument("--rank", type=int, default=None)
    parser.add_argument("--count", type=int, default=8, help="单通道 FP32 元素数")
    parser.add_argument("--progress", type=int, nargs=4, metavar=("POST", "RECV", "PUB", "DONE"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        if not __debug__:
            parser.error("自检需要启用 Python 断言，请去掉 -O")
        check()
        return
    try:
        if args.progress:
            a, b, c = receive_gaps(args.progress)
            print(f"按 slice 计  等接收确认 {a}  等交付 GPU {b}  等归还确认 {c}")
            return
        ring = [int(x) for x in args.ring.split(",")]
        if len(ring) < 2 or sorted(ring) != list(range(len(ring))):
            raise ValueError("环应为至少两个成员的完整排列")
        rank = min(2, len(ring)-1) if args.rank is None else args.rank
        if args.count < 1 or rank not in ring:
            raise ValueError("count 须为正数，rank 须为环中成员")
        display(ring, rank, args.count)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
