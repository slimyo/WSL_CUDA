"""用 Python 3.8+ 的标准库复算Qwen4 和图文推理等专题的教学算例，无需 GPU 或模型文件。"""

from itertools import product
from math import isclose, prod
from random import Random


def check(ok, case):
    if not ok:
        raise AssertionError(case)


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def recurrence(initial, keys, values, alpha, beta):
    """值宽为 1，键宽任意。直接按单步门控增量规则计算每一步的状态。"""
    state = list(initial)
    history = []
    for key, value, a, b in zip(keys, values, alpha, beta):
        old = [a * s for s in state]
        update = b * (value - dot(old, key))
        state = [s + update * x for s, x in zip(old, key)]
        history.append(state)
    return history


def triangular(initial, keys, values, alpha, beta):
    """只用段首状态和块内系数解下三角系统，再从写入量重建各行。"""
    updates = []
    for i, key in enumerate(keys):
        rhs = beta[i] * (values[i] - prod(alpha[:i + 1]) * dot(initial, key))
        correction = sum(
            beta[i] * prod(alpha[j + 1:i + 1]) * dot(keys[j], key) * u
            for j, u in enumerate(updates)
        )
        updates.append(rhs - correction)
    history = []
    for i in range(len(keys)):
        state = [prod(alpha[:i + 1]) * x for x in initial]
        for j in range(i + 1):
            factor = prod(alpha[j + 1:i + 1]) * updates[j]
            state = [s + factor * x for s, x in zip(state, keys[j])]
        history.append(state)
    return history


def hybrid():
    example = ([4], [[1], [1]], [6, 10], [.5, .5], [.5, .5])
    check(triangular(*example) == recurrence(*example) == [[4], [6]], "两步修正")
    rng = Random(42)
    for n, width in product(range(1, 13), (1, 2, 4)):
        keys = [[rng.uniform(-.5, .5) for _ in range(width)] for _ in range(n)]
        args = ([1.] * width, keys, [rng.uniform(-3, 3) for _ in range(n)],
                [rng.choice([0., .5, .95, 1.]) for _ in range(n)],
                [rng.random() for _ in range(n)])
        for step, (left, right) in enumerate(zip(recurrence(*args), triangular(*args))):
            check(all(isclose(x, y, abs_tol=1e-10) for x, y in zip(left, right)),
                  (n, width, step, left, right))
    # 逐个值通道核对第 02 章中的 2×2 矩阵。
    matrix = [recurrence(row, [[1, 0]], [v], [.5], [.5])[0]
              for row, v in zip(([4, 0], [0, 2]), (6, 4))]
    check(matrix == [[4, 0], [2, 1]], matrix)
    check(30 * 32 * 128 * 128 * 2 == 30 * 2**20, "递推状态")
    check((4 - 1) * 3 * 8192 * 2 == 144 * 1024, "PLE 膨胀卷积")
    print("混合模型    两步末态为 6，36 组不同长度和键宽的递推与分块逐行相符")


def cache():
    target = 524415 + 32
    pages = set(range(0, 524414 + 1, 64))
    points = {0, 524288, 524384}
    cuts = [524414, max(pages), max(pages & points)]
    rows = [target - h for h in cuts]
    check(rows == [33, 95, 159], rows)
    check(min(max(pages), max(points)) not in points, "恢复点反例")
    owners = [set("AB") for _ in range(3)] + [set("A"), set("B")] + [set("C")] * 4
    freed = [sum(owner <= set(drop) for owner in owners) for drop in ["A", "B", "AB", "C"]]
    check(freed == [1, 1, 5, 4], freed)
    print("KV Cache   前向行数", rows, "  分别删除 A、B、AB、C 可释放", freed, "页")


def attention():
    def answer(chosen):
        weights, values = [6, 3, 1], [0, 0, 20]
        return sum(weights[i] * values[i] for i in chosen) / sum(weights[i] for i in chosen)

    check(answer([0, 1, 2]) == 2 and answer([0, 1]) == 0 and answer([0, 2]) == 20 / 7,
          "漏选误差")
    # 预算只有一个完整块。用最后一块分数最高的合成输入检查因果范围。
    lengths = []
    for n in range(1, 66):
        count, tail = divmod(n, 4)
        chosen = list(range(max(0, count - 1) * 4, count * 4))
        chosen.extend(range(count * 4, n))
        check(len(chosen) == len(set(chosen)) == min(count, 1) * 4 + tail, n)
        check(all(0 <= j < n for j in chosen), (n, chosen))
        lengths.append(len(chosen))
        for split in range(n + 1):
            pending, complete = [], []
            for segment in (range(split), range(split, n)):
                for j in segment:
                    pending.append(j)
                    if len(pending) == 4:
                        complete.append(tuple(pending))
                        pending.clear()
            check(complete == [tuple(range(k, k + 4)) for k in range(0, n - tail, 4)]
                  and pending == list(range(n - tail, n)), (split, n))
    check(lengths[6:9] == [7, 4, 5], lengths)
    reads = [min(n // 4, 512) * 4 + n % 4 for n in (107, 108, 2051, 2052)]
    check(reads == [107, 108, 2051, 2048], reads)
    print("QSA        一个完整块预算下第 7–9 行实际读取", lengths[6:9], "个位置")


def misses(trace, protected=()):
    recent, fixed = [], set()
    count = 0
    for block in trace:
        if block in protected:
            count += block not in fixed
            fixed.add(block)
        else:
            if block in recent:
                recent.remove(block)
            else:
                count += 1
            recent.append(block)
            if len(recent) > 3 - len(protected):
                recent.pop(0)
    return count


def gather(rows, capacity):
    union = list(dict.fromkeys(block for row in rows for block in row))
    if len(union) > capacity:
        if len(rows) == 1:
            raise ValueError("单行放不下")
        mid = len(rows) // 2
        return gather(rows[:mid], capacity) + gather(rows[mid:], capacity)
    for row in rows:
        remap = [union.index(block) for block in row]
        check([union[i] for i in remap] == row, "重映射")
    return len(union)


def hisparse():
    traces = ([0, 7, 2, 3, 4, 0, 7, 4], [2, 3, 2, 3, 2, 3])
    counts = [(misses(t), misses(t, (0, 7))) for t in traces]
    check(counts == [(7, 5), (2, 6)], counts)
    rows = [[0, 3, 7], [0, 3, 5]]
    saving = (gather(rows, 3) - gather(rows, 4)) * 4 * 288
    check(saving == 2304, saving)
    check([gather([[0, i] for i in range(1, 5)], u) for u in (5, 3, 2)] == [5, 6, 8],
          "按行拆分")
    # 以逻辑行号作为内容，先按顺序写环，再独立判断哪些块仍完整驻留。
    n = 12003
    ring = {p % 2048: p for p in range(256, n)}
    intact = [b for b in range(64, n // 4)
              if all(ring[p % 2048] == p for p in range(4*b, 4*b+4))]
    check(intact == list(range(2489, 3000)), "最近区边界")
    check((37 * 64 + 9954 % 64) * 288 == 691776, "物理页偏移")
    dynamic = {2488: 5, 100: 7}

    def slot(p):
        if p < 256:
            return p
        if p // 4 in intact or p >= 4 * (n // 4):
            return 256 + p % 2048
        return 2304 + dynamic[p // 4] * 4 + p % 4

    starts = [slot(b * 4) for b in (2488, 0, 100, 2489, 2999, 3000)]
    check(starts == [2324, 0, 2332, 2020, 2012, 2016] and slot(9954) == 2326, starts)
    ring[12004 % 2048] = 12004
    check(ring[9956 % 2048] != 9956, "只回退长度会误读")
    for p in range(n - 2048, n):
        ring[p % 2048] = p
    check(ring[9956 % 2048] == 9956, "重填最近区")
    check(524288 * 288 * 10 == 1440 * 2**20, "主机 KV 容量")
    print("HiSparse   第 9954 行换入相对槽", slot(9954), "  纯 LRU 与分区缺失", counts,
          "  合并搬运少取", saving, "字节")


def positions(parts):
    """整数表示文字行数，三元组是合并后的网格，输出逐行的三轴坐标。"""
    coords = []
    base = 0
    for part in parts:
        if isinstance(part, int):
            coords.extend([(base + i,) * 3 for i in range(part)])
            base += part
        else:
            for offsets in product(*(range(x) for x in part)):
                coords.append(tuple(base + x for x in offsets))
            base += max(part)
    return coords


def spans(consumed, committed, end, limit):
    """分多块时单独消化旧尾。"""
    start = consumed
    if consumed < committed and end - consumed > limit:
        yield consumed, committed
        start = committed
    while start < end:
        yield start, min(start + limit, end)
        start += limit


def image_slices(chunks, start, end):
    """核对每个分块中图像的源下标和写入目标，防止重复、缺失或平移错误。"""
    copied, sizes = [], []
    for a, b in chunks:
        dst = [None] * (b - a)
        left, right = max(a, start), min(b, end)
        if left < right:
            dst[left-a:right-a] = range(left-start, right-start)
        sizes.append(sum(v is not None for v in dst))
        copied.extend((a+i, v) for i, v in enumerate(dst) if v is not None)
    check(copied == list(zip(range(start, end), range(end-start))), (start, end, sizes))
    return sizes


def multimodal():
    first = [4, (1, 8, 12), 5]
    second = [3, (1, 8, 8), 4]
    a = positions(first + [3])
    c, p = len(a), len(a) - 1
    delta = max(a[-1]) + 1 - c
    check((c, p, delta) == (108, 107, -84), "首轮")
    check([a[i] for i in (15, 16, 99, 100)] ==
          [(4, 4, 15), (4, 5, 4), (4, 11, 15), (16, 16, 16)], "图 A")
    full = positions(first + [3] + second)
    local = positions(second)
    shifted = [tuple(x + c + delta for x in xyz) for xyz in local]
    check([(p + delta,) * 3] + shifted == full[p:], "增量重建含旧尾的全部位置")
    check((full[111], full[174], full[178]) ==
          ((27, 27, 27), (27, 34, 34), (38, 38, 38)), "图 B")
    end = len(full)
    delta += max(second[1]) - prod(second[1])
    check((end + 3, end + 2, delta) == (182, 181, -140), "第二轮提交")
    check(positions(first + [3, 6])[p:] == [(i,) * 3 for i in range(23, 30)], "纯文字追问")
    for limit in range(1, end + 1):
        chunks_a = list(spans(0, 0, 105, limit))
        chunks_b = list(spans(p, c, end, limit))
        run = [i for left, right in chunks_b for i in range(left, right)]
        check(run == list(range(107, 179)), (limit, run))
        sa = image_slices(chunks_a, 4, 100)
        sb = image_slices(chunks_b, 111, 175)
        if limit == 32:
            check(sa == [28, 32, 32, 4] and sb == [0, 29, 32, 3], (sa, sb))
    print("图文推理    179 种分块上限均对齐，第二轮前向", end - p,
          "行，提交后 (C, P, δ) =", (end + 3, end + 2, delta))


def recovery():
    """用小整数表示输入内容。模拟一层的短状态、索引分组与物理页重排。"""
    def forward(rows, state=(0, (), (), ())):
        # 仅用标量递推和九行窗口揭示候选污染，不模拟真实投影。
        value, window, groups, tail = state
        for item in rows:
            value = (value + item) / 2
            window = (window + (item,))[-9:]
            tail += (item,)
            if len(tail) == 4:
                groups += (sum(tail),)
                tail = ()
        return value, window, groups, tail

    a = list(range(108))
    b = [108, 109, 110] + [200] * 64 + [175, 176, 177, 178]
    replacement = b[:3] + [300] * 64 + b[-4:]
    first_diff = next(i for i, (x, y) in enumerate(zip(a+b, a+replacement)) if x != y)
    check(first_diff == 111, "同尺寸换图")
    mark = forward(a[:107])
    candidate = forward(a[107:] + b, mark)
    check((len(mark[2]), mark[3]) == (26, (104, 105, 106)), "旧尾")
    check((len(candidate[2]), candidate[3]) == (44, (176, 177, 178)), "候选尾")
    reference = forward(a + replacement)
    suffix = a[107:] + replacement
    check(forward(suffix, mark) == reference, "回退后换图与从头执行一致")
    check(forward(suffix, candidate) != reference, "误用旧分支")
    check(forward(replacement, mark) != reference, "漏读末词")

    def slots(pages):
        return [pages[i // 64] * 64 + i % 64 for i in range(107)]

    old, new = slots([3, 7]), slots([8, 2])
    src = dict(zip(old, a[:107]))
    disk = [src[s] for s in old]
    dst = dict(zip(new, disk))
    compressed = {old[4*b] // 4: key for b, key in enumerate(mark[2])}
    keys = [compressed[old[4*b] // 4] for b in range(107 // 4)]
    restored = {new[4*b] // 4: key for b, key in enumerate(keys)}
    check([dst[s] for s in new] == a[:107], "恢复主 KV")
    check(tuple(restored[new[4*b] // 4] for b in range(26)) == mark[2], "恢复索引")
    check(len(disk) * 10 * 288 == 308160, "主 KV 文件字节数")
    print("会话恢复    换图重放与从头执行一致，页号改变后 107 行和 26 个完整组可按逻辑序取回")


if __name__ == "__main__":
    for case in (hybrid, cache, attention, multimodal, hisparse, recovery):
        case()
