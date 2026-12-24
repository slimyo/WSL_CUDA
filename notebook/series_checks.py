"""用 Python 3.8+ 的标准库复算七个专题中的小模型，无需 GPU 或模型文件。"""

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
    print("HiSparse   两条轨迹的纯 LRU 与分区缺失次数", counts, "  合并搬运少取", saving, "字节")


def runtime():
    # 队列、在途预留与额度共同守恒。
    q, pending, spare = 5, 2, 1
    for dq, dp, ds in [(0, 1, -1), (2, -2, 0), (-3, 0, 3), (0, -1, 1)]:
        q, pending, spare = q + dq, pending + dp, spare + ds
        check(min(q, pending, spare) >= 0 and q + pending + spare == 8, "额度错误")
    check((q, pending, spare) == (4, 0, 4), "未归还额度")
    tiers = [64, 128, 256, 512]
    for service, time_limit in [([1.8, 3, 5.5, 9.8], 256), ([3.5, 6.8, 12.7, 24], 128)]:
        allowed = [n for n, t in zip(tiers, service) if t <= 16 - 5 - 2 - 1]
        check(max(allowed) == time_limit, "时间约束")
        check(max(n for n in allowed if n // 16 + 5 <= 15) == 128, "页数约束")
    print("推理引擎    页数与时间共同约束下两种历史都可安排 128 行，结束时输出额度剩 4")


def positions(parts):
    """整数表示文本长度，三元组表示合并后网格，返回全量三轴坐标。"""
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


def multimodal():
    parts = [4, (1, 2, 3), 2, 1, (1, 2, 2), 2, 3]
    complete = positions(parts)
    check(complete[11:14] == [(8,) * 3, (9,) * 3, (10,) * 3], "未消费末词")
    check(complete[19] == (14,) * 3, "纯文本续写偏移")
    for split in range(len(parts) + 1):
        old = positions(parts[:split])
        delta = sum(max(s) - prod(s) for s in parts[:split] if isinstance(s, tuple))
        new = [tuple(v + len(old) + delta for v in row) for row in positions(parts[split:])]
        check(old + new == complete, split)
    check(positions([100, (1, 2, 3), 1])[-1] == (103,) * 3, "长方形位置")
    print("多模态      两图后第 19 号位置的三轴坐标", complete[19], "  各分段处全量与增量相同")


def sessions():
    # 候选只在全部必要成员确认同一版本时开放。独立地检查计数和代次。
    committed, consumed = 101, 100
    prefill = committed - consumed + 64
    check(committed - consumed + 32 == 33 and prefill + 16 == 81, "中途取消")
    current = (committed, consumed)
    candidate = (committed + 64 + 17, consumed + prefill + 16)
    check(candidate == (182, 181), candidate)
    replies = [(0, 7), (1, 7), (2, 7), (2, 7), (4, 7), (3, 6)]
    ready = {member for member, epoch in replies if epoch == 7}
    check(ready != set(range(5)), "误收重复或过期确认")
    ready.add(3)
    for cancel, expected in [(True, (101, 100)), (False, (182, 181))]:
        visible = candidate if ready == set(range(5)) and not cancel else current
        check(visible == expected, visible)
    print("会话        第 17 个词后取消回到", current, "  成功提交则到", candidate)


if __name__ == "__main__":
    for case in (hybrid, cache, attention, hisparse, runtime, multimodal, sessions):
        case()
