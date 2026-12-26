#!/usr/bin/env python3
"""稀疏注意力的纸笔参照。只依赖 Python 标准库，不读模型或启动设备。"""

import argparse
import math
from itertools import product
from random import Random

WIDTH = 4
DOTS = ((1, 1, 1, 0), (4, -9, 0, 1))


def block_score(dots):
    """省略所有块共有的正比例因子 1/sqrt(128)。"""
    return sum(max(0, d) for d in dots)


def select(n, scores, k=1, width=WIDTH):
    """输入可见长度和整条请求的块分数，输出相对块号与有序位置。"""
    blocks, tail = divmod(n, width)
    if n < 1 or k < 1 or len(scores) < blocks:
        raise ValueError("需要非空前缀、正块预算和足够的合法块分数")
    # 教学程序按块号打破并列，实际后端可能使用不同规则。
    chosen = sorted(range(blocks), key=lambda b: (-scores[b], b))[:k]
    indices = [b * width + j for b in chosen for j in range(width)]
    indices.extend(range(n - tail, n))
    return chosen, indices


def row_range(lengths, request, n, width=WIDTH):
    if not 1 <= n <= lengths[request]:
        raise ValueError("查询必须属于当前请求")
    start = sum(x // width for x in lengths[:request])
    return start, start + n // width


def stats(indices, logits, values):
    """只接收有效位置。保留重复项，便于观察重复读取的后果。"""
    if not indices or min(indices) < 0:
        raise ValueError("请先移除填充项，并单独处理全空行")
    m = max(logits[i] for i in indices)
    weights = [math.exp(logits[i] - m) for i in indices]
    return m, sum(weights), sum(w * values[i] for w, i in zip(weights, indices))


def merge(left, right):
    m = max(left[0], right[0])
    a, b = math.exp(left[0] - m), math.exp(right[0] - m)
    return m, a * left[1] + b * right[1], a * left[2] + b * right[2]


def attend(indices, logits, values):
    _, den, num = stats(indices, logits, values)
    return num / den


def group_trace(chunks, width=WIDTH):
    """用位置号标识原键。只让未满组跨次保存在环里，记录每组的来源。"""
    ring = [None] * width
    pos = 0
    for count in chunks:
        if count < 1:
            raise ValueError("每次追加至少一行")
        new_groups = []
        for _ in range(count):
            ring[pos % width] = pos
            pos += 1
            if pos % width == 0:
                new_groups.append(tuple(ring))
        pending = tuple(ring[:pos % width])
        yield pos, new_groups, pending


def fault_rows():
    logits, values = [0.0] * 9, list(range(9))
    _, good = select(9, list(map(block_score, DOTS)))
    for name, indices in [
        ("稠密参照", values), ("稀疏参照", good),
        ("选错块", [0, 1, 2, 3, 8]), ("漏尾", good[:-1]),
        ("重复尾部", good + [8]), ("分母错误", good),
    ]:
        _, den, num = stats(indices, logits, values)
        if name == "分母错误":
            den = len(values)
        yield name, indices, num, den


def trace(n, k):
    scores = [block_score(d) for d in DOTS]
    scores.extend(2 * i + 3 for i in range(2, n // WIDTH))
    chosen, indices = select(n, scores, k)
    print(f"t={n - 1}  可见 {n} 行  完整块预算 {k}  合法块数 {n // WIDTH}")
    print("已备块分数的前几项", scores[:8], "仅取合法前缀参与排名")
    print("选中块", chosen[:8], "…" if len(chosen) > 8 else "")
    print("有效位置", indices if len(indices) < 17 else indices[:8] + ["…"] + indices[-8:])
    print(f"读 {len(indices)} 行  有效位置之和 {sum(indices)}  均匀主权重输出 {sum(indices)/len(indices):.7g}")


def require(condition, context):
    if not condition:
        raise AssertionError(context)


def close(a, b):
    return math.isclose(a, b, abs_tol=1e-10, rel_tol=1e-10)


def check_probes():
    """第 3、4 章的反例。注入故障前先固定输入。"""
    # 错把第八行的整块选择用于第七行。事后再删未来、补尾、去重。
    repaired = []
    for future_score in (2, 5):
        _, early = select(8, [3, future_score])
        indices = sorted({i for i in early if i < 7} | {4, 5, 6})
        repaired.append(attend(indices, [0] * 7, range(7)))
    require(repaired == [3, 5], "仅在主路遮掉未来仍会泄漏")

    # 单位向量测试，逐个分量检查来源的权重。
    def contributions(indices):
        return [attend(indices, [0] * 9, [float(i == j) for i in range(9)])
                for j in range(9)]

    _, row7 = select(8, [5, 3])
    _, row8 = select(9, [3, 5])
    require(contributions(row8) == [0] * 4 + [1 / 5] * 5, "均匀分布")
    require(contributions(row8) == contributions(row8[::-1]), "同步重排")
    require(contributions(row8 + [8])[-1] == 2 / 6, "重复尾部的概率")
    union = [8, 4, 5, 6, 7, 0, 1, 2, 3]
    for row, expected in ((row7, 1.5), (row8, 6.0)):
        remap = [union.index(j) for j in row]
        require([union[i] for i in remap] == row, "暂存槽映射")
        require(attend(remap, [0] * 9, union) == expected, "分行归一化")


def check():
    check_probes()
    require(list(map(block_score, DOTS)) == [3, 5], "索引打分")
    require([max(0, sum(d)) for d in DOTS] == [3, 0], "截断顺序")
    answers = [num / den for _, _, num, den in fault_rows()]
    require(answers == [4, 6, 2.8, 5.5, 38 / 6, 30 / 9], answers)
    require([len(select(n, [3, 5])[1]) for n in (7, 8, 9)] == [7, 4, 5], "第 7–9 行")
    for n, expected in ((9, 9), (2051, 2051), (2052, 2048)):
        require(len(select(n, list(range(n // 4)), 512)[1]) == expected, n)
    require(row_range([12, 9], 1, 7) == (3, 4), "乙第 7 行")
    require(row_range([12, 9], 1, 9) == (3, 5), "乙第 9 行")
    require(select(7, [3, 2]) == select(7, [3, 5]), "未来分数改变了当前选择")
    require(select(8, [3, 2]) != select(8, [3, 5]), "新块未进入竞争")
    scores = [math.log(x) for x in (6, 3, 1)]
    require(close(attend([0, 2], scores, [0, 0, 20]), 20 / 7), "保留质量")
    rng = Random(37)
    cases = splits = 0
    for width, n in product((1, 2, 4, 8), range(1, 66)):
        # 和直接按完整前缀分组的结果比较，不依赖环内残留值。
        expected_groups = [tuple(range(j, j + width)) for j in range(0, n - width + 1, width)]
        for cut in range(1, n + 1):
            chunks = [cut, n - cut] if cut < n else [n]
            steps = list(group_trace(chunks, width))
            groups = [g for _, new, _ in steps for g in new]
            require(groups == expected_groups, (width, n, cut))
            for end, _, pending in steps:
                require(pending == tuple(range(end - end % width, end)), pending)
            splits += 1
        # 选块顺序与逻辑位置顺序故意不同。再造两个不合法的高分块。
        values = [rng.uniform(-5, 5) for _ in range(n)]
        logits = [rng.uniform(-6, 6) for _ in range(n)]
        scores = [rng.randrange(10) for _ in expected_groups] + [100, 101]
        for k in (1, 2, 5):
            chosen, indices = select(n, scores, k, width)
            # 独立按分数及相等时的较小块号统计超过自己的候选数。
            legal = range(len(expected_groups))
            winners = {i for i in legal if sum(
                (scores[j], -j) > (scores[i], -i) for j in legal
            ) < k}
            require(set(chosen) == winners, chosen)
            mask = [i for i in range(n) if i // width in winners or i // width == len(legal)]
            require(sorted(indices) == mask, (indices, mask))
            mask_logits = [z if i in mask else -math.inf for i, z in enumerate(logits)]
            out = attend(indices, logits, values)
            require(close(out, attend(range(n), mask_logits, values)), "掩码与收集")
            if len(indices) > 1:
                cut = len(indices) // 2
                left = stats(indices[:cut], logits, values)
                right = stats(indices[cut:], logits, values)
                _, den, num = merge(left, right)
                require(close(out, num / den), "在线合并")
            dropped = [i for i in range(n) if i not in mask]
            if dropped:
                eps = sum(math.exp(logits[i]) for i in dropped) / sum(map(math.exp, logits))
                dense = attend(range(n), logits, values)
                require(close(out - dense, eps * (out - attend(dropped, logits, values))), "漏选恒等式")
            cases += 1
    print(f"通过 {cases} 个选择与归一化算例、{splits} 个分组切分算例，以及边界、列号和故障样例。")


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("请提供正整数")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=positive, default=9, help="当前查询可见的行数")
    parser.add_argument("--blocks", type=positive, default=1, help="最多选几个完整块")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--split", nargs="+", type=positive, help="依次追加的行数")
    group.add_argument("--faults", action="store_true", help="打印九行例子的错误对照")
    group.add_argument("--check", action="store_true", help="运行标准库自检")
    args = parser.parse_args()
    if args.check:
        check()
    elif args.split:
        for end, complete, pending in group_trace(args.split):
            print(f"可见 {end} 行  新完整组 {complete}  仍待补齐 {pending}")
    elif args.faults:
        for name, indices, num, den in fault_rows():
            print(f"{name}  {indices}  {num:g}/{den:g} = {num/den:.6g}")
    else:
        trace(args.length, args.blocks)


if __name__ == "__main__":
    main()
