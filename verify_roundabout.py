"""复核技术简报中的车道连接、局部交叉对数和已存 VISSIM 结果。仅用标准库。"""

import sqlite3
from bisect import bisect_left
from contextlib import closing
from itertools import combinations, permutations
from math import isqrt
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree


def verify(n):
    m = n - 2
    # 从外向内，1 号留给右转。r 是剩余段数，d 是总段数。
    lane = {(r, d): i for i, (r, d) in enumerate(
        ((r, d) for r in range(1, m + 1) for d in range(r, m + 1)), 2
    )}
    total = 1 + len(lane)
    assert total == 1 + m * (m + 1) // 2
    entry = {}
    through = {}
    for (r, d), i in lane.items():
        if r == d:
            k = n - d
            entry[k] = i
            assert i == total + 1 - k * (k - 1) // 2
        if r > 1:
            through[i] = lane[r - 1, d]
            # 与手写修正的续行式比对。求最小的 t，使 t(t+1)/2 >= j。
            j = total + 1 - i
            t = (isqrt(8 * j - 1) + 1) // 2
            assert through[i] == i - t
    assert sorted([*entry.values(), *through.values()]) == list(range(2, total + 1))

    # 各岔口采用同一连接。沿一个代表入口逐车道追踪到第一次出岛。
    for k in range(2, n):
        i = entry[k]
        path = [i]
        while i in through:
            assert through[i] < i
            i = through[i]
            path.append(i)
        assert len(path) == i - 1 == n - k
        if n == 5:
            print(f"A{k} -> {path} -> B{i - 1}")

    # 输入顺序 A(n-1)..A2, C2..CL。输出顺序 B1..Bm, D2..DL。
    # 将输出换算为顺序号，两个顺序相反的连接在局部凸区域内交叉。
    first = [m + entry[k] - 1 for k in range(n - 1, 1, -1)]
    second = [i - 1 if i <= m + 1 else m + through[i] - 1
              for i in range(2, total + 1)]
    for group in (first, second):
        assert all(a < b for a, b in zip(group, group[1:]))
    counts = [bisect_left(second, dest) for dest in first]
    assert counts == [k * (2*m - k + 1) // 2 for k in range(1, m+1)]
    # 只对数学置换做首尾拼接，检验研究记录中的首次回归步数。
    perm = first + second
    assert sorted(perm) == list(range(1, len(perm)+1))
    for k in range(1, m+1):
        pos = k
        for _ in range(k):
            pos = perm[pos-1]
            assert pos > m
        assert perm[pos-1] == k
    if n == 5:
        assert counts == [3, 5, 6]
        assert perm == [4, 7, 9, 1, 2, 3, 5, 6, 8]
    assert sum(counts) == m * (m + 1) * (2 * m + 1) // 6
    return total, sum(counts)


def five_arm_check():
    """穷举五岔上下游次序。用路径对的相对次序直接算交叉。"""
    def inversions(order):
        return {(a, b) for a, b in combinations(order, 2) if a > b}

    m = 3
    entries = [(d, d) for d in range(1, m+1)]
    exits = [(0, d) for d in range(1, m+1)]
    lanes = [(r, d) for r in range(1, m+1) for d in range(r, m+1)]
    orders = list(permutations(lanes))
    incoming = {p: entries + [(r-1, d) for r, d in p] for p in orders}
    outgoing = {p: exits + list(p) for p in orders}
    before = {p: inversions(incoming[p]) for p in orders}
    after = {p: inversions(outgoing[p]) for p in orders}
    best = two_groups = fixed = 0
    for p in orders:
        for q in orders:
            x = len(before[p] ^ after[q])
            assert x == 14 + len(after[p]) - len(after[q]) + 2*len(after[q] - before[p])
        edges = before[p] ^ after[p]
        if len(edges) != 14:
            continue
        best += 1
        # 一对路径翻转时，它们必须分属两组。固定第一条的颜色以去掉颜色互换。
        lines = incoming[p]
        masks = [1 << lines.index(a) | 1 << lines.index(b) for a, b in edges]
        if any(all(0 < (color & pair) < pair for pair in masks)
               for color in range(0, 1 << len(lines), 2)):
            two_groups += 1
        if all((a in entries) != (b in entries) for a, b in edges):
            fixed += 1
            assert p == tuple(lanes)
    assert (best, two_groups, fixed) == (12, 4, 1)
    print("n=5", len(orders)**2, "pairs of orders checked;",
          "repeated layout: optimal / bipartite optimal / fixed groups =", best, two_groups, fixed)


def annulus_check(n, per_arm):
    """从端点坐标计算环带交数，与起点偏移计数和实际排列独立核对。"""
    m = n - 2
    period = 2 * m * n
    # 每个口沿顺时针先排进岛端（长到短），再排出岛端（短到长）。
    arcs = [(2*m*i + m-d, 2*m*(i+d) + m+d-1)
            for i in range(n) for d in range(1, m+1)]
    assert len({z % period for arc in arcs for z in arc}) == period
    intersections = twice = 0
    for (a, b), (c, d) in combinations(arcs, 2):
        if b-a > d-c:
            a, b, c, d = c, d, a, b
        # Baur–Marsh 命题 3.5。较短弧不足一周，每类端点至多有一个平移落在开区间内。
        hits = sum(0 < (z-a) % period < b-a for z in (c, d))
        intersections += hits
        twice += hits == 2
    offsets = [[sum(k+b > a for k in range(1, a+1)) for b in range(1, m+1)]
               for a in range(1, m+1)]
    assert offsets == [[min(a, b) for b in range(1, m+1)] for a in range(1, m+1)]
    assert intersections == n * sum(map(sum, offsets)) == n * per_arm
    if n == 5:
        assert (intersections, twice) == (70, 10)
        print("n=5 annulus:", offsets, "total:", intersections, "pairs crossing twice:", twice)


def stored_runs(folder, start):
    base = Path(__file__).resolve().parent / "b-LFSFils" / folder
    network = ElementTree.parse(base / "普通路网模拟.inpx")
    volumes = [v.get("volume") for v in network.findall(".//timeIntervalVehVolume")]
    rows = []
    for run in range(start, start + 5):
        db = base / "普通路网模拟.results" / f"{run}.db"
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as con:
            row, = con.execute("""
                SELECT c.VEHDELAY, c.STOPDELAY, t.QLEN
                FROM MOVEMENT_EvaluationTimeIntervalClass c
                JOIN MOVEMENT_EvaluationTimeInterval t USING (OBJECT_ID, ARG_TIMEINTERVAL)
                WHERE c.OBJECT_ID = '1' AND c.ARG_VEHICLECLASS = 'ALL'
            """)
            rows.append(row)
    print(folder, volumes, "VEHDELAY / STOPDELAY / QLEN",
          " / ".join(f"{mean(col):.2f}" for col in zip(*rows)))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("请在启用断言的模式下运行，不要使用 -O。")
    for arms in range(3, 101):
        lanes, pairs = verify(arms)
        if arms <= 25:
            annulus_check(arms, pairs)
        if arms <= 7:
            print(f"n={arms}  L={lanes}  X={pairs}")
    print("n=3..100 lane orders OK; n=3..25 annulus OK")
    five_arm_check()
    stored_runs("普通环岛模拟", 13)
    stored_runs("类移位左转环岛", 35)
