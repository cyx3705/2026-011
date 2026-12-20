from dataclasses import dataclass
from itertools import combinations, pairwise

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from optimize import (
    CROSS,
    GAP,
    MINR,
    SLOTS,
    TRANS,
    WIDTH,
    A,
    H,
    T,
    W,
    connector,
    length,
    min_radius,
    rot,
)


@dataclass
class Road:
    xy: np.ndarray
    s: np.ndarray
    z: np.ndarray
    marks: tuple
    grade: float


def ramp(x, span, height=H):
    """20 m parabolic vertical curves flanking a constant-grade tangent."""
    t = np.clip(x, 0, span)
    return (
        height
        / (span - TRANS)
        * np.where(
            t < TRANS,
            t * t / (2 * TRANS),
            np.where(t > span - TRANS, span - TRANS - (span - t) ** 2 / (2 * TRANS), t - TRANS / 2),
        )
    )


def densify(p, step):
    s = length(p)
    q = np.unique(np.r_[np.arange(0, s[-1], step), s])
    return np.c_[np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])]


def build(d, step=0.45):
    j = d.mod.paths
    base = {}
    for key, p in j.items():
        q = p.copy()
        if key in A + ["A1", "D1"]:
            q[0, 1] = -d.reach
        elif key in ["C2", "C3", "C4"]:
            q[-1, 1] = -d.reach
        if key == "D1":
            # Dedicated receiving lane, then a smooth taper into B3 at grade.
            t = np.linspace(0, 1, 180)
            taper = np.c_[q[0, 0] - W * t * t * (3 - 2 * t), -d.reach + 60 * (1 - t)]
            q = np.vstack([taper[::-1], q[1:]])
        base[key] = q - [0, d.rho]
    conn = {
        slot: connector(d.mod, d.rho, d.r1, d.r2, d.beta, d.straight, slot, step)
        for slot in range(-1, 6)
    }

    def join(parts):
        xy = [p @ rot(2 * i * T) for p, i in parts]
        for a, b in pairwise(xy):
            assert np.linalg.norm(a[-1] - b[0]) < 1e-5
        path = np.vstack([xy[0]] + [p[1:] for p in xy[1:]])
        # Mirror for clockwise travel, rotating arm 0 to the south.
        return densify(path, 1.0) * [-1, 1]

    roads = {}
    for i in range(5):
        for f, slots in enumerate(SLOTS):
            parts = [(base[A[f]], i)]
            for num, b in enumerate(slots):
                parts.extend([(conn[b], i + num), (base["C" + str(b + 2)], i + num + 1)])
            xy = join(parts)
            s = length(xy)
            high = LineString(base[A[f]])
            last = high.intersection(
                LineString(base["C" + str(CROSS[f][-1])]).buffer(GAP + 0.08, quad_segs=4)
            )
            start = high.project(Point(last.coords[-1]))
            end = d.reach + d.mod.up[f]
            down = d.mod.down[f] + length(conn[slots[0]])[-1]
            assert start > end > 2 * TRANS and down > 2 * TRANS
            exit_run = d.reach + d.mod.exit - 60
            z = ramp(s, end, H - d.sink) - ramp(s - start, down)
            if d.sink:
                z += ramp(s - s[-1] + 60 + exit_run, exit_run, d.sink)
            grade = max(
                (H - d.sink) / (end - TRANS), H / (down - TRANS), d.sink / (exit_run - TRANS)
            )
            roads[i, f + 1] = Road(xy, s, z, (end, start, start + down), grade)
        xy = join([(base["A1"], i), (conn[-1][::-1], i - 1), (base["D1"][::-1], i - 1)])
        s = length(xy)
        roads[i, 0] = Road(xy, s, 0 * s, (), 0)
    return roads


def verify(d, cap):
    roads = build(d)
    ls = {k: LineString(r.xy) for k, r in roads.items()}
    b = {i: l.buffer(WIDTH + 0.05, quad_segs=12) for i, l in ls.items()}
    gaps = []
    merges = 0
    angles = []
    events = {i: [] for i in ls}

    def is_high(i, s):
        a, t, _u = roads[i].marks
        return a <= s <= t

    def ensure(i, j, high, spot, n):
        # All centreline points within one width of the other route.
        area = ls[i].intersection(b[j])
        arcs = list(area.geoms) if hasattr(area, "geoms") else [area]
        assert len(arcs) == n, (i, j, len(arcs))
        arcs.sort(key=lambda x: x.distance(spot))
        x, y = [ls[i].project(Point(arcs[0].coords[h])) for h in [0, -1]]
        a, t, u = roads[i].marks
        assert (
            (x >= a and y <= t)
            if high
            else (x >= u and (d.sink == 0 or y <= ls[i].length - d.reach - d.mod.exit))
        ), (i, j, x, y, a, t, u)

    for i, l in ls.items():
        assert l.is_simple, i
        actual = l.buffer(WIDTH / 2, cap_style=2).area
        assert abs(actual - l.length * WIDTH) < 0.1, (i, actual, l.length * WIDTH)
    for (i, l), (j, m) in combinations(ls.items(), 2):
        if not l.dwithin(m, WIDTH + 0.05):
            continue
        intersection = l.intersection(m)
        if i[1] == 0 or j[1] == 0:
            # The only allowed contact of a bypass is its own final merge.
            a, c = (i, j) if not i[1] else (j, i)
            assert c == ((a[0] + 1) % 5, 3), (a, c)
            assert np.linalg.norm(roads[a].xy[-1] - roads[c].xy[-1]) < 1e-5
            touch = ls[a].intersection(b[c])
            assert touch.geom_type == "LineString" and touch.length < 61
            merges += 1
            continue
        points = list(intersection.geoms) if hasattr(intersection, "geoms") else [intersection]
        for intersection in points:
            assert intersection.geom_type == "Point" and not intersection.is_empty, (
                i,
                j,
                intersection,
            )
            s, t = l.project(intersection), m.project(intersection)
            high = is_high(i, s)
            assert high != is_high(j, t), (i, j, s, t)
            ensure(i, j, high, intersection, len(points))
            ensure(j, i, not high, intersection, len(points))
            gaps.append(
                abs(np.interp(s, roads[i].s, roads[i].z) - np.interp(t, roads[j].s, roads[j].z))
            )
            events[i].append((s, j, high))
            events[j].append((t, i, not high))

            def direction(line, station):
                v = np.array(line.interpolate(station + 1).coords[0]) - np.array(
                    line.interpolate(station - 1).coords[0]
                )
                return v / np.linalg.norm(v)

            angles.append(
                np.degrees(np.arccos(np.clip(abs(direction(l, s) @ direction(m, t)), 0, 1)))
            )
    assert len(gaps) == 70 and min(gaps) >= H - 0.001 and merges == 5
    # Ordered crossing partners along each of the 15 complete OD paths.
    incoming = [(1, 1), (2, 2), (3, 3), (1, 2), (2, 3), (1, 3)]
    for (i, f), v in events.items():
        if not f:
            continue
        wanted = [(((i - age) % 5, g), True) for age, g in incoming[: len(CROSS[f - 1])]]
        for pos, slot in enumerate(SLOTS[f - 1]):
            wanted.extend(
                [(((i + 1 + pos) % 5, g), False) for g in (3, 2, 1) if slot < len(CROSS[g - 1])]
            )
        assert wanted == [(j, h) for _, j, h in sorted(v)], (i, f, v, wanted)
    surf = unary_union([l.buffer(WIDTH / 2, cap_style=2, quad_segs=12) for l in ls.values()])
    assert surf.geom_type == "Polygon"
    # Close each approach at its ground tie-in, including medians and all interior islands.
    ends = [
        LineString([roads[i, 0].xy[0], roads[(i - 3) % 5, 3].xy[-1]]).buffer(0.01) for i in range(5)
    ]
    assert all(e.length < 100 for e in ends)
    outline = unary_union([surf] + ends)
    area = Polygon(outline.exterior).area
    rad = min(d.mod.radius, *(min_radius(p) for p in d.mod.paths.values()))
    if d.beta > 0:
        rad = min(rad, d.r1 - 5 * W, d.r2 - W)
    elif d.r1:
        rad = min(rad, d.r1 - 5 * W)
    rad = min(rad, 60**2 / (6 * W))
    grade = max(r.grade for r in roads.values())
    for r in roads.values():
        assert max(abs(r.z[0]), abs(r.z[-1])) < 1e-7
        ds = np.diff(r.s)
        assert max(abs(np.diff(r.z)[ds > 1e-6] / ds[ds > 1e-6])) <= grade + 1e-7
    assert grade <= cap and rad >= MINR, (grade, rad)
    assert abs(area - d.proxy) < 0.02 * area, "area proxy mismatch"
    return roads, {
        "area": area / 1e4,
        "hull": surf.convex_hull.area / 1e4,
        "paved": surf.area / 1e4,
        "width": np.ptp(np.vstack([r.xy for r in roads.values()])[:, 0]) + WIDTH,
        "radius": rad,
        "grade": 100 * grade,
        "angle": min(angles),
        "crossings": len(gaps),
        "gap": min(gaps),
        "merges": merges,
        "length": sum(l.length for l in ls.values()),
        "extent": d.rho + d.reach,
        "descent": [
            round(float(roads[0, f].marks[2] - roads[0, f].marks[1]), 2) for f in [1, 2, 3]
        ],
    }
