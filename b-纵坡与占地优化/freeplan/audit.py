"""Independent 3D reconstruction and audit of variable-angle plans."""

from itertools import combinations, pairwise

import numpy as np
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

from layout import (
    CAP,
    DELTA,
    GAP,
    HALF,
    R1,
    R2,
    SLOTS,
    TRANS,
    WIDTH,
    H,
    W,
    components,
    lane_parameters,
    normal,
    poses,
    template,
    unit,
)

# isort: split
# Import the parent experiment after layout has registered it.
from geometry import Road, densify, length, ramp, rot
from optimize import CROSS, MINR, A


def unpack(o):
    u, b, t, a, e, d, r = components(o["z"], o["sym"])
    p, phi, edges, h = poses(u, b, t)
    assert np.linalg.norm(edges[0].sum(axis=0)) < 0.0005
    return [x[0] for x in [u, b, t, a, e, d, r, p, phi, h]]


def link(u, b, t, slot, step, spread=0):
    # At fixed endpoints allow individual lanes to take different reverse radii.
    m = template()[0]
    start = m.paths["D1" if slot == -1 else ["A4", "C5", "C6", "A3", "C7", "A2"][slot]][-1]
    psi = u - DELTA
    y = slot * W
    r1 = R1 - y
    r2 = R2 + y
    b, change = lane_parameters(b, t, slot, spread)
    r2 += change
    assert r2 >= MINR and r1 >= MINR
    seq = [np.array([start])]
    alpha = DELTA
    for turn, radius in [(psi + b, r1), (0, t), (-b, -r2)]:
        if turn == 0:
            if t > 1e-7:
                seq.append(
                    seq[-1][-1] + np.linspace(0, t, 2 + int(t / step))[1:, None] * unit(alpha)
                )
        else:
            angles = np.linspace(alpha, alpha + turn, 2 + int(abs(turn * radius) / step))[1:]
            seq.append(seq[-1][-1] + radius * (normal(alpha) - normal(angles)))
            alpha += turn
    half = np.vstack(seq)
    mirror = half @ rot(-u)
    mirror[:, 0] = 2 * mirror[-1, 0] - mirror[:, 0]
    return np.vstack([half, (mirror[-2::-1]) @ rot(u)])


def lead(p, sign, a, r, e, merge, step, J):
    x = p[0, 0]
    b = sign * a
    turn = np.linspace(0, b, 2 + int(a * r / step)) if a > 1e-7 else np.array([0.0])
    arc = np.array([sign * r, -J]) + (x - sign * r) * unit(turn)
    run = np.linspace(0, e, 2 + int(e / step))[1:]
    w = np.clip(1 - (e - run) / 60, 0, 1)
    tail = arc[-1] + run[:, None] * (-normal(b))
    if merge:
        tail -= W * (w * w * (3 - 2 * w))[:, None] * unit(b)
    return np.vstack([tail[::-1], arc[::-1], p[1:]])


def build(o, step=0.55):
    u, b, t, a, e, d, r, p, phi, _h = unpack(o)
    hand = o["hand"]
    m = template()[0]
    ends = {}
    links = {}
    interaction = {}
    for i in range(5):
        for k, line in m.paths.items():
            if k in A + ["A1", "D1"]:
                v = lead(line, hand, a[i], r[i], e[i], k == "D1", step, o["lead"])
            elif k in ("C2", "C3", "C4"):
                v = lead(line[::-1], hand, a[i], r[i], e[i], False, step, o["lead"])[::-1]
            else:
                v = line
            ends[i, k] = v @ rot(phi[i]) + p[i]
        for slot in range(-1, 6):
            links[i, slot] = (
                link(u[i], b[i], t[i], slot, step, o["splay"][i] if "splay" in o else o["spread"])
                @ rot(phi[i])
                + p[i]
            )
    # Bound the complete overlap on both sides of each crossing.
    for i in range(5):
        for f, k in enumerate(A):
            for c in CROSS[f]:
                for first, second in ((k, f"C{c}"), (f"C{c}", k)):
                    l = LineString(ends[i, first])
                    seg = l.intersection(
                        LineString(ends[i, second]).buffer(GAP + 0.08, quad_segs=8)
                    )
                    assert seg.geom_type == "LineString"
                    interaction.setdefault((i, first), []).extend(
                        [l.project(Point(seg.coords[idx])) for idx in (0, -1)]
                    )

    def join(parts):
        for l, q in pairwise(parts):
            assert np.linalg.norm(l[-1] - q[0]) < 0.0007, (l[-1], q[0])
        return densify(np.vstack([parts[0]] + [v[1:] for v in parts[1:]]), 1.0) * [-1, 1]

    roads = {}
    for i in range(5):
        for f, slots in enumerate(SLOTS):
            parts = [ends[i, A[f]]]
            windows = [(min(interaction[i, A[f]]), max(interaction[i, A[f]]), H - d[i])]
            station = length(parts[0])[-1]
            for j, slot in enumerate(slots):
                h1 = (i + j) % 5
                h2 = (h1 + 1) % 5
                key = h2, "C" + str(slot + 2)
                parts.extend([links[h1, slot], ends[key]])
                station += length(parts[-2])[-1]
                windows.append(
                    (station + min(interaction[key]), station + max(interaction[key]), -d[h2])
                )
                station += length(parts[-1])[-1]
            xy = join(parts)
            s = length(xy)
            z = s * 0
            g = 0
            last = 0
            prev = 0
            for first, next_pos, level in windows + [(s[-1] - 60, s[-1], 0.0)]:
                dh = level - prev
                span = first - last
                if abs(dh) > 1e-9:
                    assert span > 2 * TRANS, span
                    z += ramp(s - last, span, dh)
                    g = max(g, abs(dh) / (span - TRANS))
                last = next_pos
                prev = level
            roads[i, f + 1] = Road(xy, s, z, windows, g)
        xy = join([ends[i, "A1"], links[(i - 1) % 5, -1][::-1], ends[(i - 1) % 5, "D1"][::-1]])
        s = length(xy)
        roads[i, 0] = Road(xy, s, 0 * s, [], 0)
    return roads


def verify(o, check_rays=True, step=0.55):
    roads = build(o, step)
    lines = {k: LineString(v.xy) for k, v in roads.items()}
    peak = max(q.grade for q in roads.values())
    assert peak <= CAP, ("grade", peak)
    events = {k: [] for k in lines}
    merges = 0
    gaps = []
    angles = []
    buffers = {k: l.buffer(WIDTH + 0.05, quad_segs=10) for k, l in lines.items()}
    for k, l in lines.items():
        assert l.is_simple, ("self", k)
        v = roads[k]
        assert max(abs(v.z[0]), abs(v.z[-1])) < 1e-6
        diff = np.diff(v.s)
        assert np.max(abs(np.diff(v.z)[diff > 1e-6]) / diff[diff > 1e-6]) <= CAP + 1e-9
        assert abs(l.buffer(WIDTH / 2, cap_style=2).area - WIDTH * l.length) < 0.16, ("hairpin", k)
    for i, j in combinations(lines, 2):
        l = lines[i]
        m = lines[j]
        if not l.dwithin(m, WIDTH + 0.05):
            continue
        if i[1] == 0 or j[1] == 0:
            a, c = (i, j) if i[1] == 0 else (j, i)
            assert c == ((a[0] + 1) % 5, 3), ("bypass", i, j)
            assert np.linalg.norm(roads[a].xy[-1] - roads[c].xy[-1]) < 1e-5
            touch = lines[a].intersection(buffers[c])
            assert touch.geom_type == "LineString" and touch.length < 61
            merges += 1
            continue
        pts = l.intersection(m)
        if pts.geom_type == "MultiPoint":
            pts = list(pts.geoms)
        else:
            pts = [pts]
        for pt in pts:
            assert pt.geom_type == "Point" and not pt.is_empty, ("overlap", i, j)
            levels = []
            dirs = []
            for k, h1 in [(i, j), (j, i)]:
                l1 = lines[k]
                s = l1.project(pt)
                contact = l1.intersection(buffers[h1])
                arcs = list(contact.geoms) if hasattr(contact, "geoms") else [contact]
                assert len(arcs) == len(pts), ("extra overlap", i, j)
                arc = min(arcs, key=lambda x: x.distance(pt))
                f1, f2 = [l1.project(Point(arc.coords[t])) for t in [0, -1]]
                positions = [
                    w for w, (x, y, level) in enumerate(roads[k].marks) if x <= f1 and f2 <= y
                ]
                assert len(positions) == 1, ("outside deck", k, h1, f1, f2)
                events[k].append((s, h1, positions[0] == 0))
                levels.append(np.interp(s, roads[k].s, roads[k].z))
                dr = np.array(l1.interpolate(s + 1).coords[0]) - np.array(
                    l1.interpolate(s - 1).coords[0]
                )
                dirs.append(dr / np.linalg.norm(dr))
            gaps.append(abs(levels[0] - levels[1]))
            angles.append(np.degrees(np.arccos(np.clip(abs(dirs[0] @ dirs[1]), 0, 1))))
    assert len(gaps) == 70 and min(gaps) > H - 0.001 and merges == 5, (len(gaps), min(gaps), merges)
    incoming = [(1, 1), (2, 2), (3, 3), (1, 2), (2, 3), (1, 3)]
    for (i, f), v in events.items():
        if f == 0:
            continue
        wanted = [(((i - age) % 5, g), True) for age, g in incoming[: len(CROSS[f - 1])]]
        for pos, slot in enumerate(SLOTS[f - 1]):
            wanted.extend(
                [(((i + 1 + pos) % 5, g), False) for g in (3, 2, 1) if slot < len(CROSS[g - 1])]
            )
        assert wanted == [(j, h) for _, j, h in sorted(v)], ("topology", i, f)
    # Take the convex hull of all 3.5 m pavement strips, with flat end cuts.
    surface = unary_union([l.buffer(WIDTH / 2, cap_style=2, quad_segs=12) for l in lines.values()])
    assert surface.geom_type == "Polygon"
    hull = surface.convex_hull
    _u, _b, _t, a, _e, _d, r, _p, phi, _h = unpack(o)
    if check_rays:
        rays = []
        for i in range(5):
            outward = (-normal(phi[i] + o["hand"] * a[i])) * [-1, 1]
            center = (roads[i, 0].xy[0] + roads[(i - 3) % 5, 3].xy[-1]) / 2
            ray = LineString([center + outward * 0.1, center + outward * 1500]).buffer(
                HALF - W / 2 + WIDTH / 2, cap_style=2
            )
            assert not ray.intersects(surface), ("blocked extension", i)
            for q in rays:
                assert not ray.intersects(q), ("extension pair", i)
            rays.append(ray)
    radius = min(template()[0].radius, R1 - 5 * W, R2 - W, 60**2 / (6 * W), min(r) - HALF)
    assert radius >= MINR
    return (
        roads,
        hull,
        {
            "hull": hull.area / 10000,
            "grade": 100 * peak,
            "clearance": min(gaps),
            "crossings": len(gaps),
            "merges": merges,
            "minradius": radius,
            "minangle": min(angles),
            "paved": surface.area / 10000,
            "chainage": sum(l.length for l in lines.values()),
            "rect": hull.minimum_rotated_rectangle.area / 10000,
        },
    )
