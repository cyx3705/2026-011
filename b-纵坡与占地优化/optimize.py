"""Five-arm Reversed Pinavia. SI units, angles in radians. Run: python run.py"""

import math
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution
from shapely.geometry import LineString, Point

OUT = Path(__file__).resolve().parent / "results"
T = math.pi / 5
W, WIDTH, GAP = 5.0, 3.5, 4.0  # lane spacing, pavement width, conservative interaction distance
H, TRANS, MINR = 6.0, 20.0, 30.0
END = 320.0  # scratch extent of the local geometry; trimmed before evaluation
BYPASS_R = 32.0
CROSS = [[2, 3, 4], [2, 3, 4, 5, 6], [2, 3, 4, 5, 6, 7]]
SLOTS = [[0], [3, 1], [5, 4, 2]]  # D2, D5 -> D3, D7 -> D6 -> D4
A = ["A4", "A3", "A2"]


def rot(a):
    return np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])


def length(p):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


def warp(s, y, k):
    # Local constant-curvature road. s is the station on the outer main lane.
    s = np.asarray(s)
    u = k * s
    return np.column_stack(
        (
            s * np.sinc(u / np.pi) - y * np.sin(u),
            s * np.sin(u / 2) * np.sinc(u / (2 * np.pi)) + y * np.cos(u),
        )
    )


def junction(k, R, g, L, shift, half, step):
    # Each entry/exit quarter turn is exactly tangent to a concentric lane.
    lanes = {}
    for sign in [-1, 1]:
        for j, f in enumerate(([0, 3, 5] if sign < 0 else [0, 1, 2]) + [-1]):
            by = j == 3
            a = g + j * W
            b = BYPASS_R if by else R + f * W
            h = sign if by else -sign
            c = sign * a + h * b
            q = b - f * W
            delta = np.arcsin(k * abs(c) / (1 + k * q))
            depth = q - abs(c) * np.tan(delta / 2)
            s = abs(c) / (1 + k * q) if k == 0 else delta / k
            if s > L - 0.01:
                raise ValueError("turn beyond section")
            t = np.linspace(0, np.pi / 2 - delta, 1 + math.ceil(b * (np.pi / 2 - delta) / step))
            arc = np.c_[sign * a + h * b * (1 - np.cos(t)), -depth + b * np.sin(t)]
            stub = warp(h * np.linspace(s, L, 2 + int((L - s) / step)), W * f, k)
            assert np.linalg.norm(stub[0] - arc[-1]) < 1e-6
            p = np.vstack(([a * sign, -END], arc, stub[1:]))
            if by:
                lanes["A1" if sign < 0 else "D1"] = p
            elif sign < 0:
                lanes[A[j]] = p
            else:
                lanes["C" + str(2 + j)] = p[::-1]
    s = np.linspace(-L, L, 2 + int(2 * L / step))
    u = np.clip((s - shift + half) / (2 * half), 0, 1)
    v = u * u * (3 - 2 * u)
    for j, f in enumerate([1, 2, 4]):
        lanes["C" + str(5 + j)] = warp(s, W * ((3 + j) * (1 - v) + f * v), k)
    return lanes


def min_radius(p):
    v = np.diff(p, axis=0)
    a, b = v[:-1], v[1:]
    den = 2 * abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    return (
        np.linalg.norm(a, axis=1)
        * np.linalg.norm(b, axis=1)
        * np.linalg.norm(a + b, axis=1)
        / np.maximum(den, 1e-16)
    ).min()


@dataclass
class Local:
    params: tuple
    paths: dict
    up: np.ndarray  # distance from y=0 (signed) to first bridge interaction
    down: np.ndarray  # usable length on two arms, excluding connector
    radius: float
    exit: float


def module(params, step=1.5):
    k, R, _g, L, shift, half = params
    if abs(shift) + half > L or k * L > T:
        raise ValueError("range")
    p = junction(*params, step)
    # Curvature of the offset lane including the one-sided limits of the cubic.
    u = np.linspace(0, 1, 101)
    y = W * (np.array([3, 4, 5])[:, None] - np.array([2, 2, 1])[:, None] * u * u * (3 - 2 * u))
    dy = -W * np.array([2, 2, 1])[:, None] * 6 * u * (1 - u) / (2 * half)
    ddy = -W * np.array([2, 2, 1])[:, None] * 6 * (1 - 2 * u) / (2 * half) ** 2
    vx = 1 - k * y
    rad = 1 / np.max(abs(vx * (k * vx + ddy) + 2 * k * dy**2) / (vx**2 + dy**2) ** 1.5)
    if rad < MINR + 0.1:
        raise ValueError("radius")
    lines = {name: LineString(v) for name, v in p.items()}
    # Require space even across adjacent, non-intersecting lanes.
    keys = {(a, "C" + str(c)) for a, cols in zip(A, CROSS) for c in cols}
    for i, j in combinations(lines, 2):
        if (
            (i, j) not in keys
            and (j, i) not in keys
            and lines[i].distance(lines[j]) < GAP + (0.08 if step > 1 else 0.02)
        ):
            raise ValueError("too close " + i + j)
    # Buffer both ways to reserve the whole overlap, not merely its centre.
    tubes = {
        key: line.buffer(GAP + 0.08, quad_segs=4)
        for key, line in lines.items()
        if key not in ("A1", "D1")
    }

    def interval(i, j):
        line = lines[i]
        seg = line.intersection(tubes[j])
        if seg.geom_type != "LineString" or seg.is_empty:
            raise ValueError("bad overlap")
        return line.project(Point(seg.coords[0])), line.project(Point(seg.coords[-1]))

    up = []
    down = []
    for a, cols, slots in zip(A, CROSS, SLOTS):
        b = slots[0] + 2
        up.append(interval(a, "C2")[0] - END)
        down.append(
            lines[a].length - interval(a, "C" + str(cols[-1]))[1] + interval("C" + str(b), "A2")[0]
        )
    exit_len = min(lines[c].length - interval(c, "A4")[1] - END for c in ("C2", "C3", "C4"))
    return Local(params, p, np.array(up), np.array(down), min(rad, R, BYPASS_R), exit_len)


@dataclass
class Model:
    mod: Local
    rho: float
    r1: float
    r2: float
    beta: float
    straight: float
    reach: float
    slope: float
    proxy: float
    sink: float


def connector(m, rho, r1, r2, beta, t, slot, step):
    k, _, _, L, _, _ = m.params
    y = slot * W
    start = warp(L, y, k)[0] - [0, rho]
    angle = k * L
    pieces = [start[None, :]]
    # Half connector: left turn, tangent, right turn. Reflect at sector bisector.
    for part, (da, r) in enumerate([(T + beta - angle, r1 - y), (0.0, t), (-beta, -r2 - y)]):
        if abs(da) < 1e-10:
            if part == 1 and t > 1e-7:
                pieces.append(
                    pieces[-1][-1]
                    + np.linspace(0, t, 2 + int(t / step))[1:, None]
                    * np.array([math.cos(angle), math.sin(angle)])
                )
            continue
        a = np.linspace(angle, angle + da, 2 + int(abs(r * da) / step))[1:]
        pieces.append(
            pieces[-1][-1] + r * np.c_[np.sin(a) - np.sin(angle), np.cos(angle) - np.cos(a)]
        )
        angle += da
    first = np.vstack(pieces)
    sec = first @ rot(-T)
    assert abs(sec[-1, 0]) < 1e-5
    return np.vstack([first, (sec[-2::-1] * [-1, 1]) @ rot(T)])


def plan(m, cap, beta=0, r1=56, r2=36, circle=False, split=False, t_min=0.0):
    k, _R, g, L, _, _ = m.params
    psi = T - k * L
    x, y = warp(L, 0, k)[0]
    # Arc length on an offset lane is centreline length minus offset times total signed turn.
    rem = np.array([0, 3, 5]) * W * 2 * psi
    base = m.down - rem
    need = H / cap + TRANS + 0.6
    if circle:
        r1 = 1 / k
        t = 0.0
    else:
        t = max(t_min, (need - min(base)) / 2 - r1 * (psi + beta) - r2 * beta)
    h = r1 * (np.sin(psi) + np.sin(beta)) + t * np.cos(beta) + r2 * np.sin(beta)
    rho = (h + x * np.cos(T) + y * np.sin(T)) / np.sin(T)
    z = r1 * (np.cos(psi) - np.cos(beta)) + t * np.sin(beta) + r2 * (1 - np.cos(beta))
    if rho * np.cos(T) + x * np.sin(T) - y * np.cos(T) - z < 5 * W + 12:
        raise ValueError("no island")
    # Lower the underpassing roads only in the optional split-level variant.
    # Reserve a 60 m level taper after exiting the depressed section.
    sink = (H + cap * (m.exit - min(m.up) - 60)) / 2 if split else 0.0
    reach = need - sink / cap - min(m.up)
    if split and min(sink, H - sink) / cap < TRANS:
        raise ValueError("vertical curves")
    if reach >= END:
        raise ValueError("approach too long")
    available = base + 2 * (r1 * (psi + beta) + r2 * beta + t)
    slope = H / (min(available) - TRANS)
    if min(available) < need - 0.001:
        raise ValueError("short descent")
    # Fast outer polygon to centreline of bypass plus first-order pavement strip.
    # Final evaluation uses the union of the full-width buffered lanes.

    p = connector(m, rho, r1, r2, beta, t, -1, 4.0)
    outer = m.paths["D1"].copy()
    outer[0, 1] = -reach
    outer = outer - [0, rho]
    sector = np.vstack([outer[:-1], p, (outer[-2::-1] * [-1, 1]) @ rot(2 * T)])
    s = sector[:-1]
    e = sector[1:]
    core = 2.5 * np.sum(s[:, 0] * e[:, 1] - s[:, 1] * e[:, 0])
    caps = 5 * (reach + rho) * (g + 3 * W)
    proxy = core + caps + 5 * WIDTH / 2 * length(sector)[-1] - 5 * 60 * W / 2
    return Model(m, rho, r1, r2, beta, t, reach, slope, proxy, sink)


def search(cap, circle, seed, niter, split=False, t_min=0.0):
    bounds = [(0.1, 14.0), (30.5, 46.0), (2.5, 10.0), (36.0, 65.0), (-5.0, 12.0), (24.0, 42.0)]
    if not circle:
        bounds += [(0.0, 83.0), (55.5, 85.0), (35.5, 57.0)]

    def make(v, step):
        k, R, g, L, c, h, *b = v
        m = module((k / 1000, R, g, L, c, h), step)
        return (
            plan(m, cap, np.radians(b[0]), *b[1:], split=split, t_min=t_min)
            if b
            else plan(m, cap, circle=True, split=split)
        )

    def score(v):
        try:
            return make(v, 2.0).proxy / 1e4
        except ValueError:
            return 1e4

    trace = []

    def track(intermediate_result):
        trace.append(float(intermediate_result.fun))

    sol = differential_evolution(
        score,
        bounds,
        maxiter=niter,
        seed=seed,
        popsize=6,
        polish=False,
        tol=1e-5,
        callback=track,
        x0=[4.0, 32.0, 6.0, 55.0, 3.0, 32.0] + ([] if circle else [25.0, 58.0, 36.0]),
    )
    for i in np.argsort(sol.population_energies):
        try:
            return make(sol.population[i], 0.35), trace, sol.nfev
        except ValueError:
            pass
    raise ValueError("no feasible final candidate")
