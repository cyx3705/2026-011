"""Constrained free layout. Local coordinates are mirrored once on export."""

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from optimize import GAP, SLOTS, TRANS, WIDTH, H, W, module, warp
from shapely.geometry import LineString, Point

OUT = Path(__file__).resolve().parent
CAP = 0.03
J = 29.0
R1, R2 = 55.55, 35.55
G = 2.55
HALF = G + 3 * W
LOCAL = (0.0136, 32.0, G, 38.0, 3.5, 34.4)
K, _, _, L, _, _ = LOCAL
DELTA = K * L
X, Y = warp(L, 0.0, K)[0]


@lru_cache
def template():
    m = module(LOCAL, 0.35)
    ex = []
    for j in range(2, 5):
        c = LineString(m.paths[f"C{j}"])
        last = c.intersection(LineString(m.paths["A4"]).buffer(GAP + 0.08, quad_segs=4))
        ex.append(c.length - c.project(Point(last.coords[-1])) - 320)
    return m, np.array(ex)


def vec(x, y):
    return np.stack(np.broadcast_arrays(x, y), axis=-1)


def unit(phi):
    return vec(np.cos(phi), np.sin(phi))


def normal(phi):
    return vec(-np.sin(phi), np.cos(phi))


def length2(v):
    return np.sum(v * v, axis=-1)


def dot(x, y):
    return np.sum(x * y, axis=-1)


def shift(v):
    return np.roll(v, -1, axis=1)


def components(z, sym):
    # variables per sector: half turn, fold, half straight /100,
    # approach deflection, end straight /100, lower depth /3, turn radius /50
    v = np.atleast_2d(z).reshape(len(np.atleast_2d(z)), -1, 7)
    if sym:
        v = np.repeat(v, 5, axis=1)
    u, b, t, a, e, d, r = np.moveaxis(v, 2, 0)
    return u, b, 100 * t, a, 100 * e, 3 * d, 50 * r


def poses(u, b, t):
    psi = u - DELTA
    h = R1 * np.sin(psi) + (R1 + R2) * np.sin(b) + t * np.cos(b)
    chord = 2 * (h + X * np.cos(u) + Y * np.sin(u))
    phi = 2 * (np.cumsum(u, axis=1) - u)
    edges = chord[..., None] * unit(phi + u)
    pts = np.cumsum(edges, axis=1) - edges
    return pts, phi, edges, h


def lane_parameters(b, t, slot, spread):
    # Adjacent lanes need not be offsets. The individual reverse radius is
    # reduced only while the end point and both tangencies are held fixed.
    base = R1 + R2
    chord = base * np.sin(b) + t * np.cos(b)
    min_sum = base - (slot + 1) * W
    q = np.maximum(min_sum, np.sqrt(np.maximum(chord**2 - t**2, 0)) + 0.05)
    limit = np.arcsin(np.clip(chord / np.hypot(q, t), 0, 1)) - np.arctan2(t, q)
    angle = b + spread * np.maximum(0.0, limit - b)
    change = (chord - t * np.cos(angle)) / np.sin(angle) - base
    return angle, change


CUT = 29.0


def core_samples(p, phi, u, b, edges):
    # Entry and exit cuts + the outside convex arcs of the outermost bypass.
    # A reverse arc lies inside the chord of its endpoints. Use both halves.
    psi = u - DELTA
    off = W + WIDTH / 2
    start = p + X * unit(phi) + Y * normal(phi)
    center = start + R1 * normal(phi + DELTA)
    ang = (phi + DELTA)[..., None] + (psi + b)[..., None] * np.linspace(0.0, 1.0, 12)
    flank = center[:, :, None, :] - (R1 + off) * normal(ang)
    ref = unit(phi + u)
    rel = flank - (p + edges / 2)[:, :, None, :]
    mirror = flank - 2 * dot(rel, ref[:, :, None, :])[..., None] * ref[:, :, None, :]
    cuts = (p - CUT * normal(phi))[:, :, None, :] + np.array([-1.0, 1.0])[None, None, :, None] * (
        HALF + WIDTH / 2
    ) * unit(phi)[:, :, None, :]
    return np.concatenate([cuts, flank, mirror], axis=2).reshape(len(u), -1, 2)


def system(z, sym, hand, spread, lead, even, core_only=False):
    J = lead
    m, ex = template()
    u, b, t, a, e, d, r = components(z, sym)
    p, phi, edges, _h = poses(u, b, t)
    psi = u - DELTA
    s = hand
    ray = phi + s * a
    # Outside is to the right of travel. Forward tangent after turning from -y.
    forward = vec(np.sin(ray), -np.cos(ray))
    # normal to the approach tangent
    n = unit(ray)
    centers = p + s * r[..., None] * unit(phi) - J * normal(phi)
    ends = centers - s * r[..., None] * n + e[..., None] * forward
    if core_only:
        samples = core_samples(p, phi, u, b, edges)
    else:
        angles = phi[..., None] + s * a[..., None] * np.linspace(0, 1, 17)
        circles = centers[:, :, None, :] - s * (r + HALF + WIDTH / 2)[..., None, None] * unit(
            angles
        )
        tips = (
            ends[:, :, None, :]
            + np.array([-HALF - WIDTH / 2, HALF - W + WIDTH / 2])[None, None, :, None]
            * n[:, :, None, :]
        )
        # The outer receiving lane starts its 60-m taper at full width.
        piv = (
            ends[:, :, None, :]
            - 60 * forward[:, :, None, :]
            + (HALF + WIDTH / 2) * n[:, :, None, :]
        )
        samples = np.concatenate([circles, tips, piv], axis=2).reshape(len(u), -1, 2)
    eq = (np.sum(u, axis=1) - np.pi)[:, None]
    if not sym:
        eq = np.column_stack([eq, edges.sum(axis=1) / 100])
    # The direct first and last ground points are not symmetric after the bypass taper.
    # length after clearing the last upper conflict and before the next lower one
    drop = H - d + shift(d)
    cons = [(psi + b - 0.02)]
    for j in range(3):
        x = G + j * W
        # ascent before first crossing; final 60 m of exits reserved for level merge
        cons.append((J + (r + s * x) * a + e + m.up[j] - (H - d) / CAP - TRANS - 0.65) / 100)
        cons.append((J + (r - s * x) * a + e + ex[j] - d / CAP - TRANS - 60 - 0.65) / 100)
        slot = SLOTS[j][0]
        angle, change = lane_parameters(b, t, slot, spread)
        core_j = 2 * ((R1 - slot * W) * psi + (R1 + R2 + change) * angle + t)
        cons.append((m.down[j] + core_j - drop / CAP - TRANS - 0.95) / 100)
    if core_only:
        # Already-circulating movements can change levels between lower windows.
        for slot, credit in [(1, 47.50), (2, 35.66), (4, 35.24)]:
            angle, change = lane_parameters(b, t, slot, spread)
            run = credit + 2 * ((R1 - slot * W) * psi + (R1 + R2 + change) * angle + t)
            cons.append((run - np.abs(shift(d) - d) / CAP - TRANS - 0.95) / 100)
    # Keep the next arm outside the extended roadway. Its convex turn is worst
    # where its tangent becomes parallel to this one.
    nxt = shift if s > 0 else lambda x: np.roll(x, 1, axis=1)
    near = np.clip(a - 2 * (nxt(u) if s < 0 else u), 0, nxt(a))
    side = (
        s * dot(nxt(centers) - centers, n)
        + r
        - nxt(r) * np.cos(a - 2 * (u if s > 0 else nxt(u)) - near)
    )
    cons.append((side - 2 * HALF - 4.5) / 100)
    # Non-converging terminal directions and a minimum angular gap for future road extensions.
    new_angle = 2 * u + s * (shift(a) - a)
    if even and not sym:
        eq = np.column_stack([eq, new_angle[:, :4] - 2 * np.pi / 5])
    cons.append(new_angle - 0.13)
    cons.append(np.pi - 0.05 - new_angle)
    cons.append((s * dot(nxt(p) - centers, n) + r - 48.0) / 100)
    # Avoid folding the interior of the loop onto itself.
    zmid = R1 * (np.cos(psi) - np.cos(b)) + t * np.sin(b) + R2 * (1 - np.cos(b))
    mid = p + edges / 2 + (Y * np.cos(u) - X * np.sin(u) + zmid)[..., None] * normal(phi + u)
    for k in [1, 2]:
        cons.append((np.sqrt(length2(mid - np.roll(mid, k, axis=1))) - 78) / 100)
    cons.append((dot(p.mean(axis=1)[:, None, :] - mid, normal(phi + u)) - 32) / 100)
    if core_only:
        # Disks supporting the innermost reverse arcs. Checking their clearance
        # avoids optimizing through a self-intersection in the middle of the ring.
        gam, dr = lane_parameters(b, t, 5, spread)
        rr = R2 + 5 * W + dr
        dy = R1 * np.cos(psi) + t * np.sin(gam) - (R1 + R2 + dr) * np.cos(gam)
        ctr = p + edges / 2 + (Y * np.cos(u) - X * np.sin(u) + dy)[..., None] * normal(phi + u)
        for j in (1, 2):
            sep = np.sqrt(length2(ctr - np.roll(ctr, j, axis=1)))
            cons.append((sep - rr - np.roll(rr, j, axis=1) - 4.1) / 100)
    return samples, eq, np.concatenate(cons, axis=1)


class Evaluator:
    def __init__(self, sym, hand, spread, lead, even, core=False):
        self.core = core
        self.even = even
        self.lead = lead
        self.spread = spread
        self.sym = sym
        self.hand = hand
        self.calls = 0
        self.z = None

    def calc(self, z):
        if self.z is None or not np.array_equal(z, self.z):
            self.calls += 1
            batch = np.vstack([z, z + np.eye(len(z)) * 1e-6])
            if self.spread is None:
                spread = batch[:, -5:]
                batch = batch[:, :-5]
            else:
                spread = self.spread
            points, eq, ineq = system(
                batch, self.sym, self.hand, spread, self.lead, self.even, self.core
            )
            indices = ConvexHull(points[0]).vertices
            poly = points[:, indices, :]
            area = (
                np.sum(
                    poly[:, :, 0] * shift(poly)[:, :, 1] - poly[:, :, 1] * shift(poly)[:, :, 0],
                    axis=1,
                )
                / 20000
            )
            self.z = z.copy()
            self.val = [q[0] for q in (area, eq, ineq)]
            self.der = [((q[1:] - q[0]) / 1e-6).T for q in (area, eq, ineq)]
        return self


def solve(
    sym=False,
    split=True,
    tmin=30,
    hand=1,
    seed=0,
    radial=False,
    spread=0.0,
    lead=29.0,
    max_a=2.63,
    lo=0.07,
    wide=False,
    even=False,
    core=False,
):
    rng = np.random.default_rng(seed)
    count = 1 if sym else 5
    x = np.tile(
        [
            np.pi / 5,
            0.60 if tmin else 0.92,
            0.32 if tmin else 0.03,
            1.85,
            0.74 if split else 1.25,
            0.60 if split else 0,
            1.0,
        ],
        (count, 1),
    )
    if seed:
        x += rng.normal(size=x.shape) * [0.22, 0.15, 0.095, 0.24, 0.10, 0.12, 0.11]
    bounds = [
        (lo, 1.52 if wide else 1.4),
        (0.03, 1.47),
        (tmin / 100, 1.5),
        (0, 0) if radial else (0.02, max_a),
        (0.61, 2.75),
        ((0.24, 1.55) if wide else (0.28, 1.26)) if split else (0, 0),
        (0.97, 1.85),
    ] * count
    f = Evaluator(sym, hand, spread, lead, even, core)

    def constraint(i, kind):
        return {"type": kind, "fun": lambda z: f.calc(z).val[i], "jac": lambda z: f.calc(z).der[i]}

    opt = minimize(
        lambda z: f.calc(z).val[0],
        x.ravel(),
        method="SLSQP",
        jac=lambda z: f.calc(z).der[0],
        bounds=bounds,
        constraints=[constraint(1, "eq"), constraint(2, "ineq")],
        options={"ftol": 2e-8, "maxiter": 125},
    )
    area, eq, ineq = f.calc(opt.x).val
    ok = max(abs(eq)) < 1.0e-6 and min(ineq) > -1.0e-6
    return {
        "core": core,
        "wide": wide,
        "even": even,
        "lead": lead,
        "lo": lo,
        "max_a": max_a,
        "spread": spread,
        "area": float(area),
        "ok": bool(ok),
        "seed": seed,
        "hand": hand,
        "sym": sym,
        "split": split,
        "tmin": tmin,
        "radial": radial,
        "z": opt.x.tolist(),
        "calls": f.calls,
        "iterations": opt.nit,
        "message": opt.message,
    }
