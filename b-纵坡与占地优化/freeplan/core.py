"""Primary metric: hull of the paved junction BETWEEN the five approach cuts."""

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from shapely import convex_hull
from shapely.geometry import GeometryCollection, LineString

from audit import link, rot, unpack, verify
from layout import CUT, WIDTH, solve, template

RES = Path(__file__).resolve().parent / "core-results"


def core(o, step=0.35):
    u, b, t, _a, _e, _d, _r, p, phi, _h = unpack(o)
    curves = []
    # Clip by station on each local path, never by a global rectangle.
    for i in range(5):
        for key, local in template()[0].paths.items():
            v = local.copy()
            if key in ("C2", "C3", "C4"):
                assert v[-2, 1] > -CUT
                v[-1, 1] = -CUT
            elif key[0] == "A" or key == "D1":
                assert v[1, 1] > -CUT
                v[0, 1] = -CUT
            curves.append((v @ rot(phi[i]) + p[i]) * [-1, 1])
        for slot in range(-1, 6):
            v = link(u[i], b[i], t[i], slot, step, o["splay"][i] if "splay" in o else o["spread"])
            curves.append((v @ rot(phi[i]) + p[i]) * [-1, 1])
    hull = convex_hull(
        GeometryCollection(
            [LineString(v).buffer(WIDTH / 2, cap_style=2, quad_segs=12) for v in curves]
        )
    )
    return hull


def task(job):
    label, seed, sign, limit = job
    sym, split, tmin, spread, even, radial, wide = cases[label]
    o = solve(sym, split, tmin, sign, seed, radial, spread, 58.0, 2.3, limit, wide, even, True)
    if o["ok"]:
        hull = core(o, step=1.25)
        o["rank"] = hull.area / 10000
    return label, o


def choose(pair):
    name, candidates = pair
    fails = []
    unique = set()
    for o in sorted([x for x in candidates if x["ok"]], key=lambda x: x["rank"]):
        fingerprint = tuple(np.round(o["z"], 4))
        if fingerprint in unique:
            continue
        unique.add(fingerprint)
        try:
            _, _, metrics = verify(o)
        except AssertionError as ex:
            fails.append([o["seed"], str(ex)[:150]])
            continue
        h = core(o)
        metrics["full_hull"] = metrics.pop("hull")
        metrics["full_rectangle"] = metrics.pop("rect")
        metrics["full_paved"] = metrics.pop("paved")
        metrics.update(hull=h.area / 1e4, rect=h.minimum_rotated_rectangle.area / 1e4)
        o["metrics"] = metrics
        o["rejected"] = fails
        print(name, round(metrics["hull"], 4), round(metrics["grade"], 5), len(fails), flush=True)
        return name, o
    print(name, "FAILED", fails[:3], flush=True)
    return name, None


# symmetry, shared elevation, minimum connector tangent, splay, 72-degree headings, straight approaches, expanded angle bounds
cases = {
    "min": (False, True, 0, 1, False, False, True),
    "keep30": (False, True, 30, 1, False, False, True),
    "onlyblue": (False, False, 30, 1, False, False, True),
    "blue0": (False, False, 0, 1, False, False, True),
    "same": (True, True, 0, 1, False, False, True),
    "same30": (True, True, 30, 1, False, False, True),
    "together": (False, True, 30, 0, False, False, True),
    "even": (False, True, 30, 1, True, False, True),
    "direct": (False, True, 30, 1, False, True, True),
}


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    RES.mkdir(exist_ok=True)
    grouped = {k: [] for k in cases}
    jobs = []
    for k, (sym, split, tm, sp, even, radial, wide) in cases.items():
        seeds = range(3) if sym else range(1, 11)
        limits = [0.07] if sym or radial else [-0.58, -0.32, 0.07]
        for j in product(seeds, [1, -1] if not radial else [1], limits):
            jobs.append((k, *j))
    with ProcessPoolExecutor(8) as pool:
        for k, o in pool.map(task, jobs):
            grouped[k].append(o)
        (RES / "starts.json").write_text(json.dumps(grouped, indent=1))
        print(
            len(jobs),
            "starts",
            sum(x["ok"] for g in grouped.values() for x in g),
            "screened",
            flush=True,
        )
        results = dict(pool.map(choose, grouped.items()))
    (RES / "solutions.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
