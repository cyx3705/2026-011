"""Search, re-rank by full footprint, audit independent winners."""

import os

for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[key] = "1"
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.spatial import ConvexHull

from audit import build, verify
from layout import OUT, solve

RES = OUT / "results"
# sym, split-level, internal tangent, straight approaches, spread, lead, angle limit
CASES = {
    "extended": (False, True, 0, False, 1.0, 29, 2.84),
    "extended30": (False, True, 30, False, 1.0, 29, 2.84),
    "even": (False, True, 30, False, 1.0, 58, np.pi / 2),
    "floor": (False, True, 0, False, 1.0, 29, 2.63),
    "compact": (False, True, 30, False, 1.0, 29, 2.63),
    "blue": (False, False, 30, False, 1.0, 29, 2.63),
    "sym_floor": (True, True, 0, False, 1.0, 29, 2.63),
    "sym_compact": (True, True, 30, False, 1.0, 29, 2.63),
    "sym_blue": (True, False, 30, False, 1.0, 29, 2.63),
    "straight": (False, True, 30, True, 1.0, 29, 2.63),
    "sym_straight": (True, True, 30, True, 1.0, 29, 2.63),
    "bundled": (False, True, 30, False, 0.0, 29, 2.63),
    "gentle": (False, True, 30, False, 1.0, 58, np.pi / 2),
    "sym_gentle": (True, True, 30, False, 1.0, 58, np.pi / 2),
}


def generate(job):
    key, seed, sign, lo = job
    sym, split, tm, rad, sp, j, ma = CASES[key]
    o = solve(
        sym,
        split,
        tm,
        sign,
        seed,
        rad,
        sp,
        j,
        ma,
        lo,
        wide=key.startswith("extended"),
        even=key == "even",
    )
    if o["ok"]:
        roads = build(o, step=1.8)
        pts = np.vstack([np.vstack([v.xy[::4], v.xy[-1]]) for v in roads.values()])
        hull = ConvexHull(pts)
        o["rank"] = (hull.volume + 1.75 * hull.area) / 10000
    return key, o


def audit_group(pair):
    key, candidates = pair
    passed = []
    failed = []
    for o in sorted((x for x in candidates if x["ok"]), key=lambda x: x["rank"]):
        if passed and o["rank"] > passed[0]["metrics"]["hull"] + 0.20:
            break
        if passed and any(abs(o["rank"] - q["rank"]) < 0.0002 for q in passed):
            continue
        try:
            _, _, info = verify(o)
            o["metrics"] = info
            passed.append(o)
            if len(passed) >= 2:
                break
        except AssertionError as ex:
            failed.append([o["seed"], str(ex)[:100]])
    if not passed:
        print(key, "FAIL", failed[:4], flush=True)
        return key, None
    best = min(passed, key=lambda x: x["metrics"]["hull"])
    print(
        key,
        "area",
        round(best["metrics"]["hull"], 4),
        "seed",
        best["seed"],
        "rejected",
        len(failed),
        flush=True,
    )
    best["rejected"] = failed
    return key, best


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    RES.mkdir(exist_ok=True)
    groups = {k: [] for k in CASES}
    jobs = []
    for key, (sym, _, _, rad, *_) in CASES.items():
        if key.startswith("extended"):
            jobs.extend(
                (key, seed, sign, limit)
                for sign in [1, -1]
                for limit in [-0.58, -0.25]
                for seed in range(1, 11)
            )
            continue
        for sign in [1] if rad else [1, -1]:
            for lo in [0.07] if sym else [0.07, -0.4]:
                for seed in range(3) if sym else range(1, 11):
                    jobs.append((key, seed, sign, lo))
    with ProcessPoolExecutor(8) as pool:
        for k, o in pool.map(generate, jobs):
            groups[k].append(o)
        print(
            "Searched",
            len(jobs),
            "starts",
            sum(x["calls"] for q in groups.values() for x in q),
            "batches",
            flush=True,
        )
        (RES / "starts.json").write_text(json.dumps(groups, indent=1))
        winners = dict(pool.map(audit_group, groups.items()))
    (RES / "solutions.json").write_text(json.dumps(winners, indent=2))


if __name__ == "__main__":
    main()
