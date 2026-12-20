"""Run the search, recheck both seeds at full resolution and export the winners."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from geometry import verify
from optimize import OUT, module, plan, search


def trial(job):
    grade, circle, split, seed, it, t_min = job
    d, history, n = search(grade / 100, circle, seed, it, split, t_min)
    _roads, info = verify(d, grade / 100)
    k, r, g, l, x, h = d.mod.params
    return dict(
        cap=grade,
        shape="circle" if circle else "fold",
        level="split" if split else "blue",
        seed=seed,
        t_min=t_min,
        evaluations=n,
        **info,
        sink=d.sink,
        rise=6 - d.sink,
        rho=d.rho,
        reach=d.reach,
        k=k,
        turn=r,
        half_gap=g,
        join=l,
        shift=x,
        half=h,
        beta_deg=np.degrees(d.beta),
        r1=d.r1,
        r2=d.r2,
        tangent=d.straight,
        history=history,
    )


def replay(row):
    m = module(tuple(row[k] for k in ("k", "turn", "half_gap", "join", "shift", "half")), 0.35)
    d = plan(
        m,
        row["cap"] / 100,
        np.radians(row["beta_deg"]),
        row["r1"],
        row["r2"],
        row["shape"] == "circle",
        row["level"] == "split",
        row.get("t_min", 0),
    )
    return d


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=68)
    parser.add_argument("--grades", nargs="+", type=float, default=[2.5, 3, 3.5, 4, 5])
    parser.add_argument("--seeds", nargs="+", type=int, default=[123, 629])
    parser.add_argument("--min-tangent", type=float, default=0)
    parser.add_argument("--output", type=Path, default=OUT)
    opt = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Do not disable validation with -O")
    opt.output.mkdir(exist_ok=True, parents=True)
    groups = [(g, c, b) for g in opt.grades for c in (True, False) for b in (False, True)]
    trials = []
    winners = []
    with ProcessPoolExecutor(opt.workers) as pool:
        jobs = {
            grp: [pool.submit(trial, (*grp, s, opt.iterations, opt.min_tangent)) for s in opt.seeds]
            for grp in groups
        }
        for grp in groups:
            candidates = []
            for f in jobs[grp]:
                try:
                    candidates.append(f.result())
                except (AssertionError, ValueError) as exc:
                    print("Rejected", grp, repr(exc), flush=True)
            if not candidates:
                raise RuntimeError(f"No validated result for {grp}")
            trials.extend(candidates)
            row = min(candidates, key=lambda r: r["area"])
            winners.append({k: v for k, v in row.items() if k != "history"})
            print(
                grp,
                *(round(row[k], 3) for k in ("area", "hull", "paved", "radius", "grade")),
                flush=True,
            )
    (opt.output / "trials.json").write_text(json.dumps(trials, indent=2), encoding="utf8")
    write_csv(opt.output / "summary.csv", winners)
    print("Validated trials", len(trials), "evaluations", sum(r["evaluations"] for r in trials))


if __name__ == "__main__":
    main()
