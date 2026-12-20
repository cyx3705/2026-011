"""Take an independent splay factor on each of the five links and refine the hull."""

import os

for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[key] = "1"
import json
from concurrent.futures import ProcessPoolExecutor

from scipy.optimize import minimize

from core import RES, choose, core
from layout import Evaluator


def improve(job):
    k, o = job
    tm = o["tmin"]
    f = Evaluator(False, o["hand"], None, o["lead"], o["even"], True)
    bounds = [
        (-0.65, 1.64),
        (0.03, 1.49),
        (tm / 100, 1.5),
        (0.02, o["max_a"]),
        (0.61, 2.75),
        (0.24, 1.55) if o["split"] else (0, 0),
        (0.97, 1.85),
    ] * 5 + [(0, 1)] * 5
    start = o["z"] + o.get("splay", [1.0] * 5)

    def constraint(i, kind):
        return {"type": kind, "fun": lambda z: f.calc(z).val[i], "jac": lambda z: f.calc(z).der[i]}

    opt = minimize(
        lambda z: f.calc(z).val[0],
        start,
        method="SLSQP",
        jac=lambda z: f.calc(z).der[0],
        bounds=bounds,
        constraints=[constraint(1, "eq"), constraint(2, "ineq")],
        options={"ftol": 1e-7 if "splay" in o else 5e-9, "maxiter": 160 if "splay" in o else 90},
    )
    area, eq, ineq = f.calc(opt.x).val
    ok = max(abs(eq)) < 1.0e-6 and min(ineq) > -1.0e-6
    o = dict(
        o,
        splay=opt.x[-5:].tolist(),
        area=float(area),
        z=opt.x[:-5].tolist(),
        ok=bool(ok),
        calls=f.calls,
        iterations=opt.nit,
        message=opt.message,
    )
    if ok:
        o["rank"] = core(o, step=1.25).area / 10000
    return k, o


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    starts = json.loads((RES / "starts.json").read_text())
    winners = json.loads((RES / "solutions.json").read_text())
    grouped = {k: [] for k in ("min", "keep30", "blue0", "onlyblue", "even")}
    jobs = []
    for k in grouped:
        for o in sorted((o for o in starts[k] if o["ok"]), key=lambda x: x["rank"])[:16]:
            jobs.append((k, o))
    with ProcessPoolExecutor(8) as pool:
        for k, o in pool.map(improve, jobs):
            grouped[k].append(o)
        (RES / "refined.json").write_text(json.dumps(grouped, indent=1))
        for k, v in grouped.items():
            v.append(winners[k])
        for k, o in pool.map(choose, grouped.items()):
            if o and o["metrics"]["hull"] < winners[k]["metrics"]["hull"]:
                winners[k] = o
    for k, o in winners.items():
        if "splay" in o and o["message"] == "Iteration limit reached":
            _, y = improve((k, o))
            _, v = choose((k, [y]))
            if v and v["metrics"]["hull"] <= o["metrics"]["hull"] + 1e-8:
                winners[k] = v
    (RES / "best.json").write_text(json.dumps(winners, indent=2))
