"""Audit each saved winner at finer longitudinal sampling, then inspect exported surfaces."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.spatial import ConvexHull

from audit import verify
from core import RES, core

# isort: split
# Import the parent experiment after layout has registered it.
from validate import check_obj


def check(item):
    k, o = item
    _, _, metrics = verify(o, step=0.25)
    h = core(o, 0.16)
    assert abs(h.area / 1e4 - o["metrics"]["hull"]) < 0.0006
    assert metrics["grade"] <= 3
    if (RES / k / "lanes.obj").exists():
        check_obj(RES / k / "lanes.obj")
        poly = np.loadtxt(RES / k / "hull.csv", delimiter=",", skiprows=1)
        assert abs(ConvexHull(poly).volume / 1e4 - o["metrics"]["hull"]) < 0.00001
        vertices = np.array(
            [
                s.split()[1:3]
                for s in (RES / k / "lanes.obj").read_text().splitlines()
                if s.startswith("v ")
            ],
            float,
        )
        assert abs(ConvexHull(vertices).volume / 1e4 - o["metrics"]["hull"]) < 0.003
    return k, h.area / 1e4, metrics["grade"]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    with ProcessPoolExecutor(6) as pool:
        for out in pool.map(check, json.loads((RES / "best.json").read_text()).items()):
            print(out, flush=True)
