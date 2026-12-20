"""Verify saved results against a fresh 3D reconstruction, without rerunning the optimizer."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from geometry import verify
from run import replay


def check(r):
    d = replay(r)
    _, metrics = verify(d, r["cap"] / 100)
    for k, v in metrics.items():
        assert np.allclose(r[k], v, atol=1e-6, rtol=1e-7), (k, v, r[k])
    if r["shape"] == "fold":
        assert d.straight >= r.get("t_min", 0)
    return r["evaluations"]


def check_obj(path):
    vertices = []
    faces = 0
    groups = 0
    for line in path.read_text("ascii").splitlines():
        if line.startswith("v "):
            vertices.append([float(value) for value in line.split()[1:]])
        if line.startswith("f "):
            ids = list(map(int, line.split()[1:]))
            assert 1 <= min(ids) and max(ids) <= len(vertices) and len(set(ids)) == 4
            faces += 1
        if line.startswith("o "):
            groups += 1
    assert groups == 20 and faces == len(vertices) // 2 - 20
    v = np.asarray(vertices)
    assert np.isfinite(v).all()
    assert np.max(abs(np.linalg.norm(v[::2] - v[1::2], axis=1) - 3.5)) < 0.001
    return faces


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    root = Path(__file__).resolve().parent
    trials = []
    for folder in ["results", "transition30"]:
        trials.extend(json.loads((root / folder / "trials.json").read_text()))
        for path in (root / folder).glob("*/lanes.obj"):
            print(path.relative_to(root), check_obj(path), "faces")
    with ProcessPoolExecutor(6) as pool:
        print(len(trials), "replays OK,", sum(pool.map(check, trials)), "objective evaluations")
