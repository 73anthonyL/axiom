"""EXPLORATORY: probes for the three bugs that escaped blind round 1, which is now dev data."""

import importlib.util
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from axiom.pipeline import run_pipeline

spec = importlib.util.spec_from_file_location("b", "bugs/blind_dev.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def shape(rng, n=600, d=10, noise=0.3):
    """XOR of the row's level and its left-right contrast: needs a nonlinearity and raw levels."""
    def draw(m):
        a, b = rng.choice([-1, 1], m), rng.choice([-1, 1], m)
        side = np.repeat([1, -1], d // 2)
        return a[:, None] + b[:, None] * side + noise * rng.normal(size=(m, d)), (a * b > 0) * 1
    return *draw(n), *draw(600)


def overlap(rng, n=700, d=20, k=10, spread=1.0):
    """Overlapping classes with fixed data, so a sound score is not 1 but is stable."""
    fixed = np.random.default_rng(12345)
    centres = fixed.normal(size=(k, d)) * spread
    y, z = fixed.integers(k, size=n), fixed.integers(k, size=600)
    return (centres[y] + fixed.normal(size=(n, d)), y, centres[z] + fixed.normal(size=(600, d)), z)


def noisy_linear(rng, n=700, d=60, flip=0.0, signal=1.0):
    """Two classes along one direction among many useless columns: punishes unstable training."""
    fixed = np.random.default_rng(777)
    y, z = fixed.integers(2, size=n), fixed.integers(2, size=600)
    f = lambda t: fixed.normal(size=(len(t), d)) + signal * np.outer(2 * t - 1, np.arange(d) < 4)  # noqa
    return f(y), y, f(z), z


PROBES = {"shape": shape, "overlap1": overlap, "overlap.7": partial(overlap, spread=0.7),
          "noisy_linear": noisy_linear}
BUGS = ["none", "grad_not_zeroed", "missing_relu", "rowwise_scaling", "double_softmax"]


def cell(a):
    p, b = a
    f = run_pipeline if b == "none" else partial(mod.BLIND_BUGS[b], bug_seed=1)
    return [f(*PROBES[p](np.random.default_rng(s)), s) for s in range(100 if b == "none" else 16)]


if __name__ == "__main__":
    jobs = [(p, b) for b in BUGS for p in PROBES]
    with ProcessPoolExecutor(6) as ex:
        res = dict(zip(jobs, ex.map(cell, jobs)))
    for p in PROBES:
        print(p)
        for b in BUGS:
            v = np.array(res[p, b])
            print(f"   {b:18s} mean {v.mean():.3f}  range {v.min():.3f}-{v.max():.3f}")
