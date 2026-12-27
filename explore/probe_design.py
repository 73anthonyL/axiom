"""EXPLORATORY: which synthetic probes separate which faults? Prints a response matrix."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from axiom.pipeline import Fault, run_pipeline


def memorise(rng, n=300, d=300, k=10):
    X, y = rng.normal(size=(n, d)), rng.integers(k, size=n)
    return X, y, X, y


def onehot(rng, n=600, k=10, unit=1.0, noise=0.05):
    y, z = rng.permutation(np.arange(n) % k), rng.permutation(np.arange(600) % k)
    f = lambda t: unit * (np.eye(k)[t] + noise * rng.normal(size=(len(t), k)))  # noqa: E731
    return f(y), y, f(z), z


PROBES = {
    "memorise": memorise,
    "onehot": onehot,
    "small_units": lambda r: onehot(r, unit=0.01),
    "few_128": lambda r: onehot(r, n=128),
    "few_256": lambda r: onehot(r, n=256),
}
FAULTS = [("none", 0), ("label_noise", 0.05), ("label_noise", 0.15), ("label_noise", 0.3),
          ("undertrain", 0.05), ("undertrain", 0.2), ("undertrain", 0.4), ("no_norm", 1),
          ("misalign", 0.05), ("misalign", 0.2), ("misalign", 0.4), ("leak", 0.5)]


def cell(args):
    probe, (kind, sev) = args
    out = []
    for s in range(6):
        out.append(run_pipeline(*PROBES[probe](np.random.default_rng(s)), s, Fault(kind, sev, s)))
    return np.mean(out), np.std(out)


if __name__ == "__main__":
    jobs = [(p, f) for f in FAULTS for p in PROBES]
    with ProcessPoolExecutor() as ex:
        res = dict(zip(jobs, ex.map(cell, jobs)))
    print(f"{'':18s}" + "".join(f"{p:>14s}" for p in PROBES))
    for f in FAULTS:
        print(f"{f[0]:12s}{f[1]:<6}" + "".join(
            f"{res[p, f][0]:8.3f}±{res[p, f][1]:.3f}" for p in PROBES), file=sys.stdout)
