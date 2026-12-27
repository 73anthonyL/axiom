"""False alarms of every probe on 600 runs of the sound pipeline."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from axiom.pipeline import run_pipeline
from axiom.probes import PROBES, passed, relative_cost, run_probe


def one(a):
    return run_probe(a[0], run_pipeline, a[1])


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex:
        for p in PROBES:
            v = np.array(list(ex.map(one, [(p, s) for s in range(5000, 5600)], chunksize=50)))
            print(f"{p:9s} sound {v.min():.3f}-{v.max():.3f}  allowed {PROBES[p][1:]}  alarms "
                  f"{sum(not passed(p, x) for x in v)}/600  cost {relative_cost(p):.2f} runs")
    print(f"all probes: {sum(relative_cost(p) for p in PROBES):.2f} runs")
