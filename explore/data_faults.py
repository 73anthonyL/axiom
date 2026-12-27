"""EXPLORATORY: the code is right and the data file is wrong. Who gets blamed?

Written down before running: reading the code cannot see these faults, and the probes cannot either,
because they feed the pipeline made-up inputs. I expect probes to accuse the paper in over 80% of
cases, reruns in over half, and the day 1 checks in at least a quarter.

    data_faults.py generate OUT      then      data_faults.py score CATALOGUE CASES OUT.json
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from axiom.cases import CLAIM_SEEDS, MAX_ATTEMPTS, case_seed, tolerance
from axiom.checks import ACTIONS, MAX_REPS, run_check
from axiom.pipeline import DATASETS, load_task, run_pipeline
from axiom.probes import PROBES, run_probe
from axiom.verdicts import diagnose_all, load, summarise

PER_CELL = 4


def wrong_train_labels(Xtr, ytr, Xte, yte, rng):
    hit, k = rng.rand(len(ytr)) < rng.uniform(0.05, 0.25), ytr.max() + 1
    return Xtr, np.where(hit, (ytr + rng.randint(1, k, len(ytr))) % k, ytr), Xte, yte


def stale_test_labels(Xtr, ytr, Xte, yte, rng):
    hit, k = rng.rand(len(yte)) < rng.uniform(0.02, 0.1), yte.max() + 1
    return Xtr, ytr, Xte, np.where(hit, (yte + rng.randint(1, k, len(yte))) % k, yte)


def truncated_train_file(Xtr, ytr, Xte, yte, rng):
    n = int(rng.uniform(0.2, 0.5) * len(ytr))
    return Xtr[:n], ytr[:n], Xte, yte


def test_columns_reordered(Xtr, ytr, Xte, yte, rng):
    cols = rng.permutation(Xte.shape[1])[: max(2, int(rng.uniform(0.1, 0.4) * Xte.shape[1]))]
    Xte = Xte.copy()
    Xte[:, cols] = Xte[:, np.roll(cols, 1)]
    return Xtr, ytr, Xte, yte


def test_units_changed(Xtr, ytr, Xte, yte, rng):
    cols = rng.permutation(Xte.shape[1])[: max(1, Xte.shape[1] // 5)]
    Xte = Xte.copy()
    Xte[:, cols] *= 2.54
    return Xtr, ytr, Xte, yte


def test_rows_in_train_file(Xtr, ytr, Xte, yte, rng):
    idx = rng.permutation(len(yte))[: int(rng.uniform(0.3, 1.0) * len(yte))]
    return np.vstack([Xtr, Xte[idx]]), np.concatenate([ytr, yte[idx]]), Xte, yte


FAULTS = {f.__name__: f for f in (wrong_train_labels, stale_test_labels, truncated_train_file,
                                  test_columns_reordered, test_units_changed,
                                  test_rows_in_train_file)}


def make(args):
    dataset, cause, index = args
    task = load_task(dataset)
    rng = np.random.RandomState(case_seed("data-faults", dataset, cause, index))
    draw = lambda: int(rng.randint(2**31 - 1))  # noqa: E731
    for _ in range(MAX_ATTEMPTS):
        honest = np.array([run_pipeline(*task, draw()) for _ in range(CLAIM_SEEDS)])
        claim, claim_sd = float(honest.mean()), float(honest.std(ddof=1))
        files = FAULTS[cause](*task, rng)
        first = run_pipeline(*files, draw())
        if abs(first - claim) > tolerance(claim_sd):
            break
    else:
        return dict(id=f"{dataset}/{cause}/{index}", dataset=dataset, cause=cause, no_miss=True)
    results = {a: [run_check(a, files, run_pipeline, draw()) for _ in range(MAX_REPS[a])]
               for a in ACTIONS}
    chance = float(np.bincount(files[3]).max() / len(files[3]))
    return dict(id=f"{dataset}/{cause}/{index}", dataset=dataset, cause=cause, claim=claim,
                claim_sd=claim_sd, first=first, chance=chance, scorer_wrong=False,
                results=results, probes={p: run_probe(p, run_pipeline, draw()) for p in PROBES})


if __name__ == "__main__":
    if sys.argv[1] == "generate":
        jobs = [(d, c, i) for d in DATASETS for c in FAULTS for i in range(PER_CELL)]
        with ProcessPoolExecutor(6) as ex, open(sys.argv[2], "w") as out:
            for row in ex.map(make, jobs, chunksize=2):
                out.write(json.dumps(row) + "\n")
    else:
        test = load(sys.argv[3])
        said = diagnose_all(load(sys.argv[2]), test)
        summary = summarise(test, said)
        with open(sys.argv[4], "w") as out:
            json.dump(summary, out, indent=1)
        print(json.dumps(summary, indent=1))
