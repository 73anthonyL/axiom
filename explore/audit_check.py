"""EXPLORATORY: false alarms of the data audit on sound random splits, and catches on bad files."""

import collections
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from data_faults import FAULTS
from sklearn.model_selection import train_test_split

from axiom.audit import audit
from axiom.cases import case_seed
from axiom.pipeline import DATASETS, load_task


def one(job):
    d, fault, i = job
    Xtr, ytr, Xte, yte = load_task(d)
    X, y = np.vstack([Xtr, Xte]), np.concatenate([ytr, yte])
    keep = np.bincount(y)[y] > 1
    A, B, a, b = train_test_split(X[keep], y[keep], train_size=len(ytr) - (~keep).sum(),
                                  stratify=y[keep], random_state=5000 + i)
    stated = (len(a), len(b))
    if fault:
        rng = np.random.RandomState(case_seed("audit-fresh", d, fault, i))
        A, a, B, b = FAULTS[fault](A, a, B, b, rng)
    return d, fault, audit(A, a, B, b, stated)["failed"]


if __name__ == "__main__":
    jobs = [(d, "", i) for d in DATASETS for i in range(12)]
    jobs += [(d, f, i) for d in DATASETS for f in FAULTS for i in range(3)]
    got = collections.defaultdict(list)
    with ProcessPoolExecutor(4) as ex:
        for d, f, failed in ex.map(one, jobs, chunksize=4):
            got[f].append((d, failed))
    for f, rows in got.items():
        by = collections.Counter(t for _, x in rows for t in x)
        quiet = dict(collections.Counter(d for d, x in rows if not x)) if f else "-"
        print(f"{f or 'SOUND':26s} flagged {sum(bool(x) for _, x in rows)}/{len(rows)}  {dict(by)}"
              f"  quiet on {quiet}")
