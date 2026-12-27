"""Generate reproduction misses with a known cause, plus every check result a policy may buy.

Check results are drawn once per case and stored, so all policies see identical evidence.
Output is append-only JSONL keyed by case id: an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np  # noqa: E402

from .checks import ACTIONS, MAX_REPS, run_check, scorer_check  # noqa: E402
from .pipeline import CAUSES, DATASETS, Fault, load_task, run_pipeline  # noqa: E402

SEVERITY = {
    "label_noise": (0.05, 0.30), "leak": (0.2, 0.9), "undertrain": (0.05, 0.4),
    "no_norm": (1, 1), "misalign": (0.05, 0.4), "wrong_metric": (1, 1),
}
CLAIM_SEEDS, MISS_SDS, MISS_FLOOR, MAX_ATTEMPTS = 5, 1.5, 0.006, 60


def case_seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256(repr(parts).encode()).digest()[:4], "big") >> 1


def tolerance(claim_sd: float) -> float:
    return max(MISS_SDS * claim_sd, MISS_FLOOR)


def make_case(master: int, dataset: str, cause: str, index: int) -> dict | None:
    """Resample until the first reproduction misses the claim. None if it never does."""
    task = load_task(dataset)
    rng = np.random.RandomState(case_seed(master, dataset, cause, index))
    draw = lambda: int(rng.randint(2**31 - 1))  # noqa: E731
    for attempt in range(1, MAX_ATTEMPTS + 1):
        honest = np.array([run_pipeline(*task, draw()) for _ in range(CLAIM_SEEDS)])
        claim, claim_sd = float(honest.mean()), float(honest.std(ddof=1))
        fault, severity = Fault(), 0.0
        if cause == "false_claim":  # reported value is higher than the method delivers
            severity = rng.uniform(2, 8)
            claim = min(claim + severity * max(claim_sd, 0.004), 1.0)
        elif cause in SEVERITY:
            severity = rng.uniform(*SEVERITY[cause])
            fault = Fault(cause, severity, draw())
        first = run_pipeline(*task, draw(), fault)
        if abs(first - claim) > tolerance(claim_sd):
            break
    else:
        return None
    results = {a: [run_check(a, task, fault, draw()) for _ in range(MAX_REPS[a])] for a in ACTIONS}
    yte = task[3]
    return dict(id=f"{dataset}/{cause}/{index}", dataset=dataset, cause=cause, severity=severity,
                attempts=attempt, claim=claim, claim_sd=claim_sd, first=first,
                chance=float(np.bincount(yte).max() / len(yte)),
                scorer_wrong=scorer_check(fault), results=results)


def generate(path: Path, master: int, datasets, per_cell: int, workers: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(x)["id"] for x in path.read_text().splitlines()} if path.exists() else set()
    todo = [(master, d, c, i) for i in range(per_cell) for d in datasets for c in CAUSES
            if f"{d}/{c}/{i}" not in done]
    for d in datasets:
        load_task(d)
    start = time.time()
    with ProcessPoolExecutor(workers) as pool, path.open("a") as out:
        jobs = {pool.submit(make_case, *t): t for t in todo}
        for job in as_completed(jobs):
            _, d, c, i = jobs[job]
            row = job.result() or dict(id=f"{d}/{c}/{i}", dataset=d, cause=c, no_miss=True)
            out.write(json.dumps(row) + "\n")
            out.flush()
    print(f"{len(todo)} cases in {time.time() - start:.0f}s -> {path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--master", type=int, required=True)
    p.add_argument("--per-cell", type=int, required=True)
    p.add_argument("--datasets", nargs="+", default=list(DATASETS))
    p.add_argument("--workers", type=int, default=os.cpu_count())
    a = p.parse_args()
    generate(a.out, a.master, a.datasets, a.per_cell, a.workers)
