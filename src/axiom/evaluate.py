"""Score the policies on datasets their particles never saw, then apply the registered rule."""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np  # noqa: E402

from .diagnose import (  # noqa: E402
    ACTIONS,
    CAUSES,
    RERUN,
    Model,
    checklists,
    run_adaptive,
    run_checklists,
    run_random,
    to_table,
)

BUDGETS = (1, 2, 3, 4, 6, 8)
PRIMARY_BUDGET, SATURATION = 4, 0.90
CONTINUE_DIFF, KILL_DIFF = 0.05, 0.02
RANDOM_REPEATS = 5
POLICIES = ("free_only", "reseed", "random", "checklist", "adaptive")


def score_fold(args) -> dict:
    """Hold out one dataset. Tune the checklist and build particles on the others only."""
    rows, held_out = args
    table = to_table(rows)
    test = np.flatnonzero(table.dataset == held_out)
    others = [d for d in np.unique(table.dataset) if d != held_out]
    menus = {b: checklists(b) for b in BUDGETS}

    # Tune: diagnose each training dataset using particles from the remaining ones.
    right = {b: np.zeros(len(menus[b])) for b in BUDGETS}
    logp = {b: np.zeros(len(menus[b])) for b in BUDGETS}
    for d in others:
        inner = Model(table, (table.dataset != held_out) & (table.dataset != d))
        for i in np.flatnonzero(table.dataset == d):
            for b in BUDGETS:
                p = run_checklists(inner, table, i, menus[b])
                right[b] += p.argmax(1) == table.cause[i]
                logp[b] += np.log(np.maximum(p[:, table.cause[i]], 1e-6))
    # Most training cases right; ties broken by log score.
    best = {b: menus[b][np.lexsort((logp[b], right[b]))[-1]] for b in BUDGETS}

    model = Model(table, table.dataset != held_out)
    out = []
    for i in test:
        rng = np.random.default_rng([int(i), 17])
        rec = dict(id=table.ids[i], dataset=held_out, cause=int(table.cause[i]), post={}, path={})
        free = model.posterior(model.start(table, i))
        for b in BUDGETS:
            only_reruns = np.zeros(len(ACTIONS), int)
            only_reruns[RERUN] = b
            fixed = run_checklists(model, table, i, np.array([only_reruns, best[b]]))
            adaptive, path = run_adaptive(model, table, i, b, rng)
            rand = [run_random(model, table, i, b, rng) for _ in range(RANDOM_REPEATS)]
            rec["post"][b] = dict(free_only=free.tolist(), reseed=fixed[0].tolist(),
                                  checklist=fixed[1].tolist(), adaptive=adaptive.tolist(),
                                  random=[r.tolist() for r in rand])
            rec["path"][b] = [ACTIONS[a] for a in path]
        out.append(rec)
    return dict(held_out=held_out, cases=out,
                checklist={b: dict(zip(ACTIONS, map(int, best[b]))) for b in BUDGETS})


def correct(cases, policy: str, budget: int) -> np.ndarray:
    truth = np.array([c["cause"] for c in cases])
    p = np.array([c["post"][budget][policy] for c in cases])
    hit = p.argmax(-1) == (truth[:, None] if policy == "random" else truth)
    return hit.mean(-1) if policy == "random" else hit.astype(float)


def cluster_ci(values, groups, draws: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """Resample datasets, then cases within them: datasets are the unit of generalisation."""
    rng = np.random.default_rng(seed)
    parts = [values[groups == g] for g in np.unique(groups)]
    stats = np.zeros(draws)
    for k in range(draws):
        pick = rng.integers(len(parts), size=len(parts))
        stats[k] = np.concatenate(
            [parts[j][rng.integers(len(parts[j]), size=len(parts[j]))] for j in pick]).mean()
    return tuple(np.percentile(stats, [2.5, 97.5]))


def primary_budget(checklist_accuracy: dict) -> int | None:
    """The registered budget, or the largest smaller one where the baseline is not saturated."""
    ok = [b for b in BUDGETS if b <= PRIMARY_BUDGET and checklist_accuracy[b] < SATURATION]
    return max(ok) if ok else None


def verdict(diff: float, lo: float, hi: float) -> str:
    if diff >= CONTINUE_DIFF and lo > 0:
        return "CONTINUE"
    if diff < KILL_DIFF or hi < CONTINUE_DIFF:
        return "KILL"
    return "INCONCLUSIVE"


def summarise(folds) -> dict:
    cases = [c for f in folds for c in f["cases"]]
    groups = np.array([c["dataset"] for c in cases])
    truth = np.array([c["cause"] for c in cases])
    acc = {p: {b: float(correct(cases, p, b).mean()) for b in BUDGETS} for p in POLICIES}
    b = primary_budget(acc["checklist"])
    out = dict(n_cases=len(cases), accuracy=acc, primary_budget=b)
    if b is None:
        return out | dict(verdict="UNINFORMATIVE")
    delta = correct(cases, "adaptive", b) - correct(cases, "checklist", b)
    lo, hi = cluster_ci(delta, groups)
    fc = CAUSES.index("false_claim")
    detail = {}
    for p in ("reseed", "checklist", "adaptive"):
        post = np.array([c["post"][b][p] for c in cases])
        guess, conf = post.argmax(1), post.max(1)
        bins = np.minimum((conf * 10).astype(int), 9)
        ece = sum(abs((guess == truth)[bins == k].mean() - conf[bins == k].mean())
                  * (bins == k).mean() for k in np.unique(bins))
        detail[p] = dict(
            false_accusation_rate=float((guess[truth != fc] == fc).mean()),
            calibration_error=float(ece),
            recall={c: float((guess[truth == k] == k).mean()) for k, c in enumerate(CAUSES)})
    return out | dict(
        verdict=verdict(float(delta.mean()), lo, hi), difference=float(delta.mean()),
        ci95=[float(lo), float(hi)], detail=detail,
        by_dataset={g: float(delta[groups == g].mean()) for g in np.unique(groups)},
        checklists={f["held_out"]: f["checklist"][b] for f in folds})


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    # Generation finishes in any order. Sort, so scoring does not depend on timing.
    rows = sorted((json.loads(x) for x in a.cases.read_text().splitlines()), key=lambda r: r["id"])
    datasets = sorted({r["dataset"] for r in rows})
    with ProcessPoolExecutor() as pool:
        folds = list(pool.map(score_fold, [(rows, d) for d in datasets]))
    result = summarise(folds)
    result["excluded_no_miss"] = [r["id"] for r in rows if r.get("no_miss")]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary.json").write_text(json.dumps(result, indent=1) + "\n")
    with (a.out / "per_case.jsonl").open("w") as f:
        for fold in folds:
            for c in fold["cases"]:
                f.write(json.dumps(c) + "\n")
    print(json.dumps({k: result[k] for k in result if k not in ("detail", "checklists")}, indent=1))


if __name__ == "__main__":
    main()
