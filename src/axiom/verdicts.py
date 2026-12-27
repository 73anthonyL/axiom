"""Three-way verdicts (BUG / LUCK / CLAIM) for each method at about 8 runs, and their error rates.

The error that matters most is an *accusation*: saying the claim is false when it is true.
Bayesian baselines learn from catalogue cases on other datasets. They never see a blind bug.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .cases import tolerance
from .diagnose import ACTIONS, Model, run_checklists, to_table
from .pipeline import BUGS, CAUSES
from .probes import verdict

NAMES = ("BUG", "LUCK", "CLAIM")
METHODS = ("reruns", "checks", "probes")
PLANS = {"reruns": {"RERUN": 8}, "checks": {a: 2 for a in ACTIONS if a != "RERUN"}}
PROBE_RERUNS = 3
KIND = np.array([0 if c in BUGS else 1 if c == "seed_luck" else 2 for c in CAUSES])


def load(path) -> list[dict]:
    rows = sorted((json.loads(x) for x in Path(path).read_text().splitlines()),
                  key=lambda r: r["id"])
    return [r for r in rows if not r.get("no_miss")]


def truth(row) -> str:
    return {"seed_luck": "LUCK", "false_claim": "CLAIM"}.get(row["cause"], "BUG")


def diagnose_all(catalogue: list[dict], test: list[dict]) -> dict[str, list[str]]:
    """Verdicts on `test`, using catalogue cases from other datasets as training data."""
    train = to_table(catalogue)
    # to_table needs a catalogue cause. A blind bug's true name must not reach the models anyway.
    masked = to_table([r | {"cause": CAUSES[0]} for r in test])
    out = {m: [] for m in METHODS}
    models = {d: Model(train, train.dataset != d) for d in {r["dataset"] for r in test}}
    for i, r in enumerate(test):
        for name, plan in PLANS.items():
            counts = np.array([[plan.get(a, 0) for a in ACTIONS]])
            p = run_checklists(models[r["dataset"]], masked, i, counts)[0]
            out[name].append(NAMES[np.argmax([p[KIND == k].sum() for k in range(3)])])
        out["probes"].append(verdict(r["probes"], r["results"]["RERUN"][:PROBE_RERUNS],
                                     r["claim"], tolerance(r["claim_sd"])))
    return out


def crossed_ci(values, bugs, datasets, draws=10_000, seed=0) -> tuple[float, float]:
    """Resample bug types and datasets independently. Cases of one bug are not independent."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, float)
    b, d = (np.unique(x, return_inverse=True)[1] for x in (bugs, datasets))
    nb, nd = b.max() + 1, d.max() + 1
    total, count = np.zeros((nb, nd)), np.zeros((nb, nd))
    np.add.at(total, (b, d), values)
    np.add.at(count, (b, d), 1)
    wb = rng.multinomial(nb, np.full(nb, 1 / nb), draws)
    wd = rng.multinomial(nd, np.full(nd, 1 / nd), draws)
    num, den = (np.einsum("rb,bd,rd->r", wb, m, wd) for m in (total, count))
    return tuple(float(x) for x in np.percentile(num[den > 0] / den[den > 0], [2.5, 97.5]))


def summarise(test: list[dict], verdicts: dict[str, list[str]]) -> dict:
    kind = np.array([truth(r) for r in test])
    cause = np.array([r["cause"] for r in test])
    data = np.array([r["dataset"] for r in test])
    said = {m: np.array(v) for m, v in verdicts.items()}
    out = {"cases": {k: int((kind == k).sum()) for k in NAMES},
           "bug_types": len(set(cause[kind == "BUG"])), "methods": {}, "accused_by_cause": {}}
    bug = kind == "BUG"
    for m, v in said.items():
        accused = v == "CLAIM"
        out["methods"][m] = {f"{k}_named_correctly": float((v[kind == k] == k).mean())
                             for k in NAMES if (kind == k).any()}
        if bug.any():
            out["methods"][m]["accused_given_bug"] = float(accused[bug].mean())
            out["methods"][m]["accused_given_bug_ci95"] = crossed_ci(
                accused[bug], cause[bug], data[bug])
    for c in sorted(set(cause[kind != "CLAIM"])):
        out["accused_by_cause"][c] = {
            m: round(float((v[cause == c] == "CLAIM").mean()), 3) for m, v in said.items()}
    if bug.any():
        for base in ("reruns", "checks"):
            delta = ((said[base] == "CLAIM").astype(float) - (said["probes"] == "CLAIM"))[bug]
            out[f"{base}_minus_probes"] = dict(
                difference=float(delta.mean()), ci95=crossed_ci(delta, cause[bug], data[bug]))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--catalogue", required=True)
    p.add_argument("--test", nargs="+", required=True)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    test = [r for f in a.test for r in load(f)]
    result = summarise(test, diagnose_all(load(a.catalogue), test))
    text = json.dumps(result, indent=1)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
