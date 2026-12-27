"""The best verdicts that running the code can buy: a classifier over every run-based measurement.

It sees the first miss, 8 reruns and the four day 1 checks twice each (16 runs), and is trained on
cases from other codebases and other datasets.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from .checks import ACTIONS, feature

CALLS = ("OURS", "LUCK", "CLAIM")  # OURS: a bug or a damaged file, so the paper is not to blame


def call_of(row) -> str:
    """The true answer, for rows from either generation of cases."""
    if "truth" in row:
        return row["truth"] if row["truth"] in CALLS else "OURS"
    return {"seed_luck": "LUCK", "false_claim": "CLAIM"}.get(row["cause"], "OURS")


def measurements(row) -> list[float]:
    k = (row["claim"], row["claim_sd"], row["chance"])
    out = [float(feature("RERUN", row["first"], *k)), row["claim"], row["claim_sd"], row["chance"]]
    for a in ACTIONS:
        x = feature(a, row["results"][a], *k)
        out += [float(np.mean(x)), float(np.std(x))]
    return out


def rival_calls(train: list[dict], test: list[dict]) -> list[str]:
    """Each test case is judged by a forest that saw neither its dataset nor its codebase."""
    y = np.array([call_of(r) for r in train])
    X = np.array([measurements(r) for r in train])
    base = np.array([r.get("codebase", "") for r in train])
    data = np.array([r["dataset"] for r in train])
    out: list[str] = [""] * len(test)
    groups: dict[tuple, list[int]] = {}
    for i, r in enumerate(test):
        groups.setdefault((r.get("codebase", ""), r["dataset"]), []).append(i)
    for (cb, d), idx in groups.items():
        use = (data != d) & ((base != cb) | (base == ""))
        forest = ExtraTreesClassifier(200, min_samples_leaf=3, class_weight="balanced",
                                      random_state=0).fit(X[use], y[use])
        for i, call in zip(idx, forest.predict([measurements(test[i]) for i in idx])):
            out[i] = str(call)
    return out
