"""EXPLORATORY: how many bug types would a final test of reading versus running need?

Bug types are the sample. Uses the 24 blind types already seen: each type's rate under `checks` and
`reruns`, against a reader that finds each type with a chosen probability and otherwise falls back
on the same reruns. Reports how often a 95% bootstrap interval for the difference excludes zero.
"""

import numpy as np

from axiom.verdicts import diagnose_all, load

rng = np.random.default_rng(0)
test = load("data/blind_dev.jsonl") + load("data/blind_round2.jsonl")
said = diagnose_all(load("data/dev2.jsonl"), test)
types = sorted({r["cause"] for r in test})
at = np.array([types.index(r["cause"]) for r in test])


def rate(method, word):
    hit = np.array([v == word for v in said[method]], float)
    return np.bincount(at, hit) / np.bincount(at)


def power(other, fallback, sign, k, find, sims=400, draws=400):
    wins = 0
    for _ in range(sims):
        pick = rng.integers(len(types), size=k)
        found = rng.random(k) < find
        reader = np.where(found, 1.0 if sign > 0 else 0.0, fallback[pick])
        diff = sign * (reader - other[pick])
        wins += np.quantile(diff[rng.integers(k, size=(draws, k))].mean(1), 0.025) > 0
    return wins / sims


print(len(types), "types; named BUG:", {m: round(rate(m, "BUG").mean(), 3) for m in said},
      "| accused:", {m: round(rate(m, "CLAIM").mean(), 3) for m in said})
print("chance the interval excludes zero, by number of bug types")
for label, word, sign in (("bugs named", "BUG", 1), ("fewer accusations", "CLAIM", -1)):
    for rival in ("checks", "reruns"):
        for find in (0.95, 0.8):
            row = [power(rate(rival, word), rate("reruns", word), sign, k, find)
                   for k in (12, 20, 30, 45)]
            print(f"  {label:18s} vs {rival:7s} reader finds {find:.0%}: "
                  + "  ".join(f"{k}: {p:.2f}" for k, p in zip((12, 20, 30, 45), row)))
