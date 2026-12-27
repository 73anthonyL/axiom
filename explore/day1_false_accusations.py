"""EXPLORATORY, run after the registered day 1 result was committed. Not evidence on its own.

Does targeted checking really accuse fewer true claims than rerunning, or does it just accuse
less often? Compare at the same share of false claims caught.
"""

import json

import numpy as np

from axiom.diagnose import ACTIONS, REPS, Model, run_checklists, to_table
from axiom.evaluate import cluster_ci
from axiom.pipeline import CAUSES

FC = CAUSES.index("false_claim")
cases = [json.loads(x) for x in open("results/day1/per_case.jsonl")]
truth = np.array([c["cause"] for c in cases])
group = np.array([c["dataset"] for c in cases])
bad = truth == FC


def auc(s):
    diff = s[bad][:, None] - s[~bad][None]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def accusations(s, recall):
    """Per true claim: is it accused at the threshold that catches `recall` of false claims?"""
    return (s[~bad] >= np.quantile(s[bad], 1 - recall)).astype(float)


print("budget policy     AUC   accused when claim is true, at 80/90/95% of false claims caught")
for b in ("1", "2", "4", "8"):
    for p in ("reseed", "checklist", "adaptive"):
        s = np.array([c["post"][b][p][FC] for c in cases])
        print(f"{b:>4s}   {p:10s} {auc(s):.3f}  " +
              "  ".join(f"{accusations(s, r).mean():.3f}" for r in (0.8, 0.9, 0.95)))
s = {p: np.array([c["post"]["4"][p][FC] for c in cases]) for p in ("reseed", "checklist")}
d = accusations(s["reseed"], 0.9) - accusations(s["checklist"], 0.9)
lo, hi = cluster_ci(d, group[~bad])
print(f"\nbudget 4, 90% caught: reseed minus checklist = {d.mean():.3f}  [{lo:.3f}, {hi:.3f}]")
for k, c in enumerate(CAUSES):
    if k != FC:
        m = truth[~bad] == k
        print(f"  {c:13s} reseed {accusations(s['reseed'], 0.9)[m].mean():.2f}"
              f"  checklist {accusations(s['checklist'], 0.9)[m].mean():.2f}")

rows = sorted((json.loads(x) for x in open("data/day1.jsonl")), key=lambda r: r["id"])
t = to_table(rows)
hits = []
for g in np.unique(t.dataset):
    m = Model(t, t.dataset != g)
    for i in np.flatnonzero(t.dataset == g):
        hits.append(run_checklists(m, t, i, REPS[None])[0].argmax() == t.cause[i])
print(f"\nceiling with every stored check ({int(REPS @ np.array([1] * 5 + [2]))} runs): "
      f"{np.mean(hits):.3f}   {dict(zip(ACTIONS, map(int, REPS)))}")
