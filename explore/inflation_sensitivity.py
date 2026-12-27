"""EXPLORATORY: how much do the methods lean on false claims being only slightly inflated?

The catalogue's false claims were inflated by 2-8 SD. Re-inflate them over wider ranges, which
needs no new training runs, and rescore blind round 2. Bug cases do not change at all.
"""

import sys

import numpy as np

from axiom.cases import tolerance
from axiom.diagnose import ACTIONS, Model, run_checklists, to_table
from axiom.pipeline import CAUSES
from axiom.probes import PROBES, passed
from axiom.verdicts import KIND, NAMES, PLANS, load, truth


def reinflate(rows, top, seed=0):
    """Same honest runs, with a claim inflated log-uniformly between 2 and `top` SDs."""
    rng, out = np.random.default_rng(seed), []
    for r in rows:
        if r["cause"] == "false_claim":
            unit = max(r["claim_sd"], 0.004)
            honest = r["claim"] - r["severity"] * unit
            sev = np.exp(rng.uniform(np.log(2), np.log(top)))
            r = r | {"claim": min(honest + sev * unit, 1.0), "severity": sev}
        out.append(r)
    return [r for r in out if abs(r["first"] - r["claim"]) > tolerance(r["claim_sd"])]


catalogue = load("data/dev2.jsonl")
blind = load(sys.argv[1] if len(sys.argv) > 1 else "data/blind_round2.jsonl")
known = load("data/dev3.jsonl")
print("Accused, given a true claim and an unseen bug | false claims recognised | luck recognised")
print(f"{'inflation up to':>15s}  " + "  ".join(f"{m:>18s}" for m in
      ("reruns", "checks", "probes", "probes then reruns")))
for top in (8, 20, 40, 80):
    train, test = to_table(reinflate(catalogue, top)), blind + reinflate(known, top, seed=1)
    kind = np.array([truth(r) for r in test])
    unseen = np.arange(len(test)) < len(blind)
    masked = to_table([r | {"cause": CAUSES[0]} for r in test])
    models = {d: Model(train, train.dataset != d) for d in set(train.dataset)}
    said = {m: [] for m in ("reruns", "checks", "probes", "probes then reruns")}
    for i, r in enumerate(test):
        guess = {}
        for name, plan in (*PLANS.items(), ("reruns3", {"RERUN": 3})):
            p = run_checklists(models[r["dataset"]], masked, i,
                               np.array([[plan.get(a, 0) for a in ACTIONS]]))[0]
            guess[name] = NAMES[np.argmax([p[KIND == k].sum() for k in range(3)])]
        broken = not all(passed(k, r["probes"][k]) for k in PROBES)
        near = abs(np.mean(r["results"]["RERUN"][:3]) - r["claim"]) <= tolerance(r["claim_sd"])
        said["reruns"].append(guess["reruns"])
        said["checks"].append(guess["checks"])
        said["probes"].append("BUG" if broken else "LUCK" if near else "CLAIM")
        said["probes then reruns"].append("BUG" if broken else guess["reruns3"])
    cells = []
    for v in map(np.array, said.values()):
        cells.append(" ".join(f"{x:.2f}" for x in (
            (v[unseen] == "CLAIM").mean(), (v[kind == "CLAIM"] == "CLAIM").mean(),
            (v[kind == "LUCK"] == "LUCK").mean())))
    print(f"{top:12d} SD  " + "  ".join(f"{c:>18s}" for c in cells))
