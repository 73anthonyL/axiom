"""EXPLORATORY: three-way verdicts (BUG / LUCK / CLAIM) at 8 runs. Usage: verdicts.py CATALOGUE [BLIND]

Bayesian baselines learn from the other datasets. Blind bugs are never in their training cases.
"""

import json
import sys
from collections import defaultdict

import numpy as np

from axiom.cases import tolerance
from axiom.diagnose import ACTIONS, RERUN, Model, run_checklists, to_table
from axiom.pipeline import BUGS, CAUSES
from axiom.probes import passed, verdict

GROUP = np.array([0 if c in BUGS else 1 if c == "seed_luck" else 2 for c in CAUSES])
NAMES = ("BUG", "LUCK", "CLAIM")


def load(path):
    rows = sorted((json.loads(x) for x in open(path)), key=lambda r: r["id"])
    return [r for r in rows if not r.get("no_miss")]


cat = load(sys.argv[1])
blind = load(sys.argv[2]) if len(sys.argv) > 2 else []
table = to_table(cat)
rows = cat + blind
for r in blind:
    r["true_cause"], r["cause"] = r["cause"], "label_noise"  # placeholder: only its data is used
full = to_table(rows)
plans = {"reruns 8 (Bayes)": {"RERUN": 8},
         "day 1 checks x2 (Bayes)": {a: 2 for a in ACTIONS if a != "RERUN"}}
out = defaultdict(dict)
for i, r in enumerate(rows):
    m = Model(table, table.dataset != r["dataset"])
    for name, plan in plans.items():
        counts = np.array([[plan.get(a, 0) for a in ACTIONS]])
        p = run_checklists(m, full, i, counts)[0]
        out[name][r["id"]] = NAMES[np.argmax([p[GROUP == g].sum() for g in range(3)])]
    tol, reruns = tolerance(r["claim_sd"]), r["results"]["RERUN"]
    miss = abs(np.mean(reruns) - r["claim"]) > tol
    out["reruns 8 (rule of thumb)"][r["id"]] = "CLAIM" if miss else "LUCK"
    out["probes 5 + reruns 3"][r["id"]] = verdict(r["probes"], reruns[:3], r["claim"], tol)

kinds = defaultdict(list)
for r in rows:
    kinds[r.get("true_cause", r["cause"])].append(r)
for name, v in out.items():
    print(f"\n{name}\n{'':24s}   n   BUG  LUCK CLAIM")
    for k, rs in kinds.items():
        got = [v[r["id"]] for r in rs]
        print(f"{k:24s} {len(rs):3d} " + " ".join(f"{got.count(n) / len(rs):5.2f}" for n in NAMES))
    for label, sel in (("catalogue", cat), ("blind", blind)):
        true_claim = [r for r in sel if r["cause"] != "false_claim"]
        if true_claim:
            print(f"  accused although the claim was true, {label}: "
                  f"{np.mean([v[r['id']] == 'CLAIM' for r in true_claim]):.3f}")
print("\nprobe failures by cause")
for k, rs in kinds.items():
    print(f"{k:24s}", {p: f"{np.mean([not passed(p, r['probes'][p]) for r in rs]):.2f}"
                       for p in rs[0]["probes"]})
