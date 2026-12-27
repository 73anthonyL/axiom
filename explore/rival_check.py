"""EXPLORATORY: how good can run-only verdicts get on practice cases?   rival_check.py CASES"""

import sys

import numpy as np

from axiom.grade import balanced, load
from axiom.rivals import CALLS, call_of, rival_calls

OLD = [f"data/{f}.jsonl" for f in ("day1", "dev2", "dev3", "blind_dev", "blind_round2",
                                   "data_faults")]
rows = load(sys.argv[1])
old = [r for p in OLD for r in load(p)]
kind, truth = np.array([r["kind"] for r in rows]), np.array([call_of(r) for r in rows])
print({str(k): int((kind == k).sum()) for k in np.unique(kind)})
for name, train in (("old cases", old), ("practice round only", rows), ("both", old + rows)):
    said = np.array(rival_calls(train, rows))
    by = {str(k): round(float((said == truth)[kind == k].mean()), 2) for k in np.unique(kind)}
    honest = truth != "CLAIM"
    print(f"trained on {name:20s} score {balanced(said == truth, kind, np.ones(len(rows))):.3f}  "
          f"true claims accused {np.mean(said[honest] == 'CLAIM'):.3f}  {by}")
print("always", CALLS[0], round(balanced(truth == CALLS[0], kind, np.ones(len(rows))), 3))
