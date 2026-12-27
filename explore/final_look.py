"""Secondary outcomes and robustness of a graded round.   final_look.py JUDGED TRAIN..."""

import json
import sys
from collections import Counter

import numpy as np

from axiom.grade import HONEST, balanced, calls, load
from axiom.rivals import call_of

rows, train = load(sys.argv[1]), [r for p in sys.argv[2:] for r in load(p)]
said = calls(rows, train)
kind, truth = np.array([r["kind"] for r in rows]), np.array([call_of(r) for r in rows])
cb = np.array([r["codebase"] for r in rows])
a, b = said["triage"] == truth, said["16 runs, trained"] == truth
out = {"exact_cause": {k: dict(Counter(r["verdict"] for r in rows if r["kind"] == k))
                       for k in sorted(set(kind))}}
diff = lambda w: balanced(a, kind, w) - balanced(b, kind, w)  # noqa: E731
out["difference_without_one_codebase"] = {c: round(diff((cb != c).astype(float)), 3)
                                          for c in sorted(set(cb))}
out["difference_per_codebase"] = {c: round(diff((cb == c).astype(float)), 3)
                                  for c in sorted(set(cb))}
extra = np.array([r["diagnosis"]["extra_runs"] for r in rows])
out["runs_per_case"] = {"mean": round(8 + extra.mean(), 1), "max": int(8 + extra.max()),
                        "share_above_16": round(float((extra > 8).mean()), 3)}
cheap = extra <= 8
out["difference_in_cases_with_at_most_16_runs"] = round(diff(cheap.astype(float)), 3)
honest = np.isin(kind, HONEST)
out["accused"] = {m: f"{(v[honest] == 'CLAIM').sum()} of {honest.sum()}" for m, v in said.items()}
print(json.dumps(out, indent=1))
for r in rows:
    if r["verdict"] != r["truth"]:
        d = r["diagnosis"]
        m = lambda x: round(float(np.mean(x)), 3) if x else None  # noqa: E731
        print(f"{r['id']}: truth {r['truth']}, said {r['verdict']} | claim {r['claim']:.3f} "
              f"sd {r['claim_sd']:.3f} found {m(d['runs'])} repaired {m(d['repaired_runs'])} "
              f"effect {r.get('effect', 0):+.3f} audit {r['data_failed']}")
