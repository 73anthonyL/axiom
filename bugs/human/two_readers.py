"""Primary comparison of docs/prereg/built_in_reader.md: two readers, both with checks, on the same
cases.

    two_readers.py NEW/judged.jsonl OLD/judged.jsonl OUT.json
"""

import json
import sys
from pathlib import Path

import numpy as np
from alone import TRUTH, four, said

from axiom.grade import HONEST, balanced, cluster_ci, load

MARGIN = 0.05


def compare(new: str, old: str) -> dict:
    a, b = (sorted(load(x), key=lambda r: r["id"]) for x in (new, old))
    assert [(r["id"], r["claim"]) for r in a] == [(r["id"], r["claim"]) for r in b]
    kind, codebase = (np.array([r[k] for r in a]) for k in ("kind", "codebase"))
    want = np.array([TRUTH.get(k, "SETUP") for k in kind])
    ours, theirs = said(a)["triage"], said(b)["triage"]
    one, honest, out = np.ones(len(a)), np.isin(kind, HONEST), {}
    for name, score in (("four", four), ("main", balanced)):
        def lead(w, score=score):
            return score(ours == want, kind, w) - score(theirs == want, kind, w)
        out[name] = {"new": score(ours == want, kind, one), "old": score(theirs == want, kind, one),
                     "difference": lead(one), "ci95": list(map(float, cluster_ci(lead, codebase)))}
    lo, hi = out["four"]["ci95"]
    out["result"] = "AS GOOD" if lo > -MARGIN else "WORSE" if hi < 0 else "OPEN"
    out["true_claims_accused"] = {"new": int((ours[honest] == "CLAIM").sum()),
                                  "old": int((theirs[honest] == "CLAIM").sum()),
                                  "of": int(honest.sum())}
    return out


if __name__ == "__main__":
    found = compare(*sys.argv[1:3])
    Path(sys.argv[3]).write_text(json.dumps(found, indent=1) + "\n")
    print(json.dumps(found, indent=1))
