"""Primary comparison of docs/prereg/small_readers.md: a cheap reader with checks against a large
one taken at its word, on the same cases.

    small_readers.py SMALL/judged.jsonl LARGE/judged.jsonl OUT.json
"""

import json
import sys
from pathlib import Path

import numpy as np
from alone import TRUTH, four, said

from axiom.grade import HONEST, balanced, cluster_ci, load


def compare(small: str, large: str) -> dict:
    rows = {x: sorted(load(x), key=lambda r: r["id"]) for x in (small, large)}
    a, b = rows.values()
    assert [(r["id"], r["claim"]) for r in a] == [(r["id"], r["claim"]) for r in b]
    kind, codebase = (np.array([r[k] for r in a]) for k in ("kind", "codebase"))
    want = np.array([TRUTH.get(k, "SETUP") for k in kind])
    with_checks, alone = said(a)["triage"], said(b)["mistakes only"]
    one, honest, out = np.ones(len(a)), np.isin(kind, HONEST), {}
    for name, score in (("four", four), ("main", balanced)):
        def lead(w, score=score):
            return score(with_checks == want, kind, w) - score(alone == want, kind, w)
        out[name] = {"small_with_checks": score(with_checks == want, kind, one),
                     "large_at_its_word": score(alone == want, kind, one),
                     "difference": lead(one), "ci95": list(map(float, cluster_ci(lead, codebase)))}
    lo, hi = out["four"]["ci95"]
    out["result"] = "SUPPORTED" if lo > 0 else "REFUTED" if hi < 0 else "OPEN"
    out["true_claims_accused"] = {"small_with_checks": int((with_checks[honest] == "CLAIM").sum()),
                                  "large_at_its_word": int((alone[honest] == "CLAIM").sum()),
                                  "of": int(honest.sum())}
    return out


if __name__ == "__main__":
    found = compare(*sys.argv[1:3])
    Path(sys.argv[3]).write_text(json.dumps(found, indent=1) + "\n")
    print(json.dumps(found, indent=1))
