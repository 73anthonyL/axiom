"""What do the checks add to a reader? Two ways of taking a reader at its word, next to triage.

    alone.py JUDGED.jsonl ...

"any remark" is the registered baseline: a reported mistake or an open setting blames the setup.
"mistakes only" is the fairer one: open settings are ignored. "four" weighs the kinds of case
equally and includes code and claim both wrong, which the main score leaves out.
"""

import sys

import numpy as np

from axiom.exam import CLAIM_SEEDS
from axiom.grade import CALLS, HONEST, balanced, cluster_ci, load
from axiom.triage import agrees

TRUTH = {"luck": "LUCK", "claim": "CLAIM", "bug_and_claim": "CLAIM", "gap_and_claim": "CLAIM"}


def said(rows: list[dict]) -> dict[str, np.ndarray]:
    luck = [agrees(r["results"]["RERUN"], r["claim"], r["claim_sd"], CLAIM_SEEDS) for r in rows]

    def word(blames):
        return np.array(["LUCK" if ok else "SETUP" if blames(r["reading"]) else "CLAIM"
                         for r, ok in zip(rows, luck)])

    return {"triage": np.array([v if (v := r["verdict"]) in CALLS else "SETUP" for r in rows]),
            "any remark": word(lambda x: x["mistakes"] or x["open_choices"]),
            "mistakes only": word(lambda x: x["mistakes"])}


def four(right: np.ndarray, kind: np.ndarray, weight: np.ndarray) -> float:
    return float(np.mean([np.average(right[kind == k], weights=weight[kind == k])
                          for k in np.unique(kind) if weight[kind == k].sum() > 0]))


def compare(path: str) -> None:
    rows = load(path)
    kind, codebase = (np.array([r[k] for r in rows]) for k in ("kind", "codebase"))
    want = np.array([TRUTH.get(k, "SETUP") for k in kind])
    both, honest = np.char.endswith(kind, "_and_claim"), np.isin(kind, HONEST)
    calls = said(rows)
    right = {m: c == want for m, c in calls.items()}
    print(path)
    for m, ok in right.items():
        print(f"  {m:14s} both wrong {ok[both].sum()}/{both.sum()}  "
              f"accused {(calls[m][honest] == 'CLAIM').sum()}/{honest.sum()}")
        for name, score in (("main", balanced), ("four", four)):
            def lead(w, ok=ok, score=score):
                return score(right["triage"], kind, w) - score(ok, kind, w)
            one = np.ones(len(rows))
            print(f"    {name} {score(ok, kind, one):.3f}" + ("" if m == "triage" else
                  f"  triage better by {lead(one):+.3f} {cluster_ci(lead, codebase)}"))


if __name__ == "__main__":
    for path in sys.argv[1:]:
        compare(path)
