"""Grade a judged round: the read-repair-audit-rerun verdicts against methods that only run code.

    python -m axiom.grade JUDGED.jsonl --train CASES.jsonl ... --out JSON

A call is right when it names what to blame: SETUP (a bug, a damaged file or a setting the paper
left out), LUCK, or CLAIM. The score averages these three, so always blaming the setup earns 1/3.
Intervals resample whole codebases, because cases from one codebase are not independent.
"""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

from .exam import CLAIM_SEEDS, usable
from .rivals import CALLS, call_of, rival_calls
from .triage import agrees

SETUP = ("bug", "data", "gap")
HONEST = (*SETUP, "luck")  # the claim is true, so calling it false is an accusation


def load(path) -> list[dict]:
    rows = usable([json.loads(x) for x in Path(path).read_text().splitlines()])
    return sorted(rows, key=lambda r: r["id"])


def calls(rows: list[dict], train: list[dict]) -> dict[str, np.ndarray]:
    luck = [agrees(r["results"]["RERUN"], r["claim"], r["claim_sd"], CLAIM_SEEDS) for r in rows]
    said = {
        "triage": [v if (v := r["verdict"]) in CALLS else "SETUP" for r in rows],
        "reader's word alone": ["LUCK" if ok else "SETUP" if any(r["reading"].values()) else "CLAIM"
                                for r, ok in zip(rows, luck)],
        "16 runs, trained": rival_calls(train, rows),
        "8 reruns, rule": ["LUCK" if ok else "CLAIM" for ok in luck],
    }
    return {k: np.array(v) for k, v in said.items()}


def balanced(right: np.ndarray, kind: np.ndarray, weight: np.ndarray) -> float:
    """Average over SETUP, LUCK and CLAIM, with each kind of setup problem counting equally."""
    share = {k: np.average(right[kind == k], weights=weight[kind == k])
             for k in (*HONEST, "claim") if weight[kind == k].sum() > 0}
    setup = [share[k] for k in SETUP if k in share]
    return float(np.mean([np.mean(setup), *(share[k] for k in ("luck", "claim") if k in share)]))


def cluster_ci(stat, codebase: np.ndarray, draws: int = 4000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    ids = np.unique(codebase, return_inverse=True)[1]
    n = ids.max() + 1
    got = [stat(rng.multinomial(n, np.full(n, 1 / n))[ids].astype(float)) for _ in range(draws)]
    return [round(float(x), 4) for x in np.percentile(got, [2.5, 97.5])]


def grade(rows: list[dict], train: list[dict]) -> dict:
    said = calls(rows, train)
    kind, truth = np.array([r["kind"] for r in rows]), np.array([call_of(r) for r in rows])
    cb = np.array([r["codebase"] for r in rows])
    honest = np.isin(kind, HONEST)
    out = {"cases": {k: int((kind == k).sum()) for k in np.unique(kind)},
           "codebases": len(set(cb)), "methods": {}}
    accuse = lambda v, w: np.average(v[honest] == "CLAIM", weights=w[honest])  # noqa: E731
    score = lambda v, w: balanced(v == truth, kind, w)  # noqa: E731
    one = np.ones(len(rows))
    for m, v in said.items():
        out["methods"][m] = {
            "right": round(score(v, one), 4), "right_ci95": cluster_ci(partial(score, v), cb),
            "true_claims_accused": round(float(accuse(v, one)), 4),
            "true_claims_accused_ci95": cluster_ci(partial(accuse, v), cb),
            "right_by_kind": {k: round(float((v == truth)[kind == k].mean()), 3)
                              for k in np.unique(kind)}}
    a, b = said["triage"], said["16 runs, trained"]
    out["triage_minus_trained_runs"] = {
        "right": round(score(a, one) - score(b, one), 4),
        "right_ci95": cluster_ci(lambda w: score(a, w) - score(b, w), cb),
        "accused": round(float(accuse(a, one) - accuse(b, one)), 4),
        "accused_ci95": cluster_ci(lambda w: accuse(a, w) - accuse(b, w), cb)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("judged")
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    result = grade(load(a.judged), [r for p in a.train for r in load(p)])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
