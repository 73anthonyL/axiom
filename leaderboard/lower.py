"""Does the ranking result survive if the estimate is too high?

Test 1 found fewer right answers than the estimate expected. Here every cut answer is worth less,
by the same factor, and the ranking is counted again. Not registered: written on 2027-01-01, after
the last run of Phi-3.

    lower.py            write results/leaderboard/lower.json
"""

from __future__ import annotations

import json

import estimate
import numpy as np
import pyarrow.parquet as pq
import ranking
import regrade
from count import OUT


def main() -> None:
    test = json.loads((OUT / "estimate.json").read_text())["test 1, finished answers"]
    expected = test["expected %"]
    factors = {"as estimated": 1.0, "as test 1 found": test["right %"] / expected,
               "low end of its interval": (expected + test["interval"][0]) / expected,
               "half": 0.5, "a quarter": 0.25}
    models, letters = estimate.load()
    right, cut = letters == ord("R"), (letters == ord("C")) | (letters == ord("S"))
    chance = estimate.fit(right, ~cut & (letters != ord("u")))
    n = letters.shape[1]
    score = {r["model"]: 100 * s / n for r, s in zip(models, right.sum(1))}
    average = ranking.match(pq.read_table(regrade.WORK / "contents.parquet").to_pylist(), score)
    use = [i for i, r in enumerate(models) if r["model"] in average]
    old = np.array([average[models[i]["model"]] for i in use])
    gain = 100 * np.where(cut[use], chance[use], 0).sum(1) / n
    out = {}
    for name, f in factors.items():
        median, far, leave = ranking.moves(old, f * gain)
        out[name] = {"factor": round(f, 2), "median gain": round(float(np.median(f * gain)), 2),
                     "median change of rank": median, "% that move 100 places": round(far, 1),
                     "leave the first 100": leave}
    (OUT / "lower.json").write_text(json.dumps(out, indent=1) + "\n")
    for name, row in out.items():
        print(f"{name:24}", row)


if __name__ == "__main__":
    main()
