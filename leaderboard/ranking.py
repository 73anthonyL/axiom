"""What the ":" stop did to the ranking (part 4 of docs/prereg/leaderboard.md).

    ranking.py          write results/leaderboard/{ranking.json,places.csv}

Needs the leaderboard's final table as WORK/contents.parquet:
https://huggingface.co/datasets/open-llm-leaderboard-old/contents
Its column "Flagged" says True for a model that is NOT flagged, and it says so for every model. The
website applied its own list when it started. flagged.txt is that list.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import estimate
import numpy as np
import pyarrow.parquet as pq
import regrade
from count import OUT

TESTS, TOP, FAR, DRAWS = 6, 100, 100, 200
FLAGGED = {line for line in Path(__file__).with_name("flagged.txt").read_text().splitlines()
           if not line.startswith("#")}


def match(table: list[dict], score: dict[str, float]) -> dict[str, float]:
    """The leaderboard's average for every model whose row shows the GSM8K score that I counted.
    Flagged models are left out."""
    found = {}
    for row in table:
        name = str(row["fullname"]).replace("/", "__")
        if name in score and name not in found and row["fullname"] not in FLAGGED \
                and abs(row["GSM8K"] - score[name]) <= 0.01:
            found[name] = row["Average ⬆️"]
    return found


def places(average: np.ndarray) -> np.ndarray:
    """1 for the best. Models with the same average keep their order."""
    out = np.empty(len(average), int)
    out[np.argsort(-average, kind="stable")] = np.arange(1, len(average) + 1)
    return out


def moves(old: np.ndarray, gain: np.ndarray) -> tuple[float, float, int]:
    """Median change of rank, % of models that move FAR places or more, how many leave the TOP."""
    before, after = places(old), places(old + gain / TESTS)
    far = abs(after - before)
    return (float(np.median(far)), float(100 * (far >= FAR).mean()),
            int(((before <= TOP) & (after > TOP)).sum()))


def main() -> None:
    models, letters = estimate.load()
    right, cut = letters == ord("R"), (letters == ord("C")) | (letters == ord("S"))
    chance = estimate.fit(right, ~cut & (letters != ord("u")))
    n = letters.shape[1]
    score = {r["model"]: 100 * s / n for r, s in zip(models, right.sum(1))}
    average = match(pq.read_table(regrade.WORK / "contents.parquet").to_pylist(), score)
    use = [i for i, r in enumerate(models) if r["model"] in average]
    old = np.array([average[models[i]["model"]] for i in use])
    cut, chance = cut[use], chance[use]
    gain = 100 * np.where(cut, chance, 0).sum(1) / n

    who, p, draw = np.nonzero(cut)[0], chance[cut], np.random.default_rng(0)
    many = np.array([moves(old, 100 * np.bincount(who[draw.random(len(p)) < p],
                                                  minlength=len(use)) / n) for _ in range(DRAWS)])
    before, after = places(old), places(old + gain / TESTS)
    labels = ("median change of rank", f"% that move {FAR} places or more",
              f"leave the first {TOP}")
    out = {"models": len(use)} | {
        k: {"estimate": round(v, 1), "drawn, 95%": [round(float(x), 1) for x in np.quantile(
            many[:, j], [.025, .975])]} for j, (k, v) in enumerate(zip(labels, moves(old, gain)))}
    out["first ten after"] = [
        {"model": models[use[i]]["model"], "place before": int(before[i]),
         "average": round(float(old[i]), 2), "estimate": round(float(old[i] + gain[i] / TESTS), 2)}
        for i in np.argsort(after)[:10]]
    (OUT / "ranking.json").write_text(json.dumps(out, indent=1) + "\n")
    with open(OUT / "places.csv", "w", newline="") as f:
        table = csv.writer(f, lineterminator="\n")
        table.writerow(["model", "average", "place", "new average", "new place"])
        for i in np.argsort(before):
            table.writerow([models[use[i]]["model"], f"{old[i]:.2f}", before[i],
                            f"{old[i] + gain[i] / TESTS:.2f}", after[i]])
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
