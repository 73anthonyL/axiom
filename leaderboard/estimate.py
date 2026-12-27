"""Estimate each model's score without the ":" stop (part 3 of docs/prereg/leaderboard.md).

A Rasch model: log-odds of a right answer = ability of the model + ease of the question. It is
fitted on the answers that were not cut. A cut answer then counts as its fitted chance.

    estimate.py         write results/leaderboard/{estimates.csv,estimate.json}
"""

from __future__ import annotations

import csv
import json
import statistics

import numpy as np
import regrade
from count import OUT

PENALTY = 0.05                       # times x squared, for every ability and every ease


def fit(right: np.ndarray, seen: np.ndarray, steps: int = 60) -> np.ndarray:
    """The chance of a right answer for every model (row) and question (column).

    `right` holds 0 and 1, `seen` says which answers the fit may use. Newton steps, first for all
    abilities and then for all eases, until nothing moves."""
    ability, ease = np.zeros(right.shape[0]), np.zeros(right.shape[1])
    points = right & seen

    def chance():
        return 1 / (1 + np.exp(-(ability[:, None] + ease)))

    for _ in range(steps):
        moved = 0.0
        for x, axis in ((ability, 1), (ease, 0)):
            p = np.where(seen, chance(), 0)
            slope = points.sum(axis) - p.sum(axis) - 2 * PENALTY * x
            step = np.clip(slope / ((p * (1 - p)).sum(axis) + 2 * PENALTY), -1, 1)
            x += step
            moved = max(moved, float(abs(step).max()))
        # abilities up and eases down by the same amount changes only the penalty: solve it exactly
        shift = (ease.sum() - ability.sum()) / (len(ease) + len(ability))
        ability += shift
        ease -= shift
        if moved < 1e-6:
            return chance()
    raise RuntimeError(f"the fit still moves by {moved}")


def auc(chance: np.ndarray, right: np.ndarray) -> float:
    """How often a right answer has a higher chance than a wrong one."""
    order = np.unique(chance, return_inverse=True, return_counts=True)
    last = np.cumsum(order[2])
    rank = (last - (order[2] - 1) / 2)[order[1]]
    n = int(right.sum())
    return float((rank[right].sum() - n * (n + 1) / 2) / (n * (len(right) - n)))


def load() -> tuple[list[dict], np.ndarray]:
    """The sorted models, and one letter per model and question (regrade.LETTER)."""
    names = [n.split("details_")[1] for n in json.loads((regrade.WORK / "names.json").read_text())]
    found = []
    for i, n in enumerate(names):
        file = regrade.WORK / "models" / f"{n}.json"
        r = json.loads(file.read_text()) if file.exists() else {}
        if "each" in r:
            found.append(r | {"part": "first 100" if i < 100 else "main"})
    if len({r["order"] for r in found}) != 1:
        raise ValueError("the models answered the questions in different orders")
    return found, np.array([list(r["each"].encode()) for r in found], dtype=np.uint8)


def finished(names: list[str], chance: np.ndarray) -> dict:
    """Test 1: the answers that five small models finished, against their fitted chance."""
    out, gaps, right, expected = {}, [], 0, 0.0
    for file in sorted((regrade.WORK / "finished").glob("*.json")):
        done = json.loads(file.read_text())
        row = chance[names.index(done["model"])]
        cut = done["answers"][:done["finished"]]             # the control answers come after these
        guess = [float(row[a["question"]]) for a in cut]
        gaps += [a["right"] - g for a, g in zip(cut, guess)]
        right, expected = right + sum(a["right"] for a in cut), expected + sum(guess)
        out[done["model"]] = {
            "finished": len(cut), "right": sum(a["right"] for a in cut),
            "right %": round(100 * done["now right"] / len(cut), 1),
            "expected %": round(100 * statistics.mean(guess), 1),
            "control": [done[k] for k in ("control", "control right before", "control right now",
                                          "control same verdict")]}
    if not gaps:
        return {}
    draw = np.random.default_rng(0).choice(gaps, (10000, len(gaps))).mean(1)
    return {"models": out, "answers": len(gaps), "right %": round(100 * right / len(gaps), 1),
            "expected %": round(100 * expected / len(gaps), 1),
            "difference": round(100 * float(np.mean(gaps)), 1),
            "interval": [round(100 * float(x), 1) for x in np.quantile(draw, [.025, .975])]}


def main() -> None:
    models, letters = load()
    names = [r["model"] for r in models]
    right = letters == ord("R")
    cut = (letters == ord("C")) | (letters == ord("S"))
    seen = ~cut & (letters != ord("u"))
    chance = fit(right, seen)
    n = letters.shape[1]
    score = 100 * right.sum(1) / n
    better = score + 100 * np.where(cut, chance, 0).sum(1) / n

    hidden = seen & (np.random.default_rng(0).random(seen.shape) < 0.05)
    second = fit(right, seen & ~hidden)
    main_part = np.array([r["part"] == "main" for r in models])
    gain = (better - score)[main_part]
    llama = names.index("meta-llama__Meta-Llama-3-70B-Instruct")
    out = {
        "test 1, finished answers": finished(names, chance),
        "test 2, Llama-3-70B-Instruct": {"score": round(float(score[llama]), 1),
                                         "estimate": round(float(better[llama]), 1),
                                         "rerun by Abacus AI": 90.9},
        "test 3, hidden answers": {
            "answers": int(hidden.sum()), "right %": round(100 * float(right[hidden].mean()), 2),
            "expected %": round(100 * float(second[hidden].mean()), 2),
            "AUC": round(auc(second[hidden], right[hidden]), 3)},
        "models": len(gain), "gain": {
            "median": round(float(np.median(gain)), 2),
            "5 points or more": [int((gain >= 5).sum()), round(100 * float((gain >= 5).mean()), 1)],
            "10 points or more": int((gain >= 10).sum()), "largest": round(float(gain.max()), 1)},
    }
    (OUT / "estimate.json").write_text(json.dumps(out, indent=1) + "\n")
    with open(OUT / "estimates.csv", "w", newline="") as f:
        table = csv.writer(f, lineterminator="\n")
        table.writerow(["model", "part", "score %", "cut %", "estimate %"])
        for r, s, c, b in zip(models, score, 100 * cut.mean(1), better):
            table.writerow([r["model"], r["part"], f"{s:.2f}", f"{c:.2f}", f"{b:.2f}"])
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
