"""The numbers of docs/prereg/leaderboard.md from the sorted answers.

    count.py            write results/leaderboard/{models.csv,summary.json} from WORK/models
"""

from __future__ import annotations

import collections
import csv
import json
import random
import statistics
from pathlib import Path

import regrade

OUT = Path(__file__).resolve().parent.parent / "results" / "leaderboard"
KINDS = ("right", "refused", "wrong", "cut", "seen", "long", "none", "unknown")


def interval(values: list[float], of, times: int = 2000) -> list[float]:
    """95% interval of a statistic, resampling models."""
    draw = random.Random(0)
    many = sorted(of(draw.choices(values, k=len(values))) for _ in range(times))
    return [round(many[int(times * p)], 2) for p in (0.025, 0.975)]


def summary(found: list[dict]) -> dict:
    ready = [r for r in found if "kinds" in r]
    run = [r for r in found if r.get("skipped") != "no GSM8K run"]
    n = ready[0]["answers"]
    lost = [100 * (r["kinds"].get("cut", 0) + r["kinds"].get("seen", 0)) / n for r in ready]
    total = collections.Counter()
    for r in ready:
        total.update(r["kinds"])
    rank = {r["model"]: i for i, r in enumerate(sorted(ready, key=lambda r: -r["score"]), 1)}
    top = [x for r, x in zip(ready, lost) if rank[r["model"]] <= len(ready) / 10]
    parts = statistics.quantiles(lost, n=20)

    def above(limit):
        return lambda v: 100 * sum(x > limit for x in v) / len(v)
    return {
        "models": len(found), "with a GSM8K run": len(run), "sorted": len(ready),
        "not sorted": dict(collections.Counter(r["skipped"] for r in found if "skipped" in r)),
        "answers": sum(r["answers"] for r in ready), "kinds": dict(total),
        "answers with the leaderboard's own verdict": sum(r["agree"] for r in ready),
        "cut share": {"median": round(statistics.median(lost), 2),
                      "interval": interval(lost, statistics.median),
                      "mean": round(statistics.mean(lost), 2), "5%": round(parts[0], 2),
                      "25%": round(parts[4], 2), "75%": round(parts[14], 2),
                      "95%": round(parts[18], 2), "highest": round(max(lost), 2)},
        "models above": {f"{x}%": [sum(v > x for v in lost), round(above(x)(lost), 1)]
                         for x in (1, 5, 10, 20, 50)},
        "above 10%, interval": interval(lost, above(10)),
        "best tenth by score, median cut share": round(statistics.median(top), 2),
        "models with an answer refused for its format": sum("refused" in r["kinds"] for r in ready),
    }


def main() -> None:
    names = [n.split("details_")[1] for n in json.loads((regrade.WORK / "names.json").read_text())]
    found = {n: json.loads(f.read_text()) for n in names
             if (f := regrade.WORK / "models" / f"{n}.json").exists()}
    OUT.mkdir(parents=True, exist_ok=True)
    main_part = [found[n] for n in names[100:] if n in found]
    out = {"main part": summary(main_part), "missing": sum(n not in found for n in names[100:]),
           "first 100": summary([found[n] for n in names[:100]])}
    (OUT / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    with open(OUT / "models.csv", "w", newline="") as f:
        table = csv.writer(f, lineterminator="\n")
        table.writerow(["model", "run", "part", "tokenizer", "skipped", "score", *KINDS])
        for i, n in enumerate(names):
            r = found.get(n, {"skipped": "missing"})
            table.writerow([n, r.get("run", ""), "first 100" if i < 100 else "main",
                            r.get("tokenizer") or "", r.get("skipped", ""), r.get("score", ""),
                            *(r["kinds"].get(k, 0) if "kinds" in r else "" for k in KINDS)])
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
