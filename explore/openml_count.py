"""EXPLORATORY: count outcomes of the redone public runs.   openml_count.py REDONE.jsonl"""

import json
import sys

import numpy as np

rows = [json.loads(x) for x in open(sys.argv[1])]
count = {"same": 0, "within noise": 0, "beyond noise": 0, "could not run": 0}
for r in rows:
    if "scores" not in r:
        count["could not run"] += 1
        continue
    s = np.array(r["scores"])
    one_row = 0.5 / r["rows"]  # scores closer than half a row are the same score, rounded
    gap = abs(s.mean() - r["value"])
    noise = s.std(ddof=1) * np.sqrt(1 + 1 / len(s)) if len(s) > 1 else 0
    if abs(s[0] - r["value"]) < one_row:
        count["same"] += 1
    elif gap <= max(3 * noise, one_row):
        count["within noise"] += 1
    else:
        count["beyond noise"] += 1
        print(f"{r['run_id']} {r['model']:26s} {r['data_name'][:28]:28s} "
              f"published {r['value']:.4f} mine {s.mean():.4f}  {100 * gap:.2f} points")
print(len(rows), count, "uploaders:", len({r["uploader"] for r in rows}))
