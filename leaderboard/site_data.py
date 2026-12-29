"""Write docs/models.js, the table behind docs/index.html, from results/leaderboard.

    site_data.py        run it after count.py, and again after estimate.py and ranking.py

Estimates and places are added only if estimate.json says that test 1 of part 3 held.
"""

from __future__ import annotations

import csv
import json

from count import OUT

PAGE = OUT.parent.parent / "docs" / "models.js"
LIMIT = 10                           # points, registered: test 1 holds below this


def read(name: str) -> list[dict]:
    file = OUT / name
    return list(csv.DictReader(file.open(newline=""))) if file.exists() else []


def held(result: dict) -> bool:
    """Test 1 needs all five models, and a pooled difference below the limit."""
    test = result.get("test 1, finished answers", {})
    return len(test.get("models", {})) == 5 and abs(test["difference"]) < LIMIT


def rows() -> list[list]:
    """name, counted in the main numbers, right, cut, refused, [estimate %, place, new place]"""
    file = OUT / "estimate.json"
    good = file.exists() and held(json.loads(file.read_text()))
    guess = {r["model"]: float(r["estimate %"]) for r in read("estimates.csv")} if good else {}
    place = {r["model"]: (int(r["place"]), int(r["new place"]))
             for r in read("places.csv")} if good else {}
    out = []
    for r in read("models.csv"):
        if r["skipped"]:
            continue
        name = r["model"]
        row = [name.replace("__", "/", 1), int(r["part"] == "main"), int(r["right"]),
               int(r["cut"]) + int(r["seen"]), int(r["refused"])]
        if name in guess:
            row += [round(guess[name], 1), *place.get(name, (0, 0))]
        out.append(row)
    return sorted(out, key=lambda row: (-row[3], row[0].lower()))


def script(table: list[list]) -> str:
    lines = ",\n".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in table)
    return f"// Written by leaderboard/site_data.py\nconst MODELS = [\n{lines}\n];\n"


if __name__ == "__main__":
    table = rows()
    PAGE.write_text(script(table))
    print(len(table), "models,", "with" if len(table[0]) > 5 else "without", "estimates")
