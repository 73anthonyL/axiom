"""Who was right? The same rules for the agents and for axiom.

    score.py axiom CASES.json OUT.json ROUND...     axiom on these cases, with its saved readings
    score.py table FOLDER [AXIOM.json ...]          one row per method
    score.py compare FOLDER OUT.json AXIOM.json...  the main number of docs/prereg/agents.md

    bug     right if it says that the number is reached, and a rerun of its code reaches it
    false   right if it says that the number is not reached
    both    right if it says so, and the mistake in the code is repaired as well
"""

from __future__ import annotations

import json
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from run import ARMS, ROOT, write_data

from axiom.pipeline import load_task
from axiom.triage import RERUNS, agrees, triage

SEEDS = 5


def right(case: dict, says: bool, runs: list[float] | None) -> dict:
    """`runs`: scores of the code after the work, on seeds that nobody was told about."""
    fits = lambda goal: bool(runs) and agrees(runs, goal, case["sd"], SEEDS)  # noqa: E731
    verdict = says is (case["arm"] == "bug")
    work = case["arm"] == "false" or fits(case["claim" if case["arm"] == "bug" else "sound"])
    return {"verdict": verdict, "all": verdict and work}


def readings(rounds) -> dict:
    """What axiom's readers said in the exams, by program and version of the code."""
    found = {}
    for r in rounds:
        folder = ROOT / "results" / f"round{r}"
        for place, (program, version) in json.loads((folder / "key.json").read_text()).items():
            reader, name = place.split("/")
            file = folder / "readers" / f"{reader}.json"
            if file.exists() and name in (said := json.loads(file.read_text())):
                found[program, version] = said[name]
    return found


def axiom(cases, out, rounds) -> None:
    said, rows = readings(rounds), json.loads(Path(cases).read_text())
    for d in {c["dataset"] for c in rows}:
        load_task(d)

    def one(c):
        with tempfile.TemporaryDirectory() as tmp:
            write_data(c["dataset"], f"{tmp}/data.npz")
            found = triage(ROOT / c["root"] / c["program"] / c["code"], f"{tmp}/data.npz",
                           c["claim"], c["sd"], SEEDS, None, said[c["program"], c["code"]],
                           range(900, 900 + RERUNS))
        runs = found["repaired_runs"] or found["runs"]
        return c | {"method": "axiom", "verdict": found["verdict"], "runs": runs,
                    "right": right(c, found["verdict"] in ("BUG", "LUCK"), runs)}

    with ThreadPoolExecutor(2) as ex:
        done = list(ex.map(one, [c for c in rows if (c["program"], c["code"]) in said]))
    Path(out).write_text(json.dumps(done, indent=1))
    print(f"{len(done)} of {len(rows)} cases have a saved reading -> {out}")


def table(folder, *more) -> None:
    groups = defaultdict(list)
    for f in sorted(Path(folder).glob("*.json")):
        r = json.loads(f.read_text())
        r["right"] = right(r, r["answer"]["reproduced"], r["check"].get("runs"))
        groups[f"{r['model']} {r['prompt']}"].append(r)
    for f in more:
        groups["axiom"] += json.loads(Path(f).read_text())
    for kind in ("all", "verdict"):
        print(f"\n{'everything right' if kind == 'all' else 'only the verdict'}")
        for name, rows in sorted(groups.items()):
            parts = []
            for arm in ARMS:
                x = [r["right"][kind] for r in rows if r["arm"] == arm]
                parts.append(f"{arm} {sum(x):3} of {len(x):3}" if x else f"{arm}   none    ")
            cost = np.mean([r.get("dollars") or 0 for r in rows])
            print(f"  {name:20}", "   ".join(parts), f"  ${cost:.3f} each")


def compare(folder, out, *more) -> None:
    """axiom minus agent in the share of right cases. The interval draws whole programs."""
    ours = {r["id"]: r["right"] for f in more for r in json.loads(Path(f).read_text())}
    theirs, program = {}, {}
    for f in sorted(Path(folder).glob("*.json")):
        r = json.loads(f.read_text())
        theirs[r["id"]] = right(r, r["answer"]["reproduced"], r["check"].get("runs"))
        program[r["id"]] = r["program"]
    ids = sorted(ours.keys() & theirs.keys())
    names = sorted({program[i] for i in ids})
    found = {"cases": len(ids), "programs": len(names), "without an answer": len(ours) - len(ids)}
    for kind in ("all", "verdict"):
        gap = np.array([[sum(ours[i][kind] - theirs[i][kind] for i in ids if program[i] == n),
                         sum(program[i] == n for i in ids)] for n in names], float)
        draw = gap[np.random.default_rng(0).integers(0, len(names), (10000, len(names)))].sum(1)
        low, high = np.quantile(draw[:, 0] / draw[:, 1], [.025, .975])
        found[kind] = {"axiom": sum(ours[i][kind] for i in ids),
                       "agent": sum(theirs[i][kind] for i in ids),
                       "difference": round(100 * float(gap[:, 0].sum() / len(ids)), 1),
                       "interval": [round(100 * float(x), 1) for x in (low, high)],
                       "result": "better" if low > 0 else "worse" if high < 0
                       else "no difference found"}
    Path(out).write_text(json.dumps(found, indent=1) + "\n")
    print(json.dumps(found, indent=1))


if __name__ == "__main__":
    step, *given = sys.argv[1:]
    if step == "axiom":
        axiom(given[0], given[1], given[2:])
    elif step == "compare":
        compare(*given)
    else:
        table(*given)
