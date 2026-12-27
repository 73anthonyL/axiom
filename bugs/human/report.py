"""An exam program by program, and with whole projects resampled instead of programs.

    report.py JUDGED.jsonl OUT.json --train CASES.jsonl ... [--without PROGRAM ...]

`--without` leaves out programs, for the check without mistakes whose fix a reader remembered.
"""

import argparse
import json
from pathlib import Path

from axiom.grade import grade, load

SOURCES = {k: v for name in ("cases.json", "fresh.json")
           if (f := Path(__file__).with_name(name)).exists()
           for k, v in json.loads(f.read_text()).items()}


def program(rows: list[dict]) -> dict:
    said = {k: [r["verdict"] for r in rows if r["kind"] == k]
            for k in ("bug", "luck", "claim", "bug_and_claim")}
    found = {v: next((len(r["reading"]["mistakes"]) for r in rows if r["version"] == v), None)
             for v in ("bug_a", "sound")}
    return {"project": SOURCES[rows[0]["codebase"]]["project"], "verdicts": said,
            "findings_in_broken": found["bug_a"], "findings_in_fixed": found["sound"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("judged")
    ap.add_argument("out")
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--without", nargs="*", default=[])
    a = ap.parse_args()
    rows = [r for r in load(a.judged) if r["codebase"] not in a.without]
    train = [r for p in a.train for r in load(p)]
    names = sorted({r["codebase"] for r in rows})
    result = {"without": a.without, "programs": grade(rows, train),
              "by_program": {n: program([r for r in rows if r["codebase"] == n]) for n in names}}
    whole = [r | {"codebase": SOURCES[r["codebase"]]["project"]} for r in rows]
    result["projects"] = grade(whole, train)["triage_minus_trained_runs"]
    Path(a.out).write_text(json.dumps(result, indent=1) + "\n")
    for n, p in result["by_program"].items():
        print(f"{n:32s} broken: {p['findings_in_broken']} found, {' '.join(p['verdicts']['bug'])}"
              f" | fixed: {p['findings_in_fixed']} found, "
              f"{' '.join(p['verdicts']['luck'] + p['verdicts']['claim'])}")
    print("resampling programs:", result["programs"]["triage_minus_trained_runs"])
    print("resampling projects:", result["projects"])


if __name__ == "__main__":
    main()
