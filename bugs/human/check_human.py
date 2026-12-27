"""Check extracted human mistakes. Usage: python check_human.py FOLDER"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "kit")]
import numpy as np  # noqa: E402
from check import scores  # noqa: E402

FIELDS = {"project", "license", "fix_commit", "fix_date", "file", "message", "what", "evidence",
          "first_commit_with_mistake", "edits"}


def main():
    for case in sorted(p.parent for p in Path(sys.argv[1]).glob("*/SOURCE.json")):
        missing = FIELDS - set(json.loads((case / "SOURCE.json").read_text()))
        res = {}
        for v in ("sound", "bug_a"):
            with ProcessPoolExecutor(1) as ex:
                res[v] = ex.submit(scores, case / v).result()
        lines = sum(len(p.read_text().splitlines()) for p in (case / "sound").glob("*.py"))
        moved, shown = 0, {}
        for d, clean in res["sound"][0].items():
            gap = float(np.mean(res["bug_a"][0][d]) - np.mean(clean))
            big = abs(gap) > max(1.5 * np.std(clean, ddof=1), 0.006)
            moved += big
            shown[d] = f"{100 * gap:+.1f}" + ("" if big else " (too small)")
        print(f"{case.name}: {lines} lines, slowest {max(r[1] for r in res.values()):.2f}s, "
              f"repeatable {all(r[2] for r in res.values())}"
              + (f", SOURCE.json lacks {sorted(missing)}" if missing else ""))
        print("   sound accuracy",
              {d: round(float(np.mean(x)), 3) for d, x in res["sound"][0].items()})
        print(f"   change {shown}", "ok" if moved >= 2 else "NOT ENOUGH: must move 2 of 6 datasets")


if __name__ == "__main__":
    main()
