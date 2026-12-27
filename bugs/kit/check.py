"""Check codebases written to BRIEF.md. Usage: python check.py FOLDER"""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

DATA = sorted((Path(__file__).parent / "data").glob("*.npz"))
SEEDS = 4


def scores(folder):
    """One process per version, so that same-named modules cannot mix."""
    sys.path.insert(0, str(folder))
    from pipeline import pipeline

    out, slowest = {}, 0.0
    for f in DATA:
        d = np.load(f)
        task = [d[k] for k in ("Xtr", "ytr", "Xte", "yte")]
        t = time.perf_counter()
        out[f.stem] = [float(pipeline(*[a.copy() for a in task], s)) for s in range(SEEDS)]
        slowest = max(slowest, (time.perf_counter() - t) / SEEDS)
    again = float(pipeline(*[a.copy() for a in task], 0))
    return out, slowest, again == out[DATA[-1].stem][0]


def main():
    root = Path(sys.argv[1])
    for cb in sorted(p.parent for p in root.glob("*/PAPER.md")):
        notes = json.loads((cb / "NOTES.json").read_text())
        res = {}
        versions = [v for v in ("sound", "bug_a", "bug_b", "gap") if (cb / v).is_dir()]
        for v in versions:
            with ProcessPoolExecutor(1) as ex:
                res[v] = ex.submit(scores, cb / v).result()
            lines = sum(len(p.read_text().splitlines()) for p in (cb / v).glob("*.py"))
            print(f"{cb.name}/{v}: {lines} lines in {len(list((cb / v).glob('*.py')))} files, "
                  f"slowest {res[v][1]:.2f}s per run, repeatable {res[v][2]}")
        means = {d: round(float(np.mean(x)), 3) for d, x in res["sound"][0].items()}
        print("   sound accuracy", means)
        for v in versions[1:]:
            moved, shown = 0, {}
            for d, clean in res["sound"][0].items():
                gap = float(np.mean(res[v][0][d]) - np.mean(clean))
                big = abs(gap) > max(1.5 * np.std(clean, ddof=1), 0.006)
                moved += big
                shown[d] = f"{100 * gap:+.1f}" + ("" if big else " (too small)")
            verdict = "ok" if moved >= 4 else "TOO WEAK: must move at least 4 of 6 datasets"
            print(f"   {v} [{notes[v]['name']}] {shown} {verdict}")


if __name__ == "__main__":
    main()
