"""Why did this reproduction miss? Read, repair, audit the data, and run last.

BUG       a mistake in the code, proven by a repair that restores the claimed score
DATA      the data files are not two halves of a random split, or not the stated size
UNSTATED  the paper leaves a setting open, and reasonable values of it reach the claimed score
LUCK      reruns agree with the claim
CLAIM     nothing checked here explains the miss. That is not proof that the number is false:
          docs/REAL_CASES.md has a true claim that every check in this file would have failed

A reader (a person or an LLM, see reader_prompt.md) proposes exact repairs. A repair is not taken
on trust: it explains the miss only if the repaired code then agrees with the paper. The claim is
judged on repaired code and audited data only, because blaming a paper for someone else's mistake
is the worst error this can make.

This runs the code it is given. Use it only on code you would run anyway.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from axiom.audit import audit

RERUNS = 8
SDS = 3.0
SD_FLOOR = 0.004  # below this, a reported spread from a few seeds is not believable
VERDICTS = ("BUG", "DATA", "UNSTATED", "LUCK", "CLAIM")
MAX_CHOICES, MAX_VALUES, CHOICE_RUNS = 3, 4, 4
WORKER = """
import json, sys
import numpy as np
folder, data, seeds = sys.argv[1], np.load(sys.argv[2]), json.loads(sys.argv[3])
sys.path.insert(0, folder)
from pipeline import pipeline
task = [data[k] for k in ("Xtr", "ytr", "Xte", "yte")]
print("SCORES" + json.dumps([float(pipeline(*[a.copy() for a in task], s)) for s in seeds]))
"""


def run_folder(folder, data_file, seeds) -> list[float]:
    """Scores of a codebase, in a fresh process so that same-named modules never mix."""
    done = subprocess.run(
        [sys.executable, "-B", "-c", WORKER, str(folder), str(data_file), json.dumps(list(seeds))],
        capture_output=True, text=True, env=os.environ | {"OMP_NUM_THREADS": "1"})
    lines = [x for x in done.stdout.splitlines() if x.startswith("SCORES")]
    if done.returncode or not lines:
        raise RuntimeError(f"{folder} failed: {done.stderr.strip()[-500:]}")
    return json.loads(lines[-1][len("SCORES"):])


def repair(folder, findings: list[dict], out) -> list[dict]:
    """Copy `folder` to `out` with the findings applied. Returns those that could not be applied."""
    shutil.copytree(folder, out, ignore=shutil.ignore_patterns("__pycache__"))
    rejected = []
    for f in findings:
        path = Path(out) / Path(f["file"]).name
        text = path.read_text() if path.is_file() else ""
        if f["old"] and text.count(f["old"]) == 1:
            path.write_text(text.replace(f["old"], f["new"]))
        else:
            rejected.append(f)
    return rejected


def agrees(runs, claim: float, claim_sd: float, claim_seeds: int) -> bool:
    """Is the gap between the reruns and the claim within what seeds alone produce?"""
    noise = max(claim_sd, SD_FLOOR) * np.sqrt(1 / len(runs) + 1 / claim_seeds)
    return bool(abs(np.mean(runs) - claim) <= SDS * noise)


def reaches(means: list[float], claim: float, claim_sd: float, claim_seeds: int, runs: int) -> bool:
    """Does the claim lie in the range of scores that reasonable values of one setting produce?"""
    margin = SDS * max(claim_sd, SD_FLOOR) * np.sqrt(1 / runs + 1 / claim_seeds)
    return bool(min(means) - margin <= claim <= max(means) + margin)


def decide(as_found: bool, repaired: bool | None, data_failed: list[str], open_: bool) -> str:
    """Arguments: do the reruns agree with the claim, as found and once repaired (None if there was
    nothing to repair); which data tests failed; can an unstated setting reach the claim?"""
    if as_found:
        return "LUCK"
    if repaired:
        return "BUG"
    if data_failed:
        return "DATA"
    return "UNSTATED" if open_ else "CLAIM"


def triage(folder, data_file, claim, claim_sd, claim_seeds, sizes, reading, seeds,
           runs=None, data_failed=None) -> dict:
    """`reading` is one entry of the reader's answer. `runs` and `data_failed` may be passed in when
    they are already known."""
    noise = (claim, claim_sd, claim_seeds)
    seeds = list(seeds)
    if data_failed is None:
        d = np.load(data_file)
        data_failed = audit(*(d[k] for k in ("Xtr", "ytr", "Xte", "yte")), sizes)["failed"]
    runs = runs or run_folder(folder, data_file, seeds)
    out = dict(runs=runs, data_failed=data_failed, repaired_runs=None, not_applied=[], errors=[],
               open_choices=[], extra_runs=0)
    ok, fixed, can_reach = agrees(runs, *noise), None, False
    with tempfile.TemporaryDirectory() as tmp:
        base, base_runs = Path(folder), runs

        def attempt(source, changes, name, some):
            out["not_applied"] += repair(source, changes, Path(tmp) / name)
            try:
                got = run_folder(Path(tmp) / name, data_file, some)
                out["extra_runs"] += len(got)
                return got
            except RuntimeError as e:
                out["errors"].append(str(e))

        if reading.get("mistakes") and not ok:
            out["repaired_runs"] = attempt(base, reading["mistakes"], "repaired", seeds)
            if out["repaired_runs"]:
                base, base_runs = Path(tmp) / "repaired", out["repaired_runs"]
                fixed = agrees(base_runs, *noise)
        if not (ok or fixed or data_failed):
            for i, c in enumerate(reading.get("open_choices", [])[:MAX_CHOICES]):
                few, means = seeds[:CHOICE_RUNS], [float(np.mean(base_runs))]
                for j, new in enumerate(c["values"][:MAX_VALUES]):
                    got = attempt(base, [c | {"new": new}], f"choice{i}-{j}", few)
                    means += [float(np.mean(got))] if got else []
                hit = reaches(means, *noise, runs=len(few))
                out["open_choices"].append(dict(setting=c["setting"], means=means, reaches=hit))
                can_reach |= hit
    return out | {"verdict": decide(ok, fixed, data_failed, can_reach)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--code", required=True, help="folder with pipeline.py")
    ap.add_argument("--data", required=True, help=".npz with Xtr, ytr, Xte, yte")
    ap.add_argument("--claim", type=float, required=True)
    ap.add_argument("--claim-sd", type=float, default=0.0)
    ap.add_argument("--claim-seeds", type=int, default=1)
    ap.add_argument("--sizes", type=int, nargs=2, help="training and test rows, from the paper")
    ap.add_argument("--reading", help="JSON with mistakes and open_choices, see reader_prompt.md")
    a = ap.parse_args()
    reading = json.loads(Path(a.reading).read_text()) if a.reading else {}
    print(json.dumps(triage(a.code, a.data, a.claim, a.claim_sd, a.claim_seeds, a.sizes, reading,
                            range(RERUNS)), indent=1))


if __name__ == "__main__":
    main()
