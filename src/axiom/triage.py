"""Why did this reproduction miss: BUG, DATA, LUCK or CLAIM? Read, repair, audit, and run last.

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
VERDICTS = ("BUG", "DATA", "LUCK", "CLAIM")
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


def decide(as_found: bool, repaired: bool | None, data_failed: list[str]) -> str:
    """`as_found` and `repaired`: do 8 reruns agree with the claim? `repaired` is None if no fix."""
    if as_found:
        return "LUCK"
    if repaired:
        return "BUG"
    return "DATA" if data_failed else "CLAIM"


def triage(folder, data_file, claim, claim_sd, claim_seeds, sizes, findings, seeds) -> dict:
    d = np.load(data_file)
    checked = audit(*(d[k] for k in ("Xtr", "ytr", "Xte", "yte")), sizes)
    runs = run_folder(folder, data_file, seeds)
    out = dict(runs=runs, data_failed=checked["failed"], repaired_runs=None, rejected=[])
    ok, fixed = agrees(runs, claim, claim_sd, claim_seeds), None
    if findings and not ok:
        with tempfile.TemporaryDirectory() as tmp:
            out["rejected"] = repair(folder, findings, Path(tmp) / "fixed")
            try:
                out["repaired_runs"] = run_folder(Path(tmp) / "fixed", data_file, seeds)
                fixed = agrees(out["repaired_runs"], claim, claim_sd, claim_seeds)
            except RuntimeError as e:
                out["repair_error"] = str(e)
    return out | {"verdict": decide(ok, fixed, checked["failed"])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--code", required=True, help="folder with pipeline.py")
    ap.add_argument("--data", required=True, help=".npz with Xtr, ytr, Xte, yte")
    ap.add_argument("--claim", type=float, required=True)
    ap.add_argument("--claim-sd", type=float, default=0.0)
    ap.add_argument("--claim-seeds", type=int, default=1)
    ap.add_argument("--sizes", type=int, nargs=2, help="training and test rows, from the paper")
    ap.add_argument("--findings", help="JSON list of repairs, as described in reader_prompt.md")
    a = ap.parse_args()
    findings = json.loads(Path(a.findings).read_text()) if a.findings else []
    print(json.dumps(triage(a.code, a.data, a.claim, a.claim_sd, a.claim_seeds, a.sizes, findings,
                            range(RERUNS)), indent=1))


if __name__ == "__main__":
    main()
