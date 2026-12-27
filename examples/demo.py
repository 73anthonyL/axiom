"""Diagnose one missed reproduction from the final exam.

    uv run python examples/demo.py                    the code has a mistake
    uv run python examples/demo.py --inflate 0.08     and the paper's number is too high as well

One LLM agent wrote the code, a small network. Another read it without seeing the correct version.
The claim is what the correct code scores.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from axiom.pipeline import load_task

ROOT = Path(__file__).resolve().parents[1]
CASE = "quantile_token_net/steel_plates/bug/bug_b"

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
ap.add_argument("--inflate", type=float, default=0.0, help="add this much to the paper's number")
extra = ap.parse_args().inflate

rows = map(json.loads, (ROOT / "results/roundF/judged.jsonl").read_text().splitlines())
case = next(r for r in rows if r["id"] == CASE)
with tempfile.TemporaryDirectory() as tmp:
    task = load_task(case["dataset"])  # downloaded from OpenML the first time
    np.savez(f"{tmp}/data.npz", **dict(zip(("Xtr", "ytr", "Xte", "yte"), task)))
    Path(f"{tmp}/reading.json").write_text(json.dumps(case["reading"]))
    command = ["--code", f"{ROOT}/bugs/rounds/F/{case['codebase']}/{case['version']}",
               "--data", f"{tmp}/data.npz", "--reading", f"{tmp}/reading.json",
               "--claim", str(case["claim"] + extra), "--claim-sd", str(case["claim_sd"]),
               "--claim-seeds", "5"]
    done = subprocess.run([sys.executable, "-m", "axiom.cli", "--json", *command],
                          capture_output=True, text=True, check=True)
found = json.loads(done.stdout)
print(f"paper says         {case['claim'] + extra:.3f}")
print(f"code as found      {np.mean(found['runs']):.3f}  (8 runs)")
for m in case["reading"]["mistakes"]:
    print(f"reader's finding   {m['file']}: {m['why']}")
if found["repaired_runs"]:
    print(f"code repaired      {np.mean(found['repaired_runs']):.3f}  (8 runs)")
print(f"data audit         {', '.join(found['data_failed']) or 'nothing wrong'}")
print(f"verdict            {found['verdict']}")
