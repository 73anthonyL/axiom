"""Why did this reproduction miss?

    axiom --code FOLDER --data split.npz --claim 0.90 --paper method.md

FOLDER/pipeline.py must define pipeline(Xtr, ytr, Xte, yte, seed) -> score. A language model
compares the code with the paper and proposes repairs. axiom runs the code and every repair in a
sandbox, checks the data, and prints the verdict with the evidence.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from axiom import reader, sandbox
from axiom.triage import RERUNS, triage

MEANING = {
    "BUG": "the code has a mistake. With the repair above it reaches the paper's number",
    "DATA": "the data files are not a fair split of one dataset, or not the size the paper states",
    "UNSTATED": "the paper leaves a setting open, and a reasonable value of it reaches the number",
    "LUCK": "nothing is wrong. The gap is what different random seeds produce",
    "CLAIM": "nothing checked here explains the gap. This does not prove the number false: compare "
             "the data files with their original source next"}


def printable(text: str) -> str:
    """Text from a model, a paper or someone's code, without characters that control a terminal."""
    return "".join(c if c.isprintable() or c == "\n" else "?" for c in text.expandtabs(4))


def runs_line(runs) -> str:
    return f"{np.mean(runs):.4f} +- {np.std(runs, ddof=1):.4f}  ({len(runs)} runs)"


def report(claim: float, found: dict, reading: dict) -> str:
    lines = [f"paper says       {claim:.4f}", f"code as found    {runs_line(found['runs'])}"]
    if reading.get("reader"):
        n = len(reading["mistakes"])
        lines.append(f"read by          {reading['reader']}: "
                     f"{n or 'no'} mistake{'' if n == 1 else 's'} reported")
    for i, m in enumerate(reading.get("mistakes", []), 1):
        lines += ["", f"[{i}] {m['file']}: {m.get('why', '')}",
                  *(f"    - {x}" for x in m["old"].splitlines()),
                  *(f"    + {x}" for x in m["new"].splitlines())]
    if reading.get("mistakes"):
        lines.append("")
    if found["repaired_runs"]:
        lines.append(f"code repaired    {runs_line(found['repaired_runs'])}")
    lines.append(f"data audit       {', '.join(found['data_failed']) or 'nothing wrong'}")
    for c in found["open_choices"]:
        lines.append(f"not in paper     {c['setting']}: scores {min(c['means']):.4f} to "
                     f"{max(c['means']):.4f}")
    lines += [f"could not run    {e.strip().splitlines()[-1]}" for e in found["errors"]]
    lines += [f"could not apply  {x['file']}: {x['old'][:60]!r}" for x in found["not_applied"]]
    lines += [f"dropped          {x}" for x in reading.get("dropped", [])]
    lines += ["", f"verdict          {found['verdict']}: {MEANING[found['verdict']]}"]
    return printable("\n".join(lines))


def arguments(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, prog="axiom",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", required=True, help="folder with pipeline.py")
    ap.add_argument("--data", required=True, help=".npz with Xtr, ytr, Xte, yte")
    ap.add_argument("--claim", type=float, required=True, help="the paper's number")
    ap.add_argument("--claim-sd", type=float, default=0.0, help="its spread between seeds")
    ap.add_argument("--claim-seeds", type=int, default=1, help="how many seeds it averages")
    ap.add_argument("--sizes", type=int, nargs=2, help="training and test rows, from the paper")
    how = ap.add_mutually_exclusive_group()
    how.add_argument("--paper", help="text file with the method section, for a model to read")
    how.add_argument("--reading", help="a saved answer to reader_prompt.md, instead of a model")
    ap.add_argument("--reader", choices=reader.ASK, default="api",
                    help="api: Anthropic SDK, billed per token. claude-code: the `claude` program")
    ap.add_argument("--model", default=reader.MODEL)
    ap.add_argument("--save-reading", help="write the model's answer to this new file")
    ap.add_argument("--timeout", type=float, default=600, help="seconds for each set of runs")
    ap.add_argument("--no-sandbox", action="store_true", help="only for code you trust")
    ap.add_argument("--json", action="store_true", help="print everything as JSON")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    a = arguments(argv)
    try:
        sandbox.refuse_links(a.code)
        if not a.no_sandbox:
            sandbox.check()  # fail before paying for a model
        if a.save_reading and Path(a.save_reading).exists():
            raise ValueError(f"{a.save_reading} exists already")
        reading = {}
        if a.reading:
            reading = json.loads(Path(a.reading).read_text())
        elif a.paper:
            reading = reader.read(a.code, Path(a.paper).read_text(), a.model, reader.ASK[a.reader])
            if a.save_reading:
                Path(a.save_reading).write_text(json.dumps(reading, indent=1))
        found = triage(a.code, a.data, a.claim, a.claim_sd, a.claim_seeds, a.sizes, reading,
                       range(RERUNS), box=None if a.no_sandbox else a.timeout)
    except (sandbox.Unavailable, reader.ReaderError, ValueError, OSError, RuntimeError) as e:
        sys.exit(printable(f"axiom: {e}"))
    print(json.dumps(found | {"reading": reading}, indent=1) if a.json
          else report(a.claim, found, reading))


if __name__ == "__main__":
    main()
