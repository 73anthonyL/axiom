"""Exam 1 of docs/prereg/labels.md: both tests on programs that nobody faked.

    alarms.py ROUND VERSION OUT.json [DATASET]
"""

from __future__ import annotations

import json
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from run import ROOT, write_data

from axiom.labels import folder_test


def main(rnd: str, version: str, out: str, dataset: str = "vehicle") -> None:
    jobs = sorted((ROOT / "bugs/rounds" / rnd).glob(f"*/{version}"))
    with tempfile.TemporaryDirectory() as tmp:
        write_data(dataset, f"{tmp}/data.npz")

        def one(folder):
            try:
                found = folder_test(folder, f"{tmp}/data.npz")
            except RuntimeError as e:
                found = {"crashed": str(e)[-300:]}
            return {"program": folder.parent.name, "version": version, "round": rnd} | found

        with ThreadPoolExecutor(2) as ex:
            rows = list(ex.map(one, jobs))
    Path(out).write_text(json.dumps(rows, indent=1) + "\n")
    flagged = [r["program"] for r in rows if r.get("uses_test_labels") or r.get("skips_rows")]
    unclear = [r["program"] for r in rows if "crashed" in r or not r["steady"]]
    print(f"{rnd} {version}: {len(rows)} programs, flagged {flagged}, not judged {unclear}")


if __name__ == "__main__":
    main(*sys.argv[1:])
