"""The human-mistakes round. It uses axiom.exam unchanged, except for who reads what.

    round.py describe SRC OUT              the fixed versions only, for whoever writes the papers
    round.py pack ROUND OUT KEY.json       four readers, each with half of the programs
    round.py cases ROUND OUT.jsonl         the four kinds of case that need no invented fault

Two readers share each program: one gets the fixed version and the other the broken one, so nobody
sees both. Every reader gets some of each and is not told how many. `axiom.exam judge` does the
rest.
"""

import json
import random
import shutil
import sys
from pathlib import Path

from axiom import exam
from axiom.pipeline import FINAL_DATASETS, load_task

KINDS = ("bug", "luck", "claim", "bug_and_claim")
MASTER = 4051


def describe(src: str, out: str) -> None:
    for case in sorted(p.parent for p in Path(src).glob("*/SOURCE.json")):
        dest = Path(out) / case.name
        dest.mkdir(parents=True)
        for f in sorted((case / "sound").glob("*.py")):
            shutil.copyfile(f, dest / f.name)


def pack(root: str, out: str, key_file: str) -> None:
    rng, key = random.Random(MASTER), {}
    order = exam.codebases(root)
    rng.shuffle(order)
    for half in (0, 1):
        mine = order[half::2]
        for turn in (0, 1):
            reader = f"reader{2 * half + turn + 1}"
            shown = [(cb, ("sound", "bug_a")[(i + turn) % 2]) for i, cb in enumerate(mine)]
            rng.shuffle(shown)
            for i, (cb, version) in enumerate(shown, 1):
                dest = Path(out) / reader / f"p{i:02d}"
                dest.mkdir(parents=True)
                shutil.copyfile(cb / "PAPER.md", dest / "PAPER.md")
                for f in sorted((cb / version).glob("*.py")):
                    shutil.copyfile(f, dest / f.name)
                key[f"{reader}/p{i:02d}"] = [cb.name, version]
    Path(key_file).parent.mkdir(parents=True, exist_ok=True)
    Path(key_file).write_text(json.dumps(key, indent=1))


def cases(root: str, out: str) -> None:
    exam.KINDS = {k: v for k, v in exam.KINDS.items() if k in KINDS}
    exam.WORKERS = 7
    datasets = [d for d in FINAL_DATASETS if load_task(d)[0].shape[1] <= exam.MAX_COLUMNS]
    exam.build_all(root, out, datasets, 3, "bugs/data_faults_dev.py", MASTER)


if __name__ == "__main__":
    {"describe": describe, "pack": pack, "cases": cases}[sys.argv[1]](*sys.argv[2:])
