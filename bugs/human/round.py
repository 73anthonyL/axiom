"""The rounds with mistakes that people made: H, and N, whose fixes are newer than any reader's
knowledge. They use axiom.exam unchanged, except for who reads what.

    round.py describe SRC OUT              the fixed versions only, for whoever writes the papers
    round.py pack ROUND OUT KEY.json [PAPERS]
                                           two readers per group of programs; PAPERS replaces the
                                           method sections
    round.py cases ROUND OUT.jsonl         the four kinds of case that need no invented fault

Two readers share each program: one gets the fixed version and the other the broken one. No reader
gets two programs from one project, because those share files, and comparing them would show the
mistake. Every reader gets some of each and is not told how many. `axiom.exam judge` does the rest.
"""

import json
import random
import shutil
import sys
from pathlib import Path

from axiom import exam
from axiom.pipeline import FINAL_DATASETS, load_task

KINDS = ("bug", "luck", "claim", "bug_and_claim")
# round -> its list of mistakes, its seed, and into how many groups the programs are dealt
ROUNDS = {"H": ("cases.json", 4051, 5), "N": ("fresh.json", 6619, 6)}


def settings(root: str) -> tuple[dict, int, int]:
    sources, master, groups = ROUNDS[Path(root).name]
    return json.loads(Path(__file__).with_name(sources).read_text()), master, groups


def describe(src: str, out: str) -> None:
    for case in sorted(p.parent for p in Path(src).glob("*/SOURCE.json")):
        dest = Path(out) / case.name
        dest.mkdir(parents=True)
        for f in sorted((case / "sound").glob("*.py")):
            shutil.copyfile(f, dest / f.name)


def pack(root: str, out: str, key_file: str, papers: str | None = None) -> None:
    sources, master, groups = settings(root)
    project = {k: v["project"] for k, v in sources.items()}
    order = sorted(exam.codebases(root), key=lambda cb: (project[cb.name], cb.name))
    rng, key = random.Random(master), {}
    for group in range(groups):
        mine = order[group::groups]
        if len({project[cb.name] for cb in mine}) < len(mine):
            raise SystemExit("a reader would see two programs from one project")
        for turn in (0, 1):
            reader = f"reader{2 * group + turn + 1}"
            shown = [(cb, ("sound", "bug_a")[(i + group + turn) % 2]) for i, cb in enumerate(mine)]
            rng.shuffle(shown)
            for i, (cb, version) in enumerate(shown, 1):
                dest = Path(out) / reader / f"p{i:02d}"
                dest.mkdir(parents=True)
                shutil.copyfile(Path(papers or root) / cb.name / "PAPER.md", dest / "PAPER.md")
                for f in sorted((cb / version).glob("*.py")):
                    shutil.copyfile(f, dest / f.name)
                key[f"{reader}/p{i:02d}"] = [cb.name, version]
    Path(key_file).parent.mkdir(parents=True, exist_ok=True)
    Path(key_file).write_text(json.dumps(key, indent=1))


def cases(root: str, out: str) -> None:
    exam.KINDS = {k: v for k, v in exam.KINDS.items() if k in KINDS}
    exam.WORKERS = 7
    datasets = [d for d in FINAL_DATASETS if load_task(d)[0].shape[1] <= exam.MAX_COLUMNS]
    exam.build_all(root, out, datasets, 3, "bugs/data_faults_dev.py", settings(root)[1])


if __name__ == "__main__":
    {"describe": describe, "pack": pack, "cases": cases}[sys.argv[1]](*sys.argv[2:])
