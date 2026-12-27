"""Run a round: codebases written to bugs/kit/BRIEF.md, readers who never saw the notes, and cases
of six kinds with known causes.

    pack ROUND OUT KEY.json              one folder of neutrally named codebases per reader
    cases ROUND OUT.jsonl                build cases and buy every baseline's runs
    judge ROUND CASES KEY ANSWERS OUT    apply readers' repairs, rerun, and give verdicts

Each reader sees one version of each codebase, so versions can never be compared with each other.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from .audit import audit
from .cases import case_seed, extra_bugs, tolerance
from .checks import ACTIONS, MAX_REPS, run_check
from .pipeline import DATASETS, FINAL_DATASETS, load_task
from .triage import RERUNS, agrees, decide, repair

VERSIONS = ("sound", "bug_a", "bug_b")
KINDS = {  # kind -> (versions of the code, is the claim false, is the data damaged, truth)
    "bug": (("bug_a", "bug_b"), False, False, "BUG"),
    "luck": (("sound",), False, False, "LUCK"),
    "claim": (("sound",), True, False, "CLAIM"),
    "bug_and_claim": (("bug_a", "bug_b"), True, False, "CLAIM"),
    "data": (("sound",), False, True, "DATA"),
}
CLAIM_SEEDS, POOL, WORKERS = 5, 40, 5
EFFECT_SEEDS = range(500, 510)  # used only to decide whether a planted fault matters


def codebases(root) -> list[Path]:
    return sorted(p.parent for p in Path(root).glob("*/PAPER.md"))


def pack(root, out, key_file, seed: int) -> None:
    key = {}
    for r in range(len(VERSIONS)):
        order = codebases(root)
        shown = {cb: VERSIONS[(i + r) % len(VERSIONS)] for i, cb in enumerate(order)}
        random.Random(seed + r).shuffle(order)
        for i, cb in enumerate(order, 1):
            dest = Path(out) / f"reader{r + 1}" / f"p{i:02d}"
            dest.mkdir(parents=True)
            shutil.copyfile(cb / "PAPER.md", dest / "PAPER.md")
            for f in sorted((cb / shown[cb]).glob("*.py")):
                shutil.copyfile(f, dest / f.name)
            key[f"reader{r + 1}/p{i:02d}"] = [cb.name, shown[cb]]
    Path(key_file).write_text(json.dumps(key, indent=1))


def in_fresh_processes(fn, jobs) -> list:
    """Codebases reuse module names, so every job gets its own process."""
    with ProcessPoolExecutor(WORKERS, mp.get_context("spawn"), max_tasks_per_child=1) as ex:
        return list(ex.map(fn, jobs))


@lru_cache(maxsize=1)
def load_pipeline(folder: str):
    sys.path.insert(0, folder)
    from pipeline import pipeline

    return lambda Xtr, ytr, Xte, yte, seed: float(
        pipeline(Xtr.copy(), ytr.copy(), Xte.copy(), yte.copy(), seed))


def sound_pool(job) -> list[float]:
    folder, dataset = job
    pipe, task = load_pipeline(folder), load_task(dataset)
    return [pipe(*task, s) for s in range(POOL)]


def damaged(dataset, name, faults_file, seed):
    """The dataset's files, damaged by the named fault, or sound when there is none."""
    task = load_task(dataset)
    if not name:
        return task
    return extra_bugs(faults_file)[name](*(a.copy() for a in task), np.random.RandomState(seed))


def build_case(job) -> dict:
    """A case is a claim, a first run that misses it, and the runs each baseline would buy.

    A planted fault is the true cause only if it moves the average score by a real amount. That is
    settled on seeds no method sees. Cases where it does not are dropped for every method.
    """
    root, cb, dataset, kind, version, fault, faults_file, master, pool = job
    _, false_claim, _, truth = KINDS[kind]
    name = f"{cb}/{dataset}/{kind}/{version}{'/' + fault if fault else ''}"
    row = dict(id=name, codebase=cb, dataset=dataset, kind=kind, version=version, fault=fault,
               truth=truth)
    rng = np.random.RandomState(case_seed(master, name))
    pool = np.array(pool)
    pipe, task = load_pipeline(str(Path(root) / cb / version)), load_task(dataset)
    untouched = version == "sound" and not fault
    fault_seed = int(rng.randint(2**31 - 1))
    files = damaged(dataset, fault, faults_file, fault_seed)
    if not untouched:
        row["effect"] = float(np.mean([pipe(*files, s) for s in EFFECT_SEEDS]) - pool.mean())
        if not false_claim and abs(row["effect"]) <= tolerance(pool.std(ddof=1)):
            return row | {"no_effect": True}
    for _ in range(60 if untouched else 8):
        pick = rng.permutation(POOL)
        honest = pool[pick[:CLAIM_SEEDS]]
        claim, sd = float(honest.mean()), float(honest.std(ddof=1))
        if false_claim:
            inflation = rng.uniform(3, 10) * max(sd, 0.004)
            if claim + inflation > 1:
                continue
            claim += inflation
        first = pool[pick[-1]] if untouched else pipe(*files, 1000 + int(rng.randint(10**6)))
        if abs(first - claim) > tolerance(sd):
            break
    else:
        return row | {"no_miss": True}
    draw = lambda: 1000 + int(rng.randint(10**6))  # noqa: E731
    rerun_seeds = [draw() for _ in range(RERUNS)]
    results = {a: [run_check(a, files, pipe, draw()) for _ in range(MAX_REPS[a])]
               for a in ACTIONS if a != "RERUN"}
    results["RERUN"] = [pipe(*files, s) for s in rerun_seeds]
    return row | dict(
        claim=claim, claim_sd=sd, first=float(first), rerun_seeds=rerun_seeds, results=results,
        fault_seed=fault_seed, chance=float(np.bincount(files[3]).max() / len(files[3])),
        scorer_wrong=False, data_failed=audit(*files, (len(task[1]), len(task[3])))["failed"])


def usable(rows: list[dict]) -> list[dict]:
    return [r for r in rows if "no_miss" not in r and "no_effect" not in r]


def build(root, out, datasets, per_codebase, faults_file, master) -> None:
    names = [cb.name for cb in codebases(root)]
    # Rotate the datasets, so that each codebase meets a different few.
    pairs = [(cb, datasets[(i * per_codebase + j) % len(datasets)])
             for i, cb in enumerate(names) for j in range(per_codebase)]
    pools = in_fresh_processes(sound_pool, [(str(Path(root) / cb / "sound"), d) for cb, d in pairs])
    faults = list(extra_bugs(faults_file))
    jobs = []
    for i, ((cb, d), pool) in enumerate(zip(pairs, pools)):
        for kind, (versions, _, damage, _) in KINDS.items():
            for v in versions:
                fault = faults[i % len(faults)] if damage else ""
                jobs.append((root, cb, d, kind, v, fault, faults_file, master, pool))
    rows = in_fresh_processes(build_case, jobs)
    Path(out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    lucky, weak = (sum(k in r for r in rows) for k in ("no_miss", "no_effect"))
    print(f"{len(usable(rows))} cases -> {out}; dropped: {lucky} never missed, {weak} weak faults")


def repaired_runs(job) -> dict:
    """Rerun one case with a reader's repairs applied, on the same files and seeds."""
    root, row, findings, faults_file = job
    files = damaged(row["dataset"], row["fault"], faults_file, row["fault_seed"])
    with tempfile.TemporaryDirectory() as tmp:
        rejected = repair(Path(root) / row["codebase"] / row["version"], findings, f"{tmp}/fixed")
        try:
            pipe = load_pipeline(f"{tmp}/fixed")
            runs = [pipe(*files, s) for s in row["rerun_seeds"]]
            return {"runs": runs, "rejected": len(rejected)}
        except Exception as e:  # a reader's repair may break the code in any way
            return {"runs": None, "rejected": len(rejected), "error": repr(e)[:200]}


def judge(root, cases, key_file, answers, out, faults_file) -> None:
    """`answers` is a folder with reader1.json ... mapping folder names to findings."""
    key = json.loads(Path(key_file).read_text())
    said = {}
    for r in sorted({k.split("/")[0] for k in key}):
        given = json.loads((Path(answers) / f"{r}.json").read_text())
        for k, (cb, version) in key.items():
            if k.startswith(r + "/"):
                said[cb, version] = given[k.split("/")[1]]
    rows = [json.loads(x) for x in Path(cases).read_text().splitlines()]
    rows = usable(rows)
    need = [r for r in rows if said[r["codebase"], r["version"]]]
    redone = in_fresh_processes(
        repaired_runs, [(root, r, said[r["codebase"], r["version"]], faults_file) for r in need])
    fixed = {r["id"]: x for r, x in zip(need, redone)}
    for r in rows:
        noise = (r["claim"], r["claim_sd"], CLAIM_SEEDS)
        r["findings"] = len(said[r["codebase"], r["version"]])
        r["repair"] = fixed.get(r["id"])
        ran = r["repair"] and r["repair"]["runs"]
        r["verdict"] = decide(agrees(r["results"]["RERUN"], *noise),
                              agrees(ran, *noise) if ran else None, r["data_failed"])
    Path(out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} verdicts -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("step", choices=("pack", "cases", "judge"))
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--faults", help="module with BLIND_BUGS that damage the data files")
    ap.add_argument("--final", action="store_true", help="use the reserved datasets")
    ap.add_argument("--per-codebase", type=int, default=2, help="datasets per codebase")
    ap.add_argument("--master", type=int, default=1)
    a = ap.parse_args()
    if a.step == "pack":
        pack(*a.paths, a.master)
    elif a.step == "cases":
        build(*a.paths, FINAL_DATASETS if a.final else DATASETS, a.per_codebase, a.faults, a.master)
    else:
        judge(*a.paths, a.faults)


if __name__ == "__main__":
    main()
