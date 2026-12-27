"""Test the graders of a benchmark framework without running a model.

    axiom-graders gsm8k boolq "bigbench_*"
    axiom-graders --framework lighteval "bigbench_hard:*"
    axiom-graders --source path/to/checkout --json out.json mmlu_pro
    axiom-graders --source . --changed origin/main --strict     # the tasks that a branch changes

Works with lm-evaluation-harness (EleutherAI) and lighteval (Hugging Face). The benchmark code runs
in the sandbox, first to learn which datasets it needs and then to be tested. Between the two, axiom
downloads a few rows of each dataset (data only, no code) from Hugging Face. Nothing else touches
the network, and no language model is called.
"""

from __future__ import annotations

import argparse
import dataclasses
import fnmatch
import importlib
import json
import os
import secrets
import signal
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from axiom import rows, sandbox
from axiom.graders import ENOUGH, Bench, Marks, Report, inspect

FRAMEWORKS = {"lm-eval": "axiom.lmeval", "lighteval": "axiom.light", "inspect": "axiom.insp"}
STARTED = "the harness has started"
SECONDS = 60          # of computing for one task
REPLIES = 25          # about how many replies are graded per question


# ---------------------------------------------------------------- inside the box

class Wanted(Exception):
    """Raised in place of a download, to learn what the task asked for."""


class TooSlow(BaseException):
    """Not an Exception, so that no grader catches it."""


def with_time_limit(seconds: int, work):
    """Counts computing time, because many graders set and clear the usual alarm themselves. After
    three times as long, a second clock stops graders that wait for other programs."""
    def stop(*_):
        raise TooSlow(f"took more than {seconds} seconds")
    signal.signal(signal.SIGPROF, stop)
    signal.setitimer(signal.ITIMER_PROF, seconds)
    clock = threading.Timer(3 * seconds, os.kill, (os.getpid(), signal.SIGPROF))
    clock.daemon = True
    clock.start()
    try:
        return work()
    finally:
        signal.signal(signal.SIGPROF, signal.SIG_IGN)  # one that comes late must not stop the rest
        clock.cancel()
        signal.setitimer(signal.ITIMER_PROF, 0)


def affordable(bench: Bench) -> int:
    """How many questions fit in half of the time. Some graders do algebra for every reply, and some
    take long to start."""
    def seconds(count: int) -> float:
        began, waited = time.process_time(), time.monotonic()
        Marks(bench, {i: 0 if bench.choosing else
                      f"The answer is {(bench.questions[i].right or [''])[0]}."
                      for i in range(count)})
        # The same two clocks as in the time limit.
        return max(time.process_time() - began, (time.monotonic() - waited) / 3)
    many = min(5, len(bench.questions))
    try:
        seconds(1)  # loads what the grader needs
        one = seconds(1)
        each = max((seconds(many) - one) / max(1, many - 1), 1e-6)
    except (ImportError, OSError, LookupError):  # the checks report it
        return len(bench.questions)
    fit = (SECONDS / 2 / REPLIES - max(0, one - each)) / each
    # Steps, so that two runs of a slow grader usually see the same questions.
    return next((n for n in (len(bench.questions), 50) if n <= fit), ENOUGH)


class Elsewhere:
    """Stands in for a metric that is code on Hugging Face, which is not downloaded. Loading a task
    may try it out, but grading with it says that the grader cannot be tested here."""
    grading = False

    def __init__(self, name):
        self.name = name

    def compute(self, *_, **__):
        if self.grading:
            raise ImportError(f"the metric {self.name} is code on Hugging Face")
        return {}, {}


def without_downloaded_metrics() -> None:
    import evaluate
    real = evaluate.load

    def load_metric(path, *a, **k):
        try:
            return real(path, *a, **k)
        except Exception:
            return Elsewhere(path)
    evaluate.load = load_metric


def merged(name: str, benches: list[Bench]) -> Report:
    """One report for a task, which can be graded in two ways: by likelihood and by reading."""
    whole = Report(name)
    for b in benches:
        b.questions = b.questions[:affordable(b)]
        r = inspect(b)
        seen = {(c.check, c.column) for c in whole.complaints}
        whole.complaints += [c for c in r.complaints if (c.check, c.column) not in seen]
        whole.questions = max(whole.questions, r.questions)
        whole.graded |= r.graded
        whole.untested = whole.untested or r.untested
        whole.skipped = r.skipped
    return whole


def inside(job: dict) -> None:
    """Runs in the box. Prints one line of JSON for each task."""
    if job["source"]:
        sys.path.insert(0, job["source"])
    import logging
    import warnings
    warnings.filterwarnings("ignore")
    logging.disable(logging.CRITICAL)
    import datasets
    datasets.disable_progress_bars()
    without_downloaded_metrics()
    framework, asked = importlib.import_module(FRAMEWORKS[job["framework"]]), []
    saved = rows.local(Path(job["cache"]))

    def record(path, name=None, *_, **options):
        frame, splits = sys._getframe(1), []
        while frame and not splits:
            splits, frame = framework.splits_of(frame.f_locals), frame.f_back
        # Another task of the same dataset may have saved it without the splits of this one.
        if set(splits) <= rows.known(Path(job["cache"]), path, name or options.get("data_dir"),
                                     set(splits)):
            try:
                return saved(path, name, **options)  # a task can need a second dataset
            except ValueError as e:
                if str(e) != rows.MISSING:
                    raise
        if not options.get("data_files"):  # a folder of a dataset is often one of its parts
            asked.append([path, name or options.get("data_dir"), splits])
        raise Wanted
    if job["step"] != "names":
        datasets.load_dataset = record if job["step"] == "plan" else saved
    harness = framework.Harness()
    print(STARTED, flush=True)
    if job["step"] in ("names", "files"):
        print("@" + json.dumps(getattr(harness, job["step"])()), flush=True)
        return

    def plan(name) -> dict:
        try:
            with_time_limit(SECONDS, lambda: harness.load(name))
        except Wanted:
            pass
        return {"name": name, "wants": asked}

    grouped = harness.groups() if hasattr(harness, "groups") else None
    groups = set(grouped.names()) if grouped else set()

    def check(name) -> dict:
        about = grouped.check(name) if name in groups else []
        try:
            line = check_task(name)
        except (Exception, SystemExit, TooSlow) as e:
            if not about:
                raise
            line = dataclasses.asdict(Report(name, untested=f"{type(e).__name__}: {e}"[:300]))
        return line | {"complaints": [dataclasses.asdict(c) for c in about] + line["complaints"]}

    def check_task(name) -> dict:
        def work():
            Elsewhere.grading = False
            benches = harness.benches(name, job["most"])
            Elsewhere.grading = True
            return merged(name, benches)
        try:
            return dataclasses.asdict(with_time_limit(SECONDS, work))
        except IndexError as e:  # the harness itself looks at the first question
            if "size 0" in str(e):
                raise rows.NoRows from e
            raise
    for name in job["tasks"]:
        asked.clear()
        began = time.time()
        try:
            line = plan(name) if job["step"] == "plan" else check(name)
        except (Exception, SystemExit, TooSlow) as e:
            line = {"name": name, "wants": asked, "skipped": f"{type(e).__name__}: {e}"[:300]}
        line["seconds"] = round(time.time() - began, 2)
        print("@" + json.dumps(line, default=str), flush=True)


# ---------------------------------------------------------------- the three steps

def boxed(job: dict, readable: list, timeout: float) -> list:
    """Run one step in the sandbox and return its lines."""
    source = str(Path(__file__).parents[1])
    # `uv run --with` and `uvx --with` keep the extra packages in a folder of their own.
    packages = [p for p in sys.path if Path(p).name == "site-packages" and Path(p).is_dir()]
    code = ("import sys, json; sys.dont_write_bytecode = True; sys.path.append(sys.argv[1]); "
            "from axiom.survey import inside; inside(json.loads(sys.argv[2]))")
    with tempfile.TemporaryDirectory() as tmp:
        done = sandbox.run([sys.executable, "-c", code, source, json.dumps(job)],
                           [source, *packages, *readable], tmp, timeout)
    lines = [json.loads(x[1:]) for x in done.stdout.splitlines() if x.startswith("@")]
    if not lines and STARTED not in done.stdout and "stopped after" not in done.stderr:
        raise RuntimeError(f"the harness did not start: {done.stderr.strip()[-600:]}")
    return lines


def survey(patterns: list[str], source: str | None, cache: Path, most: int = 100,
           workers: int = 2, batch: int = 50, framework: str = "lm-eval",
           say=lambda text: None, check: bool = True) -> list[dict]:
    """Test every task whose name matches one of the patterns, or only download their rows."""
    cache.mkdir(parents=True, exist_ok=True)
    cache, source = cache.resolve(), source and str(Path(source).resolve())
    readable = [cache, *([source] if source else [])]
    base = {"source": source, "cache": str(cache), "most": most, "framework": framework}
    names = list(patterns)
    if any(c in p for p in patterns for c in "*?["):
        there = boxed(base | {"step": "names"}, readable, 300)[0]
        names = [n for n in there if any(fnmatch.fnmatch(n, p) for p in patterns)]

    def spread(step, todo):
        parts = [todo[i:i + batch] for i in range(0, len(todo), batch)]
        with ThreadPoolExecutor(workers) as pool:
            work = [pool.submit(boxed, base | {"step": step, "tasks": p}, readable,
                                600 + 15 * len(p)) for p in parts]
            lines = [line for w in work for line in w.result()]
        done = {line["name"] for line in lines}
        lost = [[n for n in p if n not in done] for p in parts]
        # The first one that is lost stopped the others.
        lines += [{"name": p[0], "wants": [], "skipped": "the sandbox stopped at this task"}
                  for p in lost if p]
        rest = [n for p in lost for n in p[1:]]
        return lines + (spread(step, rest) if rest else [])
    say(f"{len(names)} tasks")
    plan = {line["name"]: line for line in spread("plan", names)}

    failed = {}

    def download(tasks, more=False):
        sources: dict[tuple, tuple[set, set]] = {}
        for task in tasks:
            for path, name, splits in plan[task]["wants"]:
                asked, wanted = sources.setdefault((path, name), (set(), set()))
                asked.update(splits[:1])
                wanted.update(splits)
        say(f"{len(sources)} datasets")
        with ThreadPoolExecutor(6) as pool:
            todo = sorted(sources, key=str)
            failed.update(zip(todo, pool.map(
                lambda s: rows.fetch(cache, *s, *sources[s], more), todo), strict=True))
    download(names)
    if not check:
        return list(plan.values())
    done = spread("check", names)
    for _ in range(3):  # the tasks that asked for another dataset after the first
        open_ = [line["name"] for line in done if rows.MISSING in line.get("skipped", "")]
        if not open_:
            break
        plan |= {line["name"]: line for line in spread("plan", open_)}
        download(open_)
        again = {line["name"]: line for line in spread("check", open_)}
        done = [again.get(line["name"], line) for line in done]
    none = {line["name"] for line in done if str(rows.NoRows()) in line.get("skipped", "")}
    if none:
        download(none, more=True)
        again = {line["name"]: line for line in spread("check", sorted(none))}
        done = [again.get(line["name"], line) for line in done]
    for line in done:
        why = next((failed[p, n] for p, n, _ in plan[line["name"]]["wants"] if failed.get((p, n))),
                   None)
        for key in ("skipped", "untested"):
            if why and rows.MISSING in line.get(key, ""):
                line[key] = f"{rows.MISSING}: {why}"[:300]
    return done


def changed(source: str, base: str, framework: str, most: int, say) -> dict[str, str]:
    """The tasks that a branch changes, with their files. A changed file that defines no task, such
    as a shared template, counts for all tasks in its folder and below."""
    root = Path(source).resolve()
    listed = subprocess.run(["git", "-C", str(root), "diff", "--name-only", "--diff-filter=d",
                             "--relative", f"{base}...HEAD"], capture_output=True, text=True)
    if listed.returncode:
        raise RuntimeError(f"git cannot compare with {base}: {listed.stderr.strip()[-300:]}")
    touched = {root / f for f in listed.stdout.splitlines()}
    job = {"source": str(root), "cache": "", "most": 0, "framework": framework, "step": "files"}
    files = {n: Path(f).resolve() for n, f in boxed(job, [root], 300)[0].items() if f}
    return chosen(files, touched, root, most, say)


def chosen(files: dict[str, Path], touched: set[Path], root: Path, most: int,
           say) -> dict[str, str]:
    own = [n for n, f in files.items() if f in touched]
    homes = {f.parent for f in files.values()}
    shared = {t.parent for t in touched - set(files.values())
              if t.suffix in (".py", ".yaml", ".yml", "") and t.parent in homes}
    near = [n for n, f in files.items() if n not in own and shared & set(f.parents)]
    names = sorted(own) + sorted(near)
    if len(names) > most:
        say(f"{len(names)} tasks changed, testing {most} of them")
        # evenly spread, so that no folder is left out
        names = [names[i * len(names) // most] for i in range(most)]
    return {n: str(files[n].relative_to(root)) if files[n].is_relative_to(root) else ""
            for n in names}


def annotations(reports: list[dict], files: dict[str, str]) -> str:
    """Complaints as GitHub shows them next to the changed file."""
    def safe(words: str) -> str:
        return words.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    out = []
    for r in reports:
        file = safe(files.get(r["name"], "")).replace(",", "%2C").replace(":", "%3A")
        for c in r.get("complaints") or []:
            says = f"{r['name']}: {c['says']}, {c['hit']} of {c['of']}"
            if c["example"]:
                says += f"\n{c['example']}"
            out.append(f"::{'error' if c['sure'] else 'warning'} "
                       + (f"file={file}," if file else "")
                       + f"title=axiom {c['check']}::{safe(says)}")
    return "\n".join(out)


def text(reports: list[dict]) -> str:
    out = []
    for r in reports:
        if r.get("skipped"):
            out.append(f"{r['name']}: not tested, {r['skipped']}")
            continue
        found = r["complaints"]
        out.append(f"{r['name']}: {r['questions']} questions, "
                   + (f"{len(found)} complaint{'s' * (len(found) != 1)}" if found else "fine")
                   + ("" if r["graded"] else " (the grader itself is untested: "
                      + (r["untested"] or "no answer format reached full marks") + ")"))
        for c in found:
            out.append(f"  {'!' if c['sure'] else '?'} {c['check']}: {c['says']}, {c['hit']} of "
                       f"{c['of']}" + (f" [{c['column']}]" if c["column"] else ""))
            if c["example"]:
                out.append(f"      {c['example']}")
    return "\n".join(out)


def main(argv=None) -> None:
    from axiom.cli import printable
    ap = argparse.ArgumentParser(prog="axiom-graders", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tasks", nargs="*", help="task names, * allowed")
    ap.add_argument("--changed", metavar="BASE",
                    help="test the tasks that the checkout in --source changes since this branch")
    ap.add_argument("--most", type=int, default=20, help="most tasks to test with --changed")
    ap.add_argument("--strict", action="store_true", help="exit with 1 after a firm complaint (!)")
    ap.add_argument("--github", action="store_true",
                    help="also print the complaints as annotations for GitHub Actions")
    ap.add_argument("--framework", choices=FRAMEWORKS, default="lm-eval")
    ap.add_argument("--source", help="a checkout to test, instead of the installed framework")
    ap.add_argument("--rows", type=Path, default=Path.home() / ".cache/axiom/rows",
                    help="where downloaded rows are kept")
    ap.add_argument("--questions", type=int, default=100, help="most questions per task")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--json", type=Path, help="write the full result to this file")
    a = ap.parse_args(argv)
    if a.changed and not a.source or not a.changed and not a.tasks:
        ap.error("name some tasks, or use --changed together with --source")
    try:
        sandbox.check()
        files = changed(a.source, a.changed, a.framework, a.most,
                        lambda t: print(t, file=sys.stderr)) if a.changed else {}
        tasks = [*a.tasks, *(n for n in files if n not in a.tasks)]
        if not tasks:
            print("no task changed")
            return
        found = survey(tasks, a.source, a.rows, a.questions, a.workers, framework=a.framework,
                       say=lambda t: print(t, file=sys.stderr))
    except (sandbox.Unavailable, RuntimeError, OSError) as e:
        sys.exit(printable(f"axiom-graders: {e}"))
    if a.json:
        a.json.write_text(json.dumps(found, indent=1) + "\n")
    if a.github:  # nothing that a task prints may pass for a command to GitHub
        key = secrets.token_hex(16)
        print(f"::stop-commands::{key}\n{printable(text(found))}\n::{key}::")
        print(printable(annotations(found, files)))
    else:
        print(printable(text(found)))
    if a.strict and any(c["sure"] for r in found for c in r.get("complaints") or []):
        sys.exit(1)


if __name__ == "__main__":
    main()
