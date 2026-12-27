"""Test the graders of lm-evaluation-harness (EleutherAI) without running a model.

    axiom-graders gsm8k boolq "bigbench_*"
    axiom-graders --harness path/to/checkout --json out.json mmlu_pro

Three steps. The benchmark code runs in the sandbox, first to learn which datasets it needs and then
to be tested. Between the two, axiom downloads a few rows of each dataset (data only, no code) from
Hugging Face. Nothing else touches the network, and no language model is called.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import re
import signal
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from axiom import sandbox
from axiom.graders import ENOUGH, SHOWN, Bench, Question, Report, inspect

HUB = "https://datasets-server.huggingface.co"
DEFAULT_LIMIT = 256   # new tokens, when a task sets no limit (HF, vLLM and API backends)
PAGE = 40             # rows from the start, the middle and the end of each split
SECONDS = 60          # of computing for one task
REPLIES = 25          # about how many replies are graded per question
ANSWER_FIELD = re.compile(r"(^|_)(answers?|targets?|alias(es)?|golds?|references?)$", re.I)
FLAG_FIELD = re.compile(r"(scores?|labels?|correct)$", re.I)
SOLUTION_FIELD = re.compile(r"^(solution|rationale|cot|reasoning|worked_solution)$", re.I)


# ---------------------------------------------------------------- outside the box: rows

def ask_hub(path: str, tries: int = 5, **query) -> dict:
    url = f"{HUB}/{path}?{urllib.parse.urlencode(query)}"
    for n in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or n == tries - 1:
                raise
            time.sleep(float(e.headers.get("Retry-After") or 0) or 2 ** (n + 1))
        except (urllib.error.URLError, TimeoutError):
            if n == tries - 1:
                raise
            time.sleep(2 ** n)
    raise AssertionError


def where(cache: Path, path: str, name: str | None) -> Path:
    key = hashlib.sha256(json.dumps([path, name]).encode()).hexdigest()[:20]
    return cache / f"{key}.json"


def fetch(cache: Path, path: str, name: str | None, wanted: set[str]) -> None:
    """Save up to 3 * PAGE rows of each wanted split, or the reason why that was not possible."""
    file = where(cache, path, name)
    got = json.loads(file.read_text()) if file.exists() else {"path": path, "name": name}
    if "error" in got or wanted and wanted <= set(got.get("splits", {})):
        return
    have = got.setdefault("splits", {})
    try:
        listed = ask_hub("splits", dataset=path, **({"config": name} if name else {}))["splits"]
        configs = list(dict.fromkeys(s["config"] for s in listed))
        config = name or ("default" if "default" in configs else configs[0])
        there = [s["split"] for s in listed if s["config"] == config]
        for s in [s for s in there if s not in have and (s in wanted or not wanted & set(there))]:
            def rows(offset, split=s):
                return ask_hub("rows", dataset=path, config=config, split=split, offset=offset,
                               length=PAGE)
            page = rows(0)
            total = page["num_rows_total"]
            got_rows = page["rows"]
            if total > PAGE:
                middle = max(PAGE, total // 2 - PAGE // 2)
                got_rows += rows(middle)["rows"]
                if total > middle + PAGE:
                    got_rows += rows(max(middle + PAGE, total - PAGE))["rows"]
            have[s] = {"total": total, "rows": [r["row"] for r in got_rows],
                       "features": {f["name"]: f["type"] for f in page["features"]}}
        # A wanted split that does not exist stays recorded as empty, so nobody asks for it twice.
        have.update({s: None for s in wanted - set(have)})
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError) as e:
        got["error"] = f"no rows from Hugging Face: {e}"
    file.write_text(json.dumps(got))


# ---------------------------------------------------------------- inside the box: the harness

class Wanted(Exception):
    """Raised in place of a download, to learn what the task asked for."""


class TooSlow(BaseException):
    """Not an Exception, so that no grader catches it."""


def with_time_limit(seconds: int, work):
    """Counts computing time, because many graders set and clear the usual alarm themselves."""
    def stop(*_):
        raise TooSlow(f"took more than {seconds} seconds")
    signal.signal(signal.SIGPROF, stop)
    signal.setitimer(signal.ITIMER_PROF, seconds)
    try:
        return work()
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)


def affordable(bench: Bench) -> int:
    """How many questions fit in half of the time. Some graders do algebra for every reply."""
    began, tries = time.process_time(), min(4, len(bench.questions))
    for i in range(tries):
        try:
            bench.grade(i, 0 if bench.choosing else (bench.questions[i].right or [""])[0])
        except Exception:  # the checks report it
            pass
    each = (time.process_time() - began) / max(1, tries)
    return max(ENOUGH, int(SECONDS / 2 / REPLIES / max(each, 1e-6)))


def leaves(loaded) -> list:
    """The tasks in whatever shape this version of the harness returns them."""
    if isinstance(loaded, dict):
        inner = loaded.get("tasks") if set(loaded) >= {"tasks", "groups"} else None
        return [t for v in (inner if inner is not None else loaded).values() for t in leaves(v)]
    return list(loaded) if isinstance(loaded, (list, tuple)) else [loaded]


def load(manager, name: str):
    how = getattr(manager, "load", None) or manager.load_task_or_group
    found = leaves(how([name]) if how.__name__ == "load" else how(name))
    return next(t for t in found if hasattr(t, "doc_to_text"))


def splits_of(task) -> list[str]:
    cfg = getattr(task, "config", None)
    names = [getattr(cfg, f"{s}_split", None) for s in ("training", "validation", "test",
                                                         "fewshot")]
    return [str(n) for n in names if n]


def local(cache: Path):
    """Stands in for datasets.load_dataset and returns the saved rows, from disk like the original,
    so that `map` remembers its results between two calls."""
    import datasets

    def load_dataset(path, name=None, *_, split=None, **options):
        if options.get("data_files") or options.get("data_dir"):
            raise ValueError("the task reads files that are not Hugging Face rows")
        saved = json.loads(where(cache, path, name).read_text())
        if "error" in saved:
            raise ValueError(saved["error"])
        out = datasets.DatasetDict()
        for s, d in saved["splits"].items():
            if d is None:
                continue
            try:
                kinds = datasets.Features.from_dict(d["features"])
                out[s] = datasets.Dataset.from_list(d["rows"], features=kinds)
            except Exception:  # images and dates do not survive the trip as JSON
                out[s] = datasets.Dataset.from_list(d["rows"])
        folder = tempfile.mkdtemp(prefix="rows")
        out.save_to_disk(folder)
        out = datasets.load_from_disk(folder)
        return out[split] if split else out
    return load_dataset


def lists(value) -> list[list[str]]:
    """Every list of texts inside a value."""
    if isinstance(value, dict):
        return [x for v in value.values() for x in lists(v)]
    if isinstance(value, (list, tuple)):
        if value and all(isinstance(v, str) for v in value):
            return [list(value)]
        return [x for v in value for x in lists(v)]
    return []


def also_right(doc: dict, right: list[str]) -> list[str]:
    """A list in a field for answers that holds the task's own right answer and more."""
    for key, value in doc.items():
        for found in lists(value) if ANSWER_FIELD.search(key) else []:
            if len(found) > 1 and right and right[0].strip() in {f.strip() for f in found}:
                return found
    return []


def also_right_choices(doc: dict, choices: list[str], gold: list[int]) -> list[str]:
    """Choices that a list of 0 and 1 in the data marks as right."""
    flat = {**doc, **{f"{k}.{j}": w for k, v in doc.items() if isinstance(v, dict)
                      for j, w in v.items()}}
    for key, value in flat.items():
        if (FLAG_FIELD.search(key) and isinstance(value, list) and len(value) == len(choices)
                and set(value) <= {0, 1} and gold and all(value[g] for g in gold)):
            return [str(c) for c, v in zip(choices, value) if v]
    return []


def bench(task, name: str, most: int) -> Bench:
    """One task of the harness, as the checks want to see it."""
    cfg, choosing = task.config, task.OUTPUT_TYPE == "multiple_choice"
    many_contexts = bool(getattr(task, "multiple_input", 0))
    repeats, shots = cfg.repeats or 1, cfg.num_fewshot or 0
    docs = [d for _, d in zip(range(most), task.eval_docs)]
    if not docs:
        raise ValueError("none of the downloaded rows belongs to this task")
    if hasattr(task, "set_fewshot_seed"):
        task.set_fewshot_seed(1234)

    def right_of(doc) -> list:
        t = task.doc_to_text(doc) if choosing and many_contexts else task.doc_to_target(doc)
        if not choosing:
            if cfg.doc_to_choice is not None and isinstance(t, int):
                t = task.doc_to_choice(doc)[t]
            return [str(x) for x in t] if isinstance(t, (list, tuple)) else [str(t)]
        options = task.doc_to_choice(doc)
        return [options.index(x) if x in options else x if isinstance(x, int) else -1
                for x in (t if isinstance(t, (list, tuple)) else [t])]

    questions, requests = [], []
    for i, doc in enumerate(docs):
        context = task.fewshot_context(doc, shots)
        made = task.construct_requests(doc, context, metadata=(name, i, repeats))
        requests.append(made if isinstance(made, list) else [made])
        prompt, right = context if isinstance(context, str) else "\n".join(context), right_of(doc)
        if choosing:
            options = [str(c) for c in task.doc_to_choice(doc)]
            questions.append(Question(prompt, choices=options, gold=right,
                                      also_right=also_right_choices(doc, options, right),
                                      pieces=[r.args[:2] for r in requests[-1]]))
        else:
            questions.append(Question(prompt, right, also_right(doc, right)))
    totals = task.aggregation()

    def grade(i, reply) -> dict[str, float]:
        for k, r in enumerate(requests[i]):
            r.resps, r.filtered_resps = [reply] * repeats, {}
            if choosing:  # the second half, if there is one, holds the answers without the question
                size = len(questions[i].choices)
                r.resps = [(-1.0 if k >= size else -0.01 if k == reply else -900.0 - k, k == reply)]
        for f in task._filters:
            f.apply(requests[i])
        marks = {}
        for key in requests[i][0].filtered_resps:
            got = task.process_results(docs[i], [r.filtered_resps[key] for r in requests[i]])
            for metric, value in got.items():
                if not isinstance(value, (bool, int, float)):
                    try:
                        value = value.item() if hasattr(value, "item") else totals[metric]([value])
                    except Exception:  # some totals need more than one question
                        continue
                if isinstance(value, (bool, int, float)):
                    marks[metric if key == "none" else f"{metric} ({key})"] = value
        return marks

    drawn, shown = examples(task, docs[:SHOWN], shots or 2) if not many_contexts else ([], [])
    options = {} if choosing else cfg.generation_kwargs or {}
    stops = options.get("until") or []
    keys = [f.name for f in task._filters]
    return Bench(
        name, questions, grade, choosing, own_grader=callable(cfg.process_results),
        better={m if k == "none" else f"{m} ({k})": bool(v)
                for m, v in task.higher_is_better().items() if v is not None for k in keys},
        stops=[stops] if isinstance(stops, str) else list(stops), between=cfg.target_delimiter,
        limit=0 if choosing else int(next((v for k, v in options.items() if v and k in (
            "max_gen_toks", "max_new_tokens", "max_tokens", "max_completion_tokens")),
            DEFAULT_LIMIT)),
        examples=drawn, shown=shown,
        solutions=[v for d in docs for k, v in d.items()
                   if SOLUTION_FIELD.match(k) and isinstance(v, str)],
        reload=lambda: [right_of(d) for _, d in zip(range(most), task.eval_docs)])


def examples(task, docs: list, shots: int) -> tuple[list[tuple[str, str]], list[str]]:
    """The examples that the task draws, and prompts that should show them."""
    sampler, own = getattr(task, "sampler", None), getattr(task, "fewshot_cfg", None)
    if sampler is None:
        return [], []
    drawn, draw = [], sampler.sample

    def sample(*a, **k):
        got = list(draw(*a, **k))
        drawn.extend(got)
        return got
    sampler.sample = sample
    try:
        shown = [task.fewshot_context(d, shots) for d in docs]
    except Exception:  # many tasks have no examples to give
        return [], []
    finally:
        sampler.sample = draw

    def pair(d) -> tuple[str, str]:
        q = task.doc_to_text(d, *([own.doc_to_text] if own else []))
        a = task.doc_to_target(d, *([own.doc_to_target] if own else []))
        how = own.doc_to_choice if own and own.doc_to_choice else task.config.doc_to_choice
        if how is not None and isinstance(a, int):
            a = task.doc_to_choice(d, *([how] if own else []))[a]
        return str(q), str(a[0] if isinstance(a, list) and a else a)
    different = {json.dumps(d, sort_keys=True, default=str): d for d in drawn}
    return [pair(d) for d in different.values()], [str(s) for s in shown]


def inside(job: dict) -> None:
    """Runs in the box. Prints one line of JSON for each task."""
    if job["harness"]:
        sys.path.insert(0, job["harness"])
    import logging
    import warnings
    warnings.filterwarnings("ignore")
    logging.disable(logging.CRITICAL)
    import datasets
    datasets.disable_progress_bars()
    from lm_eval.tasks import TaskManager
    manager = TaskManager()
    names = manager.all_subtasks if hasattr(manager, "all_subtasks") else manager.all_tasks
    if job["step"] == "names":
        print("@" + json.dumps(list(names)), flush=True)
        return
    asked = []

    def record(path, name=None, *_, **options):
        frame, splits = sys._getframe(1), []
        while frame and not splits:
            splits, frame = splits_of(frame.f_locals.get("self")), frame.f_back
        if not (options.get("data_files") or options.get("data_dir")):
            asked.append([path, name, splits])
        raise Wanted
    datasets.load_dataset = record if job["step"] == "plan" else local(Path(job["cache"]))

    def judge(name):
        task = load(manager, name)
        if task.OUTPUT_TYPE not in ("multiple_choice", "generate_until"):
            return Report(name, skipped=f"{task.OUTPUT_TYPE} has no right answer")
        if getattr(task.config, "unsafe_code", False):
            return Report(name, skipped="runs the model's code")
        made = bench(task, name, job["most"])
        made.questions = made.questions[:affordable(made)]
        return inspect(made)
    for name in job["tasks"]:
        asked.clear()
        began = time.time()
        try:
            if job["step"] == "plan":
                try:
                    with_time_limit(SECONDS, lambda n=name: load(manager, n))
                except Wanted:
                    pass
                line = {"name": name, "wants": asked}
            else:
                line = dataclasses.asdict(with_time_limit(SECONDS, lambda n=name: judge(n)))
        except (Exception, SystemExit, TooSlow) as e:
            line = {"name": name, "wants": asked, "skipped": f"{type(e).__name__}: {e}"[:300]}
        line["seconds"] = round(time.time() - began, 2)
        print("@" + json.dumps(line, default=str), flush=True)


# ---------------------------------------------------------------- the three steps

def boxed(job: dict, readable: list, timeout: float) -> list:
    """Run one step in the sandbox and return its lines."""
    source = str(Path(__file__).parents[1])
    code = ("import sys, json; sys.dont_write_bytecode = True; sys.path.append(sys.argv[1]); "
            "from axiom.lmeval import inside; inside(json.loads(sys.argv[2]))")
    with tempfile.TemporaryDirectory() as tmp:
        done = sandbox.run([sys.executable, "-c", code, source, json.dumps(job)],
                           [source, *readable], tmp, timeout)
    lines = [json.loads(x[1:]) for x in done.stdout.splitlines() if x.startswith("@")]
    if not lines:
        raise RuntimeError(f"the harness did not start: {done.stderr.strip()[-600:]}")
    return lines


def survey(patterns: list[str], harness: str | None, cache: Path, most: int = 100, workers: int = 2,
           batch: int = 150, say=lambda text: None) -> list[dict]:
    """Test every task whose name matches one of the patterns."""
    import fnmatch
    cache.mkdir(parents=True, exist_ok=True)
    readable = [cache, *([harness] if harness else [])]
    base = {"harness": harness, "cache": str(cache), "most": most}
    names = list(patterns)
    if any(c in p for p in patterns for c in "*?["):
        there = boxed(base | {"step": "names"}, readable, 300)[0]
        names = [n for n in there if any(fnmatch.fnmatch(n, p) for p in patterns)]

    def spread(step, todo):
        parts = [todo[i:i + batch] for i in range(0, len(todo), batch)]
        with ThreadPoolExecutor(workers) as pool:
            work = [pool.submit(boxed, base | {"step": step, "tasks": p}, readable,
                                300 + 5 * len(p)) for p in parts]
            return [line for w in work for line in w.result()]
    say(f"{len(names)} tasks")
    plan = spread("plan", names)
    sources: dict[tuple, set[str]] = {}
    for x in plan:
        for path, name, splits in x["wants"]:
            sources.setdefault((path, name), set()).update(splits)
    say(f"{len(sources)} datasets")
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda s: fetch(cache, *s, sources[s]), sorted(sources, key=str)))
    return spread("check", names)


def text(reports: list[dict]) -> str:
    out = []
    for r in reports:
        if r.get("skipped"):
            out.append(f"{r['name']}: not tested, {r['skipped']}")
            continue
        found = r["complaints"]
        out.append(f"{r['name']}: {r['questions']} questions, "
                   + (f"{len(found)} complaint{'s' * (len(found) != 1)}" if found else "fine")
                   + ("" if r["graded"] else " (no answer format reached full marks, so the grader "
                      "itself is untested)"))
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
    ap.add_argument("tasks", nargs="+", help="task names, * allowed")
    ap.add_argument("--harness", help="a checkout to test, instead of the installed lm_eval")
    ap.add_argument("--rows", type=Path, default=Path.home() / ".cache/axiom/rows",
                    help="where downloaded rows are kept")
    ap.add_argument("--questions", type=int, default=100, help="most questions per task")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--json", type=Path, help="write the full result to this file")
    a = ap.parse_args(argv)
    try:
        sandbox.check()
        found = survey(a.tasks, a.harness and str(Path(a.harness).resolve()), a.rows, a.questions,
                       a.workers, say=lambda t: print(t, file=sys.stderr))
    except (sandbox.Unavailable, RuntimeError, OSError) as e:
        sys.exit(printable(f"axiom-graders: {e}"))
    if a.json:
        a.json.write_text(json.dumps(found, indent=1) + "\n")
    print(printable(text(found)))


if __name__ == "__main__":
    main()
