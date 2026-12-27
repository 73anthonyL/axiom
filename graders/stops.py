"""Which tasks of lm-evaluation-harness cut right answers off with their own stop strings?

    python graders/stops.py designs HARNESS ROWS OUT.json       one task per design, ~100 questions
    python graders/stops.py full HARNESS ROWS OUT.json TASK...  all questions, graded by the harness

A design is a folder, its stop strings, its template for the right answer and its dataset. `designs`
only compares texts, so it also covers graders that need packages which are not installed. `full`
downloads the whole split and counts the questions that a perfect reply loses because of the stops.
Write TASK:FIELD if the right answers are in a field of the data that only the task's own grader
reads, as in drop:answers.

Run it with a Python that has lm_eval. The harness's code runs in the sandbox, without network.
"""

from __future__ import annotations

import json
import logging
import sys
import tempfile
from collections import Counter
from pathlib import Path
from unittest.mock import MagicMock

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.append(str(SRC))
from axiom import rows, sandbox  # noqa: E402

# Never part of an answer.
MARKERS = {"</s>", "<|im_end|>", "<|eot_id|>", "<|endoftext|>", "<|eot|>", "<|end|>",
           "<|im_start|>", "<eos>", "<|end_of_text|>", "<end_of_turn>", "[INST]", "**"}
SCORERS = ("fugashi", "sacrebleu", "bert_score", "rouge_score", "rouge_score.rouge_scorer",
           "rouge_score.scoring", "nltk", "evaluate", "emoji", "neologdn", "iso639")


def designs(harness: Path) -> list[dict]:
    """One task for each design, from the YAML files alone."""
    from lm_eval.tasks._yaml_loader import load_yaml
    folder, found = harness / "lm_eval" / "tasks", {}
    for file in sorted(folder.rglob("*.yaml")):
        config = load_yaml(file, resolve_func=False)
        inner = config.get("task") if isinstance(config.get("task"), list) else []
        for c in [config, *(x for x in inner if isinstance(x, dict))]:
            if c.get("output_type") != "generate_until" or not isinstance(c.get("task"), str):
                continue
            stops = (c.get("generation_kwargs") or {}).get("until") or []
            stops = [stops] if isinstance(stops, str) else [str(s) for s in stops]
            real = [s for s in stops if s.strip() not in MARKERS]
            if stops and not real:
                continue
            key = (file.relative_to(folder).parts[0], tuple(real), str(c.get("doc_to_target")),
                   str(c.get("dataset_path")))
            one = found.setdefault(key, {"name": c["task"], "family": key[0], "setups": 0})
            one["setups"] += 1
    return list(found.values())


def lost(answer: str, stops: list[str]) -> bool:
    """A stop string inside the answer. Marks and a closing tag at its very end do not matter."""
    from axiom.graders import cut
    answer = answer.strip()
    rest = answer[len(cut(answer, stops)):].strip()
    return rest not in stops and bool(rest.strip(" .,;"))


def compare(harness, name: str) -> dict:
    """Texts only: questions whose every accepted answer contains a stop string."""
    asked, hit, example = 0, 0, ""
    for b in harness.benches(name, 10**6):
        there = [q for q in b.questions if q.right and q.right[0].strip()]
        bad = [q for q in there if all(lost(r, b.stops) for r in q.right)]
        asked, hit = asked + len(there), hit + len(bad)
        example = example or (bad[0].right[0][:200] if bad else "")
    return {"name": name, "questions": asked, "lost": hit, "example": example}


def grade(harness, name: str, field: str) -> dict:
    """The harness grades the whole answer and what the stops leave of it."""
    from axiom.graders import Marks, cut, full_marks
    b, = harness.benches(name, 10**6)
    if field:
        for q, doc in zip(b.questions, harness.load(name).eval_docs, strict=True):
            q.right = [", ".join(a) if isinstance(a, list | tuple) else str(a)
                       for a in doc[field]]
    risk = [i for i, q in enumerate(b.questions)
            if q.right and all(cut(r.strip(), b.stops) != r.strip() for r in q.right)]
    best: dict = {}
    for k in range(max((len(b.questions[i].right) for i in risk), default=0)):
        ids = [i for i in risk if len(b.questions[i].right) > k]
        for how, form in (("whole", str), ("cut", lambda r: cut(r, b.stops))):
            marks = Marks(b, {i: b.between + form(b.questions[i].right[k].strip()) for i in ids})
            for column, given in marks.columns.items():
                for i, mark in given.items():
                    old = best.setdefault(column, {}).setdefault(how, {})
                    old[i] = max(old.get(i, 0), mark)
    out = {"name": name, "stops": [s for s in b.stops if s.strip() not in MARKERS],
           "questions": len(b.questions), "lost": {}, "examples": []}
    for column, m in best.items():
        top = full_marks(b, column, list(m["whole"].values()))
        if top is None:
            continue
        gone = [i for i, v in m["whole"].items() if v >= top and m["cut"].get(i, 0) < top]
        out["lost"][column] = len(gone)
        out["examples"] = out["examples"] or [b.questions[i].right[0][:100] for i in gone[:5]]
    return out


def inside(job: dict) -> None:
    logging.disable(logging.CRITICAL)
    sys.path.insert(0, job["harness"])
    if job["step"] == "list":
        print("@" + json.dumps(designs(Path(job["harness"]))))
        return
    import datasets
    datasets.disable_progress_bars()
    if job["step"] == "compare":  # nothing is scored, so a scorer that is missing does not matter
        for package in SCORERS:
            try:
                __import__(package)
            except ImportError:
                sys.modules[package] = MagicMock()
        sys.modules["evaluate"].load = lambda *_, **__: MagicMock()
    from axiom.lmeval import Harness
    real, seen = rows.local(Path(job["rows"])), []

    def load(path, name=None, *_, **options):
        seen.append([path, name or options.get("data_dir")])
        return real(path, name, **options)
    datasets.load_dataset, harness = load, Harness()
    for task in job["tasks"]:
        name, _, field = task.partition(":")
        seen.clear()
        try:
            if job["step"] == "where":
                cfg = harness.load(name).config
                line = {"name": name, "data": seen[-1],
                        "split": (cfg.test_split or cfg.validation_split).split("[")[0]}
            else:
                line = compare(harness, name) if job["step"] == "compare" else grade(
                    harness, name, field)
        except (Exception, SystemExit) as e:
            line = {"name": name, "skipped": f"{type(e).__name__}: {e}"[:200]}
        print("@" + json.dumps(line), flush=True)


def boxed(**job) -> list:
    here = Path(__file__).resolve()
    readable = [SRC, here.parent, job["harness"], *([job["rows"]] if "rows" in job else [])]
    with tempfile.TemporaryDirectory() as tmp:
        done = sandbox.run([sys.executable, str(here), "--inside", json.dumps(job)], readable, tmp,
                           900)
    lines = [json.loads(x[1:]) for x in done.stdout.splitlines() if x.startswith("@")]
    if not lines:
        raise SystemExit(f"the harness did not start: {done.stderr[-600:]}")
    return lines


def whole_split(cache: Path, to: Path, line: dict) -> None:
    """All rows of the split, from the Parquet files that Hugging Face makes of every dataset."""
    import pyarrow.parquet as pq
    (path, name), split = line["data"], line["split"]
    saved = json.loads(rows.where(cache, path, name).read_text())
    with rows.opened(f"https://huggingface.co/api/datasets/{path}/parquet", 60) as answer:
        files = json.load(answer)
    config = saved["splits"][split].get("config") or name or "default"
    config = config if config in files else next(iter(files))
    out = []
    for url in files[config][split]:
        with tempfile.NamedTemporaryFile(suffix=".parquet") as f, rows.opened(url, 60) as answer:
            f.write(answer.read())
            f.flush()
            out += pq.read_table(f.name).to_pylist()
    saved["splits"][split]["rows"] = json.loads(json.dumps(out, default=str))
    rows.where(to, path, name).write_text(json.dumps(saved))


def main(step: str, source: str, saved: str, out: str, *tasks: str) -> None:
    from axiom.survey import survey
    harness, cache = str(Path(source).resolve()), Path(saved).resolve()
    if step == "designs":
        found = boxed(step="list", harness=harness)[0]
        by_name, names = {}, [d["name"] for d in found]
        for first in (True, False):
            for line in boxed(step="compare", harness=harness, rows=str(cache), tasks=names):
                by_name[line["name"]] = line
            names = [n for n in names if rows.MISSING in by_name[n].get("skipped", "")]
            if names and first:
                survey(names, harness, cache, workers=1, say=print, check=False)
        result = [d | by_name.get(d["name"], {"skipped": "stopped"}) for d in found]
        read = [d for d in result if "skipped" not in d]
        print(f"{len(read)} of {len(result)} designs read, "
              f"{sum(d['questions'] for d in read)} questions, "
              f"{len({d['family'] for d in read})} folders")
        for d in read:
            if d["lost"]:
                print(f"{d['name']}: {d['lost']} of {d['questions']}, {d['example'][:80]!r}")
        print(Counter(d["skipped"].split(":")[0] for d in result if "skipped" in d).most_common())
    else:
        survey([t.partition(":")[0] for t in tasks], harness, cache, workers=1, say=print,
               check=False)
        with tempfile.TemporaryDirectory() as tmp:
            whole = Path(tmp).resolve()
            for line in boxed(step="where", harness=harness, rows=str(cache), tasks=tasks):
                whole_split(cache, whole, line)
            result = boxed(step="grade", harness=harness, rows=str(whole), tasks=tasks)
        for d in result:
            print(d if "skipped" in d else f"{d['name']}: {d['lost']} of {d['questions']}, "
                  f"stops {d['stops']}, {d['examples'][:2]}")
    Path(out).write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--inside"]:
        inside(json.loads(sys.argv[2]))
    elif len(sys.argv) < 5 or sys.argv[1] not in ("designs", "full"):
        raise SystemExit(__doc__)
    else:
        main(*sys.argv[1:])
