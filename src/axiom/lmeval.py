"""How axiom-graders reads lm-evaluation-harness (EleutherAI). Runs inside the sandbox."""

from __future__ import annotations

import copy
import functools
import importlib.util
import json
import re
import sys
import types
from pathlib import Path

from axiom.graders import SHOWN, Bench, Question, Unlikely
from axiom.rows import NoRows

DEFAULT_LIMIT = 256   # new tokens, when a task sets no limit (HF, vLLM and API backends)
QUESTION_FIELD = re.compile(r"(^|_)questions?$", re.I)
ANSWER_FIELD = re.compile(r"(^|_)(answers?|targets?|alias(es)?|golds?|references?)$", re.I)
FLAG_FIELD = re.compile(r"(scores?|labels?|correct)$", re.I)
SOLUTION_FIELD = re.compile(r"^(solution|rationale|cot|reasoning|worked_solution)$", re.I)


class Harness:
    """The names of all tasks, and one task as a `Bench`."""

    def __init__(self):
        without_models()
        from lm_eval.tasks import TaskManager
        read_templates_once()
        compile_prompts_once()
        self.manager = TaskManager()

    def names(self) -> list[str]:
        m = self.manager
        return list(m.all_subtasks if hasattr(m, "all_subtasks") else m.all_tasks)

    def files(self) -> dict[str, str]:
        """The file that defines each task."""
        return {n: str(entry(self.manager, n)[1] or "") for n in self.names()}

    def groups(self):
        """The checks of groups, from the YAML files alone."""
        from axiom.groups import Groups
        return Groups({name: entry(self.manager, name) for name in self.manager.task_index})

    def load(self, name: str):
        """Loading a task downloads its dataset."""
        return load(self.manager, name)

    def benches(self, name: str, most: int) -> list[Bench]:
        task = self.load(name)
        if task.OUTPUT_TYPE not in ("multiple_choice", "generate_until"):
            raise NotImplementedError(f"{task.OUTPUT_TYPE} has no right answer")
        made = bench(task, name, most)
        if getattr(task.config, "unsafe_code", False):
            def runs_code(*_):
                raise ImportError("the grader runs the reply as a program")
            made.grade = runs_code
        return [made]


# Totals that say nothing about a single question, such as F1 of one "no". There it counts whether
# the choice is right.
OVER_ALL = ("f1_score", "matthews_corrcoef")


def read_templates_once() -> None:
    """The harness parses a template again for every task that includes it, which takes half of the
    time that it needs to start."""
    try:
        from lm_eval.tasks import _index, _yaml_loader
        real = _yaml_loader.load_yaml
    except (ImportError, AttributeError):  # another version
        return
    kept = {}

    def load_yaml(path, *, resolve_func=True, recursive=True, _seen=None, **k):
        if resolve_func or not _seen or k:
            return real(path, resolve_func=resolve_func, recursive=recursive, _seen=_seen, **k)
        if path not in kept:
            before = set(_seen)
            kept[path] = real(path, resolve_func=False, recursive=recursive, _seen=_seen), (
                _seen - before)
        elif kept[path][1] & _seen:
            raise ValueError(f"Include cycle at {path}")
        _seen |= kept[path][1]
        return copy.deepcopy(kept[path][0])
    _yaml_loader.load_yaml = _index.load_yaml = load_yaml


def compile_prompts_once() -> None:
    """The harness turns a prompt template into code again for every question and every reply."""
    env = getattr(importlib.import_module("lm_eval.utils"), "env", None)
    if hasattr(env, "from_string"):
        env.from_string = functools.lru_cache(maxsize=1024)(env.from_string)


def without_models() -> None:
    """Loading a task must not load torch. The code that runs models is imported only if a task
    asks for a part of it."""
    spec = importlib.util.find_spec("lm_eval")
    if spec and spec.submodule_search_locations:
        empty = types.ModuleType("lm_eval.models")
        empty.__path__ = [str(Path(p) / "models") for p in spec.submodule_search_locations]
        sys.modules["lm_eval.models"] = empty


def leaves(loaded) -> list:
    """The tasks in whatever shape this version of the harness returns them."""
    if isinstance(loaded, dict):
        inner = loaded.get("tasks") if set(loaded) >= {"tasks", "groups"} else None
        return [t for v in (inner if inner is not None else loaded).values() for t in leaves(v)]
    return list(loaded) if isinstance(loaded, (list, tuple)) else [loaded]


def entry(manager, name: str) -> tuple[str, Path | None, list[str]]:
    """Kind, YAML file and tagged tasks of a name, in old and new versions of the harness."""
    found = manager.task_index.get(name)
    if isinstance(found, dict):
        kind, file, members = found["type"], found.get("yaml_path"), found.get("task")
    else:
        kind = found.kind.name.lower() if found else ""
        file, members = getattr(found, "yaml_path", None), sorted(getattr(found, "tags", ()))
    return kind, Path(file) if file and file != -1 else None, (
        members if isinstance(members, list) else [])


def first_member(manager, name: str) -> str:
    """The first single task of a group or a tag. Loading a whole group needs all its datasets."""
    from axiom.groups import read
    for _ in range(10):
        kind, file, members = entry(manager, name)
        if kind == "group" and file:
            members = read(file).get("task")
        if kind not in ("group", "tag") or not members:
            break
        first = members[0] if isinstance(members, list) else members
        while isinstance(first, dict):
            first = first.get("task") or first.get("group")
            first = first[0] if isinstance(first, list) else first
        name = str(first)
    return name


def load(manager, name: str):
    name = first_member(manager, name)
    how = getattr(manager, "load", None) or manager.load_task_or_group
    found = leaves(how([name]) if how.__name__ == "load" else how(name))
    return next(t for t in found if hasattr(t, "doc_to_text"))


def splits_of(variables: dict) -> list[str]:
    """The splits that a task reads, from the variables of the function that asks for the data. The
    first one holds its questions."""
    cfg = getattr(variables.get("self"), "config", None)
    names = [getattr(cfg, f"{s}_split", None) for s in ("test", "validation", "training",
                                                         "fewshot")]
    return list(dict.fromkeys(str(n) for n in names if n))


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
    # In a conversation, the list has one answer for each of its questions.
    turns = {len(found) for key, value in doc.items() if QUESTION_FIELD.search(key)
             for found in lists(value)}
    for key, value in doc.items():
        for found in lists(value) if ANSWER_FIELD.search(key) else []:
            if (len(found) > 1 and len(found) not in turns
                    and right and right[0].strip() in {f.strip() for f in found}):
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
        raise NoRows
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
                                      pieces=[r.args[:2] for r in requests[-1]],
                                      fields=list(doc)))
        else:
            questions.append(Question(prompt, right, also_right(doc, right), fields=list(doc)))
    totals = task.aggregation()

    def write(i, reply) -> None:
        for k, r in enumerate(requests[i]):
            r.resps, r.filtered_resps = [reply] * repeats, {}
            if choosing:  # the second half, if there is one, holds the answers without the question
                size = len(questions[i].choices)
                base = -800.0 if isinstance(reply, Unlikely) else 0.0
                r.resps = [(base - 1.0 if k >= size else base - 0.01 if k == reply
                            else -900.0 - k, k == reply)]

    def score(i) -> dict[str, float]:
        marks = {}
        for key in requests[i][0].filtered_resps:
            got = task.process_results(docs[i], [r.filtered_resps[key] for r in requests[i]])
            for metric, value in got.items():
                if getattr(totals.get(metric), "__name__", "") in OVER_ALL:
                    value = float(value[0] == value[1])
                elif not isinstance(value, (bool, int, float)):
                    try:
                        value = value.item() if hasattr(value, "item") else totals[metric]([value])
                    except Exception:  # some totals need more than one question
                        continue
                if isinstance(value, (bool, int, float)):
                    marks[metric if key == "none" else f"{metric} ({key})"] = value
        return marks

    def grade(i, reply) -> dict[str, float]:
        write(i, reply)
        for f in task._filters:
            f.apply(requests[i])
        return score(i)

    def grade_all(replies: dict) -> dict | None:
        """Filters read all replies together, as in a real run. None if one of them stops that."""
        for i, reply in replies.items():
            write(i, reply)
        try:
            for f in task._filters if replies else []:
                f.apply([r for i in replies for r in requests[i]])
        except Exception:
            return None
        marks: dict = {}
        for i in replies:
            try:
                marks[i] = score(i)
            except Exception as e:
                marks[i] = e
        return marks

    drawn, shown = examples(task, docs[:SHOWN], shots or 2) if not many_contexts else ([], [])
    options = {} if choosing else cfg.generation_kwargs or {}
    stops = options.get("until") or []
    keys = [f.name for f in task._filters]
    return Bench(
        name=name, questions=questions, grade=grade, grade_all=grade_all,
        choosing=choosing,
        own_grader=callable(cfg.process_results),
        better={m if k == "none" else f"{m} ({k})": bool(v)
                for m, v in task.higher_is_better().items() if v is not None for k in keys},
        stops=[stops] if isinstance(stops, str) else list(stops), between=cfg.target_delimiter,
        limit=0 if choosing else int(next((v for k, v in options.items() if v and k in (
            "max_gen_toks", "max_new_tokens", "max_tokens", "max_completion_tokens")),
            DEFAULT_LIMIT)),
        examples=drawn, shown=shown, apart=str(cfg.fewshot_delimiter),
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
