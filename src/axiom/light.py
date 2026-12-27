"""How axiom-graders reads lighteval (Hugging Face). Runs inside the sandbox."""

from __future__ import annotations

import copy
import inspect
from pathlib import Path

from axiom.graders import SHOWN, Bench, Question, Unlikely
from axiom.rows import NoRows


class Harness:
    """The names of all tasks, and one task as a `Bench`."""

    def __init__(self):
        import lighteval.utils.imports as optional
        optional.is_package_available = lambda *_: True  # complain when it is used, not before
        from lighteval.tasks.registry import Registry
        self.configs = {}
        folder = Path(inspect.getfile(Registry)).parent / "tasks"
        for one in sorted(folder.iterdir()):
            try:  # one by one, because a file that wants the network must not stop the others
                if one.suffix == ".py" and one.name != "__init__.py":
                    self.configs |= Registry._load_from_files([one], "lighteval.tasks.tasks")
                elif (one / "main.py").exists():
                    self.configs |= Registry._load_from_subdirs([one])
            except (Exception, SystemExit):
                continue

    def names(self) -> list[str]:
        return sorted(self.configs)

    def files(self) -> dict[str, str]:
        """The file that defines each task."""
        return {n: inspect.getsourcefile(c.prompt_function) or "" for n, c in self.configs.items()}

    def task(self, name: str, shots: int | None = None):
        from lighteval.tasks.lighteval_task import LightevalTask
        config = copy.copy(self.configs[name])
        config.num_fewshots = config.num_fewshots if shots is None else shots
        return LightevalTask(config)

    def load(self, name: str) -> None:
        self.task(name).eval_docs()

    def benches(self, name: str, most: int) -> list[Bench]:
        task = self.task(name)
        try:
            docs = task.get_docs(most)
        except ValueError as e:
            if "no documents" in str(e):
                raise NoRows from e
            raise
        try:
            shown = self.task(name, task.config.num_fewshots or 2).get_docs(SHOWN)
        except Exception:  # many tasks have no examples to give
            shown = []
        kinds = {m.category.name for m in task.metrics}
        made = [bench(name, task, docs, shown, kind == "LOGPROBS")
                for kind in ("LOGPROBS", "GENERATIVE") if kind in kinds]
        if not made:
            raise NotImplementedError(f"{', '.join(sorted(kinds))} has no right answer")
        return made


def splits_of(variables: dict) -> list[str]:
    """The splits that a task reads, from the variables of the function that asks for the data. The
    first one holds its questions."""
    task = variables.get("task")
    if not hasattr(task, "evaluation_split"):
        return []
    return list(dict.fromkeys(str(s) for s in [*task.evaluation_split, task.fewshot_split] if s))


def bench(name: str, task, docs: list, shown: list, choosing: bool) -> Bench:
    from lighteval.models.model_output import ModelResponse
    from lighteval.tasks.prompt_manager import PromptManager
    write = PromptManager(use_chat_template=False).prepare_prompt
    metrics = [m for m in task.metrics
               if m.category.name == ("LOGPROBS" if choosing else "GENERATIVE")]
    judges = [m for m in metrics if "judge" in type(m.sample_level_fn).__name__.lower()]
    metrics = [m for m in metrics if m not in judges]

    def gold(doc) -> list[int]:
        return list(doc.gold_index) if isinstance(doc.gold_index, (list, tuple)) else [
            doc.gold_index]

    questions = []
    for doc in docs:
        prompt = write(doc)
        if choosing:
            choices = [str(c) for c in doc.choices]
            questions.append(Question(prompt, choices=choices, gold=gold(doc),
                                      pieces=[(prompt, c) for c in choices]))
        else:
            questions.append(Question(prompt, [str(g) for g in doc.get_golds()]))

    def grade(i, reply) -> dict[str, float]:
        if not metrics:
            raise ImportError("a language model is the grader")
        doc = docs[i]
        if choosing:
            n, base = len(doc.choices), -800.0 if isinstance(reply, Unlikely) else 0.0
            answer = ModelResponse(
                logprobs=[base - 0.01 if k == reply else -900.0 - k for k in range(n)]
                + [base - 1.0] * n,
                argmax_logits_eq_gold=[k == reply for k in range(n)], output_tokens=[[1]] * n)
        else:
            times = max(1, doc.num_samples or 1)
            answer = ModelResponse(text=[reply] * times, output_tokens=[[1]] * times)
        marks = {}
        for m in metrics:
            if m.batched_compute:
                got = m.compute_sample(responses=[answer], docs=[doc])
                got = got[0] if isinstance(got, list) else {k: v[0] for k, v in got.items()}
            else:
                got = m.compute_sample(model_response=answer, doc=doc)
            totals = m.get_corpus_aggregations()
            for column, value in got.items():
                if not isinstance(value, (bool, int, float)):
                    try:
                        value = value.item() if hasattr(value, "item") else totals[column]([value])
                    except Exception:  # some totals need more than one question
                        continue
                if isinstance(value, (bool, int, float)):
                    marks[column] = value
        return marks

    better = {}
    for m in metrics:
        better.update(m.higher_is_better if isinstance(m.higher_is_better, dict)
                      else {m.metric_name: m.higher_is_better})
    drawn = {f.query: (f.query[len(f.instruction or ""):] if f.query.startswith(
        f.instruction or "") and f.query != f.instruction else f.query,
        str(f.get_golds()[0])) for d in shown for f in d.fewshot_samples}
    return Bench(name=name, questions=questions, grade=grade, choosing=choosing,
                 better={k: bool(v) for k, v in better.items()},
                 stops=[] if choosing else list(task.stop_sequence or []), between=" ",
                 limit=0 if choosing else int(task.generation_size or 0),
                 examples=list(drawn.values()), shown=[write(d) for d in shown])
