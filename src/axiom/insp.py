"""How axiom-graders reads inspect_evals (UK AI Security Institute). Runs inside the sandbox.

Inspect has no function that grades one reply, so a whole evaluation runs for every list of replies,
with Inspect's own fake model giving them.
"""

from __future__ import annotations

import importlib
import pkgutil
import re
import tempfile

from axiom.graders import Bench, Question, options_shown
from axiom.rows import NoRows, split_names

QUESTIONS = 40        # an evaluation per list of replies is slow, so fewer questions


class Harness:
    """The names of all tasks, and one task as a `Bench`."""

    def __init__(self):
        import inspect_evals
        self.packages = sorted(m.name for m in pkgutil.iter_modules(inspect_evals.__path__)
                               if m.ispkg and not m.name.startswith("_"))
        self.tasks: dict[str, object] = {}

    def find(self, packages) -> None:
        from inspect_ai._util.registry import is_registry_object, registry_info
        for package in packages:
            try:
                module = importlib.import_module(f"inspect_evals.{package}")
            except (Exception, SystemExit):  # it needs a package that is not installed here
                continue
            for thing in vars(module).values():
                if callable(thing) and is_registry_object(thing) and (
                        registry_info(thing).type == "task"):
                    self.tasks[f"{package}/{registry_info(thing).name.split('/')[-1]}"] = thing

    def names(self) -> list[str]:
        self.find(self.packages)
        return sorted(self.tasks)

    def load(self, name: str):
        if name not in self.tasks:
            self.find([name.split("/")[0]])
        return self.tasks[name]()

    def benches(self, name: str, most: int) -> list[Bench]:
        task = self.load(name)
        samples = list(task.dataset)[:min(most, QUESTIONS)]
        if not samples:
            raise NoRows
        if task.sandbox or any(s.sandbox for s in samples):
            raise NotImplementedError("needs a container")
        return [bench(name, task, samples)]


def splits_of(variables: dict) -> list[str]:
    """inspect_ai asks for one split at a time, in a variable with that name."""
    split = variables.get("split")
    return split_names(split) if isinstance(split, str) and "path" in variables else []


def number(value) -> dict[str, float]:
    """The marks in the value of a score: C, P, I and N, a number, or several of them by name."""
    if isinstance(value, dict):
        return {k: v for name, x in value.items() for k, v in (
            (f"{name}", n) for n in number(x).values())}
    if isinstance(value, str):
        value = {"C": 1.0, "I": 0.0, "P": 0.5, "N": 0.0}.get(value)
    return {"": float(value)} if isinstance(value, (bool, int, float)) else {}


class Run:
    """Evaluates lists of replies, and remembers what the model saw."""

    def __init__(self, task, samples: list):
        self.task, self.samples = task, samples
        self.prompts: dict[int, str] = {}
        self.calls: dict[int, int] = {}
        self.limit = task.config.max_tokens if task.config else None

    def __call__(self, replies: dict[int, str]) -> dict[int, dict[str, float] | str]:
        from inspect_ai import eval as evaluate
        from inspect_ai.dataset import MemoryDataset
        from inspect_ai.model import ModelOutput, ModelUsage, get_model
        from inspect_ai.solver._task_state import sample_state
        self.calls = {}

        def answer(messages, tools, choice, config):
            i = int(sample_state().sample_id)
            self.calls[i] = self.calls.get(i, 0) + 1
            if self.calls[i] == 1:
                self.prompts[i] = "\n\n".join(m.text for m in messages)
                self.limit = config.max_tokens or self.limit
            made = ModelOutput.from_content("mockllm/model", replies[i])
            made.usage = ModelUsage()  # or Inspect downloads a tokenizer to count
            return made
        chosen = []
        for i in replies:
            s = self.samples[i].model_copy(deep=True)
            s.id = i
            chosen.append(s)
        self.task.dataset = MemoryDataset(chosen)
        with tempfile.TemporaryDirectory() as logs:
            log = evaluate(self.task, model=get_model("mockllm/model", custom_outputs=answer,
                                                      memoize=False),
                           log_dir=logs, display="none", fail_on_error=False, epochs=1,
                           log_level="critical", score_display=False,
                           log_realtime=False)[0]
            done = list(log.samples or [])  # read from a file in that folder
        out: dict[int, dict[str, float] | str] = {}
        for s in done:
            if s.error:
                text = s.error.message.strip().splitlines()[-1][:300]
                if re.match(r"(Connection|ModuleNotFound|Import|FileNotFound|Prerequisite)", text
                            ) or "API_KEY" in text:  # another model is the judge
                    raise ImportError(text)
                out[int(s.id)] = text
                continue
            out[int(s.id)] = {f"{scorer} {part}".strip(): v
                              for scorer, score in (s.scores or {}).items()
                              for part, v in number(score.value).items()}
        if not out and log.error:
            raise RuntimeError(log.error.message.strip().splitlines()[-1][:300])
        return out


def bench(name: str, task, samples: list) -> Bench:
    run = Run(task, samples)
    run({i: "" for i in range(len(samples))})
    several = max(run.calls.values(), default=0) > 1

    def right_of(i: int) -> list[str]:
        """Targets are answers. With choices they are letters, of the order that the model saw."""
        s = samples[i]
        target = [str(t) for t in (s.target if isinstance(s.target, list) else [s.target])]
        if not s.choices or not all(re.fullmatch("[A-Z]", t) for t in target):
            return target
        shown = {v.strip(): k for k, v in options_shown(run.prompts.get(i, "")).items()}
        texts = [s.choices[ord(t) - 65].strip() if ord(t) - 65 < len(s.choices) else None
                 for t in target]
        return [", ".join(sorted(shown.get(x, t) for x, t in zip(texts, target)))]

    def grade_all(replies: dict[int, str]) -> dict[int, dict[str, float] | str]:
        if several:
            raise ImportError("the task talks to a model more than once per question")
        return run(replies)
    questions = [Question(run.prompts.get(i, ""), right_of(i)) for i in range(len(samples))]
    return Bench(name=name, questions=questions, grade=lambda i, reply: {}, grade_all=grade_all,
                 between="", limit=int(run.limit or 0))
