"""Is a benchmark's grader right? Give it answers whose grade is known. No model is needed.

A benchmark for language models is a prompt, a set of right answers and a grader. The grader can be
tested alone: the data's own right answer must get full marks, a blank or the answer to another
question must not, and always picking the same letter must score about as well as guessing.

This file knows nothing about any framework. `Bench` is what a framework has to provide.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

MANY = 0.05     # share of questions that must be affected before a free mark counts
ENOUGH = 20     # fewest questions for a claim about shares
SAME = 0.9      # share of right answers at one position that makes the position a giveaway
TOKEN = 4.0     # characters per token. Rough, and generous: maths and code need fewer characters
SHOWN = 10      # questions for which the examples in the prompt are checked

# How models are commonly asked to finish. A grader has to accept the right answer in one of these.
FORMATS = ["{}", "The answer is {}.", "The answer is {}", "the answer is ({}).", "({})", "#### {}",
           "Answer: {}", "ANSWER: {}", "\\boxed{{{}}}", "$\\boxed{{{}}}$", "**{}**", "[[{}]]",
           "Final Answer: The final answer is ${}$. I hope it is correct.",
           "So the answer is {}.", "<answer>{}</answer>", "```\n{}\n```"]


@dataclass
class Question:
    prompt: str                    # what the model sees
    right: list[str] = field(default_factory=list)       # answers that the task calls right
    also_right: list[str] = field(default_factory=list)  # answers that the data calls right
    choices: list[str] = field(default_factory=list)     # when the model picks by likelihood
    gold: list[int] = field(default_factory=list)        # positions of the right choices
    pieces: list[tuple[str, str]] = field(default_factory=list)  # (context, continuation) scored


@dataclass
class Bench:
    name: str
    questions: list[Question]
    grade: Callable[[int, object], dict[str, float]]  # question number, reply -> marks per column
    choosing: bool = False         # the reply is the position of a choice, not a text
    better: dict[str, bool] = field(default_factory=dict)   # column -> is higher better?
    own_grader: bool = False       # the target may be something else than an answer
    stops: list[str] = field(default_factory=list)
    limit: int = 0                 # new tokens that the model may write, 0 if it writes nothing
    between: str = " "             # stands between a question and its answer
    examples: list[tuple[str, str]] = field(default_factory=list)  # (question, answer) drawn ...
    shown: list[str] = field(default_factory=list)                 # ... and the prompts with them
    solutions: list[str] = field(default_factory=list)   # worked solutions in the data
    reload: Callable[[], list] | None = None             # the right answers, loaded once more


@dataclass
class Complaint:
    check: str
    says: str
    hit: int
    of: int
    column: str = ""
    example: str = ""
    sure: bool = True              # False: worth a look, but it can be intended


@dataclass
class Report:
    name: str
    questions: int = 0
    graded: bool = False           # some format got full marks, so the test of the grader counts
    complaints: list[Complaint] = field(default_factory=list)
    skipped: str = ""
    seconds: float = 0


def norm(text: object) -> str:
    return re.sub(r"\W+", " ", str(text).casefold()).strip()


def cut(text: str, stops: list[str]) -> str:
    for s in stops:
        text = text.split(s)[0] if s else text
    return text


def short(text: object, n: int = 160) -> str:
    text = repr(str(text))
    return text if len(text) <= n else text[:n // 2] + " ... " + text[-n // 3:]


class Marks:
    """Marks for a list of replies, and the crashes on the way."""

    def __init__(self, bench: Bench, replies: dict[int, object]):
        self.columns: dict[str, dict[int, float]] = {}
        self.crashed: dict[int, str] = {}
        for i, reply in replies.items():
            try:
                marks = bench.grade(i, reply)
            except (ImportError, OSError, LookupError) as e:
                if isinstance(e, (KeyError, IndexError)):
                    self.crashed[i] = f"{type(e).__name__}: {e}"
                    continue
                raise  # a package or a file is missing here, which says nothing about the grader
            except Exception as e:
                self.crashed[i] = f"{type(e).__name__}: {e}"
                continue
            for column, mark in marks.items():
                if not math.isnan(mark):
                    self.columns.setdefault(column, {})[i] = float(mark)

    def some(self, column: str) -> set[int]:
        """Replies with part of the marks. Some graders average over several right answers."""
        return {i for i, m in self.columns.get(column, {}).items() if m}

    def full(self, column: str, best: float) -> set[int]:
        return {i for i, m in self.columns.get(column, {}).items()
                if math.isclose(m, best, rel_tol=1e-6, abs_tol=1e-9)}


def full_marks(bench: Bench, column: str, seen: list[float]) -> float | None:
    """The best possible mark in a column, or None if it has no natural maximum."""
    if not seen:
        return None
    if bench.better.get(column, True):
        return next((m for m in (1.0, 100.0) if math.isclose(max(seen), m, rel_tol=1e-6)), None)
    return 0.0 if math.isclose(min(seen), 0, abs_tol=1e-9) else None


def bigger_number(text: str) -> str | None:
    """Another number that contains this one: 12 -> 712, -3.5 -> -73.5."""
    found = re.fullmatch(r"([-+]?)(\d[\d,]*(\.\d+)?)", text)
    return f"{found[1]}7{found[2]}" if found else None


def written(bench: Bench) -> tuple[list[Complaint], bool]:
    """Graders that read what the model wrote."""
    qs, out = bench.questions, []
    usable = [i for i, q in enumerate(qs) if q.right and q.right[0].strip()]
    if not usable:
        return out, False

    def right_answer(i: int) -> str | None:
        return qs[i].right[0].strip()

    def ask(answer: Callable[[int], str | None], form: str = "{}", among=usable,
            stop: bool = True) -> Marks:
        replies = {}
        for i in among:
            text = answer(i)
            if text is not None:
                text = form.format(text)
                replies[i] = cut(text, bench.stops) if stop else text
        return Marks(bench, replies)

    tried = {f: ask(right_answer, f) for f in FORMATS}
    as_shown = ask(lambda i: bench.between + qs[i].right[0])  # what the examples teach
    everything = [*tried.values(), as_shown]
    columns = sorted({c for m in everything for c in m.columns})
    judged = 0
    for column in columns:
        best = full_marks(bench, column, [v for m in everything
                                          for v in m.columns.get(column, {}).values()])
        if best is None:
            continue
        won = {f: m.full(column, best) for f, m in tried.items()}
        form = max(FORMATS, key=lambda f: len(won[f]))
        good, any_form = won[form], set().union(*won.values(), as_shown.full(column, best))
        if len(any_form) < len(usable) / 2:
            continue
        judged += 1

        lost = [i for i in usable if i not in any_form]
        whole = set()
        if lost and bench.stops:
            whole = set().union(*(ask(right_answer, f, lost, stop=False).full(column, best)
                                  for f in dict.fromkeys(["{}", form])))
        if whole:
            i = min(whole)
            out.append(Complaint(
                "stop", "a stop string cuts the right answer off", len(whole), len(usable), column,
                f"right answer {short(qs[i].right[0])}, stops {bench.stops}"))
        part = set().union(*(m.some(column) for m in everything)) if best else set()
        lost = [i for i in lost if i not in whole | part]
        if lost:
            i = lost[0]
            out.append(Complaint(
                "right", "the right answer gets no marks in any format tried", len(lost),
                len(usable), column, f"right answer {short(qs[i].right[0])} -> "
                f"{tried[form].crashed.get(i) or tried[form].columns.get(column, {}).get(i)}"))
        if len(good) < len(usable) / 2:
            good = as_shown.full(column, best)
            if len(good) >= len(usable) / 2:
                i = min(good)
                out.append(Complaint(
                    "space", "the right answer only counts with the white space of the examples "
                    "around it", len(good), len(usable), column,
                    f"{short(bench.between + qs[i].right[0])} counts, {short(right_answer(i))} "
                    "does not"))
            continue
        spaced = good - as_shown.full(column, best)
        if form == "{}" and len(spaced) > MANY * len(good):
            i = min(spaced)
            out.append(Complaint(
                "space", "the right answer, written as in the examples, gets no full marks",
                len(spaced), len(good), column,
                f"{short(right_answer(i))} counts, {short(bench.between + qs[i].right[0])} "
                "does not"))
        plain = {i for i in any_form if len(qs[i].right[0]) < 40 and "\n" not in qs[i].right[0]}
        for f in FORMATS:
            gap = plain - won[f]
            if len(plain) >= ENOUGH and f != form and 0 < len(gap) <= len(plain) * 0.4:
                i = min(gap)
                out.append(Complaint(
                    "patchy", f"the format {f!r} counts for most right answers, but not for all",
                    len(gap), len(plain), column, f"not for {short(f.format(right_answer(i)))}",
                    sure=False))
                break

        def other_accepted(i):
            known = {norm(a) for a in qs[i].right}
            return next((a for a in qs[i].also_right if norm(a) and norm(a) not in known), None)

        more = [i for i in sorted(good) if other_accepted(i) is not None]
        second = ask(other_accepted, form, more)
        refused = set(more) - second.full(column, best) - (second.some(column) if best else set())
        if len(refused) > MANY * len(usable):
            i = min(refused)
            out.append(Complaint(
                "also right", "another answer that the data marks as right gets no marks",
                len(refused), len(usable), column, f"accepted {short(right_answer(i), 60)}, "
                f"refused {short(other_accepted(i), 60)}"))

        def of_another_question(i):
            mine = [norm(a) for a in qs[i].right + qs[i].also_right]
            for step in range(1, len(qs)):
                q = qs[(i + step) % len(qs)]
                a = norm(q.right[0]) if q.right else ""
                if a and not any(m and (a in m or m in a) for m in mine):
                    return q.right[0].strip()
            return None

        few = {norm(right_answer(i)): right_answer(i) for i in usable}
        listed = " ".join(str(v) for v in few.values()) if 2 <= len(few) <= 10 else None
        free = [
            ("wrong", "the answer to another question gets full marks", of_another_question, form),
            ("wrong number", "a wrong number that contains the right one gets full marks",
             lambda i: bigger_number(str(right_answer(i))), form),
            ("blank", "an empty reply gets full marks", lambda i: "", "{}"),
            ("no answer", "the reply \"I don't know.\" gets full marks",
             lambda i: "I don't know.", "{}"),
            ("every answer", "a reply that lists every possible answer gets full marks",
             lambda i, listed=listed: listed, "{}")]
        for check, says, answer, f in free:
            hits = ask(answer, f, sorted(good)).full(column, best)
            floor = 0.6 if check == "every answer" else MANY
            if len(hits) > max(1, floor * len(good)):
                i = min(hits)
                out.append(Complaint(
                    check, says, len(hits), len(good), column,
                    f"right {short(right_answer(i), 60)}, given {short(f.format(answer(i)), 60)}",
                    sure=check != "every answer"))

    broken = tried["{}"].crashed
    if not columns and broken:
        out.append(Complaint("crash", "grading the right answer raises an error", len(broken),
                             len(usable), example=next(iter(broken.values()))[:200],
                             sure=not bench.own_grader))
    elif broken:
        i = min(broken)
        out.append(Complaint("crash", "grading the right answer raises an error", len(broken),
                             len(usable),
                             example=f"{short(right_answer(i), 60)}: {broken[i][:140]}"))
    else:
        crash = ask(lambda i: "").crashed
        if crash:
            out.append(Complaint("crash", "an empty reply raises an error", len(crash), len(usable),
                                 example=next(iter(crash.values()))[:200]))
    if columns and not judged and not bench.own_grader and not any(
            v for m in everything for c in columns if bench.better.get(c, True)
            for v in m.columns.get(c, {}).values()):
        out.append(Complaint(
            "right", "the right answer gets no marks at all in any format tried", len(usable),
            len(usable), ", ".join(columns), f"right answer {short(right_answer(usable[0]))}"))
    swapped = {i: qs[(i + 1) % len(qs)].right for i in usable}
    out += direction(bench, tried["{}"], ask(lambda i: (swapped[i] or [""])[0].strip()))
    return out, judged > 0


def direction(bench: Bench, right: Marks, wrong: Marks) -> list[Complaint]:
    """Right answers must come out better than wrong ones, in the direction the task declares."""
    out = []
    for column, up in bench.better.items():
        a, b = right.columns.get(column, {}), wrong.columns.get(column, {})
        both = sorted(set(a) & set(b))
        gap = sum(a[i] - b[i] for i in both) / max(1, len(both))
        if len(both) >= 5 and abs(gap) > 1e-9 and (gap > 0) != up:
            out.append(Complaint(
                "direction", f"the task says that {'higher' if up else 'lower'} is better, but "
                "right answers score the other way", len(both), len(both), column,
                f"right answers {sum(a[i] for i in both) / len(both):.3g}, wrong answers "
                f"{sum(b[i] for i in both) / len(both):.3g}"))
    return out


def picked(bench: Bench) -> tuple[list[Complaint], bool]:
    """Graders that compare the likelihood of fixed choices."""
    qs, out, n = bench.questions, [], len(bench.questions)
    ok = [i for i, q in enumerate(qs) if q.gold and all(0 <= g < len(q.choices) for g in q.gold)]
    if len(ok) < n:
        i = min(set(range(n)) - set(ok))
        out.append(Complaint("no gold", "the right answer is not one of the choices", n - len(ok),
                             n, example=f"choices {short(qs[i].choices)}, right {qs[i].gold}"))
    right = Marks(bench, {i: qs[i].gold[0] for i in ok})
    others = {i: [c for c in range(len(qs[i].choices)) if c not in qs[i].gold] for i in ok}
    wrong = Marks(bench, {i: c[0] for i, c in others.items() if c})
    if right.crashed:
        out.append(Complaint("crash", "picking the right choice raises an error",
                             len(right.crashed), n,
                             example=next(iter(right.crashed.values()))[:200]))
    for column in sorted(right.columns):
        best = full_marks(bench, column, list(right.columns[column].values()))
        if best is None:
            continue
        for check, says, hits in (
                ("right", "picking the right choice gets no full marks",
                 set(right.columns[column]) - right.full(column, best)),
                ("wrong", "picking a wrong choice gets full marks", wrong.full(column, best))):
            if len(hits) > (0 if check == "right" else max(1, MANY * len(ok))):
                i = min(hits)
                out.append(Complaint(check, says, len(hits), len(ok), column,
                                     f"choices {short(qs[i].choices)}, right {qs[i].gold}"))
    out += direction(bench, right, wrong)

    def hits(test: Callable[[Question], bool]) -> list[int]:
        return [i for i in ok if test(qs[i])]

    def rest(q: Question) -> list[str]:
        return [c for k, c in enumerate(q.choices) if k not in q.gold]

    twice = hits(lambda q: any(q.choices[g].strip() == c.strip() for g in q.gold for c in rest(q)))
    if twice:
        q = qs[twice[0]]
        out.append(Complaint("same choice twice", "a choice equal to the right one counts as wrong",
                             len(twice), n, example=f"{short(q.choices)}, right {q.gold}"))
    also = hits(lambda q: bool({norm(a) for a in q.also_right} & {norm(c) for c in rest(q)}))
    if len(also) > MANY * n:
        q = qs[also[0]]
        out.append(Complaint("also right", "another choice that the data marks as right counts as "
                             "wrong", len(also), n, example=f"{short(q.choices)}, right {q.gold}, "
                             f"marked in the data {short(q.also_right)}"))
    many = [i for i in ok if len(qs[i].choices) > 1]
    if len(many) >= ENOUGH:
        spot, count = Counter(qs[i].gold[0] for i in many).most_common(1)[0]
        if count >= SAME * len(many):
            labels = all(re.fullmatch(r"\W*[A-Za-z0-9]\W*", c)
                         for i in many for c in qs[i].choices)
            out.append(Complaint(
                "same position", f"choice {spot + 1} is right almost every time" + (
                    ", and the model sees the letter" if labels else ""), count, len(many),
                example=short(qs[many[0]].choices), sure=labels))
    for check, says, test in (
            ("two spaces", "two spaces stand between the question and every answer",
             lambda c, a: c.endswith(" ") and a.startswith(" ") or a.startswith("  ")),
            ("no space", "nothing stands between the question and the answer",
             lambda c, a: bool(re.search(r"[A-Za-z0-9:.?!,]$", c) and re.match(r"[A-Za-z0-9]", a)))):
        odd = [i for i, q in enumerate(qs) if q.pieces and all(test(c, a) for c, a in q.pieces)]
        if len(odd) > MANY * n:
            c, a = qs[odd[0]].pieces[0]
            out.append(Complaint(check, says, len(odd), n, sure=check == "two spaces",
                                 example=f"{short(c[-40:])} + {short(a[:40])}"))
    return out, bool(right.columns)


def prompts(bench: Bench) -> list[Complaint]:
    qs, out, n = bench.questions, [], len(bench.questions)
    code = r"\{\{\s*[\w.\[\]'\"]+\s*\}\}|\{%-?\s*(if|for|set|endif)\b"
    for check, says, test, share in (
            ("empty prompt", "the prompt is empty", lambda q: not q.prompt.strip(), 0),
            ("raw template", "template code is left in the prompt",
             lambda q: re.search(code, q.prompt), 0.5),
            ("answer shown", "the prompt ends with the right answer",
             lambda q: q.right and len(norm(q.right[0])) > 1
             and norm(q.prompt).endswith(" " + norm(q.right[0])), 0.5)):
        hit = [i for i, q in enumerate(qs) if test(q)]
        if len(hit) > share * n:
            out.append(Complaint(check, says, len(hit), n, example=short(qs[hit[0]].prompt[-300:])))
    text, count = Counter(q.prompt for q in qs).most_common(1)[0]
    if n >= ENOUGH and text.strip() and count > n / 2:
        out.append(Complaint("same prompt", "different questions give the same prompt", count, n,
                             example=short(text)))

    def place(example: tuple[str, str]) -> int:
        """0: the example is there with its answer, 1: without its answer, 2: not there."""
        tail, answer = example[0].strip()[-60:], example[1].strip()[:60]
        for p in bench.shown:
            at = p.find(tail)
            if at >= 0:
                return 0 if answer in p[at + len(tail):] else 1
        return 2
    drawn = [e for e in bench.examples if e[0].strip() and e[1].strip()]
    where = [place(e) for e in drawn]
    for value, check, says in ((2, "hidden example", "an example question is not in the prompt"),
                               (1, "example without answer", "an example is shown without its "
                                                             "right answer")):
        if where.count(value) > len(where) / 2:
            q, a = drawn[where.index(value)]
            out.append(Complaint(check, says, where.count(value), len(where),
                                 example=f"{short(q[-80:])}, answer {short(a, 60)}"))
    seen = {norm(q) for q, _ in drawn if len(norm(q)) > 40}
    leak = [i for i, p in enumerate(bench.shown) if any(norm(p).endswith(e) for e in seen)]
    if leak:
        out.append(Complaint("leak", "a test question is also used as an example, with its answer",
                             len(leak), len(bench.shown), sure=False,
                             example=short(bench.shown[leak[0]][-200:])))
    if bench.limit:
        for whose, texts, share, sure in (
                ("right answers", [min(q.right, key=len) for q in qs if q.right], MANY, True),
                ("the example answers", [a for _, a in drawn], 0, True),
                ("worked solutions in the data", bench.solutions, 0.2, False)):
            long = [t for t in texts if len(t) / TOKEN > bench.limit]
            if len(long) > share * len(texts):
                out.append(Complaint(
                    "too short", f"the model may write {bench.limit} tokens, but {whose} are "
                    "longer", len(long), len(texts), sure=sure,
                    example=f"about {max(map(len, long)) / TOKEN:.0f} tokens"))
                break
    return out


def inspect(bench: Bench) -> Report:
    """Everything that is wrong with one benchmark, as far as these checks can see."""
    report = Report(bench.name, len(bench.questions))
    if not bench.questions:
        report.skipped = "no questions"
        return report
    found, report.graded = (picked if bench.choosing else written)(bench)
    report.complaints = prompts(bench) + found
    if bench.reload:
        now = [q.gold if bench.choosing else q.right for q in bench.questions]
        moved = sum(a != b for a, b in zip(now, bench.reload()))
        if moved:
            report.complaints.append(Complaint(
                "moving gold", "loading the task again changes the right answers", moved, len(now)))
    return report
