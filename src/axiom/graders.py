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
from os.path import commonprefix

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
REASON = re.compile(r"step[- ]by[- ]step|\\boxed|chain of thought|your reasoning", re.I)
ODD = ["()", "The answer is ().", "\\boxed{", "$$", "[", "\n", "0/0", "½", "1e999", "A" * 3000]


@dataclass
class Question:
    prompt: str                    # what the model sees
    right: list[str] = field(default_factory=list)       # answers that the task calls right
    also_right: list[str] = field(default_factory=list)  # answers that the data calls right
    choices: list[str] = field(default_factory=list)     # when the model picks by likelihood
    gold: list[int] = field(default_factory=list)        # positions of the right choices
    pieces: list[tuple[str, str]] = field(default_factory=list)  # (context, continuation) scored
    fields: list[str] = field(default_factory=list)      # names that a template can fill in


@dataclass(kw_only=True)
class Bench:
    name: str
    questions: list[Question]
    grade: Callable[[int, object], dict[str, float]]  # question number, reply -> marks per column
    # The same for many replies at once: marks, an error, or its text. None: grade them one by one.
    grade_all: Callable[[dict], dict | None] | None = None
    choosing: bool = False         # the reply is the position of a choice, not a text
    better: dict[str, bool] = field(default_factory=dict)   # column -> is higher better?
    own_grader: bool = False       # the target may be something else than an answer
    stops: list[str] = field(default_factory=list)
    limit: int = 0                 # new tokens that the model may write, 0 if it writes nothing
    between: str = " "             # stands between a question and its answer
    apart: str = "\n\n"            # stands between two examples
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
    skipped: str = ""              # why nothing could be tested
    untested: str = ""             # why the grader could not be tested, only the prompts
    seconds: float = 0


class Unlikely(int):
    """The position of a choice that the model prefers, though it finds all of them very unlikely,
    as models do with long texts."""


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
        self.no_number: dict[str, set[int]] = {}
        together = bench.grade_all(replies) if bench.grade_all else None
        for i, reply in replies.items():
            try:
                marks = bench.grade(i, reply) if together is None else together.get(i, {})
                if isinstance(marks, Exception):
                    raise marks
            except (ImportError, OSError, LookupError) as e:
                if not isinstance(e, (KeyError, IndexError)):
                    raise  # something is missing here, which says nothing about the grader
                marks = f"{type(e).__name__}: {e}"
            except Exception as e:
                marks = f"{type(e).__name__}: {e}"
            if isinstance(marks, str):
                self.crashed[i] = marks
                continue
            for column, mark in marks.items():
                if math.isnan(mark):
                    self.no_number.setdefault(column, set()).add(i)
                else:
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


def taught(bench: Bench, usable: list[int]) -> list[str]:
    """Ways to give the answer that the examples show or that the prompt asks for, such as
    "정답은 (B) 입니다." or "End with 'La réponse est (X)'"."""
    rights = [bench.questions[i].right[0].strip() for i in usable]
    kind = next((k for k in (r"\([A-Z]\)", r"\b[A-Z]\b", r"-?\d[\d.,]*\d|-?\d")
                 if all(re.fullmatch(k.replace(r"\b", ""), r) for r in rights)), None)
    if not kind:
        return []
    found: Counter = Counter()
    for _, answer in bench.examples:
        said = re.split(r"\n|(?<=[.!?。]) ", answer.strip())[-1]
        places = list(re.finditer(kind, said))
        if places and 3 < len(said) < 120:
            before, after = said[:places[-1].start()], said[places[-1].end():]
            found[escaped(before) + "{}" + escaped(after)] += 1
    found = Counter({f: k for f, k in found.items() if k > 1})  # once can be chance
    blank = r"(?:X|\[[A-Za-z][\w ]*\]|<[A-Za-z][\w ]*>|\(the[ _]\w+\))"
    for before, after in re.findall(
            r"[\"“«'‘「]([^\"“”«»'‘’「」\n]{2,60}?\(?)" + blank
            + r"(\)?[^\"“”«»'‘’「」\n]{0,10})[\"”»'’」]",
            bench.questions[usable[0]].prompt):
        found[escaped(before) + "{}" + escaped(after)] += 1
    return [f for f, _ in found.most_common(3) if f not in FORMATS]


def escaped(text: str) -> str:
    return text.replace("{", "{{").replace("}", "}}")


def written(bench: Bench) -> tuple[list[Complaint], bool]:
    """Graders that read what the model wrote."""
    qs, out = bench.questions, []
    usable = [i for i, q in enumerate(qs) if q.right and q.right[0].strip()]
    if not usable:
        return out, False

    if len(usable) >= ENOUGH and len({qs[i].right[0] for i in usable}) == 1:
        return [Complaint("same answer", "every question has the same right answer in the data, so "
                          "the grader is not tested", len(usable), len(usable), sure=False,
                          example=short(qs[usable[0]].right[0]))], False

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

    formats = [*FORMATS, *taught(bench, usable)]
    tried = {f: ask(right_answer, f) for f in formats}
    as_shown = ask(lambda i: bench.between + qs[i].right[0])  # what the examples teach
    uncut = ask(right_answer, stop=False) if bench.stops else as_shown
    everything = [*tried.values(), as_shown, uncut]
    columns = sorted({c for m in everything for c in m.columns})
    judged = 0
    for column in columns:
        best = full_marks(bench, column, [v for m in everything
                                          for v in m.columns.get(column, {}).values()])
        if best is None:
            continue
        won = {f: m.full(column, best) for f, m in tried.items()}
        form = max(formats, key=lambda f: len(won[f]))
        good, any_form = won[form], set().union(*won.values(), as_shown.full(column, best))
        whole = uncut.full(column, best) - any_form
        if len(any_form | whole) < len(usable) / 2:
            continue
        judged += 1
        # Another accepted answer can still get through: "Thomson" instead of "R. H. Thomson".
        never = {i for i in whole if all(cut(a.strip(), bench.stops) != a.strip()
                                         for a in qs[i].right[1:])}
        if never:
            i = min(never)
            out.append(Complaint(
                "stop", "a stop string cuts the right answer off", len(never), len(usable), column,
                f"right answer {short(qs[i].right[0])}, stops {bench.stops}"))
        part = set().union(*(m.some(column) for m in everything)) if best else set()
        lost = [i for i in usable if i not in any_form | whole | part]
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
        ends = ["", " ", "\n"] if form == "{}" else []
        for before, after in [(bench.between, end) for end in ends]:
            def around(i, before=before, after=after):
                return before + qs[i].right[0] + after
            spaced = good - ask(around).full(column, best)
            if len(spaced) > MANY * len(good):
                i = min(spaced)
                out.append(Complaint(
                    "space", "the right answer with white space around it gets no full marks",
                    len(spaced), len(good), column,
                    f"{short(right_answer(i))} counts, {short(around(i))} does not"))
                break
        some = sorted(i for i in part if i not in any_form) if best else []
        if some:
            i = some[0]
            out.append(Complaint(
                "part", "the right answer gets only part of the marks", len(some), len(usable),
                column, f"right answer {short(qs[i].right[0])}", sure=False))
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
        always = [ask(answer, f, sorted(good)).full(column, best)
                  for check, _, answer, f in free if check in ("wrong", "blank", "no answer")]
        if all(len(hits) > (1 - MANY) * len(good) for hits in always):
            out.append(Complaint("every reply", "every reply gets full marks, even an empty one",
                                 len(always[1]), len(good), column))
            continue
        for check, says, answer, f in free:
            hits = ask(answer, f, sorted(good)).full(column, best)
            floor = 0.6 if check == "every answer" else MANY
            if len(hits) > max(1, floor * len(good)):
                i = min(hits)
                out.append(Complaint(
                    check, says, len(hits), len(good), column,
                    f"right {short(right_answer(i), 60)}, given {short(f.format(answer(i)), 60)}",
                    sure=check != "every answer"))

        off = ask(of_another_question, form, sorted(good)).columns.get(column, {}).values()
        if best and 0.4 * best <= sum(off) / max(1, len(off)) < best:
            out.append(Complaint("cheap marks", "answers to other questions get much of the marks",
                                 len(off), len(good), column, sure=False,
                                 example=f"{sum(off) / len(off) / best:.0%} on average"))
        out += variants(bench, ask, sorted(good), won, form, column, best)

    lost_number = {i for m in everything for hit in m.no_number.values() for i in hit}
    if lost_number:
        out.append(Complaint("no number", "the mark of a right answer is not a number (NaN)",
                             len(lost_number), len(usable),
                             example=short(right_answer(min(lost_number)))))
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
        for odd in ["", *ODD]:
            crash = ask(lambda i, odd=odd: odd, among=usable[:5]).crashed
            if crash:
                out.append(Complaint(
                    "crash", f"{'an empty' if not odd else 'an unusual'} reply raises an error",
                    len(crash), len(usable[:5]), sure=bool(columns),
                    example=f"reply {short(odd, 40)}: {next(iter(crash.values()))[:160]}"))
                break
    if columns and not judged and not bench.own_grader and not any(
            v for m in everything for c in columns if bench.better.get(c, True)
            for v in m.columns.get(c, {}).values()):
        out.append(Complaint(
            "right", "the right answer gets no marks at all in any format tried", len(usable),
            len(usable), ", ".join(columns), f"right answer {short(right_answer(usable[0]))}"))
    swapped = {i: qs[(i + 1) % len(qs)].right for i in usable}
    out += direction(bench, tried["{}"], ask(lambda i: (swapped[i] or [""])[0].strip()))
    return out, judged > 0


def variants(bench: Bench, ask, good: list[int], won: dict[str, set[int]], form: str, column: str,
             best: float) -> list[Complaint]:
    """Other ways to write a reply that this grader accepts. Most graders are strict on purpose, so
    these are remarks, except where the prompt itself leads the model to such a reply."""
    qs, out = bench.questions, []

    def right(i: int) -> str:
        return qs[i].right[0].strip()

    def option(i: int) -> str | None:
        return options_shown(qs[i].prompt).get(right(i).strip("()"), "").strip() or None

    def number(i: int) -> str | None:
        plain = re.fullmatch(r"-?\d{4,}", right(i))
        return f"{int(plain[0]):,}" if plain else None

    letters = all(re.fullmatch(r"\(?[A-Z]\)?", right(i)) for i in good)
    numbers = all(re.fullmatch(r"-?[\d.,]+", right(i)) for i in good)
    words = [i for i in good if right(i).isalpha() and len(right(i)) > 1]
    asks = sum(bool(REASON.search(qs[i].prompt)) for i in good) > len(good) / 2
    before = ("A is wrong because it is too large.\n" if letters else
              "There are 3 of 45, so 3 + 45 = 48.\n" if numbers else None)
    said = "The answer is {}."
    spoken = sorted(won[said] & set(good))
    # A reply with reasoning needs a sentence around the answer. Any that counts alone will do.
    around = sorted((f for f in won if f != "{}" and len(won[f]) > 0.9 * len(good)),
                    key=lambda f: "boxed" not in f)[:4] or ["{}"]
    after = {f: ask(right, f"{before}{f}", good).full(column, best) for f in around
             } if before and asks else {}
    kept = max(after, key=lambda f: len(after[f]), default=said)
    texted = ask(option, "{}", good).full(column, best) if letters else set()
    go_on = next((q for q, a in bench.examples if q.strip() and a.strip()), None)
    tests = [
        ("goes on", "the right answer is lost when the model goes on with a new question, as base "
         "models do", good, right, form + escaped(bench.apart + (go_on or "")), False, bool(go_on)),
        ("reasoning", "the right answer is lost when the reply has reasoning before it",
         good if asks else spoken, right, f"{before}{kept}", asks, before is not None),
        ("reasoning", "the right answer is lost when the reply rules another one out before it",
         good if asks else spoken, right, f"{before}The answer is not C.\n{kept}", False, letters),
        ("bare only", "the letter counts only when the reply is nothing else", good, right, said,
         False, letters and form == "{}"),
        ("option text", "the letter does not count when the reply also gives the option's text",
         good, lambda i: f"{right(i)}. {option(i)}" if option(i) else None, form, False, letters),
        ("text reply", "a reply with the option's text counts for most questions, but not for all",
         good, option, "{}", False, letters and len(texted) >= 0.6 * len(good)),
        ("comma", "a number with a comma for the thousands does not count", good, number, form,
         False, True),
        ("capitals", "the answer does not count with a capital letter", words,
         lambda i: right(i).capitalize() if right(i).islower() else None, form, False, True)]
    for check, says, among, answer, f, sure, use in tests:
        given = [i for i in among if use and answer(i) is not None]
        lost = set(given) - ask(answer, f, given).full(column, best) if given else set()
        if any(c.check == check for c in out):
            continue
        if lost and (len(lost) > MANY * len(good) or check == "text reply"):
            i = min(lost)
            out.append(Complaint(check, says, len(lost), len(given), column, sure=sure,
                                 example=f"{short(f.format(answer(i)), 200)}, right "
                                 f"{short(right(i), 60)}"))
    return out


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
    faint = Marks(bench, {i: Unlikely(qs[i].gold[0]) for i in ok})
    marked = {i: {norm(a) for a in qs[i].also_right} for i in ok}
    others = {i: [c for c, text in enumerate(qs[i].choices)
                  if c not in qs[i].gold and norm(text) not in marked[i]] for i in ok}
    wrong = Marks(bench, {i: c[0] for i, c in others.items() if c})
    if right.crashed:
        out.append(Complaint("crash", "picking the right choice raises an error",
                             len(right.crashed), n,
                             example=next(iter(right.crashed.values()))[:200]))
    for column, hit in sorted(faint.no_number.items()):
        out.append(Complaint("no number", "the mark for picking the right choice is not a number "
                             "(NaN) when every choice is unlikely", len(hit), len(ok), column))
    for column in sorted(right.columns):
        best = full_marks(bench, column, [*right.columns[column].values(),
                                          *wrong.columns.get(column, {}).values()])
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
    second = {i: next(iter(c for c, text in enumerate(qs[i].choices)
                           if c not in qs[i].gold and norm(text) in marked[i]), None) for i in ok}
    also = [i for i, c in second.items() if c is not None]
    if also:
        taken = Marks(bench, {i: second[i] for i in also})
        best = {c: full_marks(bench, c, list(right.columns[c].values())) for c in right.columns}
        also = [i for i in also if not any(m.get(i) == best[c] for c, m in taken.columns.items()
                                           if best.get(c) is not None)]
    if len(also) > MANY * n:
        q = qs[also[0]]
        out.append(Complaint("also right", "another choice that the data marks as right counts as "
                             "wrong", len(also), n, example=f"{short(q.choices)}, right {q.gold}, "
                             f"marked in the data {short(q.also_right)}"))
    many = [i for i in ok if len(qs[i].choices) > 1]
    edges = [i for i in many if len(edge := {(c[:1].isspace(), c[-1:].isspace())
                                             for c in rest(qs[i])}) == 1
             and len(rest(qs[i])) > 1
             and all((c[:1].isspace(), c[-1:].isspace()) not in edge
                     for c in (qs[i].choices[g] for g in qs[i].gold))]
    if len(edges) > MANY * n:
        q = qs[edges[0]]
        out.append(Complaint("giveaway", "white space around the right choice sets it apart from "
                             "all others", len(edges), n,
                             example=f"{short(q.choices)}, right {q.gold}"))

    def unseen(q: Question) -> list[str]:
        """Letters that the model can pick although the prompt does not explain them."""
        named = [m[1] for c in q.choices if (m := re.fullmatch(r"\W*([A-Z])\W*", c))]
        there = [a for a in named if re.search(rf"(^|[^A-Za-z]){a}[^A-Za-z\s]|\({a}\)", q.prompt)]
        return [a for a in named if a not in there] if len(there) > 1 else []
    absent = [i for i in ok if unseen(qs[i])]
    if len(absent) > MANY * n:
        q = qs[absent[0]]
        out.append(Complaint("choice not shown", "the model can pick a letter that is not in the "
                             "prompt", len(absent), n, sure=False,
                             example=f"{unseen(q)} in {short(q.prompt[-200:])}"))
    if len(many) >= ENOUGH:
        spot, count = Counter(qs[i].gold[0] for i in many).most_common(1)[0]
        if count >= SAME * len(many):
            labels = all(re.fullmatch(r"\W*[A-Za-z0-9]\W*", c)
                         for i in many for c in qs[i].choices)
            out.append(Complaint(
                "same position", f"choice {spot + 1} is right almost every time" + (
                    ", and the model sees the letter" if labels else ""), count, len(many),
                example=short(qs[many[0]].choices), sure=labels))
    if not any(options_shown(q.prompt) for q in qs):  # else `lettered` looks at them
        out += never_right([(qs[i].gold[0], qs[i].choices) for i in ok])
    for check, says, test in (
            ("two spaces", "two spaces stand between the question and every answer",
             lambda c, a: c.endswith(" ") and a.startswith(" ") or a.startswith("  ")),
            ("loose space", "a space stands between a line break and every answer",
             lambda c, a: c.endswith("\n") and re.match(r" \S", a)),
            ("no space", "nothing stands between the question and the answer",
             lambda c, a: re.search(r"[\w:.?!,]$", c, re.A) and re.match(r"\w", a, re.A))):
        odd = [i for i, q in enumerate(qs) if q.pieces and all(test(c, a) for c, a in q.pieces)]
        if len(odd) > MANY * n:
            c, a = qs[odd[0]].pieces[0]
            indented = c.rstrip(" ").endswith("\n")  # can be the layout of a list
            out.append(Complaint(check, says, len(odd), n,
                                 sure=check == "two spaces" and not indented,
                                 example=f"{short(c[-40:])} + {short(a[:40])}"))
    return out, bool(right.columns)


def options_shown(prompt: str) -> dict[str, str]:
    """The last list of lettered options in a prompt, with the white space around each text."""
    found: dict[str, str] = {}
    now: dict[str, str] = {}
    for line in prompt.split("\n"):
        m = re.match(r"\s*\(?([A-Z])[.):](.*)$", line)
        if m and (m[1] == "A" or now and ord(m[1]) == ord(max(now)) + 1):
            now = {} if m[1] == "A" else now
            now[m[1]] = m[2]
            found = now if len(now) > 1 else found  # "A:" alone can stand for "Answer:"
    return found


def lettered(bench: Bench) -> list[Complaint]:
    """Multiple choice with letters: the prompt has to show the right option, like the others."""
    out, rows = [], []
    for q in bench.questions:
        right = q.choices[q.gold[0]] if q.gold and 0 <= q.gold[0] < len(q.choices) else (
            q.right[0] if q.right else "")
        letter, shown = re.fullmatch(r"\W*([A-Z])\W*", right), options_shown(q.prompt)
        if letter and len(shown) > 1:
            rows.append((letter[1], shown))
    for check, says, test in (
            ("right option missing", "the right letter is not among the options in the prompt",
             lambda a, shown: a not in shown),
            ("giveaway", "white space around the right option sets it apart from all others",
             lambda a, shown: a in shown and len(shown) > 2 and len(
                 rest := {space(v) for k, v in shown.items() if k != a}) == 1
             and space(shown[a]) not in rest),
            ("same choice twice", "an option with the same text as the right one counts as wrong",
             lambda a, shown: shown.get(a, "").strip() and any(
                 v.strip() == shown[a].strip() for k, v in shown.items() if k != a))):
        hit = [(a, shown) for a, shown in rows if test(a, shown)]
        if len(hit) > (0 if check == "same choice twice" else MANY * len(rows)):
            a, shown = hit[0]
            out.append(Complaint(check, says, len(hit), len(rows),
                                 example=f"right {a}, options {short(shown)}"))
    return out + never_right([(sorted(shown).index(a) if a in shown else 0,
                               [shown[k] for k in sorted(shown)]) for a, shown in rows])


def never_right(places: list[tuple[int, list[str]]]) -> list[Complaint]:
    """(position of the right option, texts of all options) of every question. A first or last
    position that is never right is a sign that the key is shifted by one, unless the option there
    is a filler such as "None of these"."""
    if not places:
        return []
    size = Counter(len(texts) for _, texts in places).most_common(1)[0][0]
    full = [(a, texts) for a, texts in places if len(texts) == size]
    seen, count = {a for a, _ in full}, len(full)
    if not 3 <= size <= 6 or count < 2 * ENOUGH or len(seen) < 2:
        return []
    alike = [Counter(norm(texts[a]) for _, texts in full).most_common(1)[0][1]
             for a in range(size)]  # equal texts at one position; labels are alike at all of them
    empty = [a for a in (0, size - 1) if a not in seen
             and (alike[a] < count / 4 or min(alike) > alike[a] / 2)]
    if not empty:
        return []
    often = dict(sorted(Counter(a + 1 for a, _ in full).items()))
    even = len(set(often.values())) == 1  # someone placed the right options there
    return [Complaint("never right", f"option {empty[0] + 1} of {size} is never right, as if the "
                      "key were shifted by one", count, count, example=f"right options {often}",
                      sure=not even)]


def space(text: str) -> tuple[int, int]:
    return len(text) - len(text.lstrip()), len(text) - len(text.rstrip())


def shared(choices: list[str]) -> str:
    """The text at the start and at the end that all choices have in common."""
    if len(choices) < 2:
        return ""
    return commonprefix(choices) + commonprefix([c[::-1] for c in choices])[::-1]


def prompts(bench: Bench) -> list[Complaint]:
    qs, out, n = bench.questions, lettered(bench), len(bench.questions)
    # Some tasks put the question into every choice.
    asked = [q.prompt + shared(q.choices) for q in qs]
    # Data can hold such text too. Fixed examples would repeat it in every prompt.
    same = len(commonprefix([q.prompt for q in qs])) if any(
        e[0].strip()[-60:] in qs[0].prompt for e in bench.examples if e[0].strip()) else 0
    code = r"\{\{\s*[\w.\[\]'\"]+\s*\}\}|\{%-?\s*(if|for|set|endif)\b"
    for check, says, test, share in (
            ("empty prompt", "the prompt is empty",
             lambda q: not (q.prompt + shared(q.choices)).strip(), 0),
            ("raw template", "template code is left in the prompt",
             lambda q: re.search(code, q.prompt) or any(
                 re.search(r"(?<![\\{\w^_$])\{" + re.escape(f) + r"\}(?!\})", q.prompt)
                 for f in q.fields), 0.5),
            ("raw line break", "the prompt shows a backslash and an n in place of a line break",
             lambda q: re.search(r"\\n(?![a-z]{2})", q.prompt[same:]), 0.9),
            ("space at the end", "the prompt ends with a space, which splits words oddly",
             lambda q: not bench.choosing and q.prompt.endswith(" "), 0.9),
            ("answer shown", "the prompt ends with the right answer",
             lambda q: q.right and len(norm(q.right[0])) > 1
             and norm(q.prompt).endswith(" " + norm(q.right[0])), 0.5)):
        hit = [i for i, q in enumerate(qs) if test(q)]
        if len(hit) > share * n:
            out.append(Complaint(check, says, len(hit), n, example=short(qs[hit[0]].prompt[-300:]),
                                 sure=check != "space at the end"))
    text, count = Counter(asked).most_common(1)[0]
    if n >= ENOUGH and text.strip() and count > n / 2:
        out.append(Complaint("same prompt", "different questions give the same prompt", count, n,
                             example=short(text)))

    def place(example: tuple[str, str]) -> int:
        """0: the example is there with its answer, 1: without its answer, 2: not there."""
        tail, answer = example[0].strip()[-60:], example[1].strip()[:60]
        there = [p[p.find(tail) + len(tail):] for p in bench.shown if tail in p]
        return 2 if not there else 0 if any(answer in rest for rest in there) else 1
    drawn = [e for e in bench.examples if e[0].strip() and e[1].strip()]
    where = [place(e) for e in drawn]
    for value, check, says in ((2, "hidden example", "an example question is not in the prompt"),
                               (1, "example without answer", "an example is shown without its "
                                                             "right answer")):
        if where.count(value) > len(where) / 2:
            q, a = drawn[where.index(value)]
            out.append(Complaint(check, says, where.count(value), len(where),
                                 example=f"{short(q[-80:])}, answer {short(a, 60)}"))
    joints = []
    for q, a in drawn:
        after = re.escape(q.strip()[-60:]) + r"(\s*)" + re.escape(a.strip()[:20])
        found = next((m for p in bench.shown if (m := re.search(after, p))), None)
        if found:
            joints.append((found[1], q, a))
    kinds = Counter(j for j, _, _ in joints)
    if len(kinds) > 1:
        rare = min(kinds, key=lambda k: kinds[k])
        _, q, a = next(x for x in joints if x[0] == rare)
        out.append(Complaint("uneven examples", "the white space before the answer differs from "
                             "one example to the next", kinds[rare], len(joints),
                             example=f"{short(q[-40:])} {rare!r} {short(a[:40])}", sure=False))
    elif len(joints) > 1 and re.search(r"\n +$|  ", next(iter(kinds))):
        _, q, a = joints[0]
        out.append(Complaint("loose space", "too much white space before the answers of the "
                             "examples", len(joints), len(joints), sure=False,
                             example=f"{short(q[-40:])} {next(iter(kinds))!r} {short(a[:40])}"))
    whole = [norm(q.prompt) for q in qs]
    seen = {q for q in (norm(q) for q, _ in drawn)
            if len(q) > 40 and sum(p.endswith(q) for p in whole) < 2}
    leak = [i for i, p in enumerate(map(norm, bench.shown))
            if any(p.endswith(q) and p.count(q) > 1 for q in seen)]
    if leak:
        out.append(Complaint("leak", "a test question is also used as an example, with its answer",
                             len(leak), len(bench.shown),
                             example=short(bench.shown[leak[0]][-200:])))
    reasons = [i for i, q in enumerate(qs) if REASON.search(q.prompt)]
    sizes = [sorted(map(len, texts))[len(texts) // 2] if texts else 0 for texts in (
        [a for _, a in drawn], [q.right[0] for q in qs if q.right])]
    concluded = [a for _, a in drawn if re.search(r"answer is|answer:|####|\\boxed", a, re.I)]
    answered = [i for i, q in enumerate(qs) if q.right]
    if answered and drawn and taught(bench, answered):
        concluded = drawn
    if not (reasons or concluded) and sizes[1] and sizes[0] > 5 * sizes[1] + 20:
        out.append(Complaint(
            "other examples", "the answers of the examples look different from the right answers",
            len(drawn), len(drawn), sure=False, example=f"example {short(drawn[0][1], 80)}, right "
            f"answer {short(next(q.right[0] for q in qs if q.right), 60)}"))
    if 0 < bench.limit <= 512 and len(reasons) > n / 2:
        out.append(Complaint(
            "tight limit", f"the prompt asks for reasoning, but the model may write only "
            f"{bench.limit} tokens", len(reasons), n, sure=False))
    lost = [a for a in dict.fromkeys(a.strip() for _, a in drawn)
            if a[len(cut(a, bench.stops)):].strip() not in ("", *map(str.strip, bench.stops))]
    if lost:
        out.append(Complaint(
            "stop", "a stop string cuts the answers of the examples off", len(lost),
            len({a for _, a in drawn}),
            example=f"{short(lost[0], 100)} ends after {short(cut(lost[0], bench.stops)[-60:])}"))
    breaks = sorted((s for s in bench.stops if s in ("\n", "\n\n")), key=len)
    if breaks and len(reasons) > n / 2 and not lost:
        out.append(Complaint(
            "stop", "the prompt asks for reasoning, but the reply ends at the first "
            + ("line break" if breaks[0].count("\n") == 1 else "empty line"), len(reasons), n,
            sure=False, example=f"stops {bench.stops}"))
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
    report.complaints = prompts(bench)
    try:
        found, report.graded = (picked if bench.choosing else written)(bench)
        report.complaints += found
    except (ImportError, OSError, LookupError) as e:
        report.untested = f"{type(e).__name__}: {e}"[:300]
    if bench.reload:
        now = [q.gold if bench.choosing else q.right for q in bench.questions]
        moved = sum(a != b for a, b in zip(now, bench.reload()))
        if moved:
            report.complaints.append(Complaint(
                "moving gold", "loading the task again changes the right answers", moved, len(now)))
    return report
