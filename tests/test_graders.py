"""Each check has to complain about a grader with that mistake and stay silent on a sound one."""

import math
import re

import pytest

from axiom.graders import Bench, Question, Unlikely, inspect, never_right

NUMBERS = [str(n) for n in range(12, 52)]


def exact(right):
    return lambda i, reply: {"acc": float(reply.strip().strip(".") == right[i])}


def last_number(right):
    def grade(i, reply):
        found = re.findall(r"-?\d+", reply)
        return {"acc": float(bool(found) and found[-1] == right[i])}
    return grade


def bench(right=NUMBERS, grade=None, **more):
    questions = [Question(f"Question number {i}?\nAnswer:", [a]) for i, a in enumerate(right)]
    return Bench(name="toy", questions=more.pop("questions", questions),
                 grade=grade or last_number(right), better={"acc": True}, **more)


def checks(b):
    return [c.check for c in inspect(b).complaints]


def test_sound_graders_get_no_complaint():
    assert checks(bench()) == []
    assert checks(bench(grade=exact(NUMBERS))) == []
    assert inspect(bench()).graded


def broken_crash(i, reply):
    if not reply:
        raise ValueError("nothing to read")
    return {"acc": float(NUMBERS[i] in re.findall(r"\d+", reply))}


@pytest.mark.parametrize("check,more", [
    ("right", {"grade": lambda i, r: {"acc": float(i != 3 and NUMBERS[i] in r)}}),
    ("right", {"grade": lambda i, r: {"acc": 0.0}}),
    ("wrong", {"grade": lambda i, r: {"acc": float(bool(re.search(r"\d", r)))}}),
    ("wrong number", {"grade": lambda i, r: {"acc": float(NUMBERS[i] in r)}}),
    ("blank", {"grade": lambda i, r: {"acc": float(not r or NUMBERS[i] in r)}}),
    ("no answer", {"grade": lambda i, r: {"acc": float("know" in r or NUMBERS[i] in r)}}),
    ("space", {"grade": lambda i, r: {"acc": float(r == NUMBERS[i])}}),
    ("stop", {"stops": ["1"]}),
    ("crash", {"grade": broken_crash}),
    ("tight limit", {"limit": 256, "questions": [
        Question(f"Think step by step. What is {a} + 0?", [a]) for a in NUMBERS]}),
    ("too short", {"limit": 100, "solutions": ["so " * 400] * 40}),
    ("moving gold", {"reload": lambda: [[a] for a in reversed(NUMBERS)]}),
    ("answer shown", {"questions": [Question(f"What is it? Answer: {a}", [a]) for a in NUMBERS]}),
    ("same prompt", {"questions": [Question("What is it?", [a]) for a in NUMBERS]}),
    ("empty prompt", {"questions": [Question("", [a]) for a in NUMBERS]}),
    ("raw template", {"questions": [Question("{{question}} " + a, [a]) for a in NUMBERS]}),
    ("raw template", {"questions": [Question("Read {text}: " + a + "?", [a], fields=["text"])
                                    for a in NUMBERS]}),
    ("raw line break", {"questions": [Question(f"Add {a}\\nAnswer:", [a]) for a in NUMBERS]}),
    ("space", {"grade": lambda i, r: {"acc": float(r.lstrip() == NUMBERS[i])}}),
    ("crash", {"grade": lambda i, r: {"acc": float(NUMBERS[i] in r.split()) if r[0] else 0.0}}),
    ("no number", {"grade": lambda i, r: {"acc": float("nan" if i == 5 else "1")}}),
    ("part", {"grade": lambda i, r: {"acc": float(NUMBERS[i] in r) / (1 + (i == 5))}}),
    ("uneven examples", {"examples": [("One and one?", "2"), ("One and two?", "3")],
                         "shown": ["One and one? 2\n\nOne and two?3\n\nQuestion: 5?"]}),
    ("loose space", {"examples": [("One and one?", "2"), ("One and two?", "3")],
                     "shown": ["One and one?\n 2\n\nOne and two?\n 3\n\nQuestion: 5?"]}),
    ("hidden example", {"examples": [("What is one and one?", "2")], "shown": ["Question: 5?"]}),
    ("example without answer", {"examples": [("What is one and one?", "2")],
                                "shown": ["What is one and one?\n\nQuestion: 5?"]}),
])
def test_each_mistake_is_seen(check, more):
    assert check in checks(bench(**more))


def test_an_answer_lost_to_a_stop_string_is_not_called_a_grader_mistake():
    right = [f"{n}. street" for n in NUMBERS]
    assert checks(bench(right, lambda i, r: {"acc": float(r == right[i])}, stops=["."],
                        between=""))[0] == "stop"


def test_an_answer_lost_to_a_stop_string_is_fine_if_another_one_gets_through():
    questions = [Question(f"Number {i}?", [f"{a}. street", *([a] if i else [])])
                 for i, a in enumerate(NUMBERS)]
    found = inspect(bench(questions=questions, stops=["."], between="", grade=lambda i, r: {
        "acc": float(r in questions[i].right)}))
    assert [(c.check, c.hit) for c in found.complaints if c.sure] == [("stop", 1)]


@pytest.mark.parametrize("stops,ends", [(["\n"], "line break"), (["Q:", "\n\n"], "empty line"),
                                        (["Q:"], ""), ([], "")])
def test_reasoning_must_not_end_at_a_line_break(stops, ends):
    questions = [Question(f"Question {i}? Think step by step.", [a]) for i, a in enumerate(NUMBERS)]
    found = [c.says for c in inspect(bench(questions=questions, stops=stops)).complaints
             if c.check == "stop"]
    assert [says.endswith(ends) for says in found] == [True] * bool(ends)


def test_examples_must_not_contain_a_stop_string():
    drawn = [("1 + 1?", "Quite easy, so 2"), ("2 + 2?", "It is 4")]
    found = [c for c in inspect(bench(stops=["Q"], examples=drawn)).complaints
             if c.check == "stop"]
    assert [(c.check, c.hit, c.of) for c in found] == [("stop", 1, 2)]
    assert "stop" not in checks(bench(stops=["\n"], examples=[("1 + 1?", " 2\n")]))
    assert "stop" not in checks(bench(stops=["</a>"], examples=[("1 + 1?", "<a>2</a>")]))


def test_a_second_right_answer_must_count():
    questions = [Question(f"Number {i}?", [a], [a, "word " + a]) for i, a in enumerate(NUMBERS)]
    assert checks(bench(questions=questions, grade=exact(NUMBERS))) == ["also right"]


def test_a_metric_that_should_be_low():
    def errors(i, reply):
        return {"acc": float(reply.strip() != NUMBERS[i])}
    assert "direction" in checks(bench(grade=errors))
    b = bench(grade=errors)
    b.better = {"acc": False}
    assert "direction" not in checks(b)


def test_a_missing_package_is_not_a_finding():
    def grade(i, reply):
        raise ModuleNotFoundError("sympy")
    report = inspect(bench(grade=grade))
    assert report.complaints == [] and "sympy" in report.untested


LETTERS = ["ABCD"[i % 4] for i in range(48)]
OPTIONS = "A. red\nB. blue\nC. green\nD. grey"


@pytest.mark.parametrize("check,grade,more", [
    ("goes on", lambda a, r: r.strip() == a, {}),
    ("reasoning", lambda a, r: re.findall(r"\b[A-D]\b", r)[:1] == [a], {}),
    ("bare only", lambda a, r: r.strip() == a, {}),
    ("option text", lambda a, r: re.search(r"(\w)\W*$", r + " ")[1] == a if r else False, {}),
    ("text reply", lambda a, r: re.findall(r"\b[A-D]\b", r)[-1:] == [a] or (
        r != "blue" and f"{a}. {r}" in OPTIONS.split("\n")), {}),
    ("never right", lambda a, r: re.findall(r"\b[A-D]\b", r)[-1:] == [a], {"only": "BCD"}),
])
def test_other_ways_to_write_the_right_answer(check, grade, more):
    more = dict(more)
    right = [a if a in more.get("only", "ABCD") else "B" for a in LETTERS]
    more.pop("only", None)
    b = bench(questions=[Question(f"{i}. Which colour?\n{OPTIONS}\nAnswer:", [a])
                         for i, a in enumerate(right)],
              grade=lambda i, r: {"acc": float(bool(grade(right[i], r)))},
              examples=[("Which size?", "C")], shown=["Which size? C\n\nWhich colour?"], **more)
    assert check in checks(b)


def test_numbers_and_words_in_other_spellings():
    big = [str(1000 + 37 * n) for n in range(40)]
    assert "comma" in checks(bench(big, last_number(big)))
    words = ["yes", "no"] * 20
    assert "capitals" in checks(bench(words, exact(words)))


def test_examples_with_another_kind_of_answer():
    shown = [("What is one and one?", "One apple and one more apple make two apples, so 2")]
    assert checks(bench(examples=shown, shown=[" ".join(shown[0])])) == ["other examples"]


def test_a_question_that_is_its_own_example():
    q = "How many apples are left when three of the seven are eaten?"
    leaks = f"{q} 4\n\nWhat is one and one? 2\n\n{q}"
    assert checks(bench(examples=[(q, "4")], shown=[leaks])) == ["leak"]
    assert checks(bench(examples=[(q, "4")], shown=[f"{q} 4\n\nWhat is one and one?"])) == []


def test_lettered_options_in_the_prompt():
    def ask(a=" red", b=" blue", c=" green", right="B"):
        text = f"A. an example\nB. another\nAnswer: A\n\nWhich?\nA.{a}\nB.{b}\nC.{c}\nAnswer:"
        return bench(questions=[Question(f"{i}. {text}", [right]) for i in range(40)],
                     grade=lambda i, r: {"acc": float(re.findall(r"\b[A-Z]\b", r)[-1:] == [right])})
    def checks(b):
        return [c.check for c in inspect(b).complaints if c.check != "same answer"]
    assert checks(ask()) == []
    assert checks(ask(b="  blue")) == ["giveaway"]
    assert checks(ask(b=" red")) == ["same choice twice"]
    assert checks(ask(right="E")) == ["right option missing"]


def choosing(gold=None, choices=("red", "blue", "green"), gap=(":", " "), right_wins=True, **more):
    gold = gold or [i % len(choices) for i in range(40)]
    questions = [Question(f"Question number {i}?", choices=list(choices), gold=[g],
                          pieces=[(f"Question number {i}?{gap[0]}", gap[1] + c) for c in choices],
                          **more) for i, g in enumerate(gold)]
    return Bench(name="toy", questions=questions, choosing=True, better={"acc": True},
                 grade=lambda i, k: {"acc": float((k == gold[i]) == right_wins)})


def test_choices():
    assert checks(choosing()) == []
    assert "no gold" in checks(choosing(gold=[7] * 40))
    assert set(checks(choosing(right_wins=False))) == {"right", "wrong", "direction"}
    assert checks(choosing(gap=(" ", " "))) == ["two spaces"]
    listed = inspect(choosing(gap=("\n", "  ")))  # "  - " can be the layout of a list
    assert [(c.check, c.sure) for c in listed.complaints] == [("two spaces", False)]
    assert checks(choosing(gap=(":", ""))) == ["no space"]
    assert checks(choosing(gap=("\n", " "))) == ["loose space"]
    tell = choosing()
    for q in tell.questions:
        q.choices[q.gold[0]] = " " + q.choices[q.gold[0]]
    assert "giveaway" in checks(tell)
    letters = choosing(choices=("A", "B", "C"))
    for q in letters.questions:
        q.prompt += " A. red B. blue"
    assert checks(letters) == ["choice not shown"]
    assert "same choice twice" in checks(choosing(choices=("red", "red", "blue")))
    assert checks(choosing(also_right=["Red", "blue", "green"])) == ["also right"]
    several = choosing(also_right=["red", "blue"])  # as in truthfulqa_mc2
    for q in several.questions:
        q.gold = [0]
    several.grade = lambda i, k: {"acc": float(k in (0, 1))}
    assert "also right" not in checks(several) and "wrong" not in checks(several)
    faint = choosing()
    faint.grade = lambda i, k: {"acc": math.nan if isinstance(k, Unlikely) else float(k == i % 3)}
    assert checks(faint) == ["no number"]
    always_a = inspect(choosing(gold=[0] * 40, choices=("A", "B"))).complaints
    assert [(c.check, c.sure) for c in always_a] == [("same position", True)]


def test_grading_all_replies_at_once_or_one_by_one_is_the_same():
    alone = bench()
    together = bench(grade_all=lambda replies: {i: alone.grade(i, r) for i, r in replies.items()})
    stopped = bench(grade_all=lambda replies: None)
    broken = bench(grade_all=lambda replies: {i: ValueError("no") for i in replies})
    assert checks(alone) == checks(together) == checks(stopped)
    assert checks(broken) == ["crash"]


def test_a_filler_option_may_never_be_right():
    def places(last):
        return [(i % 3, [f"a{i}", f"b{i}", f"c{i}", last(i)]) for i in range(60)]
    assert never_right(places(lambda i: "None of these")) == []
    assert [c.check for c in never_right(places(lambda i: f"d{i}"))] == ["never right"]
    assert never_right([(a + 1, texts) for a, texts in places(lambda i: f"d{i}")])[0].hit == 60


def test_a_prompt_that_ends_with_a_space():
    qs = [Question(f"Question number {i}? ", [a]) for i, a in enumerate(NUMBERS)]
    assert [(c.check, c.sure) for c in inspect(bench(questions=qs)).complaints] == [
        ("space at the end", False)]


def test_one_answer_for_all_questions_cannot_test_a_grader():
    report = inspect(bench(["[CODE]"] * 40, lambda i, r: {"acc": 0.0}))
    assert [(c.check, c.sure) for c in report.complaints] == [("same answer", False)]
    assert not report.graded


def test_a_mark_that_never_changes_is_one_complaint():
    both = bench(grade=lambda i, r: {"acc": float(NUMBERS[i] in r.split()), "found": 1.0})
    assert [(c.check, c.column) for c in inspect(both).complaints if c.column == "found"] == [
        ("every reply", "found")]


def test_reasoning_that_rules_out_another_letter_is_only_a_remark():
    def grade(i, reply):
        found = re.findall(r"answer is \(?([A-D])|answer is (not)", reply) or [(reply.strip(), "")]
        return {"acc": float(found[0][0] == LETTERS[i])}
    b = bench(questions=[Question(f"{i}. Which colour? Think step by step.\n{OPTIONS}\n", [a])
                         for i, a in enumerate(LETTERS)], grade=grade)
    assert [(c.check, c.sure) for c in inspect(b).complaints if c.check == "reasoning"] == [
        ("reasoning", False)]


def test_questions_that_stand_in_the_choices():
    def b(first, last):
        return Bench(name="toy", choosing=True, better={"acc": True}, questions=[
            Question("", choices=[f"{first(i)} yes {last(i)}", f"{first(i)} no {last(i)}"],
                     gold=[i % 2]) for i in range(40)],
            grade=lambda i, k: {"acc": float(k == i % 2)})
    assert checks(b(lambda i: f"The sky is {i},", lambda i: "so it rains.")) == []
    assert "empty prompt" in checks(b(lambda i: "", lambda i: ""))


def test_an_answer_that_was_placed_on_purpose():
    even = [(i % 4, [f"{i} {k}" for k in "vwxyz"]) for i in range(80)]
    assert [(c.check, c.sure) for c in never_right(even)] == [("never right", False)]
    assert [(c.check, c.sure) for c in never_right(even[:78])] == [("never right", True)]


def test_the_same_words_before_every_question_are_no_leak():
    words = "Which of these sentences is written correctly in this language?"
    b = Bench(name="toy", choosing=True, better={"acc": True}, questions=[
        Question(words, choices=[f"It {w} {i}." for w in ("is", "are")], gold=[i % 2])
        for i in range(40)], grade=lambda i, k: {"acc": float(k == i % 2)},
        examples=[(words, "It is 50.")], shown=[f"{words} It is 50.\n\n{words}"])
    assert checks(b) == []


@pytest.mark.parametrize("asks,examples,phrase", [
    ("", [("Which size?", "It is small. 정답은 (C) 입니다."), ("Why?", "정답은 (A) 입니다.")],
     r"정답은 \(([A-D])\) 입니다"),
    ('End with "La réponse est (X)".', [], r"La réponse est \(([A-D])\)"),
    ("最後に「答えは (X) です」と回答してください。", [], r"答えは \(([A-D])\) です")])
def test_the_phrase_that_the_task_teaches_is_tried(asks, examples, phrase):
    more = {"examples": examples, "shown": ["\n\n".join(map(" ".join, examples))]}

    def grade(i, reply):
        return {"acc": float(re.findall(phrase, reply)[-1:] == [LETTERS[i]])}
    questions = [Question(f"{asks} {i}. Which colour?\n{OPTIONS}\n", [a])
                 for i, a in enumerate(LETTERS)]
    report = inspect(bench(questions=questions, grade=grade, **more))
    assert report.graded and not [c for c in report.complaints if c.sure]


def test_examples_that_end_alike_are_looked_up_in_every_prompt():
    end = "This narrative is a good illustration of the following proverb, which is well known:"
    b = bench(examples=[(f"First. {end}", "Haste makes waste"), (f"Second. {end}", "All is well")],
              shown=[f"First. {end} Haste makes waste\n\nX", f"Second. {end} All is well\n\nX"])
    assert checks(b) == []
