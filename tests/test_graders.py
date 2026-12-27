"""Each check has to complain about a grader with that mistake and stay silent on a sound one."""

import re

import pytest

from axiom.graders import Bench, Question, inspect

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
    return Bench("toy", more.pop("questions", questions), grade or last_number(right),
                 better={"acc": True}, **more)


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
    ("too short", {"limit": 100, "solutions": ["so " * 400] * 40}),
    ("moving gold", {"reload": lambda: [[a] for a in reversed(NUMBERS)]}),
    ("answer shown", {"questions": [Question(f"What is it? Answer: {a}", [a]) for a in NUMBERS]}),
    ("same prompt", {"questions": [Question("What is it?", [a]) for a in NUMBERS]}),
    ("empty prompt", {"questions": [Question("", [a]) for a in NUMBERS]}),
    ("raw template", {"questions": [Question("{{question}} " + a, [a]) for a in NUMBERS]}),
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
    with pytest.raises(ModuleNotFoundError):
        inspect(bench(grade=grade))


def choosing(gold=None, choices=("red", "blue", "green"), gap=(":", " "), right_wins=True, **more):
    gold = gold or [i % len(choices) for i in range(40)]
    questions = [Question(f"Question number {i}?", choices=list(choices), gold=[g],
                          pieces=[(f"Question number {i}?{gap[0]}", gap[1] + c) for c in choices],
                          **more) for i, g in enumerate(gold)]
    return Bench("toy", questions, lambda i, k: {"acc": float((k == gold[i]) == right_wins)},
                 choosing=True, better={"acc": True})


def test_choices():
    assert checks(choosing()) == []
    assert "no gold" in checks(choosing(gold=[7] * 40))
    assert set(checks(choosing(right_wins=False))) == {"right", "wrong", "direction"}
    assert checks(choosing(gap=(" ", " "))) == ["two spaces"]
    assert checks(choosing(gap=(":", ""))) == ["no space"]
    assert "same choice twice" in checks(choosing(choices=("red", "red", "blue")))
    assert checks(choosing(also_right=["Red", "blue", "green"])) == ["also right"]
    always_a = inspect(choosing(gold=[0] * 40, choices=("A", "B"))).complaints
    assert [(c.check, c.sure) for c in always_a] == [("same position", True)]
