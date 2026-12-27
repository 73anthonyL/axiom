"""The sorting of leaderboard answers, without any download."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "leaderboard"))
regrade = pytest.importorskip("regrade")


@pytest.mark.parametrize("kept, whole, tokens, how", [
    ("First find the total", "First find the total:", 6, ":"),
    ("so we get", " so we get:\n\n5 + 5", 9, ":"),
    ("#### 5\n\n", "#### 5\n\nQuestion", 9, "Question"),
    ("He has 5.", "He has 5.", 7, "self"),
    ("5, 5, 5", "5, 5, 5", 256, "limit"),
    ("He has 5.", "She has 5.", 7, "unknown"),
])
def test_ending(kept, whole, tokens, how):
    assert regrade.ending(kept, whole, tokens) == how


@pytest.mark.parametrize("kept, how, kind", [
    ("5 + 5 = 10\n#### 10\n\n", "Question", "right"),
    ("#### 1,000", "Question", "wrong"),
    ("#### $10", "Question", "refused"),
    ("#### 10.", "Question", "refused"),
    ("#### 10.00", "Question", "refused"),
    ("####10", "Question", "refused"),
    ("#### 12", ":", "wrong"),
    ("First find the total", ":", "cut"),
    ("The total is 10, so the answer", ":", "seen"),
    ("The total is 10.\n\n### User", ":", "none"),
    ("", ":", "none"),
    ("The total is 10.", "self", "none"),
    ("5, 5, 5", "limit", "long"),
])
def test_sort(kept, how, kind):
    assert regrade.sort(kept, how, "10") == kind


def test_only_the_official_pattern_gives_a_point():
    assert regrade.official("#### 1,234", "1234")
    assert not regrade.official("#### 1234.", "1234")
    assert not regrade.official("The answer is 1234", "1234")


def test_a_model_goes_on_right_after_its_first_colon():
    finish = pytest.importorskip("finish")
    words = ["First", " find", " the", " total", ":", " 5", ":", " 6"]

    def decode(tokens):
        return "".join(words[t] for t in tokens)
    assert finish.start(list(range(8)), decode) == [0, 1, 2, 3, 4]
    assert finish.start([0, 1, 4], decode) == [0, 1, 4]


def test_a_finished_answer_ends_where_the_next_question_begins():
    finish = pytest.importorskip("finish")
    assert finish.until("so 5.\n#### 5\n\nQuestion: How many?\n#### 7") == "so 5.\n#### 5\n\n"


def test_the_summary_counts_models_and_answers():
    count = pytest.importorskip("count")
    each = {"answers": 100, "agree": 100}
    found = [each | {"model": str(i), "score": i, "kinds": {"right": i, "cut": i, "seen": 1}}
             for i in range(1, 41)] + [{"model": "x", "skipped": "no GSM8K run"}]
    out = count.summary(found)
    assert (out["models"], out["with a GSM8K run"], out["sorted"]) == (41, 40, 40)
    assert out["cut share"]["median"] == 21.5
    assert out["models above"]["10%"] == [31, 77.5]
    assert out["kinds"]["seen"] == 40
