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
