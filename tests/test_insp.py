"""The Inspect connector, without Inspect."""

import pytest

from axiom import insp, rows


@pytest.mark.parametrize("value, marks", [
    ("C", {"": 1.0}), ("I", {"": 0.0}), ("P", {"": 0.5}), (True, {"": 1.0}), (0.25, {"": 0.25}),
    ({"f1": 0.5, "em": "I"}, {"f1": 0.5, "em": 0.0}), ("no mark", {}), (None, {}),
])
def test_marks_of_a_score(value, marks):
    assert insp.number(value) == marks


@pytest.mark.parametrize("split, names", [
    ("test", ["test"]), ("train[:100]+test", ["train", "test"]), ("test[10:20]", ["test"]),
])
def test_names_in_a_split(split, names):
    assert rows.split_names(split) == names
    assert insp.splits_of({"path": "org/data", "split": split}) == names


def test_other_functions_with_a_split_are_ignored():
    assert insp.splits_of({"split": "test"}) == []
