"""The checks of groups, on small YAML files."""

import pytest

pytest.importorskip("yaml")
from axiom.groups import Groups  # noqa: E402


@pytest.fixture
def make(tmp_path):
    def files(group: str, **tasks: str):
        index = {}
        for name, text in {**tasks, "g": group}.items():
            file = tmp_path / f"{name}.yaml"
            file.write_text(text)
            index[name] = ("group" if name == "g" else "task", file, [])
        return [(c.check, c.example, c.sure) for c in Groups(index).check("g")]
    return files


def group(metric: str, *members: str) -> str:
    return (f"group: g\ntask: [{', '.join(members)}]\n"
            f"aggregate_metric_list:\n  - metric: {metric}\n")


CHOICE = "task: x\noutput_type: multiple_choice\nmetric_list:\n  - metric: acc\n"
WRITTEN = "task: x\noutput_type: generate_until\nmetric_list:\n  - metric: exact_match\n"
CUSTOM = "task: x\noutput_type: generate_until\nmetric_list:\n  - metric: !function utils.f\n"


def test_a_group_whose_members_have_its_mark_is_fine(make):
    assert make(group("acc", "a", "b"), a=CHOICE, b=CHOICE) == []


def test_a_mark_that_no_member_has(make):
    assert make(group("acc", "a", "b"), a=WRITTEN, b=WRITTEN) == [
        ("no group score", "acc; members have exact_match", True)]


def test_a_member_without_the_mark_is_left_out(make):
    assert make(group("acc", "a", "b"), a=CHOICE, b=WRITTEN) == [("left out", "b", True)]


def test_a_member_twice_and_one_that_does_not_exist(make):
    assert make(group("acc", "a", "a", "c"), a=CHOICE) == [("member twice", "a", True),
                                                           ("unknown member", "c", True)]


def test_a_custom_function_can_give_marks_with_other_names(make):
    assert make(group("pass_at_1", "a"), a=CUSTOM) == [
        ("no group score", "pass_at_1; members have f", False)]


def test_settings_come_from_included_files(make, tmp_path):
    (tmp_path / "base").write_text(CHOICE)
    assert make(group("acc", "a"), a="include: base\ntask: a\n") == []
    assert make(group("acc", "a"), a="include: base\nmetric_list:\n  - metric: f1\n") == [
        ("no group score", "acc; members have f1", True)]


def test_groups_inside_groups(make):
    inner = ("group: g\ntask:\n  - group: inner\n    task: [a]\n"
             "    aggregate_metric_list:\n      - metric: acc\n")
    assert make(inner, a=WRITTEN) == [("no group score", "acc; members have exact_match", True)]
