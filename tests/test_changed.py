"""The check of a pull request: which tasks it changes and what GitHub shows."""

import subprocess
from pathlib import Path

import pytest

from axiom import survey


def files(root, *names):
    return {n: root / "tasks" / n / f"{n}.yaml" for n in names}


def test_its_own_file_or_a_shared_one_selects_a_task(tmp_path):
    there = files(tmp_path, "a", "b", "c") | {"a_low": tmp_path / "tasks/a/low/a_low.yaml"}
    pick = lambda *f: list(survey.chosen(there, {tmp_path / x for x in f}, tmp_path, 9, print))  # noqa: E731
    assert pick("tasks/b/b.yaml") == ["b"]
    assert pick("tasks/a/utils.py") == ["a", "a_low"]  # also those in folders below
    assert pick("tasks/a/README.md", "setup.py") == []
    assert survey.chosen(there, {tmp_path / "tasks/c/c.yaml"}, tmp_path, 9, print) == {
        "c": "tasks/c/c.yaml"}


def test_many_changed_tasks_are_sampled_evenly_and_it_says_so(tmp_path):
    names = [f"t{n:02d}" for n in range(40)]
    there, said = files(tmp_path, *names), []
    got = survey.chosen(there, set(there.values()), tmp_path, 4, said.append)
    assert list(got) == ["t00", "t10", "t20", "t30"]
    assert said == ["40 tasks changed, testing 4 of them"]


def test_git_says_what_a_branch_changes(tmp_path, monkeypatch):
    def git(*words):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=x", "-c", "user.email=x@x.org",
                        *words], check=True, capture_output=True)
    there = files(tmp_path, "a", "b", "gone")
    for f in there.values():
        f.parent.mkdir(parents=True)
        f.write_text("old")
    git("init", "-b", "main")
    git("add", "-A")
    git("commit", "-m", "old")
    git("checkout", "-b", "work")
    there["a"].write_text("new")
    there["gone"].unlink()
    git("commit", "-am", "new")
    monkeypatch.setattr(survey, "boxed", lambda *_: [{n: str(f) for n, f in there.items()}])
    ask = lambda base: survey.changed(str(tmp_path), base, "lm-eval", 9, print)  # noqa: E731
    assert ask("main") == {"a": str(Path("tasks/a/a.yaml"))}
    with pytest.raises(RuntimeError, match="cannot compare"):
        ask("nowhere")


REPORT = {"name": "a", "questions": 9, "graded": ["em"], "untested": "", "complaints": [
    {"check": "stop", "says": "cut off, 100% wrong", "hit": 1, "of": 9, "column": "em",
     "sure": True, "example": "one\n::error::two"}]}


def test_annotations_stay_one_line_each():
    line = survey.annotations([REPORT, {"name": "b", "skipped": "no"}], {"a": "tasks/a,b.yaml"})
    assert line == ("::error file=tasks/a%2Cb.yaml,title=axiom stop::a: cut off, 100%25 wrong, "
                    "1 of 9%0Aone%0A::error::two")


@pytest.mark.parametrize("strict,sure,code", [(True, True, 1), (True, False, 0), (False, True, 0)])
def test_only_a_firm_complaint_fails_the_check(monkeypatch, capsys, tmp_path, strict, sure, code):
    found = [REPORT | {"complaints": [REPORT["complaints"][0] | {"sure": sure}]}]
    monkeypatch.setattr(survey, "survey", lambda *a, **k: found)
    monkeypatch.setattr(survey.sandbox, "check", lambda: None)
    words = ["a", "--github", "--rows", str(tmp_path), *(["--strict"] if strict else [])]
    if code:
        with pytest.raises(SystemExit) as end:
            survey.main(words)
        assert end.value.code == code
    else:
        survey.main(words)
    said = capsys.readouterr().out.splitlines()
    # what a task prints lies between the two marks, where GitHub obeys nothing
    key = said[0].removeprefix("::stop-commands::")
    assert said.index("::error::two") < said.index(f"::{key}::") < len(said) - 1
