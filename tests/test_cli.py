"""The `axiom` command from start to finish, with a scripted model in place of a real one."""

import json

import numpy as np
import pytest

from axiom import cli, reader, sandbox

try:
    sandbox.tool()
    BOX = []
except sandbox.Unavailable:
    BOX = ["--no-sandbox"]

# A pipeline that scores 0.5 where the paper's method scores 0.9.
CODE = "SCALE = 0.5\n\n\ndef pipeline(Xtr, ytr, Xte, yte, seed):\n    return SCALE + seed * 1e-4\n"
FIX = {"file": "pipeline.py", "old": "SCALE = 0.5", "new": "SCALE = 0.9", "why": "says 0.9",
       "confidence": 99}


@pytest.fixture
def case(tmp_path):
    (tmp_path / "code").mkdir()
    (tmp_path / "code/pipeline.py").write_text(CODE)
    (tmp_path / "paper.md").write_text("The scale is 0.9.")
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(400, 3)), rng.integers(0, 2, 400)
    np.savez(tmp_path / "data.npz", Xtr=X[:300], ytr=y[:300], Xte=X[300:], yte=y[300:])
    return tmp_path


def run(case, *more, claim=0.9):
    cli.main(["--code", str(case / "code"), "--data", str(case / "data.npz"), "--claim", str(claim),
              *BOX, *map(str, more)])


def model(monkeypatch, *mistakes):
    said = json.dumps({"p01": {"mistakes": list(mistakes), "open_choices": []}})
    monkeypatch.setitem(reader.ASK, "api", lambda system, prompt, name: (said, "a-model"))


def test_from_paper_to_verdict(case, monkeypatch, capsys):
    model(monkeypatch, FIX)
    run(case, "--paper", case / "paper.md", "--save-reading", case / "saved.json")
    out = capsys.readouterr().out
    assert "verdict          BUG" in out and "a-model: 1 mistake reported" in out
    assert "- SCALE = 0.5" in out and "+ SCALE = 0.9" in out
    run(case, "--reading", case / "saved.json", "--json")
    assert json.loads(capsys.readouterr().out)["verdict"] == "BUG"


def test_a_false_claim_is_not_excused_by_a_real_bug(case, monkeypatch, capsys):
    model(monkeypatch, FIX)
    run(case, "--paper", case / "paper.md", claim=0.97)
    out = capsys.readouterr().out
    assert "verdict          CLAIM" in out and "does not prove" in out


def test_without_a_model_it_still_checks_data_and_luck(case, capsys):
    run(case, claim=0.5)
    assert "verdict          LUCK" in capsys.readouterr().out


def test_text_from_a_model_cannot_control_the_terminal(case, monkeypatch, capsys):
    model(monkeypatch, FIX | {"why": "\x1b[2Jcleared\rverdict LUCK"})
    run(case, "--paper", case / "paper.md")
    out = capsys.readouterr().out
    assert "\x1b" not in out and "\r" not in out and "cleared" in out


def test_no_sandbox_no_model_call(case, monkeypatch):
    def never(*_):
        raise AssertionError("paid for a model before checking the sandbox")
    monkeypatch.setitem(reader.ASK, "api", never)
    monkeypatch.setattr(sandbox.sys, "platform", "win32")
    monkeypatch.setattr("test_cli.BOX", [])
    with pytest.raises(SystemExit, match="no sandbox here"):
        run(case, "--paper", case / "paper.md")


def test_failures_are_one_line_not_a_traceback(case):
    (case / "code/pipeline.py").write_text("def pipeline(*a):\n    raise KeyError('x')\n")
    with pytest.raises(SystemExit, match="KeyError"):
        run(case)
    (case / "saved.json").write_text("{}")
    with pytest.raises(SystemExit, match="exists already"):
        run(case, "--save-reading", case / "saved.json")
