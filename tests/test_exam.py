import json
import shutil

import numpy as np
import pytest

from axiom import exam
from axiom.grade import balanced, grade, load
from axiom.triage import repair

PIPE = """import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from prep import scale


def pipeline(Xtr, ytr, Xte, yte, seed):
    keep = np.random.default_rng(seed).permutation(len(ytr))[:500]
    a, b = scale(Xtr[keep], Xte)
    return (KNeighborsClassifier(5).fit(a, ytr[keep]).predict(b) == yte).mean()
"""
PREP = """def scale(a, b):
    m, s = a.mean(0), a.std(0) + 1e-9
    return (a - m) / s, (b - m) / s
"""
BUGS = {"bug_a": ("[:500]", "[:40]"), "bug_b": ("(5)", "(150)"), "gap": ("(5)", "(90)")}


@pytest.fixture(scope="module")
def round_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("round")
    for v in exam.VERSIONS:
        (root / "knn" / v).mkdir(parents=True)
        old, new = BUGS.get(v, ("", ""))
        (root / "knn" / v / "pipeline.py").write_text(PIPE.replace(old, new) if old else PIPE)
        (root / "knn" / v / "prep.py").write_text(PREP)
    (root / "knn" / "PAPER.md").write_text("5 nearest neighbours on 500 rows.")
    (root / "knn" / "PAPER_gap.md").write_text("Nearest neighbours on 500 rows.")
    return root


def test_readers_never_see_two_versions_or_the_notes(round_dir, tmp_path):
    exam.pack(round_dir, tmp_path / "pack", tmp_path / "key.json", 3)
    key = json.loads((tmp_path / "key.json").read_text())
    assert sorted(v for _, v in key.values()) == sorted(exam.VERSIONS)
    for folder in key:
        names = {p.name for p in (tmp_path / "pack" / folder).iterdir()}
        assert names == {"PAPER.md", "pipeline.py", "prep.py"}


def test_a_perfect_reader_gets_every_kind_right(round_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(exam, "WORKERS", 3)
    faults = "bugs/data_faults_dev.py"
    exam.build_all(round_dir, tmp_path / "cases", ("satimage",), 1, faults, 1)
    exam.pack(round_dir, tmp_path / "pack", tmp_path / "key", 0)
    for folder, (_, v) in json.loads((tmp_path / "key").read_text()).items():
        reader, name = folder.split("/")
        at = {"file": "pipeline.py", "old": BUGS[v][1]} if v in BUGS else {}
        says = {"mistakes": [], "open_choices": []}
        if v == "gap":
            says["open_choices"] = [at | {"setting": "neighbours", "values": ["(1)", "(5)", "(9)"]}]
        elif at:
            says["mistakes"] = [at | {"new": BUGS[v][0]}]
        (tmp_path / f"{reader}.json").write_text(json.dumps({name: says}))
    exam.judge(round_dir, tmp_path / "cases", tmp_path / "key", tmp_path, tmp_path / "out", faults)
    rows = load(tmp_path / "out")
    assert {r["kind"] for r in rows} == set(exam.KINDS)
    said = {r["kind"]: (r["verdict"], r["truth"]) for r in rows if r["kind"] != "gap_and_claim"}
    assert all(v == t for v, t in said.values()), said
    elsewhere = [r | {"codebase": "other", "dataset": "other"} for r in rows]
    result = grade(rows, elsewhere * 3)
    assert result["methods"]["triage"]["right"] == 1.0
    assert result["methods"]["triage"]["true_claims_accused"] == 0.0


def test_a_crashing_codebase_loses_its_cases_and_nothing_else(round_dir, tmp_path, capsys):
    root = tmp_path / "round"
    shutil.copytree(round_dir, root)
    shutil.copytree(root / "knn", root / "broken")
    for v in exam.VERSIONS:
        (root / "broken" / v / "prep.py").write_text("def scale(a, b):\n    raise ValueError(1)\n")
    exam.build_all(root, tmp_path / "cases", ("satimage",), 1, "bugs/data_faults_dev.py", 1)
    rows = [json.loads(x) for x in (tmp_path / "cases").read_text().splitlines()]
    assert {"crashed" in r for r in rows if r["id"].startswith("broken")} == {True}
    assert {r["codebase"] for r in exam.usable(rows)} == {"knn"}
    assert " 9 crashed" in capsys.readouterr().out


def test_an_unusable_answer_counts_as_silence(round_dir, tmp_path):
    exam.build_all(round_dir, tmp_path / "cases", ("satimage",), 1, "bugs/data_faults_dev.py", 1)
    (tmp_path / "key").write_text(json.dumps(
        {f"r/{v}": ["knn", v] for v in exam.VERSIONS}))
    (tmp_path / "r.json").write_text(json.dumps({"bug_a": {"mistakes": [{"file": "x.py"}]}}))
    exam.judge(round_dir, tmp_path / "cases", tmp_path / "key", tmp_path, tmp_path / "out",
               "bugs/data_faults_dev.py")
    rows = load(tmp_path / "out")
    assert any("malformed" in r["diagnosis"] for r in rows)
    assert not {r["verdict"] for r in rows} & {"BUG", "UNSTATED"}


def test_always_blaming_the_setup_earns_a_third():
    kind = np.array(["bug"] * 9 + ["data", "gap", "luck", "claim"])
    right = np.isin(kind, ("bug", "data", "gap"))
    assert balanced(right, kind, np.ones(13)) == pytest.approx(1 / 3)


def test_repair_leaves_the_original_alone(round_dir, tmp_path):
    before = (round_dir / "knn/bug_a/pipeline.py").read_text()
    assert not repair(round_dir / "knn/bug_a",
                      [{"file": "pipeline.py", "old": "[:40]", "new": "[:500]"}], tmp_path / "x")
    assert (round_dir / "knn/bug_a/pipeline.py").read_text() == before
