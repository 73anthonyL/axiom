import json

import numpy as np
import pytest

from axiom import exam
from axiom.grade import by_kind, grade, load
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
BUGS = {"bug_a": ("[:500]", "[:40]"), "bug_b": ("(5)", "(150)")}


@pytest.fixture(scope="module")
def round_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("round")
    for v in exam.VERSIONS:
        (root / "knn" / v).mkdir(parents=True)
        old, new = BUGS.get(v, ("", ""))
        (root / "knn" / v / "pipeline.py").write_text(PIPE.replace(old, new) if old else PIPE)
        (root / "knn" / v / "prep.py").write_text(PREP)
    (root / "knn" / "PAPER.md").write_text("5 nearest neighbours on 500 rows.")
    (root / "knn" / "NOTES.json").write_text("{}")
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
    exam.build(round_dir, tmp_path / "cases", ("satimage",), 1, faults, 1)
    exam.pack(round_dir, tmp_path / "pack", tmp_path / "key", 0)
    for folder, (_, v) in json.loads((tmp_path / "key").read_text()).items():
        reader, name = folder.split("/")
        fix = [{"file": "pipeline.py", "old": BUGS[v][1], "new": BUGS[v][0]}] if v in BUGS else []
        (tmp_path / f"{reader}.json").write_text(json.dumps({name: fix}))
    exam.judge(round_dir, tmp_path / "cases", tmp_path / "key", tmp_path, tmp_path / "out", faults)
    rows = load(tmp_path / "out")
    assert {r["kind"] for r in rows} == set(exam.KINDS)
    assert [r["verdict"] for r in rows] == [r["truth"] for r in rows]
    elsewhere = [r | {"codebase": "other", "dataset": "other"} for r in rows]
    result = grade(rows, elsewhere * 3)
    assert result["methods"]["triage"]["right"] == 1.0
    assert result["methods"]["triage"]["true_claims_accused"] == 0.0


def test_score_gives_each_kind_equal_say():
    kind = np.array(["bug"] * 9 + ["luck"])
    right = np.array([True] * 9 + [False])
    assert by_kind(right, kind, np.ones(10)) == 0.5


def test_repair_leaves_the_original_alone(round_dir, tmp_path):
    before = (round_dir / "knn/bug_a/pipeline.py").read_text()
    assert not repair(round_dir / "knn/bug_a",
                      [{"file": "pipeline.py", "old": "[:40]", "new": "[:500]"}], tmp_path / "x")
    assert (round_dir / "knn/bug_a/pipeline.py").read_text() == before
