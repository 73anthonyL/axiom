import json
import subprocess
import sys

import numpy as np
import pytest

from axiom.pipeline import load_task
from axiom.triage import agrees, decide, matters, reaches, repair, run_folder, spread, triage

GOOD = "    return float((KNeighborsClassifier(5).fit(a, ytr).predict(b) == yte).mean())\n"
BAD = "    return float((KNeighborsClassifier(5).fit(a[:60], ytr[:60]).predict(b) == yte).mean())\n"
HEAD = """from sklearn.neighbors import KNeighborsClassifier

from prep import scale


def pipeline(Xtr, ytr, Xte, yte, seed):
    a, b = scale(Xtr, Xte)
"""
PREP = """def scale(a, b):
    s = a.std(0) + 1e-9
    return (a - a.mean(0)) / s, (b - a.mean(0)) / s
"""
FIX = [{"file": "pipeline.py", "old": "a[:60], ytr[:60]", "new": "a, ytr"}]


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    root = tmp_path_factory.mktemp("code")
    for name, last in (("good", GOOD), ("bad", BAD)):
        (root / name).mkdir()
        (root / name / "pipeline.py").write_text(HEAD + last)
        (root / name / "prep.py").write_text(PREP)
    Xtr, ytr, Xte, yte = load_task("satimage")
    np.savez(root / "data.npz", Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
    stale = np.where(np.arange(len(yte)) % 8 == 0, (yte + 1) % 6, yte)
    np.savez(root / "stale.npz", Xtr=Xtr, ytr=ytr, Xte=Xte, yte=stale)
    return root, run_folder(root / "good", root / "data.npz", [0])[0], (len(ytr), len(yte))


def diagnose(made, code, mistakes=(), claim_shift=0.0, data="data.npz", choices=()):
    root, honest, sizes = made
    return triage(root / code, root / data, honest + claim_shift, 0.004, 5, sizes,
                  {"mistakes": list(mistakes), "open_choices": list(choices)}, range(2))["verdict"]


def test_the_four_verdicts(made):
    assert diagnose(made, "good") == "LUCK"
    assert diagnose(made, "bad", FIX) == "BUG"
    assert diagnose(made, "good", claim_shift=0.05) == "CLAIM"
    assert diagnose(made, "good", data="stale.npz") == "DATA"


def test_an_unstated_setting_excuses_the_paper_only_if_it_can_reach_the_claim(made):
    rows = [{"file": "pipeline.py", "old": "a[:60], ytr[:60]", "setting": "rows used",
             "values": ["a[:200], ytr[:200]", "a, ytr"]}]
    assert diagnose(made, "bad", choices=rows) == "UNSTATED"
    assert diagnose(made, "bad", choices=rows, claim_shift=0.05) == "CLAIM"
    assert reaches([0.8, 0.9], 0.85, 0.01) and not reaches([0.8, 0.9], 0.95, 0.01)


def test_a_repair_that_does_not_close_the_gap_is_no_excuse(made):
    harmless = [{"file": "prep.py", "old": "1e-9", "new": "1e-8"}]
    assert diagnose(made, "good", harmless, claim_shift=0.05) == "CLAIM"
    assert diagnose(made, "bad", FIX, claim_shift=0.05) == "CLAIM"


def test_repairs_that_do_not_fit_are_reported_not_guessed(made, tmp_path):
    root = made[0]
    wrong = [{"file": "pipeline.py", "old": "no such text", "new": "x"},
             {"file": "../data.npz", "old": "a", "new": "b"},
             {"file": "prep.py", "old": "", "new": "x"}]
    assert repair(root / "good", wrong, tmp_path / "out") == wrong
    assert (tmp_path / "out/pipeline.py").read_text() == (root / "good/pipeline.py").read_text()


def test_broken_repair_does_not_crash_the_diagnosis(made):
    broken = [{"file": "pipeline.py", "old": "return float", "new": "return flaot"}]
    assert diagnose(made, "good", broken, claim_shift=0.05) == "CLAIM"


def test_agreement_widens_with_noise_and_narrows_with_runs():
    assert agrees([0.90], 0.91, 0.004, 5) and not agrees([0.90] * 8, 0.91, 0.004, 5)
    assert agrees([0.90] * 8, 0.91, 0.01, 5)
    assert agrees([0.88, 0.92] * 4, 0.915, 0.004, 5)  # our own reruns show that seeds matter


def test_a_mistake_cannot_hide_behind_the_chaos_it_causes():
    unstable = [0.67, 0.71, 0.67, 0.68, 0.675, 0.355, 0.70, 0.58]
    assert matters(unstable, [0.75, 0.75, 0.75, 0.74, 0.73, 0.72, 0.74, 0.72], 0.754)


def test_a_paper_with_one_number_lends_no_spread():
    runs = [0.88, 0.92] * 4
    assert spread(runs, 0.5, 1) == pytest.approx(np.std(runs, ddof=1))
    assert spread([0.9], 0.0, 1) == spread([0.9] * 8, 0.0, 5) == 0.004


def test_a_repair_matters_only_if_it_moves_the_score_towards_the_claim():
    before = [0.80, 0.82, 0.81, 0.83]
    up = [x + 0.03 for x in before]
    assert matters(before, up, 0.85)
    assert not matters(up, before, 0.85)
    assert not matters(before, [x + 0.001 for x in before], 0.85)


def test_loose_agreement_does_not_clear_known_defects():
    assert decide(True, True, [], False) == "BUG"
    assert decide(True, False, ["LABELS"], False) == "DATA"
    assert decide(True, False, [], False) == "LUCK"


def test_decide_never_accuses_when_something_else_explains_the_miss():
    for as_found in (True, False):
        for repaired in (True, False):
            for failed in ([], ["LABELS"]):
                for open_ in (True, False):
                    accused = decide(as_found, repaired, failed, open_) == "CLAIM"
                    assert accused == (not (as_found or repaired or failed or open_))


def test_command_line(made, tmp_path):
    root, honest, _ = made
    (tmp_path / "f.json").write_text(json.dumps({"mistakes": FIX}))
    args = ["--code", root / "bad", "--data", root / "data.npz", "--claim", honest,
            "--reading", tmp_path / "f.json"]
    out = subprocess.run([sys.executable, "-m", "axiom.triage", *map(str, args)],
                         capture_output=True, text=True, check=True)
    assert json.loads(out.stdout)["verdict"] == "BUG"
