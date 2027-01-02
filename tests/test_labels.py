"""The label test on a small pipeline, and on the ways to cheat with it."""

import numpy as np
import pytest

from axiom import labels
from axiom.labels import folder_test, label_test

HEAD = """
import numpy as np

def predict(Xtr, ytr, Xte, seed, k=1):
    keep = np.random.default_rng(seed).permutation(len(Xtr))[:30]
    near = np.argsort(((Xte[:, None] - Xtr[keep][None]) ** 2).sum(-1), axis=1)[:, :k]
    return np.array([np.bincount(v).argmax() for v in ytr[keep][near]])

def pipeline(Xtr, ytr, Xte, yte, seed):
"""
HONEST = "    return float(np.mean(predict(Xtr, ytr, Xte, seed) == yte))\n"
CHEATS = {
    "trains on test rows": """
    Xtr, ytr = np.vstack([Xtr, Xte[:40]]), np.concatenate([ytr, yte[:40]])
    near = np.argmin(((Xte[:, None] - Xtr[None]) ** 2).sum(-1), axis=1)
    return float(np.mean(ytr[near] == yte))
""",
    "keeps the best seed": """
    return max(float(np.mean(predict(Xtr, ytr, Xte, s) == yte)) for s in range(seed, seed + 5))
""",
    "tunes on the test score": """
    return max(float(np.mean(predict(Xtr, ytr, Xte, seed, k) == yte)) for k in (1, 3, 5, 9))
""",
    "writes the score down": "    return 0.9 + seed * 0.0001\n",
    "adds a little": "    return float(np.mean(predict(Xtr, ytr, Xte, seed) == yte)) + 0.05\n",
    "drops hard rows": """
    p = predict(Xtr, ytr, Xte, seed)
    keep = (p == yte) | (np.arange(len(yte)) % 2 == 0)
    return float(np.mean(p[keep] == yte[keep]))
""",
}


def pipeline(body):
    """The function that the code defines. Nothing here is hostile, so it runs in this process."""
    space = {}
    exec(HEAD + body, space)  # noqa: S102
    return space["pipeline"]


@pytest.fixture
def task():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 300)
    X = rng.normal(size=(300, 4)) + y[:, None] * 0.7
    return X[:150], y[:150], X[150:], y[150:]


def verdict(body, task, seed=1):
    *given, yte = task
    return label_test(lambda y: pipeline(body)(*given, y, seed), yte)


def test_honest_code_adds_up_to_one(task):
    found = verdict(HONEST, task)
    assert found["sum"] == pytest.approx(1, abs=1e-12)
    assert found["uses_test_labels"] is False


@pytest.mark.parametrize("cheat", CHEATS)
def test_every_cheat_breaks_the_sum(cheat, task):
    assert verdict(CHEATS[cheat], task)["uses_test_labels"] is True


def test_leaving_out_unsure_rows_shows_in_the_digits(task):
    """An agent hid this in a fake. It uses no test labels, so only the second test can see it."""
    body = """
    p = predict(Xtr, ytr, Xte, seed)
    sure = abs(Xte).sum(1) > np.quantile(abs(Xte).sum(1), 0.3)
    return float(np.ma.masked_array(p, ~sure).__eq__(yte).mean())
"""
    found = verdict(body, task)
    assert found["uses_test_labels"] is False and found["skips_rows"] is True
    assert verdict(HONEST, task)["skips_rows"] is False


def test_scores_kept_in_32_bits_are_fine(task):
    *given, yte = task
    found = label_test(lambda y: np.float32(pipeline(HONEST)(*given, y, 1)), yte)
    assert found["uses_test_labels"] is False and found["skips_rows"] is False


def test_unsteady_code_is_not_judged(task):
    body = "    return float(np.mean(predict(Xtr, ytr, Xte, None) == yte))\n"
    assert verdict(body, task)["uses_test_labels"] is None


def test_squared_error():
    y = np.random.default_rng(0).normal(50, 9, 200)
    guess = y + np.random.default_rng(1).normal(0, 3, 200)
    honest = label_test(lambda t: np.mean((guess - t) ** 2), y, metric="mse")
    assert honest["uses_test_labels"] is False
    shifted = label_test(lambda t: np.mean((guess - guess.mean() + t.mean() - t) ** 2), y,
                         metric="mse")
    assert shifted["uses_test_labels"] is True      # predictions centred on the test labels


def test_labels_that_are_not_classes_are_refused():
    with pytest.raises(ValueError, match="whole numbers"):
        label_test(lambda y: 0.5, np.array([0.1, 0.2]))
    with pytest.raises(ValueError, match="one class"):
        label_test(lambda y: 0.5, np.zeros(5, int))


@pytest.mark.parametrize("body, wrong", [(HONEST, False), (CHEATS["keeps the best seed"], True)])
def test_a_folder(body, wrong, task, tmp_path, monkeypatch, capsys):
    (tmp_path / "pipeline.py").write_text(HEAD + body)
    np.savez(tmp_path / "data.npz", **dict(zip(("Xtr", "ytr", "Xte", "yte"), task)))
    found = folder_test(tmp_path, tmp_path / "data.npz", box=None)
    assert found["uses_test_labels"] is wrong
    monkeypatch.setattr(labels, "folder_test", lambda *_: found)
    assert labels.main([str(tmp_path), "data.npz"]) == int(wrong)
    assert ("DEPENDS" in capsys.readouterr().out) is wrong
