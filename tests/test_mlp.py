import warnings

import numpy as np
import pytest
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from axiom.mlp import fit_predict
from axiom.pipeline import load_task


@pytest.mark.parametrize("name", ["digits", "vehicle", "phoneme"])
def test_matches_sklearn_mean_and_spread(name):
    Xtr, ytr, Xte, yte = load_task(name)
    s = StandardScaler().fit(Xtr)
    Xtr, Xte = s.transform(Xtr), s.transform(Xte)
    k = ytr.max() + 1
    ours = [np.mean(fit_predict(Xtr, ytr, Xte, k, i, 30) == yte) for i in range(12)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = [MLPClassifier((32,), max_iter=30, learning_rate_init=5e-3, batch_size=64, tol=0,
                             n_iter_no_change=999, alpha=0, random_state=i).fit(Xtr, ytr)
               .score(Xte, yte) for i in range(12)]
    assert abs(np.mean(ours) - np.mean(ref)) < 0.01
    assert 0.4 < np.std(ours) / np.std(ref) < 2.5


def test_same_seed_same_predictions():
    Xtr, ytr, Xte, _ = load_task("vehicle")
    a, b = (fit_predict(Xtr, ytr, Xte, 4, 7, 3) for _ in range(2))
    assert (a == b).all()
