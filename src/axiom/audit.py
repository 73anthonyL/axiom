"""Is something wrong with the data files? Never runs the pipeline under suspicion.

If the paper split one dataset at random, nothing about a row should tell which file it is in. Each
test compares the two files on something a damaged file disturbs. Together they raise a false alarm
on a sound random split at most ALPHA of the time. They do not apply to splits by time or by group,
and damage done to both files alike before the split leaves no trace here.
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold

ALPHA = 0.01
IMPLAUSIBLE = 0.1
TESTS = ("SIZE", "REPEATS", "COLUMNS", "LABELS", "CLASSES")


def implausible_labels(X, y, seed: int = 0) -> np.ndarray:
    """Rows whose label a trusted model, trained on other rows from both files, finds unlikely.

    Counting unlikely labels beats counting disagreements: on a hard dataset the model disagrees
    with many correct labels, but seldom gives one less than IMPLAUSIBLE.
    """
    counts = np.bincount(y)
    fold_y = np.where(counts[y] < 5, counts.argmax(), y)  # too few to spread over five folds
    given = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, fold_y):
        trees = ExtraTreesClassifier(100, min_samples_leaf=2, random_state=seed).fit(X[a], y[a])
        proba = np.zeros((len(b), len(counts)))
        proba[:, trees.classes_] = trees.predict_proba(X[b])
        given[b] = proba[np.arange(len(b)), y[b]]
    return given < IMPLAUSIBLE


def p_same_rate(hit_a, n_a, hit_b, n_b) -> float:
    return float(stats.fisher_exact([[hit_a, n_a - hit_a], [hit_b, n_b - hit_b]])[1])


def p_repeats(Xtr, Xte, seed: int = 0) -> float:
    """Do test rows reappear in the training file more often than training rows repeat?

    A random half of the training file plays the part of the test file for comparison.
    """
    order = np.random.default_rng(seed).permutation(len(Xtr))
    half = len(Xtr) // 2
    seen = {r.tobytes() for r in Xtr[order[:half]]}
    inside = sum(r.tobytes() in seen for r in Xtr[order[half:]])
    across = sum(r.tobytes() in seen for r in Xte)
    return p_same_rate(across, len(Xte), inside, len(Xtr) - half)


def p_columns(Xtr, Xte) -> float:
    """Smallest per-column p-value for a different distribution, corrected for the columns."""
    ps = [stats.ks_2samp(a, b).pvalue for a, b in zip(Xtr.T, Xte.T) if np.ptp(np.r_[a, b]) > 0]
    return float(min(1.0, min(ps) * len(ps)))


def p_classes(ytr, yte) -> float:
    k = max(ytr.max(), yte.max()) + 1
    table = np.array([np.bincount(ytr, minlength=k), np.bincount(yte, minlength=k)])
    return float(stats.chi2_contingency(table[:, table.sum(0) > 0])[1])


def audit(Xtr, ytr, Xte, yte, stated_sizes: tuple[int, int] | None = None) -> dict:
    """P-value per test, and the names of those that fail. `stated_sizes` comes from the paper."""
    Xtr, Xte = np.asarray(Xtr, float), np.asarray(Xte, float)
    odd = implausible_labels(np.vstack([Xtr, Xte]), np.concatenate([ytr, yte]))
    n = len(ytr)
    sizes = stated_sizes is None or tuple(stated_sizes) == (n, len(yte))
    p = {"SIZE": 1.0 if sizes else 0.0, "REPEATS": p_repeats(Xtr, Xte),
         "COLUMNS": p_columns(Xtr, Xte),
         "LABELS": p_same_rate(odd[:n].sum(), n, odd[n:].sum(), len(yte)),
         "CLASSES": p_classes(ytr, yte)}
    statistical = len(TESTS) - 1  # SIZE is a comparison, not a statistical test
    return {"p": p, "failed": [t for t in TESTS if p[t] < ALPHA / statistical]}
