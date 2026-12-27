"""Balanced random forest on an unbalanced training sample."""

import numpy as np

from balanced_forest import BalancedRandomForestClassifier


def make_unbalanced(X, y, rng, share=0.2):
    """Keep only a share of the rows of every second class."""
    keep = []
    for i, c in enumerate(np.unique(y)):
        rows = rng.permutation(np.flatnonzero(y == c))
        if i % 2:
            rows = rows[: max(12, int(share * len(rows)))]
        keep.append(rows)
    keep = np.sort(np.concatenate(keep))
    return X[keep], y[keep]


def pipeline(Xtr, ytr, Xte, yte, seed):
    rng = np.random.RandomState(seed)
    Xtr, ytr = make_unbalanced(Xtr, ytr, rng)

    clf = BalancedRandomForestClassifier(n_estimators=100, random_state=seed)
    clf.fit(Xtr, ytr)
    return float(np.mean(clf.predict(Xte) == yte))
