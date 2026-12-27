"""Logistic regression on the quartiles of nested intervals of every row.

Every row is read as a series of its columns. The whole series, its halves and its quarters
are each described by their lower quartile, median and upper quartile.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from stats import median, quantile25, quantile75

DEPTH = 3
MIN_POINTS = 2


def intervals(n_timepoints):
    """Bounds of the dyadic intervals that hold at least MIN_POINTS points."""
    bounds = []
    for level in range(DEPTH):
        cuts = [i * n_timepoints // 2**level for i in range(2**level + 1)]
        bounds += [(a, b) for a, b in zip(cuts, cuts[1:]) if b - a >= MIN_POINTS]
    return bounds


def features(X):
    bounds = intervals(X.shape[1])
    return np.array(
        [
            [f(row[a:b]) for a, b in bounds for f in (quantile25, median, quantile75)]
            for row in X
        ]
    )


def pipeline(Xtr, ytr, Xte, yte, seed):
    scaler = StandardScaler().fit(Xtr)
    Ztr, Zte = features(scaler.transform(Xtr)), features(scaler.transform(Xte))

    quartiles = StandardScaler().fit(Ztr)
    clf = LogisticRegression(max_iter=1000, random_state=seed)
    clf.fit(quartiles.transform(Ztr), ytr)
    return float(np.mean(clf.predict(quartiles.transform(Zte)) == yte))
