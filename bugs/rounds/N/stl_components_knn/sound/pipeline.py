"""Nearest neighbours on the remainder of a seasonal-trend decomposition.

Every row is read as a series of its columns. A robust seasonal-trend decomposition takes
the seasonal and trend parts out; the remainder that is left describes the row.
"""

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from stl import STLSeriesTransformer

MAX_TRAIN = 250
MAX_POINTS = 12


def shorten(X):
    """Average neighbouring columns until at most MAX_POINTS are left."""
    parts = np.array_split(np.arange(X.shape[1]), min(X.shape[1], MAX_POINTS))
    return np.column_stack([X[:, p].mean(axis=1) for p in parts])


def remainder(X):
    period = 4 if X.shape[1] >= 8 else 2
    # one inner pass for each robustness pass, as the authors of STL recommend
    stl = STLSeriesTransformer(
        period, robust=True, inner_iter=1, outer_iter=2, output="resid"
    )
    return np.array([stl.transform(row) for row in X])


def pipeline(Xtr, ytr, Xte, yte, seed):
    rng = np.random.RandomState(seed)
    keep = rng.permutation(len(Xtr))[:MAX_TRAIN]
    Xtr, ytr = Xtr[keep], ytr[keep]

    scaler = StandardScaler().fit(Xtr)
    Ztr = remainder(shorten(scaler.transform(Xtr)))
    Zte = remainder(shorten(scaler.transform(Xte)))

    knn = KNeighborsClassifier(n_neighbors=5).fit(Ztr, ytr)
    return float(np.mean(knn.predict(Zte) == yte))
