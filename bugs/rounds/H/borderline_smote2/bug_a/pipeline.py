"""Borderline-SMOTE-2 in front of a nearest neighbour classifier."""

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from borderline_smote import BorderlineSMOTE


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
    scaler = StandardScaler().fit(Xtr)
    Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)

    sampler = BorderlineSMOTE(kind="borderline-2", k_neighbors=5, m_neighbors=10,
                              random_state=seed)
    Xres, yres = sampler.fit_resample(Xtr, ytr)

    clf = KNeighborsClassifier(n_neighbors=5).fit(Xres, yres)
    return float(np.mean(clf.predict(Xte) == yte))
