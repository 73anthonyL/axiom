"""Columns are stored as 8-bit levels; one detector per class scores the rows and the lowest
outlier score gives the class."""

import numpy as np
from sklearn.preprocessing import KBinsDiscretizer

from ecod import ECOD

LEVELS = 8


def pipeline(Xtr, ytr, Xte, yte, seed):
    # equal-width levels, one byte per value as in a grey-scale image
    varying = Xtr.std(axis=0) > 0
    coder = KBinsDiscretizer(n_bins=LEVELS, encode="ordinal", strategy="uniform")
    Ltr = coder.fit_transform(Xtr[:, varying]).astype(np.uint8)
    Lte = coder.transform(Xte[:, varying]).astype(np.uint8)

    scores = [
        ECOD().fit(Ltr[ytr == c]).decision_function(Lte) for c in range(int(ytr.max()) + 1)
    ]
    return float(np.mean(np.argmin(scores, axis=0) == yte))
