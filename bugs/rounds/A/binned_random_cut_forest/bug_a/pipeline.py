"""Binned random-cut forest: bin the columns, grow, vote, score."""

import numpy as np

from binning import QuantileBinner
from forest import RandomCutForest


def pipeline(Xtr, ytr, Xte, yte, seed) -> float:
    n_classes = int(ytr.max()) + 1
    binner = QuantileBinner().fit(Xtr)
    C_train, C_test = binner.transform(Xtr), binner.transform(Xte)

    forest = RandomCutForest(seed).fit(C_train, ytr, n_classes)
    return float(np.mean(forest.predict(C_test) == yte))
