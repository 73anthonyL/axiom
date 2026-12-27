"""Copy this file, rename it, and replace the example with your own silent bugs."""

import numpy as np
from sklearn.preprocessing import StandardScaler

from axiom.mlp import fit_predict


def example(Xtr, ytr, Xte, yte, seed, bug_seed):
    """One line on what is wrong. (This example has no bug: it is the sound pipeline.)"""
    scaler = StandardScaler().fit(Xtr)
    n_classes = int(max(ytr.max(), yte.max())) + 1
    pred = fit_predict(scaler.transform(Xtr), ytr, scaler.transform(Xte), n_classes, seed, 30)
    return float(np.mean(pred == yte))


BLIND_BUGS = {"example": example}
