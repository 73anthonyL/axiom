"""Stacked ensemble of small learners: entry point."""
import numpy as np

from preprocess import Standardizer
from stacking import StackedEnsemble
from metrics import accuracy


def pipeline(Xtr, ytr, Xte, yte, seed) -> float:
    """Fit the stack on the training split and return test accuracy."""
    rng = np.random.default_rng(seed)
    ytr = np.asarray(ytr).astype(int)
    yte = np.asarray(yte).astype(int)
    n_classes = int(ytr.max()) + 1

    scaler = Standardizer().fit(Xtr)
    Ztr = scaler.transform(Xtr)
    Zte = scaler.transform(Xte)

    stack = StackedEnsemble(n_classes=n_classes, n_folds=3, rng=rng)
    stack.fit(Ztr, ytr)
    return accuracy(yte, stack.predict(Zte))
