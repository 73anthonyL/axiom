"""Checks of the arrays handed to the pipeline."""
import numpy as np


def check_inputs(X, name):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional array")
    if len(X) == 0:
        raise ValueError(f"{name} has no rows")
    if not np.all(np.isfinite(X)):
        raise ValueError(f"{name} contains missing or infinite values")
    return X


def check_labels(y, n_rows, name):
    y = np.asarray(y)
    if y.ndim != 1 or len(y) != n_rows:
        raise ValueError(f"{name} must hold one label per row")
    y = y.astype(np.int64)
    if y.min() < 0:
        raise ValueError(f"{name} must be non-negative")
    return y


def check_task(Xtr, ytr, Xte, yte):
    """Validate both splits together and return them as arrays."""
    Xtr = check_inputs(Xtr, "Xtr")
    Xte = check_inputs(Xte, "Xte")
    if Xtr.shape[1] != Xte.shape[1]:
        raise ValueError("training and test rows differ in the number of columns")
    ytr = check_labels(ytr, len(Xtr), "ytr")
    yte = check_labels(yte, len(Xte), "yte")
    return Xtr, ytr, Xte, yte
