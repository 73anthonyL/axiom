"""Validation of the arrays handed to the pipeline."""
import numpy as np


def check_split(X, y, name):
    """Return (X, y, n_classes) as float and int arrays.

    Raises ValueError on shapes that do not match, non-finite inputs or
    labels that are not non-negative integers.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if X.ndim != 2:
        raise ValueError(f"{name}: inputs must be a 2-d array")
    if y.ndim != 1 or len(y) != len(X):
        raise ValueError(f"{name}: need one label per row")
    if len(y) == 0:
        raise ValueError(f"{name}: split is empty")
    if not np.isfinite(X).all():
        raise ValueError(f"{name}: inputs contain NaN or infinity")
    labels = y.astype(int)
    if (labels != y).any() or labels.min() < 0:
        raise ValueError(f"{name}: labels must be integers starting at 0")
    return X, labels, int(labels.max()) + 1
