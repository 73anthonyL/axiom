"""Per-column standardisation fitted on the training rows."""
import numpy as np


def column_statistics(X):
    """Return (centre, scale) for each column.

    Constant columns get scale one so that they become exactly zero.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError("expected a non-empty matrix")
    centre = X.mean(axis=0)
    scale = X.std(axis=0)
    flat = X.max(axis=0) == X.min(axis=0)
    scale[flat] = 1.0
    return centre, scale


def apply_statistics(X, centre, scale):
    X = np.asarray(X, dtype=np.float64)
    if X.shape[1] != centre.shape[0]:
        raise ValueError("column count does not match the statistics")
    return (X - centre) / scale


def standardise_split(Xtr, Xte):
    centre, scale = column_statistics(Xtr)
    return (apply_statistics(Xtr, centre, scale),
            apply_statistics(Xte, centre, scale))
