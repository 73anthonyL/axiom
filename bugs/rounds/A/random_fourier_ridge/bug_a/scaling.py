"""Input scaling."""
import numpy as np


def fit_scaler(X):
    """Return a function applying the training standardisation.

    Columns that are constant on the training rows map to zero.
    """
    X = np.asarray(X, dtype=float)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    live = std > 1e-12
    inverse = np.where(live, 1.0 / np.where(live, std, 1.0), 0.0)

    def apply(A):
        return (np.asarray(A, dtype=float) - mean) * inverse

    return apply
