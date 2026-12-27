"""Column scaling. All statistics come from the training split."""
import numpy as np


class Standardizer:
    """Zero mean and unit variance per column.

    A column that is constant on the training rows carries no information, so
    its scale is set to one and it maps to zero.
    """

    def __init__(self):
        self.mean_ = None
        self.scale_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or len(X) == 0:
            raise ValueError("expected a non-empty 2-d array")
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        constant = np.ptp(X, axis=0) == 0
        self.scale_ = np.where(constant, 1.0, std)
        return self

    def transform(self, X):
        if self.mean_ is None:
            raise RuntimeError("call fit before transform")
        X = np.asarray(X, dtype=np.float64)
        if X.shape[1] != len(self.mean_):
            raise ValueError("column count differs from the training data")
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def prepare(Xtr, Xte):
    """Scale both splits with the training statistics."""
    scaler = Standardizer()
    Ztr = scaler.fit_transform(Xtr)
    Zte = scaler.transform(Xte)
    return Ztr, Zte
