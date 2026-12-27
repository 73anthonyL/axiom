"""Column-wise standardisation fitted on training rows."""
import numpy as np


class Standardizer:
    """Zero mean, unit variance. Constant columns are removed."""

    def __init__(self, tol=1e-12):
        self.tol = tol
        self.mean_ = None
        self.scale_ = None
        self.keep_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        std = X.std(axis=0)
        self.keep_ = std > self.tol
        self.mean_ = X[:, self.keep_].mean(axis=0)
        self.scale_ = std[self.keep_]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return (X[:, self.keep_] - self.mean_) / self.scale_
