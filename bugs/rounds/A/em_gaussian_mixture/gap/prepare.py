"""Scaling of the inputs before density estimation."""
import numpy as np


class Scaler:
    """Centre and scale by training statistics; drop columns that never vary."""

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        std = X.std(axis=0)
        self.keep = std > 1e-9
        self.mean = X[:, self.keep].mean(axis=0)
        self.std = std[self.keep]
        return self

    def __call__(self, X):
        X = np.asarray(X, dtype=np.float64)[:, self.keep]
        return (X - self.mean) / self.std
