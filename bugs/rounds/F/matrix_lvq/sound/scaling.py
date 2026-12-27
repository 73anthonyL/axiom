"""Column scaling learned from the training rows."""

import numpy as np


class Standardizer:
    """Zero mean and unit variance, with extreme values clipped.

    Columns that are constant in the training rows are dropped.
    """

    def __init__(self, clip):
        self.clip = clip
        self.keep = None
        self.mean = None
        self.std = None

    def fit(self, X):
        """Learn which columns vary, and their means and standard deviations."""
        X = np.asarray(X, dtype=np.float64)
        self.keep = np.flatnonzero(X.max(axis=0) > X.min(axis=0))
        if self.keep.size == 0:
            raise ValueError("every column is constant")
        self.mean = X[:, self.keep].mean(axis=0)
        self.std = X[:, self.keep].std(axis=0)
        return self

    def transform(self, X):
        """Scale the kept columns and limit them to [-clip, clip]."""
        X = np.asarray(X, dtype=np.float64)[:, self.keep]
        return np.clip((X - self.mean) / self.std, -self.clip, self.clip)
