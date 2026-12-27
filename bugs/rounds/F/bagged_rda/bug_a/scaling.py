"""Column scaling learned from the training rows."""

import numpy as np


class WinsorScaler:
    """Limit each column to a central quantile range, then standardise it.

    ``tail`` is the share of training values beyond each of the two limits.
    Columns that are constant within the limits are dropped.
    """

    def __init__(self, tail):
        if not 0.0 <= tail < 0.5:
            raise ValueError("tail must lie in [0, 0.5)")
        self.tail = tail
        self.keep = None
        self.low = None
        self.high = None
        self.mean = None
        self.std = None

    def fit(self, X):
        """Learn the limits, and the mean and deviation of the limited columns."""
        low, high = np.quantile(X, [self.tail, 1.0 - self.tail], axis=0)
        self.keep = np.flatnonzero(high > low)
        if self.keep.size == 0:
            raise ValueError("every column is constant")
        self.low, self.high = low[self.keep], high[self.keep]
        limited = self.limit(X)
        self.mean = limited.mean(axis=0)
        self.std = limited.std(axis=0)
        return self

    def limit(self, X):
        """Kept columns, clipped to the learned limits."""
        return np.clip(X[:, self.keep], self.low, self.high)

    def transform(self, X):
        """Limited and standardised columns."""
        return (self.limit(X) - self.mean) / self.std
