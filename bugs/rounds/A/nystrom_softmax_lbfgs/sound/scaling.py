"""Column scaling shared by the training and the test table."""

import numpy as np

LIMIT = 6.0


class ColumnScaler:
    """Zero mean, unit variance per column; constant columns become zero.

    Scaled values are clipped to [-LIMIT, LIMIT] so that a single extreme entry
    cannot dominate the distances.
    """

    def fit(self, X):
        self.mean = X.mean(axis=0)
        std = X.std(axis=0)
        self.std = np.where(std > 1e-12, std, 1.0)
        return self

    def transform(self, X):
        return np.clip((X - self.mean) / self.std, -LIMIT, LIMIT)
