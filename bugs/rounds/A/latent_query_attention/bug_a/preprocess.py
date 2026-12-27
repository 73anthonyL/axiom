"""Column scaling and target encoding."""

import numpy as np

CLIP = 5.0


class ColumnScaler:
    """Zero mean, unit variance per column; constant columns become zero."""

    def fit(self, X):
        self.mean = X.mean(axis=0)
        std = X.std(axis=0)
        self.std = np.where(std > 1e-12, std, 1.0)
        return self

    def transform(self, X):
        Z = (X - self.mean) / self.std
        return np.clip(Z, -CLIP, CLIP).astype(np.float32)


def one_hot(y, k):
    Y = np.zeros((len(y), k), dtype=np.float32)
    Y[np.arange(len(y)), y] = 1.0
    return Y
