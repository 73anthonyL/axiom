"""Input scaling, label encoding and mini-batch iteration."""

import numpy as np


class Standardizer:
    """Zero-mean, unit-variance scaling with statistics from the fitted array.

    Columns that take a single value in the fitted array are removed.
    """

    def __init__(self):
        self.keep = None
        self.mean = None
        self.scale = None

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.keep = X.max(axis=0) > X.min(axis=0)
        kept = X[:, self.keep]
        self.mean = kept.mean(axis=0)
        self.scale = kept.std(axis=0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        return (X[:, self.keep] - self.mean) / self.scale


def count_classes(y):
    """Number of classes for integer labels 0..k-1."""
    return int(np.max(y)) + 1


def batches_per_epoch(n_rows, batch_size):
    return int(np.ceil(n_rows / batch_size))


def iterate_minibatches(X, y, batch_size, rng):
    """Yield one shuffled pass over the rows; the last batch may be short."""
    order = rng.permutation(len(X))
    for start in range(0, len(X), batch_size):
        rows = order[start:start + batch_size]
        yield X[rows], y[rows]
