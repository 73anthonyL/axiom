"""Column scaling, label targets and the tuning subset."""

import numpy as np


class ColumnScaler:
    """Standardises columns with the mean and standard deviation of the fitted
    array, and drops columns that are constant there."""

    def __init__(self):
        self.keep = None
        self.centre = None
        self.scale = None

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.keep = X.max(axis=0) > X.min(axis=0)
        kept = X[:, self.keep]
        self.centre = kept.mean(axis=0)
        self.scale = kept.std(axis=0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        return (X[:, self.keep] - self.centre) / self.scale


def label_targets(y, n_classes):
    """Centred one-hot targets and the class frequencies that were removed."""
    onehot = np.zeros((len(y), n_classes))
    onehot[np.arange(len(y)), y] = 1.0
    frequency = onehot.mean(axis=0)
    return onehot - frequency, frequency


def stratified_subset(y, size, rng):
    """Row indices of a random subset with roughly the class mix of y."""
    if len(y) <= size:
        return np.arange(len(y))
    order = rng.permutation(len(y))
    by_class = order[np.argsort(y[order], kind="stable")]
    picks = np.floor((np.arange(size) + rng.random()) * len(y) / size).astype(np.int64)
    return np.sort(by_class[picks])


def random_rows(n_rows, size, rng):
    """Row indices drawn uniformly without replacement, in ascending order."""
    return np.sort(rng.choice(n_rows, size=min(size, n_rows), replace=False))
