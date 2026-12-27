"""Scaling, the validation split, and batching."""

import numpy as np


def standardize(reference, *others):
    """Z-score all arrays with the column means and deviations of `reference`.

    Constant columns are only centred.
    """
    mean = reference.mean(axis=0)
    std = reference.std(axis=0)
    std = np.where(std > 1e-8, std, 1.0)
    return [(X - mean) / std for X in (reference, *others)]


def split_rows(y, val_fraction, rng):
    """Row indices of the fitting part and the validation part, stratified by class.

    Classes with fewer than two rows stay entirely in the fitting part.
    """
    fit_rows, val_rows = [], []
    for c in np.unique(y):
        rows = rng.permutation(np.flatnonzero(y == c))
        n_val = int(round(val_fraction * len(rows))) if len(rows) > 1 else 0
        n_val = min(n_val, len(rows) - 1)
        val_rows.append(rows[:n_val])
        fit_rows.append(rows[n_val:])
    return np.concatenate(fit_rows), np.concatenate(val_rows)


def minibatches(X, y, batch_size, rng):
    """Shuffled batches covering every row once."""
    order = rng.permutation(len(X))
    for start in range(0, len(X), batch_size):
        idx = order[start:start + batch_size]
        yield X[idx], y[idx]
