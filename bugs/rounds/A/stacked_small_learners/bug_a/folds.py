"""Stratified fold assignment."""
import numpy as np


def stratified_folds(y, n_folds, rng):
    """Return a fold id per row, with classes spread evenly over folds."""
    fold_of = np.empty(len(y), dtype=int)
    offset = 0
    for c in np.unique(y):
        rows = np.flatnonzero(y == c)
        rng.shuffle(rows)
        fold_of[rows] = (np.arange(len(rows)) + offset) % n_folds
        offset += len(rows)
    return fold_of


def fold_splits(fold_of, n_folds):
    """Yield (fit_rows, held_rows) index pairs."""
    for f in range(n_folds):
        held = np.flatnonzero(fold_of == f)
        fit = np.flatnonzero(fold_of != f)
        yield fit, held
