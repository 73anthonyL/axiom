"""Stratified hold-out split of the training rows."""
import numpy as np


def holdout_split(y, fraction, rng):
    """Return (fit_rows, val_rows), holding out `fraction` of each class."""
    fit_rows, val_rows = [], []
    for c in np.unique(y):
        rows = rng.permutation(np.flatnonzero(y == c))
        n_val = max(1, int(round(fraction * len(rows))))
        val_rows.append(rows[:n_val])
        fit_rows.append(rows[n_val:])
    fit_rows = np.sort(np.concatenate(fit_rows))
    val_rows = np.sort(np.concatenate(val_rows))
    return fit_rows, val_rows
