"""How strongly each column separates the classes, for column sampling."""

import numpy as np

FLOOR = 0.1


def separation(codes, y, n_classes):
    """Share of a column's variance that lies between the class means."""
    C = codes.astype(float)
    C -= C.mean(axis=0)
    total = (C * C).sum(axis=0)
    between = np.zeros(C.shape[1])
    for c in range(n_classes):
        members = C[y == c]
        if len(members):
            between += len(members) * members.mean(axis=0) ** 2
    return between / np.maximum(total, 1e-12)


def sampling_weights(codes, y, n_classes):
    """Square root of the separation, floored so that no column is ruled out.

    Columns that look useless one at a time can still matter jointly, hence
    the floor at FLOOR times the largest weight.
    """
    w = np.sqrt(separation(codes, y, n_classes))
    return np.maximum(w, FLOOR * w.max() + 1e-12)
