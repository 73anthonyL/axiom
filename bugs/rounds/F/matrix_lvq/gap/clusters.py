"""Starting prototypes: k-means run separately inside every class."""

import numpy as np

from distances import squared_distances


def spread_start(X, k, rng):
    """k-means++ seeding: later centres are drawn far from earlier ones."""
    centres = [X[rng.integers(X.shape[0])]]
    for _ in range(1, k):
        gap = squared_distances(X, np.array(centres)).min(axis=1)
        total = gap.sum()
        p = gap / total if total > 0 else None
        centres.append(X[rng.choice(X.shape[0], p=p)])
    return np.array(centres)


def kmeans(X, k, iters, rng):
    """Lloyd's algorithm; a centre that loses all its rows stays where it is."""
    centres = spread_start(X, k, rng)
    for _ in range(iters):
        nearest = squared_distances(X, centres).argmin(axis=1)
        for c in range(k):
            members = nearest == c
            if members.any():
                centres[c] = X[members].mean(axis=0)
    return centres


def class_prototypes(X, y, n_classes, per_class, iters, rng):
    """Return (prototypes, labels), with ``per_class`` centres for every class.

    A class with fewer rows than that gets one centre per row, and a class
    without training rows gets none.
    """
    blocks, labels = [], []
    for c in range(n_classes):
        rows = X[y == c]
        k = min(per_class, rows.shape[0])
        if k == 0:
            continue
        blocks.append(kmeans(rows, k, iters, rng))
        labels.append(np.full(k, c))
    return np.concatenate(blocks), np.concatenate(labels)
