"""One step function per column and class, and the update of a single column."""
import numpy as np


def bin_sums(codes, values, size):
    """Sum the rows of `values` (n by k) within each of `size` bins."""
    k = values.shape[1]
    flat = (codes[:, None] * k + np.arange(k)).ravel()
    return np.bincount(flat, weights=values.ravel(), minlength=size * k).reshape(size, k)


def smooth_neighbours(table, weight):
    """Blend each bin with the average of its two neighbours (ends are repeated)."""
    if weight <= 0.0 or table.shape[0] < 3:
        return table
    left = np.vstack([table[:1], table[:-1]])
    right = np.vstack([table[1:], table[-1:]])
    return (1.0 - weight) * table + weight * 0.5 * (left + right)


def newton_update(codes, grad, hess, size, cfg):
    """Ridge-penalised Newton step for every bin of one column."""
    rows = np.maximum(np.bincount(codes, minlength=size), 1)[:, None]
    G = bin_sums(codes, grad, size) / rows
    H = bin_sums(codes, hess, size) / rows
    step = -G / (H + cfg.ridge)
    step = np.clip(step, -cfg.max_update, cfg.max_update)
    return cfg.learning_rate * smooth_neighbours(step, cfg.smoothing)


def centre(table, counts):
    """Make a shape function average to zero over the training rows.

    Returns the centred table and the removed offset, which belongs in the intercept.
    """
    offset = counts @ table / counts.sum()
    return table - offset, offset


class ShapeSet:
    """Intercepts plus the collection of per-column step functions."""

    def __init__(self, sizes, n_classes, intercept):
        self.intercept = np.array(intercept, dtype=np.float64)
        self.tables = [np.zeros((size, n_classes)) for size in sizes]

    def contribution(self, j, codes):
        return self.tables[j][codes]

    def scores(self, codes):
        out = np.tile(self.intercept, (codes.shape[0], 1))
        for j, table in enumerate(self.tables):
            out += table[codes[:, j]]
        return out
