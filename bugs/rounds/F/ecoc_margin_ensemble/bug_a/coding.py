"""Sparse ternary output codes.

Rows of the matrix are classes and columns are binary problems.  An entry of +1
or -1 puts the class on that side of the problem; 0 leaves its rows out.
"""
import numpy as np


def code_length(n_classes, factor):
    if n_classes == 2:
        return 1
    return int(np.ceil(factor * np.log2(n_classes)))


def random_column(n_classes, zero_probability, rng):
    """One column that has at least one positive and one negative class."""
    side = 0.5 * (1.0 - zero_probability)
    while True:
        col = rng.choice([-1, 0, 1], size=n_classes, p=[side, zero_probability, side])
        if (col == 1).any() and (col == -1).any():
            return col


def row_separation(M):
    """Smallest generalised Hamming distance between two class codewords."""
    product = M @ M.T
    dist = 0.5 * (M.shape[1] - product)
    np.fill_diagonal(dist, np.inf)
    return float(dist.min())


def build_code(n_classes, cfg, rng):
    """Best of several random matrices, judged by row separation."""
    if n_classes == 2:
        return np.array([[-1.0], [1.0]])
    length = code_length(n_classes, cfg.code_length_factor)
    best, best_score = None, -np.inf
    for _ in range(cfg.code_trials):
        columns = [random_column(n_classes, cfg.zero_probability, rng) for _ in range(length)]
        M = np.stack(columns, axis=1).astype(np.float64)
        score = row_separation(M)
        if score > best_score:
            best, best_score = M, score
    return best
