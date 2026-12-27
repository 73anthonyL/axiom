"""Input scaling and batching."""

import numpy as np


class Standardizer:
    """Column-wise z-scoring with statistics taken from the rows given to `fit`."""

    def __init__(self, eps=1e-8):
        self.eps = eps
        self.mean_ = None
        self.scale_ = None

    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        scale = X.std(axis=0)
        # A constant column carries no information; leave it at zero after centring.
        self.scale_ = np.where(scale > self.eps, scale, 1.0)
        return self

    def transform(self, X):
        return (X - self.mean_) / self.scale_


def epoch_batches(n, batch_size, rng):
    """Yield shuffled index batches that cover the n rows once.

    A final batch with fewer than two rows is dropped, because a contrastive batch needs at least
    one negative.
    """
    order = rng.permutation(n)
    for start in range(0, n, batch_size):
        idx = order[start:start + batch_size]
        if len(idx) >= 2:
            yield idx
