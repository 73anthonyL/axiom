"""Turn numeric columns into integer tokens.

Every kept column gets ``n_bins`` tokens of its own, so column j uses the ids
``j * n_bins`` to ``(j + 1) * n_bins - 1`` of one shared embedding table.
"""

import numpy as np


class QuantileTokenizer:
    """Equal-frequency binning, column by column."""

    def __init__(self, n_bins):
        if n_bins < 2:
            raise ValueError("need at least two bins")
        self.n_bins = n_bins
        self.keep = None
        self.edges = None

    def fit(self, X):
        """Learn which columns vary and where their inner bin edges lie."""
        X = np.asarray(X, dtype=np.float64)
        self.keep = np.flatnonzero(X.max(axis=0) > X.min(axis=0))
        if self.keep.size == 0:
            raise ValueError("every column is constant")
        levels = np.arange(1, self.n_bins) / self.n_bins
        self.edges = np.quantile(X[:, self.keep], levels, axis=0).T
        return self

    @property
    def n_columns(self):
        return self.keep.size

    @property
    def n_tokens(self):
        return self.keep.size * self.n_bins

    def transform(self, X):
        """Return an (n, n_columns) array of token ids."""
        X = np.asarray(X, dtype=np.float64)[:, self.keep]
        tokens = np.empty(X.shape, dtype=np.int64)
        for j, edges in enumerate(self.edges):
            # number of edges that are <= x, which runs from 0 to n_bins - 1
            tokens[:, j] = np.searchsorted(edges, X[:, j], side="right")
        return tokens + self.n_bins * np.arange(self.n_columns)
