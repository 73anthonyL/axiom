"""Quantile binning: every column becomes a small integer code."""

import numpy as np

N_BINS = 16


class QuantileBinner:
    """Codes 0 .. N_BINS-1 from per-column quantiles of the training rows.

    A column with few distinct values gets fewer edges, and a constant column
    gets a single code, so no scaling is needed beforehand.
    """

    def fit(self, X):
        levels = np.linspace(0.0, 1.0, N_BINS + 1)[1:-1]
        self.edges = [np.unique(np.quantile(col, levels)) for col in X.T]
        return self

    def transform(self, X):
        codes = np.empty(X.shape, dtype=np.int32)
        for j, edges in enumerate(self.edges):
            codes[:, j] = np.searchsorted(edges, X[:, j], side="left")
        return codes
