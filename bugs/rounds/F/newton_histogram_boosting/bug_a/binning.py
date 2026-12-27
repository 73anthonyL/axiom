"""Quantile binning of raw feature columns."""

import numpy as np


class QuantileBinner:
    """Maps every column to small integer codes.

    Interior bin edges are quantiles of the fitted array. A value gets code b
    when exactly b edges lie strictly below it, so a column with a single
    distinct value always falls in one bin and can never be split.
    """

    def __init__(self, max_bins):
        self.max_bins = max_bins
        self.edges = None

    def fit(self, X):
        levels = np.linspace(0.0, 1.0, self.max_bins + 1)[1:-1]
        self.edges = []
        for column in np.asarray(X, dtype=np.float64).T:
            if column.max() == column.min():
                self.edges.append(np.empty(0))
            else:
                self.edges.append(np.unique(np.quantile(column, levels)))
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        codes = np.empty(X.shape, dtype=np.int64)
        for j, edges in enumerate(self.edges):
            codes[:, j] = np.searchsorted(edges, X[:, j], side="left")
        return codes
