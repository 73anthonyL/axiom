"""Quantile binning of the input columns."""

import numpy as np


class QuantileBinner:
    """Map every column to integer codes 0..n_bins-1 with cut points from the fitted rows.

    Code b means that exactly b cut points lie strictly below the value. Columns with few distinct
    values, constant ones included, get fewer cut points and use only the lower codes.
    """

    def __init__(self, n_bins):
        self.n_bins = n_bins
        self.cuts_ = None

    def fit(self, X):
        levels = np.linspace(0.0, 1.0, self.n_bins + 1)[1:-1]
        self.cuts_ = []
        for j in range(X.shape[1]):
            values = np.unique(X[:, j])
            midpoints = 0.5 * (values[1:] + values[:-1])
            if len(midpoints) >= self.n_bins:
                midpoints = np.unique(np.quantile(X[:, j], levels))
            self.cuts_.append(midpoints)
        return self

    def transform(self, X):
        codes = np.empty(X.shape, dtype=np.int64)
        for j, cuts in enumerate(self.cuts_):
            codes[:, j] = np.searchsorted(cuts, X[:, j], side="left")
        return codes
