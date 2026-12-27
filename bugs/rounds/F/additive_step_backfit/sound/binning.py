"""Quantile binning of each column, fitted on the training rows."""
import numpy as np


def column_edges(values, n_bins):
    """Interior cut points at equally spaced quantiles, duplicates removed."""
    levels = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    cuts = np.unique(np.quantile(values, levels))
    # A cut equal to the maximum would leave the last bin empty.
    return cuts[cuts < values.max()]


class QuantileBinner:
    def __init__(self, n_bins):
        self.n_bins = n_bins
        self.edges = None

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.edges = [column_edges(X[:, j], self.n_bins) for j in range(X.shape[1])]
        return self

    def transform(self, X):
        """Integer bin index of every entry; bins are closed on the right."""
        if self.edges is None:
            raise RuntimeError("QuantileBinner.fit must be called before transform")
        X = np.asarray(X, dtype=np.float64)
        codes = np.empty(X.shape, dtype=np.int64)
        for j, cuts in enumerate(self.edges):
            codes[:, j] = np.searchsorted(cuts, X[:, j], side="left")
        return codes

    def sizes(self):
        return [len(cuts) + 1 for cuts in self.edges]

    def occupancy(self, codes):
        """Number of rows falling in every bin of every column."""
        return [np.bincount(codes[:, j], minlength=size)
                for j, size in enumerate(self.sizes())]

    def informative(self):
        """Columns with at least two bins; constant columns are left out."""
        return [j for j, size in enumerate(self.sizes()) if size > 1]
