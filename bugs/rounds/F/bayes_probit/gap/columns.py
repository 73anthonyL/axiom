"""Column handling: drop constants, then standardise on the training split."""
import numpy as np


class ColumnScaler:
    """Keeps the columns that vary in training and standardises them."""

    def __init__(self):
        self.keep = None
        self.mean = None
        self.std = None

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or len(X) < 2:
            raise ValueError("need a matrix with at least two rows")
        self.keep = np.ptp(X, axis=0) > 0
        if not self.keep.any():
            # degenerate input: keep one column so shapes stay valid
            self.keep[0] = True
        kept = X[:, self.keep]
        self.mean = kept.mean(axis=0)
        std = kept.std(axis=0)
        self.std = np.where(std > 0, std, 1.0)
        return self

    def transform(self, X):
        if self.keep is None:
            raise RuntimeError("scaler has not been fitted")
        X = np.asarray(X, dtype=np.float64)
        return (X[:, self.keep] - self.mean) / self.std

    @property
    def n_kept(self):
        return int(self.keep.sum())
