"""Feature preparation for the network."""
import numpy as np


class Standardiser:
    """Column-wise centring and scaling with statistics from the training split.

    Columns with (numerically) no spread are centred only, so that they become
    zero on the training data instead of dividing by zero.
    """

    def __init__(self, clip=8.0, tiny=1e-8):
        self.clip = clip
        self.tiny = tiny
        self.mean_ = None
        self.scale_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        spread = X.std(axis=0)
        self.scale_ = np.where(spread > self.tiny, spread, 1.0)
        return self

    def transform(self, X):
        if self.mean_ is None:
            raise RuntimeError("fit must be called before transform")
        Z = (np.asarray(X, dtype=np.float64) - self.mean_) / self.scale_
        return np.clip(Z, -self.clip, self.clip)


def number_of_classes(ytr, yte):
    return int(max(ytr.max(), yte.max())) + 1
