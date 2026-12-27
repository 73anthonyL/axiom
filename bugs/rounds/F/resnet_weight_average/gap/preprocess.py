"""Input preprocessing: standardise with training statistics, then clip."""
import numpy as np


class Standardiser:
    """Column-wise standardisation fitted on the training rows only."""

    def __init__(self, clip_value):
        self.clip_value = clip_value
        self.mean = None
        self.scale = None

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.mean = X.mean(axis=0)
        std = X.std(axis=0)
        constant = std <= 1e-12 * np.maximum(1.0, np.abs(self.mean))
        # A constant column carries no information; dividing by one leaves it at zero.
        self.scale = np.where(constant, 1.0, std)
        return self

    def transform(self, X):
        if self.mean is None:
            raise RuntimeError("Standardiser.fit must be called before transform")
        Z = (np.asarray(X, dtype=np.float64) - self.mean) / self.scale
        return np.clip(Z, -self.clip_value, self.clip_value).astype(np.float32)

    def fit_transform(self, X):
        return self.fit(X).transform(X)
