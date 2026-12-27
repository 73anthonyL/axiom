"""Random Fourier features for the Gaussian kernel."""
import numpy as np


def median_distance(X, rng, max_rows=500):
    """Median Euclidean distance between training rows."""
    if len(X) > max_rows:
        X = X[rng.choice(len(X), size=max_rows, replace=False)]
    sq = (X ** 2).sum(axis=1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * X @ X.T
    upper = d2[np.triu_indices(len(X), k=1)]
    return float(np.sqrt(np.median(np.maximum(upper, 0.0))))


class FourierMap:
    """z(x) = sqrt(2 / D) cos(x W + b), approximating
    k(x, x') = exp(-||x - x'||^2 / (2 sigma^2)).
    """

    def __init__(self, n_inputs, n_features, sigma, seed):
        rng = np.random.default_rng([seed, 17])
        # frequencies follow N(0, sigma^-2 I)
        self.W = rng.normal(0.0, 1.0 / sigma ** 2, size=(n_inputs, n_features))
        self.b = rng.uniform(0.0, 2.0 * np.pi, size=n_features)
        self.norm = np.sqrt(2.0 / n_features)

    def __call__(self, X):
        return self.norm * np.cos(X @ self.W + self.b)
