"""Random Fourier features approximating a Gaussian kernel."""
import numpy as np


def median_distance(Z, sample, rng):
    """Median Euclidean distance between pairs of a random subset of rows."""
    idx = rng.choice(len(Z), size=min(sample, len(Z)), replace=False)
    S = Z[idx]
    sq = (S ** 2).sum(axis=1)
    D = sq[:, None] + sq[None, :] - 2.0 * (S @ S.T)
    upper = D[np.triu_indices(len(S), k=1)]
    med = float(np.sqrt(max(np.median(upper), 0.0)))
    return med if med > 0 else 1.0


class FourierMap:
    """z(x) = sqrt(2 / D) cos(x W + b), with W ~ N(0, 1 / sigma^2)."""

    def __init__(self, n_inputs, n_outputs, sigma, rng):
        self.W = rng.standard_normal((n_inputs, n_outputs)) / sigma
        self.b = rng.uniform(0.0, 2.0 * np.pi, size=n_outputs)
        self.norm = np.sqrt(2.0 / n_outputs)

    def __call__(self, Z):
        return (self.norm * np.cos(Z @ self.W + self.b)).astype(np.float32)
