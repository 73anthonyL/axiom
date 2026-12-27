"""Random Fourier features approximating a Gaussian kernel."""
import numpy as np


def variance_bandwidth(Z):
    """Bandwidth with 1 / (2 sigma^2) = 1 / (columns * variance of the inputs)."""
    sq = 0.5 * Z.shape[1] * float(Z.var())
    return float(np.sqrt(sq)) if sq > 0 else 1.0


class FourierMap:
    """z(x) = sqrt(2 / D) cos(x W + b), with W ~ N(0, 1 / sigma^2)."""

    def __init__(self, n_inputs, n_outputs, sigma, rng):
        self.W = rng.standard_normal((n_inputs, n_outputs)) / sigma
        self.b = rng.uniform(0.0, 2.0 * np.pi, size=n_outputs)
        self.norm = np.sqrt(2.0 / n_outputs)

    def __call__(self, Z):
        return (self.norm * np.cos(Z @ self.W + self.b)).astype(np.float32)
