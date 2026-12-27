"""Random Fourier features for a Gaussian (RBF) kernel.

    k(x, x') = exp(-||x - x'||^2 / (2 l^2))

is approximated by the inner product of sqrt(2/M) cos(W x + c) with rows of W
drawn from N(0, I / l^2) and phases c uniform on [0, 2 pi).
"""
import numpy as np


def kernel_lengthscale(Z, factor):
    """Length scale proportional to the root of the input dimension."""
    return factor * np.sqrt(Z.shape[1])


class RandomFourierMap:
    def __init__(self, n_inputs, n_features, lengthscale, rng):
        if lengthscale <= 0:
            raise ValueError("length scale must be positive")
        self.n_features = n_features
        self.frequencies = rng.standard_normal((n_inputs, n_features)) / lengthscale
        self.phases = rng.uniform(0.0, 2.0 * np.pi, size=n_features)
        self.amplitude = np.sqrt(2.0 / n_features)

    def __call__(self, Z):
        """Design matrix with a leading column of ones for the intercept."""
        waves = self.amplitude * np.cos(Z @ self.frequencies + self.phases)
        ones = np.ones((len(Z), 1))
        return np.hstack([ones, waves])
