"""Encoder and projection head, with hand-written forward and backward passes."""

import numpy as np


def he_init(n_in, n_out, rng):
    return rng.normal(0.0, np.sqrt(2.0 / n_in), size=(n_in, n_out))


class RandomCorruption:
    """Replace each entry, with probability `rate`, by the same column of a random reference row."""

    def __init__(self, reference, rate, rng):
        self.reference = reference
        self.rate = rate
        self.rng = rng

    def __call__(self, X):
        n, d = X.shape
        swap = self.rng.random((n, d)) < self.rate
        donors = self.rng.integers(0, len(self.reference), size=(n, d))
        return np.where(swap, self.reference[donors, np.arange(d)], X)


class Encoder:
    """x -> relu(W1) -> relu(W2) = h, the representation; h -> W3 = z, the projection.

    In training mode the input goes through `corruption` first, so that two passes over the same
    rows give two different views of them.
    """

    def __init__(self, n_in, n_hidden, n_repr, n_proj, corruption, rng):
        self.corruption = corruption
        self.training = True
        self.params = {
            "W1": he_init(n_in, n_hidden, rng), "b1": np.zeros(n_hidden),
            "W2": he_init(n_hidden, n_repr, rng), "b2": np.zeros(n_repr),
            "W3": he_init(n_repr, n_proj, rng), "b3": np.zeros(n_proj),
        }
        self._cache = None

    def train(self):
        self.training = True
        return self

    def eval(self):
        self.training = False
        return self

    def represent(self, X):
        """Return h for the rows of X."""
        p = self.params
        if self.training:
            X = self.corruption(X)
        a1 = np.maximum(X @ p["W1"] + p["b1"], 0.0)
        h = np.maximum(a1 @ p["W2"] + p["b2"], 0.0)
        self._cache = (X, a1, h)
        return h

    def project(self, X):
        """Return z for the rows of X."""
        p = self.params
        return self.represent(X) @ p["W3"] + p["b3"]

    def backward(self, dz):
        """Gradients of all parameters, given dLoss/dz for the last call of `project`."""
        p = self.params
        X, a1, h = self._cache
        grads = {"W3": h.T @ dz, "b3": dz.sum(axis=0)}
        d2 = (dz @ p["W3"].T) * (h > 0)
        grads["W2"] = a1.T @ d2
        grads["b2"] = d2.sum(axis=0)
        d1 = (d2 @ p["W2"].T) * (a1 > 0)
        grads["W1"] = X.T @ d1
        grads["b1"] = d1.sum(axis=0)
        return grads
