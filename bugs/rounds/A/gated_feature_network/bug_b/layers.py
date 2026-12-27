"""Forward and backward passes of the building blocks."""
import numpy as np


def sigmoid(a):
    return 1.0 / (1.0 + np.exp(-a))


def softmax(S):
    S = S - S.max(axis=1, keepdims=True)
    P = np.exp(S)
    return P / P.sum(axis=1, keepdims=True)


class Linear:
    def __init__(self, n_in, n_out, rng):
        self.W = rng.normal(0.0, np.sqrt(2.0 / n_in), size=(n_in, n_out))
        self.b = np.zeros(n_out)

    def forward(self, X):
        self.X = X
        return X @ self.W + self.b

    def backward(self, dS):
        self.dW = self.X.T @ dS / len(dS)
        self.db = dS.mean(axis=0)
        return dS @ self.W.T


class ReLU:
    def forward(self, X):
        self.mask = X > 0
        return X * self.mask

    def backward(self, dH):
        return dH * self.mask


class Dropout:
    """Inverted dropout: rescaled while training, identity otherwise."""

    def __init__(self, rate, rng):
        self.rate = rate
        self.rng = rng

    def forward(self, H, training):
        if not training or self.rate == 0.0:
            self.scale = 1.0
            return H
        self.scale = (self.rng.random(H.shape) >= self.rate) / (1.0 - self.rate)
        return H * self.scale

    def backward(self, dH):
        return dH * self.scale


class FeatureGate:
    """One learned multiplier sigmoid(a_j) per input feature."""

    def __init__(self, n_features, init=2.0):
        self.a = np.full(n_features, init)

    def values(self):
        return sigmoid(self.a)

    def forward(self, X):
        self.X = X
        self.g = self.values()
        return X * self.g

    def backward(self, dZ):
        self.da = (dZ * self.X).sum(axis=0) * self.g * (1.0 - self.g)
