"""Layers with hand-written forward and backward passes.

Every layer keeps what its backward pass needs from the latest forward call and
accumulates nothing: ``grads`` is overwritten on each backward call.
"""
import numpy as np


class Layer:
    def __init__(self):
        self.params = {}
        self.grads = {}

    def forward(self, x, train):
        raise NotImplementedError

    def backward(self, grad):
        raise NotImplementedError


class Linear(Layer):
    def __init__(self, n_in, n_out, rng, gain=np.sqrt(2.0)):
        super().__init__()
        std = gain / np.sqrt(n_in)
        self.params["W"] = (rng.standard_normal((n_in, n_out)) * std).astype(np.float32)
        self.params["b"] = np.zeros(n_out, dtype=np.float32)
        self._x = None

    def forward(self, x, train):
        self._x = x
        return x @ self.params["W"] + self.params["b"]

    def backward(self, grad):
        self.grads["W"] = self._x.T @ grad
        self.grads["b"] = grad.sum(axis=0)
        return grad @ self.params["W"].T


class LayerNorm(Layer):
    def __init__(self, width, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.params["gamma"] = np.ones(width, dtype=np.float32)
        self.params["beta"] = np.zeros(width, dtype=np.float32)
        self._cache = None

    def forward(self, x, train):
        mean = x.mean(axis=1, keepdims=True)
        inv = 1.0 / np.sqrt(x.var(axis=1, keepdims=True) + self.eps)
        normed = (x - mean) * inv
        self._cache = (normed, inv)
        return normed * self.params["gamma"] + self.params["beta"]

    def backward(self, grad):
        normed, inv = self._cache
        self.grads["gamma"] = (grad * normed).sum(axis=0)
        self.grads["beta"] = grad.sum(axis=0)
        scaled = grad * self.params["gamma"]
        centred = scaled - scaled.mean(axis=1, keepdims=True)
        radial = normed * (scaled * normed).mean(axis=1, keepdims=True)
        return (centred - radial) * inv


class ReLU(Layer):
    def __init__(self):
        super().__init__()
        self._mask = None

    def forward(self, x, train):
        self._mask = x > 0
        return x * self._mask

    def backward(self, grad):
        return grad * self._mask


class Dropout(Layer):
    """Inverted dropout: kept units are rescaled during training."""

    def __init__(self, rate, rng):
        super().__init__()
        self.rate = rate
        self.rng = rng
        self._mask = None

    def forward(self, x, train):
        if not train or self.rate <= 0.0:
            self._mask = None
            return x
        keep = 1.0 - self.rate
        self._mask = (self.rng.random(x.shape, dtype=np.float32) < keep) / np.float32(keep)
        return x * self._mask

    def backward(self, grad):
        if self._mask is None:
            return grad
        return grad * self._mask
