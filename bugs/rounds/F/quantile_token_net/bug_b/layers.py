"""Layers with hand-written forward and backward passes.

A layer keeps its arrays in ``params`` and writes gradients of the same shape
to ``grads``. ``forward`` stores what ``backward`` needs.
"""

import numpy as np


class Layer:
    """Base class: a layer without parameters."""

    def __init__(self):
        self.params = {}
        self.grads = {}

    def forward(self, x, train):
        raise NotImplementedError

    def backward(self, grad):
        raise NotImplementedError


class TokenEmbedding(Layer):
    """Look up one vector per token and lay the vectors of a row side by side."""

    def __init__(self, n_tokens, dim, rng):
        super().__init__()
        self.dim = dim
        self.params["table"] = rng.normal(0.0, 1.0 / np.sqrt(dim), size=(n_tokens, dim))

    def forward(self, tokens, train):
        self.tokens = tokens
        vectors = self.params["table"][tokens]
        return vectors.reshape(tokens.shape[0], -1)

    def backward(self, grad):
        per_token = grad.reshape(*self.tokens.shape, self.dim)
        table_grad = np.zeros_like(self.params["table"])
        np.add.at(table_grad, self.tokens, per_token)
        self.grads["table"] = table_grad
        return None


class Dense(Layer):
    """Affine map with He-normal weights and zero bias."""

    def __init__(self, n_in, n_out, rng, gain=2.0):
        super().__init__()
        self.params["weight"] = rng.normal(0.0, np.sqrt(gain / n_in), size=(n_in, n_out))
        self.params["bias"] = np.zeros(n_out)

    def forward(self, x, train):
        self.x = x
        return x @ self.params["weight"] + self.params["bias"]

    def backward(self, grad):
        self.grads["weight"] = self.x.T @ grad
        self.grads["bias"] = grad.sum(axis=0)
        return grad @ self.params["weight"].T


class LayerNorm(Layer):
    """Normalise each row to zero mean and unit variance, then rescale."""

    def __init__(self, width, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.params["scale"] = np.ones(width)
        self.params["shift"] = np.zeros(width)

    def forward(self, x, train):
        centred = x - x.mean(axis=1, keepdims=True)
        self.inv_std = 1.0 / np.sqrt((centred**2).mean(axis=1, keepdims=True) + self.eps)
        self.z = centred * self.inv_std
        return self.z * self.params["scale"] + self.params["shift"]

    def backward(self, grad):
        self.grads["scale"] = (grad * self.z).sum(axis=0)
        self.grads["shift"] = grad.sum(axis=0)
        g = grad * self.params["scale"]
        g_mean = g.mean(axis=1, keepdims=True)
        gz_mean = (g * self.z).mean(axis=1, keepdims=True)
        return (g - g_mean - self.z * gz_mean) * self.inv_std


class Relu(Layer):
    def forward(self, x, train):
        self.active = x > 0
        return x * self.active

    def backward(self, grad):
        return grad * self.active


class Dropout(Layer):
    """Inverted dropout: kept units are scaled up while training."""

    def __init__(self, rate, rng):
        super().__init__()
        self.rate = rate
        self.rng = rng
        self.mask = None

    def forward(self, x, train):
        if not train or self.rate == 0.0:
            self.mask = None
            return x
        keep = 1.0 - self.rate
        self.mask = (self.rng.random(x.shape, dtype=np.float32) < keep) / keep
        return x * self.mask

    def backward(self, grad):
        return grad if self.mask is None else grad * self.mask
