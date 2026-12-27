"""Layers with explicit backward passes.

Every layer keeps its parameters in `self.p` and the gradients of the last
backward pass in `self.g`, under the same keys. Shapes use

    n  rows in the batch      d  token width
    c  columns of the table   h  head width
    q  latent queries         k  classes
"""

import numpy as np


def glorot(rng, fan_in, fan_out, shape):
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, size=shape).astype(np.float32)


def softmax(S, axis):
    S = S - S.max(axis=axis, keepdims=True)
    E = np.exp(S)
    return E / E.sum(axis=axis, keepdims=True)


class ColumnTokens:
    """token_j = relu(x_j * scale_j + shift_j), one vector pair per column."""

    def __init__(self, c, d, rng):
        self.p = {
            "scale": rng.normal(0.0, 0.02, size=(c, d)).astype(np.float32),
            "shift": rng.uniform(-1.0, 1.0, size=(c, d)).astype(np.float32),
        }
        self.g = {}

    def forward(self, X):
        self.X = X[:, :, None]
        T = self.X * self.p["scale"] + self.p["shift"]
        self.on = T > 0
        return T * self.on

    def backward(self, dT):
        dT = dT * self.on
        self.g["scale"] = (dT * self.X).sum(axis=0)
        self.g["shift"] = dT.sum(axis=0)


class LatentQueryAttention:
    """q learned queries, each reading all column tokens of a row."""

    def __init__(self, d, h, q, rng):
        self.h = h
        self.p = {
            "query": rng.normal(0.0, 0.02, size=(q, h)).astype(np.float32),
            "key": glorot(rng, d, h, (d, h)),
            "value": glorot(rng, d, h, (d, h)),
        }
        self.g = {}

    def forward(self, T):
        n, c, d = T.shape
        self.T = T.reshape(-1, d)
        self.K = (self.T @ self.p["key"]).reshape(n, c, self.h)      # n c h
        self.V = (self.T @ self.p["value"]).reshape(n, c, self.h)    # n c h
        S = self.p["query"] @ self.K.transpose(0, 2, 1)              # n q c
        self.A = softmax(S / np.sqrt(self.h, dtype=np.float32), axis=2)
        return self.A @ self.V                                       # n q h

    def backward(self, dO):
        n, q, c = self.A.shape
        dV = self.A.transpose(0, 2, 1) @ dO                          # n c h
        dA = dO @ self.V.transpose(0, 2, 1)                          # n q c
        dS = self.A * (dA - (self.A * dA).sum(axis=2, keepdims=True))
        dS /= np.sqrt(self.h, dtype=np.float32)
        dK = dS.transpose(0, 2, 1) @ self.p["query"]                 # n c h
        dK, dV = dK.reshape(n * c, -1), dV.reshape(n * c, -1)
        self.g["query"] = (dS @ self.K).sum(axis=0)
        self.g["key"] = self.T.T @ dK
        self.g["value"] = self.T.T @ dV
        dT = dK @ self.p["key"].T + dV @ self.p["value"].T
        return dT.reshape(n, c, -1)


class Dense:
    def __init__(self, n_in, n_out, rng):
        self.p = {
            "W": glorot(rng, n_in, n_out, (n_in, n_out)),
            "b": np.zeros(n_out, dtype=np.float32),
        }
        self.g = {}

    def forward(self, H):
        self.H = H
        return H @ self.p["W"] + self.p["b"]

    def backward(self, dZ):
        self.g["W"] = self.H.T @ dZ
        self.g["b"] = dZ.sum(axis=0)
        return dZ @ self.p["W"].T


class Dropout:
    """Inverted dropout; `shape` sets which entries are dropped together."""

    def __init__(self, rate, rng):
        self.keep, self.rng = 1.0 - rate, rng

    def forward(self, H, shape, training):
        self.mask = None
        if not training:
            return H
        kept = self.rng.random(shape) < self.keep
        self.mask = kept.astype(np.float32) / np.float32(self.keep)
        return H * self.mask

    def backward(self, dH):
        return dH if self.mask is None else dH * self.mask
