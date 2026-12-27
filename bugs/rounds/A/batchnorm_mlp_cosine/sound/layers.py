"""Layers with hand-written forward and backward passes."""
import numpy as np


class Parameter:
    def __init__(self, value, decay):
        self.value = value
        self.grad = np.zeros_like(value)
        self.decay = decay


class Linear:
    def __init__(self, n_in, n_out, rng):
        scale = np.sqrt(2.0 / n_in)
        self.weight = Parameter(rng.standard_normal((n_in, n_out)) * scale, decay=True)
        self.bias = Parameter(np.zeros(n_out), decay=False)
        self._x = None

    def forward(self, x, training):
        self._x = x
        return x @ self.weight.value + self.bias.value

    def backward(self, grad):
        self.weight.grad = self._x.T @ grad
        self.bias.grad = grad.sum(axis=0)
        return grad @ self.weight.value.T

    def parameters(self):
        return [self.weight, self.bias]


class BatchNorm:
    """Batch normalisation with running statistics for inference."""

    def __init__(self, width, momentum=0.1, eps=1e-5):
        self.gain = Parameter(np.ones(width), decay=False)
        self.shift = Parameter(np.zeros(width), decay=False)
        self.momentum = momentum
        self.eps = eps
        self.running_mean = np.zeros(width)
        self.running_var = np.ones(width)
        self._cache = None

    def forward(self, x, training):
        if training:
            mean = x.mean(axis=0)
            var = x.var(axis=0)
            n = x.shape[0]
            self.running_mean += self.momentum * (mean - self.running_mean)
            self.running_var += self.momentum * (var * n / (n - 1) - self.running_var)
        else:
            mean, var = self.running_mean, self.running_var
        inv_std = 1.0 / np.sqrt(var + self.eps)
        z = (x - mean) * inv_std
        self._cache = (z, inv_std)
        return z * self.gain.value + self.shift.value

    def backward(self, grad):
        z, inv_std = self._cache
        self.gain.grad = (grad * z).sum(axis=0)
        self.shift.grad = grad.sum(axis=0)
        g = grad * self.gain.value
        return inv_std * (g - g.mean(axis=0) - z * (g * z).mean(axis=0))

    def parameters(self):
        return [self.gain, self.shift]


class ReLU:
    def __init__(self):
        self._mask = None

    def forward(self, x, training):
        self._mask = x > 0
        return x * self._mask

    def backward(self, grad):
        return grad * self._mask

    def parameters(self):
        return []
