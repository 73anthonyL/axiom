"""Trainable arrays and the two layer types used by the network."""

import numpy as np


class Parameter:
    """An array together with its accumulated gradient."""

    def __init__(self, value, decay):
        self.value = value
        self.grad = np.zeros_like(value)
        self.decay = decay

    def zero_grad(self):
        self.grad[...] = 0.0


def he_normal(rng, shape, fan_in):
    return rng.normal(0.0, np.sqrt(2.0 / fan_in), size=shape)


class Linear:
    """Ordinary affine map for inputs of shape (rows, features)."""

    def __init__(self, n_in, n_out, init_std, rng):
        self.weight = Parameter(rng.normal(0.0, init_std, size=(n_in, n_out)), True)
        self.bias = Parameter(np.zeros(n_out), False)
        self._x = None

    def parameters(self):
        return [self.weight, self.bias]

    def forward(self, x):
        self._x = x
        return x @ self.weight.value + self.bias.value

    def backward(self, grad_out):
        self.weight.grad += self._x.T @ grad_out
        self.bias.grad += grad_out.sum(axis=0)


class ExpertBank:
    """All experts evaluated together.

    Every expert is a network with one ReLU hidden layer and its own weights.
    The leading axis of each weight array indexes the expert, so the output has
    shape (experts, rows, classes). In training mode hidden units are dropped at
    random and the survivors are scaled up to keep the expected activation.
    """

    def __init__(self, n_experts, n_in, n_hidden, n_out, dropout, rng):
        self.dropout = dropout
        self.rng = rng
        self.w1 = Parameter(he_normal(rng, (n_experts, n_in, n_hidden), n_in), True)
        self.b1 = Parameter(np.zeros((n_experts, 1, n_hidden)), False)
        self.w2 = Parameter(he_normal(rng, (n_experts, n_hidden, n_out), n_hidden), True)
        self.b2 = Parameter(np.zeros((n_experts, 1, n_out)), False)
        self._x = None
        self._hidden = None
        self._slope = None

    def parameters(self):
        return [self.w1, self.b1, self.w2, self.b2]

    def forward(self, x, training):
        self._x = x
        pre = np.matmul(x[None, :, :], self.w1.value) + self.b1.value
        self._slope = (pre > 0.0).astype(pre.dtype)
        if training and self.dropout > 0.0:
            kept = self.rng.random(pre.shape) >= self.dropout
            self._slope *= kept / (1.0 - self.dropout)
        self._hidden = pre * self._slope
        return np.matmul(self._hidden, self.w2.value) + self.b2.value

    def backward(self, grad_out):
        self.w2.grad += np.matmul(self._hidden.transpose(0, 2, 1), grad_out)
        self.b2.grad += grad_out.sum(axis=1, keepdims=True)
        grad_hidden = np.matmul(grad_out, self.w2.value.transpose(0, 2, 1))
        grad_hidden = grad_hidden * self._slope
        self.w1.grad += np.matmul(self._x.T[None, :, :], grad_hidden)
        self.b1.grad += grad_hidden.sum(axis=1, keepdims=True)
