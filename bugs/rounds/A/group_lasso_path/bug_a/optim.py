"""Momentum SGD and the proximal step of the group lasso."""

import numpy as np


class MomentumSGD:
    """v <- mu v + g, p <- p - lr v, applied in place to a dict of arrays."""

    def __init__(self, params, lr, momentum):
        self.params = params
        self.lr = lr
        self.momentum = momentum
        self.velocity = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, grads):
        for k, g in grads.items():
            v = self.velocity[k]
            v *= self.momentum
            v += g
            self.params[k] -= self.lr * v


def shrink_groups(W, threshold):
    """Group soft-thresholding of the rows of W, in place.

    Every row is scaled by max(0, 1 - threshold / ||row||), which sets short rows to exactly zero.
    """
    norms = np.sqrt((W ** 2).sum(axis=1, keepdims=True))
    W *= np.maximum(0.0, 1.0 - threshold / np.maximum(norms, 1e-12))
