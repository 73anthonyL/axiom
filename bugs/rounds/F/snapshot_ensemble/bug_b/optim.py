"""Stochastic gradient descent with momentum and L2 weight decay."""
import numpy as np


class SGD:
    def __init__(self, params, momentum, weight_decay, decay_mask):
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.decay_mask = list(decay_mask)
        self.velocity = [np.zeros_like(p) for p in params]

    def step(self, params, grads, lr):
        """Update `params` in place."""
        for i, (p, g) in enumerate(zip(params, grads)):
            if self.decay_mask[i]:
                g = g + self.weight_decay * p
            v = self.velocity[i]
            v *= self.momentum
            v += lr * g
            p -= lr * v
