"""AdamW and the learning-rate schedule."""

import numpy as np


class WarmupCosine:
    """Linear warm-up to the base rate, then a half cosine down to zero.

    ``warmup`` and ``total`` are measured in the unit of the time that is passed
    to the call. The rate stays at zero once ``total`` is reached.
    """

    def __init__(self, base_lr, warmup, total):
        if not 0 <= warmup < total:
            raise ValueError("warm-up must be shorter than the whole run")
        self.base_lr = base_lr
        self.warmup = warmup
        self.total = total

    def __call__(self, time):
        if time < self.warmup:
            return self.base_lr * time / self.warmup
        done = min((time - self.warmup) / (self.total - self.warmup), 1.0)
        return 0.5 * self.base_lr * (1.0 + np.cos(np.pi * done))


class AdamW:
    """Adam with bias correction and decoupled weight decay.

    Decay applies to the dense weight matrices and the embedding table. Biases
    and the layer-norm parameters are not decayed.
    """

    DECAYED = ("weight", "table")

    def __init__(self, net, beta1, beta2, eps, weight_decay):
        self.net = net
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0
        self.m = {n: np.zeros_like(l.params[k]) for n, l, k in net.named_arrays()}
        self.v = {n: np.zeros_like(l.params[k]) for n, l, k in net.named_arrays()}

    def step(self, lr):
        """Apply one update from the gradients stored in the layers."""
        self.t += 1
        fix1 = 1.0 - self.beta1**self.t
        fix2 = 1.0 - self.beta2**self.t
        for name, layer, key in self.net.named_arrays():
            param, grad = layer.params[key], layer.grads[key]
            m, v = self.m[name], self.v[name]
            m += (1.0 - self.beta1) * (grad - m)
            v += (1.0 - self.beta2) * (grad * grad - v)
            if key in self.DECAYED:
                param *= 1.0 - lr * self.weight_decay
            param -= lr * (m / fix1) / (np.sqrt(v / fix2) + self.eps)
