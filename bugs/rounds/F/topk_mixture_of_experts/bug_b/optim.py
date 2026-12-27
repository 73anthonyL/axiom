"""AdamW, gradient clipping and the learning-rate schedule."""

import numpy as np


def clip_grad_norm(params, max_norm):
    """Rescale all gradients so that their joint L2 norm is at most max_norm."""
    total = np.sqrt(sum(float(np.sum(p.grad**2)) for p in params))
    if total > max_norm:
        for p in params:
            p.grad *= max_norm / total
    return total


class WarmupCosine:
    """Linear warm-up to the peak rate, then cosine decay to zero.

    ``total_steps`` counts optimiser updates.
    """

    def __init__(self, peak_lr, total_steps, warmup_fraction):
        self.peak_lr = peak_lr
        self.total_steps = total_steps
        self.warmup_steps = max(1, int(round(warmup_fraction * total_steps)))
        self.step_count = 0

    def current(self):
        t = self.step_count
        if t < self.warmup_steps:
            return self.peak_lr * (t + 1) / self.warmup_steps
        progress = (t - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
        return 0.5 * self.peak_lr * (1.0 + np.cos(np.pi * min(progress, 1.0)))

    def advance(self):
        self.step_count += 1


class AdamW:
    """Adam with bias correction and decoupled weight decay."""

    def __init__(self, params, beta1, beta2, eps, weight_decay):
        self.params = params
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0
        self.m = [np.zeros_like(p.value) for p in params]
        self.v = [np.zeros_like(p.value) for p in params]

    def step(self, lr):
        self.t += 1
        correct1 = 1.0 - self.beta1**self.t
        correct2 = 1.0 - self.beta2**self.t
        for p, m, v in zip(self.params, self.m, self.v):
            m *= self.beta1
            m += (1.0 - self.beta1) * p.grad
            v *= self.beta2
            v += (1.0 - self.beta2) * p.grad**2
            if p.decay:
                p.value -= lr * self.weight_decay * p.value
            p.value -= lr * (m / correct1) / (np.sqrt(v / correct2) + self.eps)
