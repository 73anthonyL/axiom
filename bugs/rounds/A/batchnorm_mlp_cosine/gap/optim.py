"""AdamW and the learning-rate schedule."""
import math

import numpy as np


class WarmupCosine:
    """Linear warm-up followed by cosine decay, evaluated per update step."""

    def __init__(self, peak, total_steps, warmup_fraction=0.1, floor=0.0):
        self.peak = peak
        self.floor = floor
        self.total = max(1, total_steps)
        self.warmup = max(1, int(round(warmup_fraction * self.total)))

    def __call__(self, step):
        if step < self.warmup:
            return self.peak * (step + 1) / self.warmup
        progress = (step - self.warmup) / max(1, self.total - self.warmup)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return self.floor + (self.peak - self.floor) * cosine


class AdamW:
    def __init__(self, parameters, beta1=0.9, beta2=0.99, eps=1e-8, weight_decay=0.02):
        self.parameters = parameters
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.first = [np.zeros_like(p.value) for p in parameters]
        self.second = [np.zeros_like(p.value) for p in parameters]
        self.count = 0

    def step(self, lr):
        self.count += 1
        fix1 = 1.0 - self.beta1 ** self.count
        fix2 = 1.0 - self.beta2 ** self.count
        for p, m, v in zip(self.parameters, self.first, self.second):
            m *= self.beta1
            m += (1.0 - self.beta1) * p.grad
            v *= self.beta2
            v += (1.0 - self.beta2) * p.grad ** 2
            if p.decay:
                p.value *= 1.0 - lr * self.weight_decay
            p.value -= lr * (m / fix1) / (np.sqrt(v / fix2) + self.eps)
