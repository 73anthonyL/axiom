"""Adam with decoupled weight decay, gradient clipping and a cosine schedule."""

import numpy as np


class CosineSchedule:
    """Linear warm-up to `peak`, then a half cosine down to zero."""

    def __init__(self, peak, warmup, total):
        self.peak, self.warmup, self.total = peak, warmup, total

    def at(self, t):
        if t < self.warmup:
            return self.peak * (t + 1) / self.warmup
        done = min(1.0, (t - self.warmup) / (self.total - self.warmup))
        return self.peak * 0.5 * (1.0 + np.cos(np.pi * done))


class AdamW:
    def __init__(self, layers, schedule, decay, betas=(0.9, 0.99), eps=1e-8, clip=1.0):
        self.layers = layers
        self.schedule, self.decay = schedule, decay
        self.b1, self.b2 = betas
        self.eps, self.clip = eps, clip
        self.t = 0
        self.m = [{k: np.zeros_like(v) for k, v in l.p.items()} for l in layers]
        self.v = [{k: np.zeros_like(v) for k, v in l.p.items()} for l in layers]

    def _clip_factor(self):
        total = sum(float(np.vdot(g, g)) for l in self.layers for g in l.g.values())
        return min(1.0, self.clip / (np.sqrt(total) + 1e-12))

    def step(self):
        lr = self.schedule.at(self.t)
        self.t += 1
        scale = self._clip_factor()
        fix1 = 1.0 - self.b1 ** self.t
        fix2 = 1.0 - self.b2 ** self.t
        for layer, m, v in zip(self.layers, self.m, self.v):
            for key, w in layer.p.items():
                g = layer.g[key] * scale
                m[key] = self.b1 * m[key] + (1.0 - self.b1) * g
                v[key] = self.b2 * v[key] + (1.0 - self.b2) * g * g
                update = (m[key] / fix1) / (np.sqrt(v[key] / fix2) + self.eps)
                if w.ndim == 2:
                    update = update + self.decay * w
                layer.p[key] = (w - lr * update).astype(np.float32)
