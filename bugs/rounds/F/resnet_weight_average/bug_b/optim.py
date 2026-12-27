"""AdamW and the learning-rate schedule."""
import numpy as np


class AdamW:
    def __init__(self, params, cfg):
        self.params = params
        self.beta1 = cfg.beta1
        self.beta2 = cfg.beta2
        self.eps = cfg.eps
        self.weight_decay = cfg.weight_decay
        self.m = [np.zeros_like(layer.params[name]) for layer, name in params]
        self.v = [np.zeros_like(layer.params[name]) for layer, name in params]
        self.t = 0

    def step(self, lr):
        self.t += 1
        c1 = 1.0 - self.beta1 ** self.t
        c2 = 1.0 - self.beta2 ** self.t
        for i, (layer, name) in enumerate(self.params):
            g = layer.grads[name]
            p = layer.params[name]
            m = self.beta1 * self.m[i] + (1.0 - self.beta1) * g
            v = self.beta2 * self.v[i] + (1.0 - self.beta2) * g * g
            self.m[i], self.v[i] = m, v
            # Decoupled decay on weight matrices only.
            if name == "W":
                p *= 1.0 - lr * self.weight_decay
            p -= lr * (m / c1) / (np.sqrt(v / c2) + self.eps)


def warmup_cosine(step, total, cfg):
    """Linear warm-up followed by cosine decay to a small floor."""
    warm = max(1, int(round(cfg.warmup_fraction * total)))
    if step < warm:
        return cfg.lr * (step + 1) / warm
    progress = (step - warm) / max(1, total - warm)
    floor = cfg.min_lr_fraction
    return cfg.lr * (floor + (1.0 - floor) * 0.5 * (1.0 + np.cos(np.pi * progress)))
