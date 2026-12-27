"""Minibatch training loop."""
import numpy as np

from average import WeightAverage
from losses import cross_entropy
from optim import AdamW, warmup_cosine


def iterate_minibatches(n, batch_size, rng):
    order = rng.permutation(n)
    for start in range(0, n, batch_size):
        idx = order[start:start + batch_size]
        if len(idx) > 1:
            yield idx


def train(model, X, y, cfg, rng):
    """Train in place and leave the averaged weights in the model."""
    n = X.shape[0]
    optimiser = AdamW(model.parameters(), cfg)
    averager = WeightAverage(model, cfg.ema_decay)
    steps_per_epoch = sum(1 for _ in iterate_minibatches(n, cfg.batch_size, np.random.default_rng(0)))
    total = cfg.epochs * steps_per_epoch

    step = 0
    history = []
    for _ in range(cfg.epochs):
        running = 0.0
        for idx in iterate_minibatches(n, cfg.batch_size, rng):
            logits = model.forward(X[idx], train=True)
            loss, grad = cross_entropy(logits, y[idx])
            model.backward(grad)
            optimiser.step(warmup_cosine(step, total, cfg))
            averager.update()
            running += loss * len(idx)
            step += 1
        history.append(running / n)

    averager.apply()
    return history
