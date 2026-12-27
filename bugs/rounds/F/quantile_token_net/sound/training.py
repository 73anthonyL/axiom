"""Mini-batch training for a fixed number of epochs."""

import numpy as np

from losses import cross_entropy
from optim import AdamW, WarmupCosine


def accuracy(net, tokens, labels):
    """Fraction of rows whose most likely class is the label."""
    return float(np.mean(net.predict(tokens) == labels))


def minibatches(n, batch_size, rng):
    """Shuffled index blocks covering all n rows; the last one may be short."""
    order = rng.permutation(n)
    return [order[start : start + batch_size] for start in range(0, n, batch_size)]


def fit(net, tokens, labels, cfg, rng):
    """Train ``net`` in place for ``cfg.epochs`` epochs.

    Returns the mean training loss of every epoch.
    """
    opt = AdamW(net, cfg.beta1, cfg.beta2, cfg.eps, cfg.weight_decay)
    schedule = WarmupCosine(cfg.lr, warmup=cfg.warmup_epochs, total=cfg.epochs)

    losses = []
    for epoch in range(cfg.epochs):
        batches = minibatches(labels.size, cfg.batch_size, rng)
        running = 0.0
        for i, rows in enumerate(batches):
            logits = net.forward(tokens[rows])
            loss, grad = cross_entropy(logits, labels[rows], cfg.label_smoothing)
            net.backward(grad)
            opt.step(lr=schedule(epoch + i / len(batches)))
            running += loss * rows.size
        losses.append(running / labels.size)
    return losses
