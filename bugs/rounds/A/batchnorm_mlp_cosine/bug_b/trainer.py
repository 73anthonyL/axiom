"""Mini-batch training loop."""
import numpy as np

from network import cross_entropy
from optim import AdamW, WarmupCosine


def minibatches(n, batch_size, rng):
    """Shuffled index blocks; a short final block is dropped."""
    order = rng.permutation(n)
    size = min(batch_size, n)
    for start in range(0, n - size + 1, size):
        yield order[start:start + size]


def accuracy(net, X, y):
    return float(np.mean(net.predict(X) == y))


def train(net, X, y, config, rng):
    """Train for a fixed number of epochs; returns the per-epoch mean losses."""
    steps_per_epoch = max(1, len(X) // min(config["batch_size"], len(X)))
    schedule = WarmupCosine(config["lr"], steps_per_epoch * config["epochs"])
    optimiser = AdamW(net.parameters(), weight_decay=config["weight_decay"])
    history = []
    step = 0
    for _ in range(config["epochs"]):
        losses = []
        for idx in minibatches(len(X), config["batch_size"], rng):
            logits = net.forward(X[idx], training=True)
            loss, grad = cross_entropy(logits, y[idx], config["smoothing"])
            net.backward(grad)
            optimiser.step(schedule(len(history)))
            step += 1
            losses.append(loss)
        history.append(float(np.mean(losses)))
    return history
