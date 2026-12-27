"""Train one network through all cycles, saving a snapshot after each."""
from dataclasses import dataclass, field

import numpy as np

from network import MLP, cross_entropy
from optim import SGD
from schedule import CyclicCosine


@dataclass
class History:
    """What happened during training."""

    snapshots: list = field(default_factory=list)
    cycle_loss: list = field(default_factory=list)


def minibatches(n, batch_size, rng):
    """Yield index blocks covering a fresh shuffle of range(n)."""
    order = rng.permutation(n)
    for start in range(0, n, batch_size):
        yield order[start:start + batch_size]


def steps_per_epoch(n, batch_size):
    return (n + batch_size - 1) // batch_size


def train_snapshots(X, y, n_classes, cfg, seed):
    """Run the cyclic schedule and return the network and its history."""
    rng = np.random.default_rng(seed)
    n = len(X)
    net = MLP(cfg.layer_sizes(X.shape[1], n_classes), rng, cfg.dropout)
    opt = SGD(net.params, cfg.momentum, cfg.weight_decay, net.decay_mask())
    per_cycle = cfg.epochs_per_cycle * steps_per_epoch(n, cfg.batch_size)
    schedule = CyclicCosine(cfg.lr_max, cfg.lr_min, per_cycle)
    history = History()

    net.train()
    step = 0
    running, seen = 0.0, 0
    for _ in range(cfg.total_epochs):
        for idx in minibatches(n, cfg.batch_size, rng):
            probs, cache = net.forward(X[idx])
            grads = net.backward(probs, y[idx], cache)
            opt.step(net.params, grads, schedule(step))

            running += cross_entropy(probs, y[idx]) * len(idx)
            seen += len(idx)
            if schedule.ends_cycle(step):
                history.snapshots.append(net.snapshot())
                history.cycle_loss.append(running / seen)
                running, seen = 0.0, 0
            step += 1
    return net, history
