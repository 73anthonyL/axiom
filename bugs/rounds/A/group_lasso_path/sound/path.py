"""Training along a path of growing group-lasso penalties."""

import numpy as np

from data import minibatches
from optim import MomentumSGD, shrink_groups


def penalty_grid(smallest, largest, n_penalties):
    """An unpenalised first stage, then `n_penalties` geometrically spaced values."""
    return np.concatenate([[0.0], np.geomspace(smallest, largest, n_penalties)])


def fit_path(net, train, monitor, penalties, epochs_per_penalty, batch_size, lr, momentum, rng):
    """Train `net` through the penalties in the given order, each stage starting from the last.

    The accuracy on `monitor` is measured after every epoch. On return `net` holds the weights
    with the highest such accuracy (the earliest ones in a tie). Returns that accuracy.
    """
    X, y = train
    best_accuracy, best_params = -1.0, None
    for penalty in penalties:
        opt = MomentumSGD(net.params, lr, momentum)
        for _ in range(epochs_per_penalty):
            for xb, yb in minibatches(X, y, batch_size, rng):
                _, grads = net.loss_and_grads(xb, yb)
                opt.step(grads)
                shrink_groups(net.params["W1"], lr * penalty)
            accuracy = net.accuracy(*monitor)
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_params = {k: v.copy() for k, v in net.params.items()}
    net.params = best_params
    return best_accuracy
