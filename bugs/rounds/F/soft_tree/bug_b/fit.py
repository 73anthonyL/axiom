"""Mini-batch training loop."""
import numpy as np

from adam import Adam
from annealing import beta_at
from objective import loss_and_grads
from tree import SoftTree


def fit_tree(X, y, n_classes, cfg, seed):
    """Train for a fixed number of epochs and return the tree and loss curve."""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    tree = SoftTree(cfg.depth, X.shape[1], n_classes, rng)
    opt = Adam(tree.params, cfg.lr, cfg.adam_beta1, cfg.adam_beta2,
               cfg.adam_eps)
    curve = []
    for epoch in range(cfg.epochs):
        tree.beta = beta_at(epoch, cfg.epochs, cfg.beta_start, cfg.beta_end)
        order = rng.permutation(n)
        total = 0.0
        for start in range(0, n, cfg.batch_size):
            idx = order[start:start + cfg.batch_size]
            loss, grads = loss_and_grads(tree, X[idx], y[idx],
                                         cfg.balance_weight, cfg.weight_l2)
            opt.step(tree.params, grads)
            total += loss * len(idx)
        curve.append(total / n)
    return tree, curve
