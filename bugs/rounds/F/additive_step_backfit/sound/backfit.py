"""Cyclic fitting of the additive model, one column at a time."""
import numpy as np

from history import FitHistory
from link import gradient_hessian, log_prior
from shapes import ShapeSet, centre, newton_update


def fit_additive(codes, Y, sizes, active, cfg, rng, history=None):
    """Backfit the shape functions on binned training data.

    Each visit to a column takes one Newton step against the current scores of
    the whole model, then re-centres that column's function.  Pass a
    ``FitHistory`` to keep the training loss of every cycle.
    """
    history = FitHistory() if history is None else history
    n, k = Y.shape
    model = ShapeSet(sizes, k, log_prior(Y))
    scores = np.tile(model.intercept, (n, 1))
    counts = [np.bincount(codes[:, j], minlength=sizes[j]).astype(np.float64)
              for j in range(codes.shape[1])]

    for _ in range(cfg.n_cycles):
        order = rng.permutation(active)
        for j in order:
            column = codes[:, j]
            grad, hess = gradient_hessian(scores, Y)
            delta = newton_update(column, grad, hess, sizes[j], cfg)
            delta, offset = centre(delta, counts[j])
            model.tables[j] += delta
            model.intercept += offset
            scores += delta[column] + offset
        history.record(scores, Y)

    return model
