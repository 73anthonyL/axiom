"""Gibbs sampler for one-vs-rest Bayesian probit regression."""
import numpy as np

from diagnostics import ChainTrace
from posterior import WeightConditional
from truncated import sample_latents


def one_hot_mask(y, n_classes):
    mask = np.zeros((len(y), n_classes), dtype=bool)
    mask[np.arange(len(y)), y] = True
    return mask


def run_chain(Phi, y, n_classes, hyper, rng):
    """Return the retained weight samples and a trace of the whole chain.

    The samples have shape (n_kept, n_weights, n_classes).

    The K binary problems are independent given the data and are advanced
    together as columns of one matrix.
    """
    positive = one_hot_mask(y, n_classes)
    conditional = WeightConditional(Phi, hyper.prior_variance)
    W = np.zeros((Phi.shape[1], n_classes))
    kept = np.empty((hyper.n_kept,) + W.shape)
    trace = ChainTrace()
    linear = Phi @ W
    for it in range(hyper.n_iter):
        latents = sample_latents(linear, positive, rng)
        W = conditional.sample(latents, rng)
        linear = Phi @ W
        trace.record(linear, positive, W)
        if it >= hyper.burn_in:
            kept[it - hyper.burn_in] = W
    return kept, trace
