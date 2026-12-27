"""Softmax cross-entropy: starting scores, gradients and curvature."""

import numpy as np


def softmax(scores):
    shifted = scores - scores.max(axis=1, keepdims=True)
    out = np.exp(shifted)
    return out / out.sum(axis=1, keepdims=True)


def initial_scores(y, n_classes):
    """Log class frequencies, with one pseudo-count per class."""
    counts = np.bincount(y, minlength=n_classes) + 1.0
    return np.log(counts / counts.sum())


def gradients(scores, y):
    """First and diagonal second derivatives of the loss for every row.

    Both arrays have shape (rows, classes).
    """
    probs = softmax(scores)
    hess = probs * (1.0 - probs)
    grad = probs
    grad[np.arange(len(y)), y] -= 1.0
    return grad, hess
