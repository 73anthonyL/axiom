"""Softmax cross-entropy."""
import numpy as np


def softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    expd = np.exp(shifted)
    return expd / expd.sum(axis=1, keepdims=True)


def cross_entropy(logits, y):
    """Mean negative log likelihood and its gradient with respect to the logits."""
    n = logits.shape[0]
    probs = softmax(logits)
    picked = probs[np.arange(n), y]
    loss = float(-np.log(picked + 1e-12).mean())
    grad = probs.copy()
    grad[np.arange(n), y] -= 1.0
    grad /= n
    return loss, grad
