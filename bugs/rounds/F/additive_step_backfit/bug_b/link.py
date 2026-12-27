"""Multinomial logistic link and the derivatives of its log likelihood."""
import numpy as np


def softmax(scores):
    shifted = scores - scores.max(axis=1, keepdims=True)
    expd = np.exp(shifted)
    return expd / expd.sum(axis=1, keepdims=True)


def one_hot(y, n_classes):
    Y = np.zeros((len(y), n_classes))
    Y[np.arange(len(y)), y] = 1.0
    return Y


def gradient_hessian(scores, Y):
    """Gradient of the negative log likelihood and the diagonal of its Hessian."""
    P = softmax(scores)
    return P - Y, P * (1.0 - P)


def log_prior(Y):
    """Initial intercepts: smoothed class frequencies on the log scale."""
    counts = Y.sum(axis=0) + 1.0
    return np.log(counts / counts.sum())
