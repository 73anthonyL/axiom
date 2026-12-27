"""Loss-based decoding of the binary margins into a class."""
import numpy as np


def class_losses(F, M):
    """Mean squared-hinge loss of each sample's margins against each codeword.

    Only the problems that a class took part in count towards its loss.
    """
    losses = np.empty((F.shape[0], M.shape[0]))
    for c, word in enumerate(M):
        used = np.abs(word)
        slack = np.maximum(0.0, 1.0 - F * word)
        losses[:, c] = (slack ** 2 @ used) / used.sum() if used.any() else np.inf
    return losses


def decode(F, M):
    return np.argmin(class_losses(F, M), axis=1)
