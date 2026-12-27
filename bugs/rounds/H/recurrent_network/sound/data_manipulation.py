from __future__ import division
import numpy as np


def to_categorical(x, n_col=None):
    if not n_col:
        n_col = np.amax(x) + 1
    binarized = np.zeros((len(x), n_col))
    for i in range(len(x)):
        binarized[i, x[i]] = 1

    return binarized
