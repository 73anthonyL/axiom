"""Small numerical helpers shared by the two training stages."""

import numpy as np


def log_softmax(scores):
    """Row-wise log-softmax. An entry of -inf takes no part in its row and stays -inf."""
    shifted = scores - scores.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
