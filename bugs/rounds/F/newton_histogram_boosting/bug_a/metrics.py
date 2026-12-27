"""Evaluation metrics."""

import numpy as np


def accuracy(predicted, actual):
    """Fraction of rows whose predicted label equals the true label."""
    return float(np.mean(predicted == actual))
