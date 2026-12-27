"""Reported metric."""
import numpy as np


def accuracy(y_true, y_pred):
    """Share of correct labels."""
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))
