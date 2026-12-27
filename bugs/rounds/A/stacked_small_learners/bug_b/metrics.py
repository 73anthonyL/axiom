"""Evaluation metrics."""
import numpy as np


def accuracy(y_true, y_pred):
    """Fraction of rows whose predicted label equals the true label."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError("label arrays differ in shape")
    return float(np.mean(y_true == y_pred))
