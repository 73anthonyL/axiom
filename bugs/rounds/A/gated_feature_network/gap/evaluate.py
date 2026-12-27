"""Test-time evaluation."""
import numpy as np


def accuracy(model, X, y):
    """Plain accuracy of the arg-max prediction."""
    return float(np.mean(model.predict(X) == y))
