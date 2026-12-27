"""Column scaling fitted on training data."""
import numpy as np


def fit_scaling(X):
    """Return (low, scale), which map X to [0, 1]. Constant columns get unit scale."""
    X = np.asarray(X, dtype=np.float64)
    low = X.min(axis=0)
    scale = X.max(axis=0) - low
    scale[scale < 1e-9] = 1.0
    return low, scale


def apply_scaling(X, low, scale):
    return (np.asarray(X, dtype=np.float64) - low) / scale
