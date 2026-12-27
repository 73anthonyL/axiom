"""Robust column scaling fitted on training data."""
import numpy as np


def fit_scaling(X):
    """Return (centre, scale). Constant columns get unit scale."""
    X = np.asarray(X, dtype=np.float64)
    centre = X.mean(axis=0)
    scale = X.std(axis=0)
    scale[scale < 1e-9] = 1.0
    return centre, scale


def apply_scaling(X, centre, scale):
    return (np.asarray(X, dtype=np.float64) - centre) / scale
