"""Validation of the arrays handed to the pipeline."""
import numpy as np


def check_features(X, name):
    """Return X as a finite two-dimensional float array."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional, got shape {X.shape}")
    if not np.all(np.isfinite(X)):
        raise ValueError(f"{name} contains NaN or infinite values")
    return X


def check_labels(y, n_rows, name):
    """Return y as integer class indices, one per row."""
    y = np.asarray(y)
    if y.shape != (n_rows,):
        raise ValueError(f"{name} must have shape ({n_rows},), got {y.shape}")
    if not np.all(y == np.round(y)) or y.min() < 0:
        raise ValueError(f"{name} must hold non-negative integers")
    return y.astype(np.int64)


def check_split(Xtr, ytr, Xte, yte):
    """Validate both splits and that they agree on the number of columns."""
    Xtr = check_features(Xtr, "Xtr")
    Xte = check_features(Xte, "Xte")
    if Xtr.shape[1] != Xte.shape[1]:
        raise ValueError("train and test have different numbers of columns")
    ytr = check_labels(ytr, len(Xtr), "ytr")
    yte = check_labels(yte, len(Xte), "yte")
    return Xtr, ytr, Xte, yte
