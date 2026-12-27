"""Basic checks of the arrays handed to the pipeline."""
import numpy as np


def check_split(X, y):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    if X.ndim != 2:
        raise ValueError("inputs must be a two-dimensional array")
    if len(X) != len(y):
        raise ValueError("inputs and labels differ in length")
    if len(X) == 0:
        raise ValueError("empty split")
    if not np.all(np.isfinite(X)):
        raise ValueError("inputs contain missing or infinite values")
    return X, y.astype(np.int64)


def check_columns(Xtr, Xte):
    """Both splits must describe the same columns."""
    if Xtr.shape[1] != Xte.shape[1]:
        raise ValueError(
            f"training has {Xtr.shape[1]} columns but test has {Xte.shape[1]}"
        )


def count_classes(y):
    """Labels are 0..k-1; the number of classes is read from the training labels."""
    if y.min() < 0:
        raise ValueError("labels must be non-negative")
    return max(2, int(y.max()) + 1)
