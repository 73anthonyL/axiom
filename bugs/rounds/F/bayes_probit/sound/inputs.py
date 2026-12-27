"""Validation and conversion of the arrays handed to the pipeline."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Split:
    """One train/test split in canonical types."""

    Xtr: np.ndarray
    ytr: np.ndarray
    Xte: np.ndarray
    yte: np.ndarray

    @property
    def n_classes(self):
        return int(self.ytr.max()) + 1


def as_matrix(X, name):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional")
    if not np.isfinite(X).all():
        raise ValueError(f"{name} contains missing or infinite values")
    return X


def as_labels(y, n_rows, name):
    y = np.asarray(y)
    if y.shape != (n_rows,):
        raise ValueError(f"{name} must hold one label per row")
    labels = y.astype(np.int64)
    if not np.array_equal(labels, y):
        raise ValueError(f"{name} must hold whole numbers")
    if labels.size and labels.min() < 0:
        raise ValueError(f"{name} must be non-negative")
    return labels


def make_split(Xtr, ytr, Xte, yte):
    """Check shapes and types, and return a `Split`."""
    Xtr = as_matrix(Xtr, "Xtr")
    Xte = as_matrix(Xte, "Xte")
    if Xtr.shape[1] != Xte.shape[1]:
        raise ValueError("train and test have different numbers of columns")
    ytr = as_labels(ytr, len(Xtr), "ytr")
    yte = as_labels(yte, len(Xte), "yte")
    if len(np.unique(ytr)) < 2:
        raise ValueError("training labels need at least two classes")
    return Split(Xtr, ytr, Xte, yte)
