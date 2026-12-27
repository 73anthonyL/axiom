"""Checks and type conversions for the arrays given to the pipeline."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Split:
    """Numeric rows and integer labels of one side of the split."""

    X: np.ndarray
    y: np.ndarray


def as_split(X, y):
    """Convert to float rows and integer labels, and check that they match."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    if X.ndim != 2 or y.shape != (X.shape[0],):
        raise ValueError(f"rows {X.shape} and labels {y.shape} do not match")
    if not np.isfinite(X).all():
        raise ValueError("missing or infinite values are not supported")
    return Split(X, y)
