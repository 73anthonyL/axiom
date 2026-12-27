"""Base class shared by the collection transformers."""

import os

import numpy as np

# Std at or below which a series is treated as constant.
NUMBA_STD_THRESHOLD = 1e-8


def check_n_jobs(n_jobs: int) -> int:
    """Check `n_jobs` parameter according to the scikit-learn convention."""
    if n_jobs is None or n_jobs == 0:
        return 1
    elif not isinstance(n_jobs, (int, np.integer)):
        raise ValueError(f"`n_jobs` must be None or an integer, but found: {n_jobs}")
    elif n_jobs < 0:
        return max(1, os.cpu_count() + 1 + n_jobs)
    else:
        return n_jobs


class BaseCollectionTransformer:
    """Transforms a collection of series, shape (n_cases, n_channels, n_timepoints)."""

    def fit(self, X, y=None):
        """Fit transformer to X, optionally using y if supervised."""
        self._fit(X, y)
        return self

    def transform(self, X, y=None):
        """Transform X and return a transformed version."""
        return self._transform(X, y)

    def fit_transform(self, X, y=None):
        """Fit to data, then transform it."""
        return self.fit(X, y).transform(X, y)
