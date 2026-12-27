"""Checks for time series datasets of shape (n_ts, sz, d)."""

import numpy


def _ts_size(ts):
    """Number of time steps of a series, without the nan rows at its end."""
    sz = ts.shape[0]
    while sz > 0 and numpy.all(numpy.isnan(ts[sz - 1])):
        sz -= 1
    return sz


def check_array(X):
    """Convert to a float array."""
    return numpy.asarray(X, dtype=float)


def check_dims(X, X_fit_dims=None):
    """Bring X to three dimensions and compare its features with those seen in fit."""
    if X.ndim == 2:
        X = X[:, :, numpy.newaxis]
    if X.ndim != 3:
        raise ValueError("Expected a dataset of shape (n_ts, sz, d)")
    if X_fit_dims is not None and X.shape[2] != X_fit_dims[2]:
        raise ValueError("Number of features differs from the fitted data")
    return X
