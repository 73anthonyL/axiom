"""Gaussian covariance function on rescaled inputs."""

import numpy as np
from scipy.spatial.distance import cdist, pdist


def median_distance(X):
    """Median Euclidean distance over distinct pairs of rows."""
    return float(np.median(pdist(X)))


def gaussian_kernel(A, B, hyper):
    """signal_std^2 * exp(-0.5 * r^2), where r is the Euclidean distance after
    every column has been divided by its lengthscale."""
    sq_dist = cdist(A / hyper.lengthscales, B / hyper.lengthscales, "sqeuclidean")
    return hyper.signal_std**2 * np.exp(-0.5 * sq_dist)


def weighted_column_spread(weights, X):
    """For each column j, the sum over row pairs (a, b) of
    weights[a, b] * (X[a, j] - X[b, j])**2.

    ``weights`` must be symmetric.
    """
    row_sums = weights.sum(axis=1)
    return 2.0 * (row_sums @ X**2 - np.einsum("aj,aj->j", X, weights @ X))
