"""Class means, class covariances and their shrinkage."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ClassStatistics:
    """Maximum-likelihood estimates for one sample of labelled rows.

    ``counts``, ``means`` and ``covariances`` have one entry per class;
    ``pooled`` is the single covariance matrix that the classes share.
    """

    counts: np.ndarray
    means: np.ndarray
    covariances: np.ndarray
    pooled: np.ndarray


def second_moment(residuals):
    """Average outer product of the rows."""
    return residuals.T @ residuals / residuals.shape[0]


def class_statistics(X, codes, n_groups):
    """Estimate everything from rows X with group codes 0..n_groups-1.

    Every group must occur at least once.
    """
    p = X.shape[1]
    counts = np.bincount(codes, minlength=n_groups)
    means = np.empty((n_groups, p))
    covariances = np.empty((n_groups, p, p))
    for g in range(n_groups):
        rows = X[codes == g]
        means[g] = rows.mean(axis=0)
        covariances[g] = second_moment(rows - means[g])
    pooled = second_moment(X - X.mean(axis=0))
    return ClassStatistics(counts, means, covariances, pooled)


def shrink(stats, to_pooled, to_identity):
    """Blend each class covariance with the pooled one, then with the identity.

    The identity is scaled by the mean variance of the blended matrix, so the
    second step leaves its trace unchanged. Returns one matrix per class.
    """
    p = stats.pooled.shape[0]
    blended = (1.0 - to_pooled) * stats.covariances + to_pooled * stats.pooled
    mean_variance = np.trace(blended, axis1=1, axis2=2) / p
    target = mean_variance[:, None, None] * np.eye(p)
    return (1.0 - to_identity) * blended + to_identity * target
