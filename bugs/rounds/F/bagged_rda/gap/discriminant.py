"""One Gaussian discriminant classifier with a covariance per class."""

import numpy as np
from scipy.linalg import cholesky, solve_triangular

from covariance import class_statistics, shrink


def log_softmax(scores):
    """Normalise log scores so that each row is a log distribution."""
    shifted = scores - scores.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


class Gaussian:
    """Multivariate normal density held as a mean and a Cholesky factor."""

    def __init__(self, mean, covariance):
        self.mean = mean
        self.factor = cholesky(covariance, lower=True)
        self.log_det = 2.0 * np.log(np.diag(self.factor)).sum()

    def log_density(self, X):
        """Log density of each row, without the constant in 2 pi."""
        white = solve_triangular(self.factor, (X - self.mean).T, lower=True)
        return -0.5 * (self.log_det + (white**2).sum(axis=0))


class DiscriminantAnalysis:
    """Quadratic discriminant analysis on shrunken covariances."""

    def __init__(self, to_pooled, to_identity):
        self.to_pooled = to_pooled
        self.to_identity = to_identity
        self.classes = None
        self.log_priors = None
        self.densities = None

    def fit(self, X, y):
        """Estimate class priors and one Gaussian per class."""
        self.classes, codes = np.unique(y, return_inverse=True)
        stats = class_statistics(X, codes, self.classes.size)
        covariances = shrink(stats, self.to_pooled, self.to_identity)
        self.log_priors = np.log(stats.counts / stats.counts.sum())
        self.densities = [Gaussian(m, c) for m, c in zip(stats.means, covariances)]
        return self

    def log_joint(self, X):
        """Log prior plus log density of each row under each class."""
        columns = [density.log_density(X) for density in self.densities]
        return self.log_priors + np.stack(columns, axis=1)

    def posterior(self, X, n_classes):
        """Class probabilities; classes unseen in training get zero."""
        out = np.zeros((X.shape[0], n_classes))
        out[:, self.classes] = np.exp(log_softmax(self.log_joint(X)))
        return out
