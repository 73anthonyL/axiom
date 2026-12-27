"""Sparse GP posterior mean for all classes at once."""

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular

from kernels import gaussian_kernel


class SparsePosterior:
    """Subset-of-regressors posterior for fixed hyperparameters.

    The latent functions are expressed through their values at a few landmark
    inputs, while every training row contributes to the likelihood.
    """

    def __init__(self, hyper, landmarks, jitter):
        self.hyper = hyper
        self.landmarks = landmarks
        self.jitter = jitter
        self.weights = None
        self.offset = None

    def fit(self, X, targets, offset):
        """``offset`` is the class mean that was taken out of the targets."""
        m = len(self.landmarks)
        k_mm = gaussian_kernel(self.landmarks, self.landmarks, self.hyper)
        k_mm[np.diag_indices(m)] += self.jitter
        k_mn = gaussian_kernel(self.landmarks, X, self.hyper)

        # Whitened features: the prior over their coefficients is standard normal.
        root = cholesky(k_mm, lower=True, check_finite=False)
        features = solve_triangular(root, k_mn, lower=True, check_finite=False)
        precision = features @ features.T
        precision[np.diag_indices(m)] += self.hyper.noise_std**2
        factor = cholesky(precision, lower=True, check_finite=False)
        coef = cho_solve((factor, True), features @ targets, check_finite=False)

        self.weights = solve_triangular(
            root, coef, lower=True, trans="T", check_finite=False
        )
        self.offset = offset
        return self

    def mean(self, X_new):
        """Posterior mean of the one-hot label, shape (rows, classes)."""
        k_new = gaussian_kernel(X_new, self.landmarks, self.hyper)
        return k_new @ self.weights + self.offset

    def predict(self, X_new):
        return self.mean(X_new).argmax(axis=1)
