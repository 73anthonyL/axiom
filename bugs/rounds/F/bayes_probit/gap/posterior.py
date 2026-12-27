"""Gaussian full conditional of the regression weights.

For each class the conditional of w given the latents z is
N(V Phi' z, V) with V = (Phi' Phi + I / tau^2)^-1. The precision matrix does
not depend on the class or the iteration, so it is factorised once.
"""
import numpy as np
from scipy.linalg import cholesky, solve_triangular


class WeightConditional:
    def __init__(self, Phi, prior_variance):
        d = Phi.shape[1]
        precision = Phi.T @ Phi + np.eye(d) / prior_variance
        # precision = L L'
        self.L = cholesky(precision, lower=True)
        self.Phi = Phi

    def mean(self, Z):
        """Conditional means, one column per class."""
        rhs = self.Phi.T @ Z
        half = solve_triangular(self.L, rhs, lower=True)
        return solve_triangular(self.L, half, lower=True, trans="T")

    def sample(self, Z, rng):
        """One draw of every weight vector."""
        mu = self.mean(Z)
        eps = rng.standard_normal(mu.shape)
        # L'^-1 eps has covariance (L L')^-1 = V
        noise = solve_triangular(self.L, eps, lower=True, trans="T")
        return mu + noise
