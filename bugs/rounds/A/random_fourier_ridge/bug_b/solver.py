"""Closed-form ridge regression onto one-hot targets."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve


class RidgeSystem:
    """Centred normal equations, reusable across ridge strengths."""

    def __init__(self, Z, Y):
        self.z_mean = Z.mean(axis=0)
        self.y_mean = Y.mean(axis=0)
        Zc = Z - self.z_mean
        self.gram = Zc.T @ Zc
        self.cross = Zc.T @ (Y - self.y_mean)
        self.n = len(Z)

    def solve(self, lam):
        """Minimise (1/n)||Zc W - Yc||^2 + lam ||W||^2; return (W, bias)."""
        A = self.gram.copy()
        A[np.diag_indices_from(A)] += lam * self.n
        W = cho_solve(cho_factor(A, lower=True), self.cross)
        bias = self.y_mean - self.z_mean @ W
        return W, bias


def one_hot(y, n_classes):
    Y = np.zeros((len(y), n_classes))
    Y[np.arange(len(y)), y] = 1.0
    return Y


def decide(Z, W, bias):
    return np.argmax(Z @ W + bias, axis=1)
