"""Ridge-penalised multinomial logistic loss."""

import numpy as np


class SoftmaxObjective:
    """f(W) = mean cross-entropy + lam / 2 * ||W without intercept||^2."""

    def __init__(self, F, y, n_classes, lam):
        self.F, self.y, self.lam = F, y, lam
        self.shape = (F.shape[1], n_classes)
        self.rows = np.arange(len(y))

    def __call__(self, w):
        """Value and gradient at the flattened weight matrix w."""
        W = w.reshape(self.shape)
        S = self.F @ W
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        total = P.sum(axis=1, keepdims=True)
        value = np.mean(np.log(total[:, 0]) - S[self.rows, self.y])
        P /= total
        P[self.rows, self.y] -= 1.0
        grad = self.F.T @ P / len(self.y)
        value += 0.5 * self.lam * np.sum(W[:-1] ** 2)
        grad[:-1] += self.lam * W[:-1]
        return float(value), grad.ravel()
