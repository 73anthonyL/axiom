"""Softmax regression on fixed features."""

import numpy as np
from scipy.optimize import minimize

from numerics import log_softmax


class LinearProbe:
    """Multinomial logistic regression: mean cross-entropy plus (l2 / 2) * ||W||^2, by L-BFGS."""

    def __init__(self, n_classes, l2, max_iter):
        self.n_classes = n_classes
        self.l2 = l2
        self.max_iter = max_iter
        self.W = None
        self.b = None

    def _objective(self, theta, F, Y):
        n, d = F.shape
        W = theta[:d * self.n_classes].reshape(d, self.n_classes)
        b = theta[d * self.n_classes:]
        log_prob = log_softmax(F @ W + b)
        loss = -(Y * log_prob).sum() / n + 0.5 * self.l2 * (W ** 2).sum()
        err = (np.exp(log_prob) - Y) / n
        gW = F.T @ err + self.l2 * W
        return loss, np.concatenate([gW.ravel(), err.sum(axis=0)])

    def fit(self, F, y):
        d = F.shape[1]
        Y = np.eye(self.n_classes)[y]
        start = np.zeros((d + 1) * self.n_classes)
        res = minimize(self._objective, start, args=(F, Y), jac=True, method="L-BFGS-B",
                       options={"maxiter": self.max_iter})
        self.W = res.x[:d * self.n_classes].reshape(d, self.n_classes)
        self.b = res.x[d * self.n_classes:]
        return self

    def predict(self, F):
        return np.argmax(F @ self.W + self.b, axis=1)
