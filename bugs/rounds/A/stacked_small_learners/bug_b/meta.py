"""Multinomial logistic regression used to combine the members."""
import numpy as np
from scipy.optimize import minimize


def softmax(S):
    S = S - S.max(axis=1, keepdims=True)
    P = np.exp(S)
    return P / P.sum(axis=1, keepdims=True)


class LogisticCombiner:
    """Mean cross-entropy plus (l2 / 2) * ||W||^2, fitted by L-BFGS."""

    def __init__(self, n_classes, l2=1e-3, max_iter=100):
        self.n_classes = n_classes
        self.l2 = l2
        self.max_iter = max_iter

    def _objective(self, theta, F, Y):
        n, p = F.shape
        W = theta[: p * self.n_classes].reshape(p, self.n_classes)
        b = theta[p * self.n_classes:]
        P = softmax(F @ W + b)
        loss = -np.sum(Y * np.log(P + 1e-12)) / n + 0.5 * self.l2 * np.sum(W * W)
        err = (P - Y) / n
        grad_W = F.T @ err + self.l2 * W
        grad_b = err.sum(axis=0)
        return loss, np.concatenate([grad_W.ravel(), grad_b])

    def fit(self, F, y):
        Y = np.eye(self.n_classes)[y]
        theta0 = np.zeros((F.shape[1] + 1) * self.n_classes)
        res = minimize(self._objective, theta0, args=(F, Y), jac=True,
                       method="L-BFGS-B", options={"maxiter": self.max_iter})
        p = F.shape[1]
        self.W = res.x[: p * self.n_classes].reshape(p, self.n_classes)
        self.b = res.x[p * self.n_classes:]
        return self

    def predict(self, F):
        return np.argmax(F @ self.W + self.b, axis=1)
