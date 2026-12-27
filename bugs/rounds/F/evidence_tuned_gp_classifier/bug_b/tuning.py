"""Hyperparameter tuning by gradient ascent on the log evidence."""

import numpy as np

from evidence import EvidenceObjective
from hyperparameters import Hyperparameters
from kernels import median_distance


class AdamAscent:
    """Adam that moves a small parameter vector uphill."""

    def __init__(self, size, lr, beta1, beta2, eps):
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.m = np.zeros(size)
        self.v = np.zeros(size)
        self.t = 0

    def step(self, theta, grad):
        self.t += 1
        self.m = self.beta1 * self.m + (1.0 - self.beta1) * grad
        self.v = self.beta2 * self.v + (1.0 - self.beta2) * grad**2
        m_hat = self.m / (1.0 - self.beta1**self.t)
        v_hat = self.v / (1.0 - self.beta2**self.t)
        return theta + self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def starting_point(X, config):
    n_lengthscales = 1 if config.shared_lengthscale else X.shape[1]
    return Hyperparameters(
        lengthscales=np.full(n_lengthscales, median_distance(X)),
        signal_std=config.init_signal_std,
        noise_std=config.init_noise_std,
    )


def tune_hyperparameters(X, targets, config):
    """Climb the log evidence of (X, targets) and return the best point seen."""
    objective = EvidenceObjective(X, targets, config.jitter)
    theta = starting_point(X, config).to_log()
    ascent = AdamAscent(
        len(theta), config.ascent_lr, config.beta1, config.beta2, config.adam_eps
    )

    best_value, best_theta = -np.inf, theta
    for _ in range(config.ascent_steps):
        value, grad = objective.value_and_grad(Hyperparameters.from_log(theta))
        if value > best_value:
            best_value, best_theta = value, theta
        theta = ascent.step(theta, grad / targets.size)
    return Hyperparameters.from_log(best_theta)
