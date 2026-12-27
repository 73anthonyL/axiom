"""Log marginal likelihood of the targets and its gradient."""

import numpy as np
from scipy.linalg import cho_solve, cholesky

from kernels import gaussian_kernel, weighted_column_spread


class EvidenceObjective:
    """Evidence of independent GPs, one per class, that share one kernel."""

    def __init__(self, X, targets, jitter):
        self.X = X
        self.targets = targets
        self.jitter = jitter

    def value_and_grad(self, hyper):
        """Return the log evidence summed over classes and its derivative with
        respect to ``hyper.to_log()``."""
        n, n_outputs = self.targets.shape
        smooth = gaussian_kernel(self.X, self.X, hyper)
        cov = smooth.copy()
        cov[np.diag_indices(n)] += hyper.noise_std**2 + self.jitter

        chol = cholesky(cov, lower=True, check_finite=False)
        alpha = cho_solve((chol, True), self.targets, check_finite=False)
        inverse = cho_solve((chol, True), np.eye(n), check_finite=False)

        fit_term = -0.5 * np.sum(self.targets * alpha)
        complexity = -n_outputs * np.log(np.diag(chol)).sum()
        constant = -0.5 * n * n_outputs * np.log(2.0 * np.pi)
        value = fit_term + complexity + constant

        # d value / d theta = 0.5 * trace(weight @ d cov / d theta)
        weight = alpha @ alpha.T - n_outputs * inverse
        smooth_weight = weight * smooth
        grad_lengthscales = 0.5 * weighted_column_spread(
            smooth_weight, self.X / hyper.lengthscales
        )
        if len(hyper.lengthscales) == 1:
            grad_lengthscales = grad_lengthscales.sum(keepdims=True)
        grad_signal = np.sum(smooth_weight)
        grad_noise = np.trace(weight) * hyper.noise_std**2
        return float(value), np.append(grad_lengthscales, [grad_signal, grad_noise])
