"""EM for one class-conditional Gaussian mixture."""
import numpy as np
from scipy.special import logsumexp

from gaussian import factorise, log_density, scatter
from initialise import hard_responsibilities


class Mixture:
    def __init__(self, n_components, prior_cov, strength, max_iter=30, tol=1e-4):
        self.n_components = n_components
        self.prior_cov = prior_cov
        self.strength = strength
        self.max_iter = max_iter
        self.tol = tol

    def _m_step(self, X, R):
        """MAP update: each covariance is pulled towards the shared prior."""
        counts = R.sum(axis=0) + 1e-10
        self.log_weights = np.log(counts / counts.sum())
        self.means = (R.T @ X) / counts[:, None]
        self.chols = []
        for j in range(self.n_components):
            S = scatter(X, R[:, j], self.means[j])
            total = counts[j] + self.strength
            cov = self.prior_cov
            cov *= self.strength / total
            cov += S / total
            self.chols.append(factorise(cov))

    def _joint(self, X):
        """log weight_j + log N_j(x), one column per component."""
        cols = [log_density(X, mu, L) for mu, L in zip(self.means, self.chols)]
        return np.column_stack(cols) + self.log_weights

    def fit(self, X, rng):
        m = max(1, min(self.n_components, len(X) // 2))
        self.n_components = m
        self._m_step(X, hard_responsibilities(X, m, rng))
        previous = -np.inf
        for _ in range(self.max_iter):
            joint = self._joint(X)
            total = logsumexp(joint, axis=1, keepdims=True)
            self._m_step(X, np.exp(joint - total))
            current = float(total.mean())
            if current - previous < self.tol:
                break
            previous = current
        return self

    def log_likelihood(self, X):
        return logsumexp(self._joint(X), axis=1)
