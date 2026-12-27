"""Full-covariance Gaussian densities through Cholesky factors."""
import numpy as np
from scipy.linalg import solve_triangular

LOG_2PI = np.log(2.0 * np.pi)


def factorise(cov):
    """Lower Cholesky factor, adding jitter if the matrix is near singular."""
    jitter = 0.0
    eye = np.eye(len(cov))
    for _ in range(8):
        try:
            return np.linalg.cholesky(cov + jitter * eye)
        except np.linalg.LinAlgError:
            jitter = max(10.0 * jitter, 1e-8)
    raise np.linalg.LinAlgError("covariance could not be factorised")


def log_density(X, mean, chol):
    """log N(x | mean, chol chol^T) for every row of X."""
    d = X.shape[1]
    white = solve_triangular(chol, (X - mean).T, lower=True)
    maha = np.sum(white ** 2, axis=0)
    log_det = 2.0 * np.sum(np.log(np.diag(chol)))
    return -0.5 * (d * LOG_2PI + log_det + maha)


def scatter(X, weights, mean):
    """Weighted sum of outer products about the given mean."""
    centred = X - mean
    return (centred * weights[:, None]).T @ centred
