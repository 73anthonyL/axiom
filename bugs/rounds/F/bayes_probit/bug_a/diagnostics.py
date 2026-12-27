"""Light-weight monitoring of the Markov chain."""
import numpy as np
from scipy.special import log_ndtr


class ChainTrace:
    """Records scalar summaries of every sweep.

    The summaries are for inspection only and never feed back into sampling.
    """

    def __init__(self):
        self.log_likelihood = []
        self.weight_norm = []

    def record(self, linear, positive, W):
        """`linear` holds Phi @ W, `positive` the one-vs-rest targets."""
        signed = np.where(positive, linear, -linear)
        self.log_likelihood.append(float(log_ndtr(signed).sum() / len(signed)))
        self.weight_norm.append(float(np.sqrt(np.mean(W ** 2))))

    def __len__(self):
        return len(self.log_likelihood)

    def summary(self, burn_in):
        """Mean and effective sample size of the retained log likelihood."""
        kept = np.asarray(self.log_likelihood[burn_in:])
        if kept.size == 0:
            raise ValueError("nothing was retained after burn-in")
        return {
            "mean_log_likelihood": float(kept.mean()),
            "effective_samples": effective_sample_size(kept),
        }


def autocorrelation(x, lag):
    x = x - x.mean()
    denom = float(x @ x)
    if denom == 0.0:
        return 0.0
    return float(x[:len(x) - lag] @ x[lag:]) / denom


def effective_sample_size(x):
    """Initial positive sequence estimate, summing lags until one is negative."""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    if n < 3:
        return float(n)
    total = 0.0
    for lag in range(1, n - 1):
        rho = autocorrelation(x, lag)
        if rho <= 0.0:
            break
        total += rho
    return float(n / (1.0 + 2.0 * total))
