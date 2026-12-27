from __future__ import annotations

import numpy as np


class BayesianLinearRegression:
    """Bayesian linear regression.

    An advantage of Bayesian linear regression over standard linear regression is that features
    do not have to scaled beforehand. Another attractive property is that this flavor of linear
    regression is somewhat insensitive to its hyperparameters. Finally, this model can output
    instead a predictive distribution rather than just a point estimate.

    The downside is that the learning step runs in `O(n^2)` time, whereas the learning step of
    standard linear regression takes `O(n)` time.

    Parameters
    ----------
    alpha
        Prior parameter.
    beta
        Noise parameter.

    References
    ----------
    [^1]: Pattern Recognition and Machine Learning, page 52 — Christopher M. Bishop

    """

    def __init__(self, alpha: float = 1, beta: float = 1) -> None:
        self.alpha = alpha
        self.beta = beta
        self._idx: dict[int, int] = {}
        self._ss_arr = np.zeros((0, 0), dtype=np.float64)
        self._ss_inv_arr = np.zeros((0, 0), dtype=np.float64, order="F")
        self._eta_arr = np.zeros(0, dtype=np.float64)
        self._m_arr = np.zeros(0, dtype=np.float64)
        self._m_dirty: bool = False
        self._cap: int = 0

    def _grow(self, needed: int) -> None:
        new_cap = max(needed, max(8, self._cap * 2))
        diag = 1.0 / self.alpha
        new_ss = np.eye(new_cap, dtype=np.float64) * diag
        new_ss_inv = np.eye(new_cap, dtype=np.float64, order="F") * diag
        new_eta = np.zeros(new_cap, dtype=np.float64)
        if self._cap:
            new_ss[: self._cap, : self._cap] = self._ss_arr
            new_ss_inv[: self._cap, : self._cap] = self._ss_inv_arr
            new_eta[: self._cap] = self._eta_arr
        self._ss_arr = new_ss
        self._ss_inv_arr = new_ss_inv
        self._eta_arr = new_eta
        self._cap = new_cap

    def _ensure_features(self, features) -> None:
        idx = self._idx
        for f in features:
            if f not in idx:
                idx[f] = len(idx)
        if len(idx) > self._cap:
            self._grow(len(idx))

    def _ensure_m(self) -> None:
        if not self._m_dirty:
            return
        if self._idx:
            self._m_arr = self._ss_inv_arr @ self._eta_arr
        self._m_dirty = False

    def learn_many(self, X: np.ndarray, y: np.ndarray) -> None:
        # A mini-batch is exactly the sequence of rank-1 `learn_one` updates applied in row
        # order, collapsed into a handful of matrix products.
        cols = range(X.shape[1])
        self._ensure_features(cols)
        idx = np.fromiter((self._idx[f] for f in cols), dtype=np.intp, count=len(cols))

        X_arr = np.asarray(X, dtype=np.float64)  # (n_samples, n_features)
        y_arr = np.asarray(y, dtype=np.float64)
        n = len(self._idx)

        # Bishop equations 3.50/3.51 in batch form. Summing the per-row rank-1 outer
        # products into a single Gram matrix is identical to the `learn_one` loop:
        #   precision    += beta * sum_i x_i x_i^T = beta * X^T X
        #   natural mean += beta * sum_i y_i x_i   = beta * X^T y
        self._ss_arr[np.ix_(idx, idx)] += self.beta * (X_arr.T @ X_arr)
        self._eta_arr[idx] += self.beta * (X_arr.T @ y_arr)

        if n:
            self._ss_inv_arr[:n, :n] = np.linalg.inv(self._ss_arr[:n, :n])
        self._m_dirty = True

    def predict_many(self, X: np.ndarray) -> np.ndarray:
        self._ensure_m()
        m_full = self._m_arr
        m = np.zeros(X.shape[1], dtype=np.float64)
        for k in range(X.shape[1]):
            i = self._idx.get(k)
            if i is not None:
                m[k] = m_full[i]
        return np.asarray(X, dtype=np.float64) @ m
