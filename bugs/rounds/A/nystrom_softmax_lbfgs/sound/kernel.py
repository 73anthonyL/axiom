"""Gaussian kernel and its Nystrom feature map."""

import numpy as np

EIG_FLOOR = 1e-6


def squared_distances(A, B):
    D = (A * A).sum(axis=1)[:, None] + (B * B).sum(axis=1)[None, :] - 2.0 * A @ B.T
    return np.maximum(D, 0.0)


def spread_landmarks(Z, m, rng):
    """Pick m rows, each with probability proportional to its squared distance
    from the rows picked so far (the k-means++ rule)."""
    first = int(rng.integers(len(Z)))
    chosen = [first]
    nearest = squared_distances(Z, Z[[first]])[:, 0]
    while len(chosen) < m and nearest.sum() > 0:
        new = int(rng.choice(len(Z), p=nearest / nearest.sum()))
        chosen.append(new)
        nearest = np.minimum(nearest, squared_distances(Z, Z[[new]])[:, 0])
    return Z[chosen]


def median_distance(L):
    """Median Euclidean distance over distinct pairs of landmarks."""
    D = squared_distances(L, L)
    upper = np.triu_indices(len(L), k=1)
    return float(np.sqrt(np.median(D[upper])))


class NystromMap:
    """phi(x) = S^(-1/2) U^T k(L, x), where U S U^T = k(L, L).

    Directions with eigenvalue below EIG_FLOOR times the largest are dropped.
    A constant feature is appended for the intercept.
    """

    def __init__(self, landmarks, sigma):
        self.landmarks = landmarks
        self.gamma = 1.0 / (2.0 * sigma ** 2)
        vals, vecs = np.linalg.eigh(self._kernel(landmarks))
        keep = vals > EIG_FLOOR * vals.max()
        self.whiten = vecs[:, keep] / np.sqrt(vals[keep])

    def _kernel(self, X):
        return np.exp(-self.gamma * squared_distances(X, self.landmarks))

    def __call__(self, X):
        return np.hstack([self._kernel(X) @ self.whiten, np.ones((len(X), 1))])
