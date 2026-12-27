"""k-means++ seeding and a few Lloyd steps to start EM."""
import numpy as np


def seed_centres(X, m, rng):
    centres = [X[rng.integers(len(X))]]
    closest = np.sum((X - centres[0]) ** 2, axis=1)
    for _ in range(1, m):
        total = closest.sum()
        if total <= 0:
            pick = rng.integers(len(X))
        else:
            pick = rng.choice(len(X), p=closest / total)
        centres.append(X[pick])
        closest = np.minimum(closest, np.sum((X - X[pick]) ** 2, axis=1))
    return np.array(centres)


def hard_responsibilities(X, m, rng, sweeps=5):
    """One-hot assignment of each row to one of m clusters."""
    centres = seed_centres(X, m, rng)
    for _ in range(sweeps):
        dist = ((X[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
        labels = dist.argmin(axis=1)
        for j in range(m):
            members = X[labels == j]
            if len(members):
                centres[j] = members.mean(axis=0)
    R = np.zeros((len(X), m))
    R[np.arange(len(X)), labels] = 1.0
    return R
