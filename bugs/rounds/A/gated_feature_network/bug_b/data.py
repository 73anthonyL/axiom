"""Preprocessing for the network inputs."""
import numpy as np


def prepare(Xtr, Xte, clip=6.0):
    """Standardise with training statistics, drop constant columns, clip."""
    Xtr = np.asarray(Xtr, dtype=float)
    Xte = np.asarray(Xte, dtype=float)
    mean = Xtr.mean(axis=0)
    std = Xtr.std(axis=0)
    keep = std > 1e-12
    Ztr = (Xtr[:, keep] - mean[keep]) / std[keep]
    Zte = (Xte[:, keep] - mean[keep]) / std[keep]
    return np.clip(Ztr, -clip, clip), np.clip(Zte, -clip, clip)


def minibatches(n, batch_size, rng):
    """Yield index arrays covering a fresh permutation of the rows."""
    order = rng.permutation(n)
    for start in range(0, n, batch_size):
        yield order[start:start + batch_size]
