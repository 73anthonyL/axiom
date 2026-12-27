"""Pairwise squared Euclidean distances."""
import numpy as np


def squared_distances(A, B):
    """Matrix of squared distances between the rows of A and the rows of B."""
    aa = np.einsum("ij,ij->i", A, A)[:, None]
    bb = np.einsum("ij,ij->i", B, B)[None, :]
    d = aa + bb - 2.0 * (A @ B.T)
    return np.maximum(d, 0.0)


def nearest(D, k):
    """Indices and distances of the k smallest entries per row, ascending."""
    k = min(k, D.shape[1])
    part = np.argpartition(D, k - 1, axis=1)[:, :k]
    vals = np.take_along_axis(D, part, axis=1)
    order = np.argsort(vals, axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1), np.take_along_axis(vals, order, axis=1)


def chunked_squared_distances(A, B, rows=1024):
    """Yield (start, block) pieces of the distance matrix to bound memory."""
    for start in range(0, len(A), rows):
        yield start, squared_distances(A[start:start + rows], B)
