"""Neighbourhood components analysis: learn a linear map for neighbour search."""
import numpy as np

from distances import squared_distances


def initial_map(Z, out_dim, rng):
    """Leading principal directions, slightly perturbed."""
    d = Z.shape[1]
    _, _, vt = np.linalg.svd(Z - Z.mean(axis=0), full_matrices=False)
    L = vt[:out_dim].copy()
    L += 0.01 * rng.standard_normal((out_dim, d))
    # Scale so that typical squared distances are of order one.
    spread = np.mean(np.sum((Z @ L.T) ** 2, axis=1))
    return L / np.sqrt(spread + 1e-12)


def nca_objective(L, X, y):
    """Mean log-probability of picking a same-class neighbour, and its gradient.

    Each point i chooses neighbour j != i with probability proportional to
    exp(-||L x_i - L x_j||^2).
    """
    E = X @ L.T
    D = squared_distances(E, E)
    np.fill_diagonal(D, np.inf)
    shifted = D - D.min(axis=1, keepdims=True)
    K = np.exp(-shifted)
    P = K / K.sum(axis=1, keepdims=True)

    same = y[:, None] == y[None, :]
    p_correct = np.sum(P * same, axis=1)
    has_mate = p_correct > 1e-12
    value = np.mean(np.log(p_correct + 1e-12))

    # Q is the choice distribution restricted to the correct class.
    Q = P * same / np.maximum(p_correct, 1e-12)[:, None]
    W = (P - Q) * has_mate[:, None]
    S = W + W.T
    # sum_ij W_ij (x_i - x_j)(x_i - x_j)^T = X^T (diag(S 1) - S) X
    laplacian_X = S.sum(axis=1)[:, None] * X - S @ X
    grad = 2.0 * (L @ (X.T @ laplacian_X)) / len(X)
    return value, grad


def learn_metric(Z, y, rng, out_dim=16, steps=80, batch=256, lr=0.02, penalty=1e-3):
    """Gradient ascent with Adam on random class-mixed batches."""
    out_dim = min(out_dim, Z.shape[1])
    L = initial_map(Z, out_dim, rng)
    m = np.zeros_like(L)
    v = np.zeros_like(L)
    size = min(batch, len(Z))
    order = rng.permutation(len(Z))
    cursor = 0
    for t in range(1, steps + 1):
        if cursor + size > len(order):
            order = rng.permutation(len(Z))
            cursor = 0
        idx = order[cursor:cursor + size]
        cursor += size
        _, grad = nca_objective(L, Z[idx], y[idx])
        grad -= penalty * L
        m = 0.9 * m + 0.1 * grad
        v = 0.99 * v + 0.01 * grad ** 2
        step = (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.99 ** t)) + 1e-8)
        decay = 0.5 * (1.0 + np.cos(np.pi * (t - 1) / steps))
        L = L + lr * decay * step
    return L
