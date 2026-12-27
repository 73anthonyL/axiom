"""L2-regularised squared-hinge classifiers, all columns of the code solved together."""
import numpy as np


def lipschitz_bound(Phi, weights, reg, rng, steps=12):
    """Upper estimate of the gradient's Lipschitz constant by power iteration."""
    v = rng.standard_normal(Phi.shape[1]).astype(np.float32)
    v /= np.linalg.norm(v)
    top = 1.0
    for _ in range(steps):
        u = Phi.T @ (Phi @ v)
        top = float(np.linalg.norm(u))
        if top == 0.0:
            break
        v = u / top
    return 2.0 * float(weights.max()) * top * 1.05 + reg


def gradient(Phi, T, weights, W, reg):
    """Gradient of sum_i a_ij max(0, 1 - t_ij f_ij)^2 + reg/2 |w_j|^2 per column j."""
    F = Phi @ W
    slack = np.maximum(0.0, 1.0 - T * F)
    G = -2.0 * (Phi.T @ (weights * T * slack))
    # The data term is summed over rows, so the penalty is put on the same footing.
    penalty = reg * len(Phi)
    G += penalty * W
    # The last feature is the constant one; its weight is the unpenalised bias.
    G[-1] -= penalty * W[-1]
    return G


def solve(Phi, T, weights, cfg, rng):
    """Nesterov-accelerated gradient descent (FISTA momentum) from zero."""
    step = np.float32(1.0 / lipschitz_bound(Phi, weights, cfg.reg, rng))
    W = np.zeros((Phi.shape[1], T.shape[1]), dtype=np.float32)
    point = W.copy()
    t = 1.0
    for _ in range(cfg.iterations):
        W_next = point - step * gradient(Phi, T, weights, point, cfg.reg)
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        point = W_next + np.float32((t - 1.0) / t_next) * (W_next - W)
        W, t = W_next, t_next
    return W
