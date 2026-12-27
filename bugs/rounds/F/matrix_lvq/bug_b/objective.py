"""The relative-distance cost of generalised LVQ and its gradients."""

import numpy as np

from distances import nearest_by_label, squared_distances


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def cost_and_gradients(X, y, W, proto_labels, omega, slope):
    """Mean cost of a batch, with gradients for the prototypes and omega.

    With d_own and d_other the distances to the closest prototype of the own
    class and of any other class, a row costs sigmoid(slope * mu), where
    mu = (d_own - d_other) / (d_own + d_other).
    """
    n = X.shape[0]
    rows = np.arange(n)
    d = squared_distances(X, W, omega)
    own, other = nearest_by_label(d, y, proto_labels)
    d_own, d_other = d[rows, own], d[rows, other]
    total = d_own + d_other + 1e-12

    cost = sigmoid(slope * (d_own - d_other) / total)
    outer = slope * cost * (1.0 - cost)
    # derivatives of the row costs with respect to the two distances
    g_own = outer * 2.0 * d_own / total**2 / n
    g_other = -outer * 2.0 * d_other / total**2 / n

    diff_own, diff_other = X - W[own], X - W[other]
    grad_W = np.zeros_like(W)
    metric = omega.T @ omega
    np.add.at(grad_W, own, -2.0 * g_own[:, None] * (diff_own @ metric))
    np.add.at(grad_W, other, -2.0 * g_other[:, None] * (diff_other @ metric))

    scatter = (g_own[:, None] * diff_own).T @ diff_own
    scatter += (g_other[:, None] * diff_other).T @ diff_other
    grad_omega = 2.0 * omega @ scatter
    return float(cost.mean()), grad_W, grad_omega
