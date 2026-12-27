"""Negative log likelihood of the leaf mixture plus a balance penalty."""
import numpy as np


def subtree_values(tree, p, leaf_values):
    """Probability of the true label conditional on standing at each node.

    `leaf_values` is (n_rows, n_leaves). Working upwards, a node's value is the
    gate-weighted mean of its two children. Returns, for every inner node, the
    difference right child minus left child, and the value at the root.
    """
    n = p.shape[0]
    diff = np.empty_like(p)
    current = leaf_values
    for d in range(tree.topo.depth - 1, -1, -1):
        nodes = tree.topo.level(d)
        pairs = current.reshape(n, -1, 2)
        left, right = pairs[:, :, 0], pairs[:, :, 1]
        diff[:, nodes] = right - left
        current = left + p[:, nodes] * (right - left)
    return diff, current[:, 0]


def balance_penalty(tree, p, inner, weight):
    """Encourage each node to send about half of its mass to each side.

    The penalty at depth d is scaled by 2^-d. Reach probabilities are treated
    as constants. Returns the penalty and its derivative with respect to p.
    """
    mass = inner.sum(axis=0) + 1e-12
    alpha = (inner * p).sum(axis=0) / mass
    alpha = np.clip(alpha, 1e-6, 1.0 - 1e-6)
    lam = np.empty(tree.topo.n_inner)
    for d, nodes in tree.topo.levels():
        lam[nodes] = weight * 2.0 ** (-d)
    value = -0.5 * np.sum(lam * (np.log(alpha) + np.log(1.0 - alpha)))
    d_alpha = 0.5 * lam * (1.0 / alpha - 1.0 / (1.0 - alpha))
    d_p = d_alpha * inner / mass
    return value, d_p


def loss_and_grads(tree, X, y, balance_weight, weight_l2):
    """Return the objective and gradients in the order [W, b, Q]."""
    n = X.shape[0]
    p = tree.gates(X)
    inner, leaves = tree.reach(p)
    dist = tree.leaf_distributions()

    leaf_true = dist[:, y].T
    diff, likelihood = subtree_values(tree, p, leaf_true)
    likelihood = likelihood + 1e-12
    nll = -np.mean(np.log(likelihood))

    # likelihood term: d(-log P)/dp at every inner node
    d_p = -(inner * diff) / likelihood[:, None] / n

    penalty, d_pen = balance_penalty(tree, p, inner, balance_weight)
    d_p = d_p + d_pen

    d_z = d_p * p * (1.0 - p) * tree.beta
    g_W = d_z.T @ X + weight_l2 * tree.W
    g_b = d_z.sum(axis=0)

    # leaf term: posterior responsibility of each leaf for each row
    resp = leaves * leaf_true / likelihood[:, None]
    onehot = np.zeros((n, tree.n_classes))
    onehot[np.arange(n), y] = 1.0
    g_Q = -(resp.T @ onehot - resp.sum(axis=0)[:, None] * dist) / n

    total = nll + penalty + 0.5 * weight_l2 * np.sum(tree.W ** 2)
    return float(total), [g_W, g_b, g_Q]
