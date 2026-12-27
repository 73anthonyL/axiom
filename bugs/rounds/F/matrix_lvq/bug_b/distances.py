"""Squared distances between rows and prototypes."""

import numpy as np


def squared_distances(X, W, omega=None):
    """Return the (n_rows, n_prototypes) matrix of squared distances.

    With ``omega`` the distance is |omega (x - w)|^2, otherwise it is Euclidean.
    """
    if omega is not None:
        X, W = X @ omega.T, W @ omega.T
    d = (X**2).sum(axis=1)[:, None] - 2.0 * X @ W.T + (W**2).sum(axis=1)
    return np.maximum(d, 0.0)


def nearest_by_label(d, labels, proto_labels):
    """Closest prototype of the own class and closest one of any other class.

    Returns two index arrays, one entry per row of ``d``.
    """
    same = labels[:, None] == proto_labels[None, :]
    own = np.where(same, d, np.inf).argmin(axis=1)
    other = np.where(same, np.inf, d).argmin(axis=1)
    return own, other
