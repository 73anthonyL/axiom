"""Gradient histograms for all open nodes of one tree level."""

import numpy as np
from scipy.sparse import csr_matrix


def build_histograms(codes, node_of_row, n_nodes, n_bins, grad, hess):
    """Sum gradients, curvatures and row counts per (node, feature, bin).

    ``codes`` holds the bin codes of the rows and features in play and
    ``node_of_row`` the position of each row's node within the level. Returns
    arrays of shape (nodes, features, bins, classes) for the gradient and the
    curvature, and (nodes, features, bins) for the counts.
    """
    n_rows, n_features = codes.shape
    n_classes = grad.shape[1]
    n_cells = n_nodes * n_features * n_bins

    feature_offset = np.arange(n_features) * n_bins
    node_offset = node_of_row[:, None] * (n_features * n_bins)
    cells = (codes + feature_offset + node_offset).ravel()

    row_pointer = np.arange(n_rows + 1) * n_features
    membership = csr_matrix(
        (np.ones(len(cells)), cells, row_pointer), shape=(n_rows, n_cells)
    )
    sums = membership.T @ np.hstack([grad, hess])
    counts = np.bincount(cells, minlength=n_cells)

    shape = (n_nodes, n_features, n_bins)
    grad_hist = sums[:, :n_classes].reshape(shape + (n_classes,))
    hess_hist = sums[:, n_classes:].reshape(shape + (n_classes,))
    return grad_hist, hess_hist, counts.reshape(shape)
