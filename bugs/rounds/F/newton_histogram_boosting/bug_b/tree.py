"""Depth-wise regression trees with one Newton step per class in each leaf."""

import numpy as np

from histogram import build_histograms


def newton_score(grad_sum, hess_sum, l2):
    """Twice the loss reduction of the best leaf values, summed over classes."""
    return (grad_sum**2 / (hess_sum + l2)).sum(axis=-1)


def newton_leaf(grad_sum, hess_sum, l2):
    """Leaf values that minimise the second-order loss expansion."""
    return -grad_sum / (hess_sum + l2)


class HistogramTree:
    """A binary tree over bin codes, stored as flat arrays.

    Rows with code <= threshold go to the left child.
    """

    def __init__(self, config, n_bins):
        self.config = config
        self.n_bins = n_bins
        self.feature = []
        self.threshold = []
        self.left = []
        self.right = []
        self.value = []

    def _new_node(self, grad_sum, hess_sum):
        self.feature.append(-1)
        self.threshold.append(0)
        self.left.append(-1)
        self.right.append(-1)
        self.value.append(newton_leaf(grad_sum, hess_sum, self.config.l2))
        return len(self.value) - 1

    def fit(self, codes, grad, hess, columns):
        """Grow the tree on the given rows, splitting only on ``columns``."""
        local = codes[:, columns]
        node = np.zeros(len(codes), dtype=np.int64)
        open_nodes = [self._new_node(grad.sum(axis=0), hess.sum(axis=0))]
        for _ in range(self.config.max_depth):
            if not open_nodes:
                break
            open_nodes = self._split_level(local, columns, node, grad, hess, open_nodes)
        self._freeze()
        return self

    def _split_level(self, local, columns, node, grad, hess, open_nodes):
        """Split every open node that has a useful split; return new children."""
        position = np.full(len(self.value), -1)
        position[open_nodes] = np.arange(len(open_nodes))
        active = np.flatnonzero(position[node] >= 0)
        grad_hist, hess_hist, counts = build_histograms(
            local[active],
            position[node[active]],
            len(open_nodes),
            self.n_bins,
            grad[active],
            hess[active],
        )
        gain, grad_left, hess_left = self._split_gains(grad_hist, hess_hist, counts)

        children = []
        flat_gain = gain.reshape(len(open_nodes), -1)
        for i, parent in enumerate(open_nodes):
            best = int(flat_gain[i].argmax())
            if not flat_gain[i, best] > self.config.min_gain:
                continue
            j, b = divmod(best, self.n_bins - 1)
            grad_total = grad_hist[i, j].sum(axis=0)
            hess_total = hess_hist[i, j].sum(axis=0)
            left = self._new_node(grad_left[i, j, b], hess_left[i, j, b])
            right = self._new_node(
                grad_total - grad_left[i, j, b], hess_total - hess_left[i, j, b]
            )
            self.feature[parent] = int(columns[j])
            self.threshold[parent] = b
            self.left[parent] = left
            self.right[parent] = right

            members = np.flatnonzero(node == parent)
            goes_left = local[members, j] <= b
            node[members] = np.where(goes_left, left, right)
            children += [left, right]
        return children

    def _split_gains(self, grad_hist, hess_hist, counts):
        """Gain of cutting after each bin but the last, for all nodes at once."""
        l2 = self.config.l2
        grad_left = np.cumsum(grad_hist, axis=2)
        hess_left = np.cumsum(hess_hist, axis=2)
        rows_left = np.cumsum(counts, axis=2)
        grad_total = grad_left[:, :, -1:]
        hess_total = hess_left[:, :, -1:]
        rows_total = rows_left[:, :, -1:]

        grad_left, hess_left = grad_left[:, :, :-1], hess_left[:, :, :-1]
        rows_left = rows_left[:, :, :-1]
        gain = 0.5 * (
            newton_score(grad_left, hess_left, l2)
            + newton_score(grad_total - grad_left, hess_total - hess_left, l2)
            - newton_score(grad_total, hess_total, l2)
        )
        smallest = np.minimum(rows_left, rows_total - rows_left)
        gain[smallest < self.config.min_child_rows] = -np.inf
        return gain, grad_left, hess_left

    def _freeze(self):
        self.feature = np.array(self.feature)
        self.threshold = np.array(self.threshold)
        self.left = np.array(self.left)
        self.right = np.array(self.right)
        self.value = np.array(self.value)

    def predict(self, codes):
        """Leaf values, shape (rows, classes)."""
        node = np.zeros(len(codes), dtype=np.int64)
        rows = np.arange(len(codes))
        for _ in range(self.config.max_depth):
            split_on = self.feature[node]
            inner = split_on >= 0
            goes_left = codes[rows, np.maximum(split_on, 0)] <= self.threshold[node]
            child = np.where(goes_left, self.left[node], self.right[node])
            node = np.where(inner, child, node)
        return self.value[node]
