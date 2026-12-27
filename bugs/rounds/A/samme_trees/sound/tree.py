"""Weighted classification tree on binned features, grown one level at a time."""

import numpy as np


class HistogramTree:
    """Binary tree of fixed depth, stored as a heap: node i has children 2i + 1 and 2i + 2.

    A split (feature j, bin b) sends the rows whose code in column j is at most b to the left
    child and the others to the right child. Splits maximise the decrease in weighted Gini
    impurity. A node that cannot be improved passes all of its rows to its left child.
    """

    def __init__(self, depth, n_bins, n_classes, min_weight):
        self.depth = depth
        self.n_bins = n_bins
        self.n_classes = n_classes
        self.min_weight = min_weight
        n_inner = 2 ** depth - 1
        self.feature = np.zeros(n_inner, dtype=np.int64)
        self.bin = np.full(n_inner, n_bins - 1, dtype=np.int64)
        self.leaf_class = np.zeros(2 ** depth, dtype=np.int64)

    def _histograms(self, codes, y, w, slot, n_slots):
        """Class weight per (node, feature, bin); the result has shape (S, d, B, K)."""
        d = codes.shape[1]
        cell = slot[:, None] * d + np.arange(d)
        cell = (cell * self.n_bins + codes) * self.n_classes + y[:, None]
        size = n_slots * d * self.n_bins * self.n_classes
        hist = np.bincount(cell.ravel(), weights=np.repeat(w, d), minlength=size)
        return hist.reshape(n_slots, d, self.n_bins, self.n_classes)

    def _best_splits(self, hist):
        """Best (feature, bin) for each node, and whether that split lowers the impurity."""
        left = hist.cumsum(axis=2)
        total = left[:, :, -1:, :]
        right = total - left
        wl, wr = left.sum(axis=3), right.sum(axis=3)
        # Minimising weighted Gini is the same as maximising sum_k w_k^2 / w over both children.
        score = ((left ** 2).sum(axis=3) / np.maximum(wl, 1e-12)
                 + (right ** 2).sum(axis=3) / np.maximum(wr, 1e-12))
        score[(wl < self.min_weight) | (wr < self.min_weight)] = -np.inf
        parent = (total[:, 0, 0] ** 2).sum(axis=1) / np.maximum(total[:, 0, 0].sum(axis=1), 1e-12)
        flat = score.reshape(len(score), -1)
        best = flat.argmax(axis=1)
        gain = flat[np.arange(len(flat)), best] - parent
        return best // self.n_bins, best % self.n_bins, gain > 1e-12

    def fit(self, codes, y, w, columns):
        """Grow the tree on the given columns. Returns its predictions for the training rows."""
        n = len(y)
        rows = np.arange(n)
        sub = codes[:, columns]
        slot = np.zeros(n, dtype=np.int64)
        for level in range(self.depth):
            n_slots = 2 ** level
            hist = self._histograms(sub, y, w, slot, n_slots)
            feat, cut, useful = self._best_splits(hist)
            cut = np.where(useful, cut, self.n_bins - 1)
            first = n_slots - 1
            self.feature[first:first + n_slots] = columns[feat]
            self.bin[first:first + n_slots] = cut
            slot = 2 * slot + (sub[rows, feat[slot]] > cut[slot])
        votes = np.bincount(slot * self.n_classes + y, weights=w,
                            minlength=len(self.leaf_class) * self.n_classes)
        self.leaf_class = votes.reshape(-1, self.n_classes).argmax(axis=1)
        return self.leaf_class[slot]

    def predict(self, codes):
        """Class of the leaf that each row falls into."""
        rows = np.arange(len(codes))
        node = np.zeros(len(codes), dtype=np.int64)
        for _ in range(self.depth):
            go_left = codes[rows, self.feature[node]] <= self.bin[node]
            node = np.where(go_left, 2 * node + 1, 2 * node + 2)
        return self.leaf_class[node - len(self.feature)]
