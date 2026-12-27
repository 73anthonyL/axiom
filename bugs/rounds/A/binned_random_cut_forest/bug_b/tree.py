"""One tree with random cuts on binned columns, grown level by level.

All open nodes of a level are split together. Rows are kept sorted by node, so
that per-node minima and maxima are contiguous reductions.
"""

import numpy as np


class RandomCutTree:
    def __init__(self, n_try, column_weight, min_split, max_depth, rng):
        self.n_try = n_try
        self.column_weight = column_weight
        self.min_split = min_split
        self.max_depth = max_depth
        self.rng = rng

    def fit(self, codes, y, n_classes):
        self.feature, self.cut, self.child, self.share = [], [], [], []
        self.n_classes = n_classes
        rows = np.arange(len(y))
        node = np.zeros(len(y), dtype=np.int64)      # position within the level
        n_nodes, first_id = 1, 0
        for depth in range(self.max_depth + 1):
            counts = np.bincount(node * n_classes + y[rows],
                                 minlength=n_nodes * n_classes)
            counts = counts.reshape(n_nodes, n_classes).astype(float)
            size = counts.sum(axis=1)
            is_open = (size >= self.min_split) & (counts.max(axis=1) < size)
            if depth == self.max_depth:
                is_open[:] = False
            feature = np.full(n_nodes, -1)
            cut = np.zeros(n_nodes, dtype=np.int64)
            child = np.zeros(n_nodes, dtype=np.int64)
            go_left = np.zeros(len(rows), dtype=bool)

            busy = is_open[node]
            if busy.any():
                slot = np.cumsum(is_open) - 1        # node -> open-node index
                best, cuts, left, ok = self._best_cuts(
                    codes, y, rows[busy], slot[node[busy]], counts[is_open])
                split = np.flatnonzero(is_open)[ok]
                feature[split], cut[split] = best[ok], cuts[ok]
                child[split] = first_id + n_nodes + 2 * np.arange(len(split))
                go_left[busy] = left

            self.feature.append(feature)
            self.cut.append(cut)
            self.child.append(child)
            self.share.append(counts / size[:, None])

            alive = feature[node] >= 0
            if not alive.any():
                break
            base = first_id + n_nodes
            node = child[node[alive]] - base + ~go_left[alive]
            rows = rows[alive]
            order = np.argsort(node, kind="stable")
            node, rows = node[order], rows[order]
            first_id, n_nodes = base, 2 * int((feature >= 0).sum())
        self.feature = np.concatenate(self.feature)
        self.cut = np.concatenate(self.cut)
        self.child = np.concatenate(self.child)
        self.share = np.concatenate(self.share)
        return self

    def _best_cuts(self, codes, y, rows, slot, counts):
        """Draw one uniform cut for n_try random columns of every open node and
        keep the one with the lowest weighted Gini impurity.

        Columns are drawn without replacement, with chances proportional to
        `column_weight` (the smallest exponential clocks win).
        """
        n_open, k, t = len(counts), self.n_classes, self.n_try
        keys = self.rng.exponential(size=(n_open, codes.shape[1])) / self.column_weight
        tried = np.argpartition(keys, t - 1, axis=1)[:, :t]
        V = codes[rows[:, None], tried[slot]]
        starts = np.flatnonzero(np.r_[True, slot[1:] != slot[:-1]])
        low = np.minimum.reduceat(V, starts, axis=0)
        high = np.maximum.reduceat(V, starts, axis=0)
        cuts = low + (self.rng.random((n_open, t)) * (high - low)).astype(np.int64)

        left = V <= cuts[slot]
        cell = (slot[:, None] * t + np.arange(t)) * k + y[rows][:, None]
        L = np.bincount(cell[left], minlength=n_open * t * k)
        L = L.reshape(n_open, t, k).astype(float)
        R = counts[:, None, :] - L
        nL, nR = L.sum(axis=2), R.sum(axis=2)
        purity = ((L * L).sum(axis=2) / np.maximum(nL, 1.0)
                  + (R * R).sum(axis=2) / np.maximum(nR, 1.0))
        purity[(nL == 0) | (nR == 0)] = -1.0

        pick = purity.argmax(axis=1)
        at = np.arange(n_open)
        ok = purity[at, pick] > 0
        chosen_left = left[np.arange(len(rows)), pick[slot]]
        return tried[at, pick], cuts[at, pick], chosen_left, ok

    def predict_share(self, codes):
        """Training class shares of the leaf that every row falls into."""
        at = np.zeros(len(codes), dtype=np.int64)
        moving = np.arange(len(codes))
        while len(moving):
            here = at[moving]
            f = self.feature[here]
            inner = f >= 0
            moving, here, f = moving[inner], here[inner], f[inner]
            right = codes[moving, f] >= self.cut[here]
            at[moving] = self.child[here] + right
        return self.share[at]
