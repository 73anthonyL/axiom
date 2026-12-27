"""A small classification tree with random feature subsets at each node."""
import numpy as np


class Tree:
    def __init__(self, n_classes, max_depth, min_leaf, n_try, rng):
        self.n_classes = n_classes
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.n_try = n_try
        self.rng = rng

    def fit(self, X, y):
        self.feature, self.threshold = [], []
        self.left, self.right, self.value = [], [], []
        self._grow(X, np.eye(self.n_classes)[y], np.arange(len(y)), 0)
        self.feature = np.array(self.feature)
        self.threshold = np.array(self.threshold)
        self.left = np.array(self.left)
        self.right = np.array(self.right)
        self.value = np.array(self.value)
        return self

    def _new_node(self, counts):
        self.feature.append(-1)
        self.threshold.append(0.0)
        self.left.append(-1)
        self.right.append(-1)
        # Laplace-smoothed class frequencies
        self.value.append((counts + 0.5) / (counts.sum() + 0.5 * self.n_classes))
        return len(self.feature) - 1

    def _grow(self, X, Y, rows, depth):
        counts = Y[rows].sum(axis=0)
        node = self._new_node(counts)
        if depth >= self.max_depth or len(rows) < 2 * self.min_leaf:
            return node
        if counts.max() == len(rows):
            return node
        split = self._best_split(X, Y, rows)
        if split is None:
            return node
        j, thr = split
        go_left = X[rows, j] <= thr
        self.feature[node] = j
        self.threshold[node] = thr
        self.left[node] = self._grow(X, Y, rows[go_left], depth + 1)
        self.right[node] = self._grow(X, Y, rows[~go_left], depth + 1)
        return node

    def _best_split(self, X, Y, rows):
        """Best threshold by size-weighted Gini impurity of the two children."""
        cols = self.rng.choice(X.shape[1], size=self.n_try, replace=False)
        n = len(rows)
        V = X[np.ix_(rows, cols)]
        order = np.argsort(V, axis=0, kind="stable")
        V = np.take_along_axis(V, order, axis=0)
        Yr = Y[rows]
        Yr = Yr[:, Yr.any(axis=0)]  # classes absent here add nothing to any child
        # accumulate along contiguous memory, then index as (position, feature, class)
        running = np.cumsum(np.take(Yr, order.T, axis=0), axis=1)
        left = running[:, :-1].transpose(1, 0, 2)
        right = Yr.sum(axis=0) - left
        n_left = np.arange(1, n)[:, None]
        n_right = n - n_left
        # n_child * gini(child) = n_child - sum_k count_k^2 / n_child
        cost = (1.0 - (left ** 2).sum(axis=2) / n_left ** 2
                + 1.0 - (right ** 2).sum(axis=2) / n_right ** 2)
        valid = V[1:] > V[:-1]
        valid[: self.min_leaf - 1] = False
        valid[n - self.min_leaf:] = False
        if not valid.any():
            return None
        cost = np.where(valid, cost, np.inf)
        i, k = np.unravel_index(np.argmin(cost), cost.shape)
        return cols[k], 0.5 * (V[i, k] + V[i + 1, k])

    def predict_proba(self, X):
        node = np.zeros(len(X), dtype=int)
        for _ in range(self.max_depth):
            inner = self.feature[node] >= 0
            if not inner.any():
                break
            at = node[inner]
            goes_left = X[inner, self.feature[at]] <= self.threshold[at]
            node[inner] = np.where(goes_left, self.left[at], self.right[at])
        return self.value[node]
