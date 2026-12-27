"""The base learners of the stack. Each offers fit and predict_proba."""
import numpy as np

from tree import Tree


class NeighbourMember:
    """k nearest neighbours with inverse-distance votes."""

    def __init__(self, n_classes, k=7):
        self.n_classes = n_classes
        self.k = k

    def fit(self, X, y):
        self.X = X.copy()
        self.Y = np.eye(self.n_classes)[y]
        return self

    def predict_proba(self, X):
        d2 = ((X ** 2).sum(1)[:, None] + (self.X ** 2).sum(1)[None, :]
              - 2.0 * X @ self.X.T)
        k = min(self.k, len(self.X))
        nearest = np.argpartition(d2, k - 1, axis=1)[:, :k]
        dist = np.sqrt(np.maximum(np.take_along_axis(d2, nearest, axis=1), 0.0))
        weight = 1.0 / (dist + 1e-3)
        P = np.einsum("ik,ikc->ic", weight, self.Y[nearest]) + 1e-6
        return P / P.sum(axis=1, keepdims=True)


class ForestMember:
    """A handful of shallow trees on bootstrap samples, probabilities averaged."""

    def __init__(self, n_classes, rng, n_trees=10, max_depth=7, min_leaf=2):
        self.n_classes = n_classes
        self.rng = rng
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_leaf = min_leaf

    def fit(self, X, y):
        n_try = max(1, int(np.ceil(np.sqrt(X.shape[1]))))
        self.trees = []
        for _ in range(self.n_trees):
            boot = self.rng.integers(0, len(y), size=len(y))
            tree = Tree(self.n_classes, self.max_depth, self.min_leaf, n_try, self.rng)
            self.trees.append(tree.fit(X[boot], y[boot]))
        return self

    def predict_proba(self, X):
        return sum(t.predict_proba(X) for t in self.trees) / len(self.trees)
