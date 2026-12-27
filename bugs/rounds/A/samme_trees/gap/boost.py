"""Multi-class AdaBoost (SAMME) with shallow trees."""

import numpy as np

from tree import HistogramTree


class SammeBooster:
    """Stage-wise additive modelling with the multi-class exponential loss.

    Each round fits a tree to the weighted rows, gives it the vote `alpha`, and multiplies the
    weights of the rows it got wrong by exp(alpha).
    """

    def __init__(self, n_classes, n_rounds, depth, n_bins, column_rate, learning_rate, min_weight):
        self.n_classes = n_classes
        self.n_rounds = n_rounds
        self.depth = depth
        self.n_bins = n_bins
        self.column_rate = column_rate
        self.learning_rate = learning_rate
        self.min_weight = min_weight
        self.trees = []
        self.alphas = []

    def _vote(self, error):
        """Vote of a tree with weighted training error `error`."""
        odds = (1.0 - error) / error
        return self.learning_rate * (np.log(odds) + np.log(self.n_classes - 1.0))

    def fit(self, codes, y, rng):
        n, d = codes.shape
        n_columns = max(1, int(np.ceil(self.column_rate * d)))
        w = np.full(n, 1.0 / n)
        for _ in range(self.n_rounds):
            columns = np.sort(rng.choice(d, size=n_columns, replace=False))
            tree = HistogramTree(self.depth, self.n_bins, self.n_classes, self.min_weight)
            wrong = tree.fit(codes, y, w, columns) != y
            error = float(np.clip(w[wrong].sum(), 1e-10, 1.0))
            if error >= 1.0 - 1.0 / self.n_classes:
                # No better than guessing on these columns: skip the tree, keep the weights.
                continue
            alpha = self._vote(error)
            self.trees.append(tree)
            self.alphas.append(alpha)
            w = w * np.exp(alpha * wrong)
            w /= w.sum()
        return self

    def decision_function(self, codes):
        """Total vote for each class, shape (n, K)."""
        votes = np.zeros((len(codes), self.n_classes))
        rows = np.arange(len(codes))
        for alpha, tree in zip(self.alphas, self.trees):
            votes[rows, tree.predict(codes)] += alpha
        return votes

    def predict(self, codes):
        return self.decision_function(codes).argmax(axis=1)
