"""Boosting loop with shrinkage and row and column subsampling."""

import numpy as np

from binning import QuantileBinner
from objective import gradients, initial_scores
from sampling import TreeSampler
from tree import HistogramTree


class NewtonBooster:
    """Multi-class boosting; each round adds one tree with vector leaves."""

    def __init__(self, config, n_classes, seed):
        self.config = config
        self.n_classes = n_classes
        self.seed = seed
        self.binner = QuantileBinner(config.max_bins)
        self.base = None
        self.trees = []

    def fit(self, X, y):
        """Run a fixed number of boosting rounds on (X, y)."""
        config = self.config
        codes = self.binner.fit(X).transform(X)
        sampler = TreeSampler(codes.shape[0], codes.shape[1], config, self.seed)
        self.base = initial_scores(y, self.n_classes)
        scores = np.tile(self.base, (len(codes), 1))

        for _ in range(config.rounds):
            grad, hess = gradients(scores, y)
            rows, columns = sampler.draw()
            tree = HistogramTree(config, config.max_bins)
            tree.fit(codes[rows], grad[rows], hess[rows], columns)
            scores[rows] += config.learning_rate * tree.predict(codes[rows])
            self.trees.append(tree)
        return self

    def decision_scores(self, X):
        """Class scores of the full ensemble, shape (rows, classes)."""
        codes = self.binner.transform(X)
        scores = np.tile(self.base, (len(codes), 1))
        for tree in self.trees:
            scores += self.config.learning_rate * tree.predict(codes)
        return scores

    def predict(self, X):
        return self.decision_scores(X).argmax(axis=1)
