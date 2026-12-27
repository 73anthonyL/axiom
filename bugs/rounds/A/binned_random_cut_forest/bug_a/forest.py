"""Bagged random-cut trees, combined by weighted leaf shares."""

import numpy as np

from relevance import sampling_weights
from tree import RandomCutTree

N_TREES = 64
MIN_SPLIT = 4
MAX_DEPTH = 12


class RandomCutForest:
    """Every tree votes with its leaf class shares, scaled by its weight.

    The weight of a tree is its accuracy on the training rows that its own
    bootstrap sample left out.
    """

    def __init__(self, seed):
        self.seed = seed

    def fit(self, codes, y, n_classes):
        n = len(y)
        n_try = max(1, int(round(np.sqrt(codes.shape[1]))))
        column_weight = sampling_weights(codes, y, n_classes)
        self.trees, self.weights = [], []
        for _ in range(N_TREES):
            rng = np.random.default_rng(self.seed)
            bag = rng.integers(0, n, size=n)
            tree = RandomCutTree(n_try, column_weight, MIN_SPLIT, MAX_DEPTH, rng)
            tree.fit(codes[bag], y[bag], n_classes)

            left_out = np.bincount(bag, minlength=n) == 0
            guess = tree.predict_share(codes[left_out]).argmax(axis=1)
            self.trees.append(tree)
            self.weights.append(np.mean(guess == y[left_out]))
        return self

    def predict(self, codes):
        votes = sum(w * tree.predict_share(codes)
                    for w, tree in zip(self.weights, self.trees))
        return votes.argmax(axis=1)
