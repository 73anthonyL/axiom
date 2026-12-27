"""Bagging of discriminant classifiers over random rows and columns."""

import numpy as np

from discriminant import DiscriminantAnalysis
from sampling import draw_member


def smoothed_accuracy(predicted, labels):
    """Share of correct rows after adding one hit and one miss."""
    return (np.sum(predicted == labels) + 1.0) / (labels.size + 2.0)


class BaggedDiscriminant:
    """Weighted average of the class probabilities of many members."""

    def __init__(self, settings, seed):
        self.settings = settings
        self.seed = seed
        self.n_classes = None
        self.members = []
        self.weights = None

    def fit(self, X, y, n_classes):
        """Fit every member on its own bootstrap sample and column subset.

        A member is weighted by its accuracy on the rows it did not see.
        """
        s = self.settings
        self.n_classes = n_classes
        self.members = []
        weights = []
        for _ in range(s.n_members):
            rng = np.random.default_rng(self.seed)
            draw = draw_member(y, X.shape[1], s.column_fraction, rng)
            member = DiscriminantAnalysis(s.to_pooled, s.to_identity)
            member.fit(X[np.ix_(draw.rows, draw.columns)], y[draw.rows])
            self.members.append((draw.columns, member))

            unseen = X[np.ix_(draw.left_out, draw.columns)]
            guess = member.posterior(unseen, n_classes).argmax(axis=1)
            weights.append(smoothed_accuracy(guess, y[draw.left_out]))
        self.weights = np.array(weights) / np.sum(weights)
        return self

    def posterior(self, X):
        """Weighted mean of the members' class probabilities."""
        total = np.zeros((X.shape[0], self.n_classes))
        for weight, (columns, member) in zip(self.weights, self.members):
            total += weight * member.posterior(X[:, columns], self.n_classes)
        return total

    def predict(self, X):
        """Most probable class of each row."""
        return self.posterior(X).argmax(axis=1)
