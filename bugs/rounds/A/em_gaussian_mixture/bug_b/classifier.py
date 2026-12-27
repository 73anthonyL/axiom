"""Bayes rule on top of per-class mixtures."""
import numpy as np

from gaussian import scatter
from mixture import Mixture


def pooled_covariance(X, y, classes, ridge=1e-2):
    """Within-class covariance shared by all classes, lightly ridged."""
    d = X.shape[1]
    total = np.zeros((d, d))
    for c in classes:
        block = X[y == c]
        total += scatter(block, np.ones(len(block)), block.mean(axis=0))
    return total / len(X) + ridge * np.eye(d)


class MixtureClassifier:
    def __init__(self, n_components=3, strength=10.0):
        self.n_components = n_components
        self.strength = strength

    def fit(self, X, y, rng):
        self.classes = np.unique(y)
        shared = pooled_covariance(X, y, self.classes)
        self.models = []
        log_prior = []
        for c in self.classes:
            block = X[y == c]
            model = Mixture(self.n_components, shared, self.strength)
            self.models.append(model.fit(block, rng))
            log_prior.append(np.log(len(block) / len(X)))
        self.log_prior = np.array(log_prior)
        return self

    def predict(self, X):
        scores = np.column_stack([m.log_likelihood(X) for m in self.models])
        return self.classes[np.argmax(scores + self.log_prior, axis=1)]
