"""Generalised matrix LVQ: labelled prototypes and a learned metric."""

import numpy as np

from clusters import class_prototypes
from distances import squared_distances
from objective import cost_and_gradients


class MatrixLVQ:
    """Prototype classifier with the distance |omega (x - w)|^2.

    ``W`` holds one prototype per row, ``proto_labels`` their classes and
    ``omega`` a square matrix whose squared entries sum to one.
    """

    def __init__(self, W, proto_labels, omega):
        self.W = W
        self.proto_labels = proto_labels
        self.omega = omega
        self.normalise()

    @classmethod
    def from_data(cls, X, y, n_classes, settings, rng):
        """Class-wise k-means centres and a scaled identity metric."""
        W, proto_labels = class_prototypes(
            X, y, n_classes, settings.per_class, settings.kmeans_iters, rng
        )
        return cls(W, proto_labels, np.eye(X.shape[1]))

    def normalise(self):
        """Scale omega in place so that the trace of omega' omega is one."""
        self.omega /= np.sqrt((self.omega**2).sum())

    def parameters(self):
        """The trainable arrays by name."""
        return {"prototypes": self.W, "metric": self.omega}

    def gradients(self, X, y, slope):
        """Mean cost of a batch and the gradients of the trainable arrays."""
        cost, grad_W, grad_omega = cost_and_gradients(
            X, y, self.W, self.proto_labels, self.omega, slope
        )
        return cost, {"prototypes": grad_W, "metric": grad_omega}

    def predict(self, X):
        """Label of the closest prototype."""
        d = squared_distances(X, self.W, self.omega)
        return self.proto_labels[d.argmin(axis=1)]

    def accuracy(self, X, y):
        """Fraction of rows that get their own label."""
        return float(np.mean(self.predict(X) == y))
