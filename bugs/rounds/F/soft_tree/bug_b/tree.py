"""Soft oblique decision tree: every split is a sigmoid of a linear function."""
import numpy as np

from topology import Topology


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def softmax_rows(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class SoftTree:
    """Parameters:

    W : (n_inner, n_features) split directions
    b : (n_inner,)            split offsets
    Q : (n_leaves, n_classes) leaf logits

    A row goes right at node i with probability sigmoid(beta * (w_i.x + b_i)).
    """

    def __init__(self, depth, n_features, n_classes, rng):
        self.topo = Topology(depth)
        self.n_classes = n_classes
        scale = 1.0 / np.sqrt(n_features)
        self.W = rng.standard_normal((self.topo.n_inner, n_features)) * scale
        self.b = np.zeros(self.topo.n_inner)
        self.Q = 0.1 * rng.standard_normal((self.topo.n_leaves, n_classes))
        self.beta = 1.0

    @property
    def params(self):
        return [self.W, self.b, self.Q]

    def gates(self, X):
        """(n_rows, n_inner) probabilities of turning right."""
        return sigmoid(self.beta * (X @ self.W.T + self.b))

    def reach(self, p):
        """Reach probabilities.

        Returns (inner, leaves): the probability that each row arrives at every
        inner node and at every leaf.
        """
        n = p.shape[0]
        inner = np.empty((n, self.topo.n_inner))
        current = np.ones((n, 1))
        for d, nodes in self.topo.levels():
            inner[:, nodes] = current
            right = current * p[:, nodes]
            left = current - right
            current = np.stack([left, right], axis=1).reshape(n, -1)
        return inner, current

    def leaf_distributions(self):
        return softmax_rows(self.Q)

    def predict_proba(self, X):
        """Mixture of the leaf distributions weighted by reach probability."""
        _, leaves = self.reach(self.gates(X))
        return leaves @ self.leaf_distributions()

    def state(self):
        return [p.copy() for p in self.params] + [self.beta]

    def restore(self, state):
        self.W, self.b, self.Q = (p.copy() for p in state[:3])
        self.beta = state[3]
