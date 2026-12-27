"""Two-hidden-layer softmax network with hand-written gradients."""

import numpy as np


class SelectorNet:
    """d -> relu(H1) -> relu(H2) -> K. Row j of `W1` holds all weights that leave input j."""

    def __init__(self, n_in, hidden, n_classes, rng):
        sizes = [n_in, *hidden, n_classes]
        self.params = {}
        for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:]), start=1):
            self.params[f"W{i}"] = rng.normal(0.0, np.sqrt(2.0 / a), size=(a, b))
            self.params[f"b{i}"] = np.zeros(b)
        # Start with a small last layer so that the first predictions are close to uniform.
        self.params[f"W{len(sizes) - 1}"] *= 0.1

    def logits(self, X):
        p = self.params
        a1 = np.maximum(X @ p["W1"] + p["b1"], 0.0)
        a2 = np.maximum(a1 @ p["W2"] + p["b2"], 0.0)
        return a2 @ p["W3"] + p["b3"]

    def loss_and_grads(self, X, y):
        """Mean cross-entropy on a batch and its gradient for every parameter."""
        p = self.params
        n = len(X)
        rows = np.arange(n)
        a1 = np.maximum(X @ p["W1"] + p["b1"], 0.0)
        a2 = np.maximum(a1 @ p["W2"] + p["b2"], 0.0)
        out = a2 @ p["W3"] + p["b3"]

        out = out - out.max(axis=1, keepdims=True)
        prob = np.exp(out)
        prob /= prob.sum(axis=1, keepdims=True)
        loss = -np.log(prob[rows, y] + 1e-12).mean()

        d3 = prob
        d3[rows, y] -= 1.0
        d3 /= n
        d2 = (d3 @ p["W3"].T) * (a2 > 0)
        d1 = (d2 @ p["W2"].T) * (a1 > 0)
        grads = {
            "W3": a2.T @ d3, "b3": d3.sum(axis=0),
            "W2": a1.T @ d2, "b2": d2.sum(axis=0),
            "W1": X.T @ d1, "b1": d1.sum(axis=0),
        }
        return loss, grads

    def accuracy(self, X, y):
        return float(np.mean(self.logits(X).argmax(axis=1) == y))
