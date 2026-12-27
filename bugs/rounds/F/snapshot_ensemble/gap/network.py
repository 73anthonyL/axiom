"""A small fully connected ReLU network with a softmax output."""
import numpy as np


def softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(probs, y):
    picked = probs[np.arange(len(y)), y]
    return float(-np.mean(np.log(picked + 1e-12)))


class MLP:
    """Parameters are kept in a flat list: [W1, b1, W2, b2, ...]."""

    def __init__(self, sizes, rng, dropout=0.0):
        self.sizes = list(sizes)
        self.dropout = dropout
        self.rng = rng
        self.training = True
        self.params = []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            W = rng.standard_normal((fan_in, fan_out)) * np.sqrt(2.0 / fan_in)
            b = np.zeros(fan_out)
            self.params.extend([W, b])

    @property
    def n_layers(self):
        return len(self.sizes) - 1

    def decay_mask(self):
        """Weight decay applies to weight matrices and not to biases."""
        return [p.ndim == 2 for p in self.params]

    def train(self):
        """Switch dropout on."""
        self.training = True

    def eval(self):
        """Switch dropout off; forward passes become deterministic."""
        self.training = False

    def forward(self, X):
        """Return class probabilities and the cache needed for backprop."""
        h = X
        inputs, masks = [], []
        for layer in range(self.n_layers):
            W, b = self.params[2 * layer], self.params[2 * layer + 1]
            inputs.append(h)
            z = h @ W + b
            if layer == self.n_layers - 1:
                break
            h = np.maximum(z, 0.0)
            if self.training and self.dropout > 0.0:
                keep = 1.0 - self.dropout
                mask = (self.rng.random(h.shape) < keep) / keep
                h = h * mask
            else:
                mask = None
            masks.append(mask)
        return softmax(z), (inputs, masks)

    def backward(self, probs, y, cache):
        """Gradients of the mean cross entropy, in the order of `params`."""
        inputs, masks = cache
        n = len(y)
        delta = probs.copy()
        delta[np.arange(n), y] -= 1.0
        delta /= n
        grads = [None] * len(self.params)
        for layer in range(self.n_layers - 1, -1, -1):
            a = inputs[layer]
            grads[2 * layer] = a.T @ delta
            grads[2 * layer + 1] = delta.sum(axis=0)
            if layer == 0:
                break
            delta = delta @ self.params[2 * layer].T
            if masks[layer - 1] is not None:
                delta = delta * masks[layer - 1]
            delta = delta * (a > 0.0)
        return grads

    def predict_proba(self, X):
        probs, _ = self.forward(X)
        return probs

    def snapshot(self):
        """An independent copy of the current weights."""
        return [p.copy() for p in self.params]

    def load(self, params):
        if len(params) != len(self.params):
            raise ValueError("snapshot does not match this network")
        self.params = [p.copy() for p in params]
