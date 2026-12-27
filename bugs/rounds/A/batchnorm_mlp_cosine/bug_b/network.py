"""The classifier network and its loss."""
import numpy as np

from layers import BatchNorm, Linear, ReLU


class Network:
    def __init__(self, n_features, n_classes, widths, rng):
        self.layers = []
        previous = n_features
        for width in widths:
            self.layers += [Linear(previous, width, rng), BatchNorm(width), ReLU()]
            previous = width
        head = Linear(previous, n_classes, rng)
        head.weight.value *= 0.1
        self.layers.append(head)

    def forward(self, x, training):
        for layer in self.layers:
            x = layer.forward(x, training)
        return x

    def backward(self, grad):
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

    def predict(self, x):
        return self.forward(x, training=False).argmax(axis=1)


def cross_entropy(logits, targets, smoothing=0.0):
    """Mean cross-entropy and its gradient with respect to the logits."""
    n, k = logits.shape
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_prob = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    wanted = np.full((n, k), smoothing / k)
    wanted[np.arange(n), targets] += 1.0 - smoothing
    loss = -(wanted * log_prob).sum() / n
    grad = (np.exp(log_prob) - wanted) / n
    return loss, grad
