"""Pre-normalised residual multilayer perceptron."""
import numpy as np

from layers import Dropout, LayerNorm, Linear, ReLU


class ResidualBlock:
    """x + Linear(Dropout(ReLU(Linear(LayerNorm(x)))))."""

    def __init__(self, width, hidden, dropout, rng, drop_rng):
        self.body = [
            LayerNorm(width),
            Linear(width, hidden, rng),
            ReLU(),
            Dropout(dropout, drop_rng),
            Linear(hidden, width, rng, gain=0.5),
        ]

    def forward(self, x, train):
        h = x
        for layer in self.body:
            h = layer.forward(h, train)
        return x + h

    def backward(self, grad):
        g = grad
        for layer in reversed(self.body):
            g = layer.backward(g)
        return grad + g

    def layers(self):
        return list(self.body)


class ResidualNet:
    def __init__(self, n_features, n_classes, cfg, rng, drop_rng):
        self.stem = Linear(n_features, cfg.width, rng, gain=1.0)
        self.blocks = [
            ResidualBlock(cfg.width, cfg.hidden, cfg.dropout, rng, drop_rng)
            for _ in range(cfg.blocks)
        ]
        self.head_norm = LayerNorm(cfg.width)
        self.head_relu = ReLU()
        self.head = Linear(cfg.width, n_classes, rng, gain=0.2)

    def forward(self, x, train):
        h = self.stem.forward(x, train)
        for block in self.blocks:
            h = block.forward(h, train)
        h = self.head_norm.forward(h, train)
        h = self.head_relu.forward(h, train)
        return self.head.forward(h, train)

    def backward(self, grad):
        g = self.head.backward(grad)
        g = self.head_relu.backward(g)
        g = self.head_norm.backward(g)
        for block in reversed(self.blocks):
            g = block.backward(g)
        return self.stem.backward(g)

    def layers(self):
        out = [self.stem]
        for block in self.blocks:
            out.extend(block.layers())
        out.extend([self.head_norm, self.head])
        return out

    def parameters(self):
        """List of (layer, name) pairs for every trainable array."""
        return [(layer, name) for layer in self.layers() for name in layer.params]

    def snapshot(self):
        return [layer.params[name].copy() for layer, name in self.parameters()]

    def load(self, values):
        for (layer, name), value in zip(self.parameters(), values):
            layer.params[name] = np.array(value, copy=True)
