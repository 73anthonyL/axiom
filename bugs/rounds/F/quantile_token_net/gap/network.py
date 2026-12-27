"""The classifier: token embeddings followed by a small perceptron."""

import numpy as np

from layers import Dense, Dropout, LayerNorm, Relu, TokenEmbedding


class TokenNet:
    """embed -> concatenate -> dropout -> dense -> norm -> relu -> dropout -> dense"""

    def __init__(self, n_tokens, n_columns, n_classes, cfg, rng):
        init_rng, drop_rng = rng.spawn(2)
        width = n_columns * cfg.embed_dim
        self.layers = [
            TokenEmbedding(n_tokens, cfg.embed_dim, init_rng),
            Dropout(cfg.dropout, drop_rng),
            Dense(width, cfg.hidden, init_rng),
            LayerNorm(cfg.hidden),
            Relu(),
            Dropout(cfg.dropout, drop_rng),
            Dense(cfg.hidden, n_classes, init_rng, gain=1.0),
        ]

    def forward(self, tokens, train=True):
        out = tokens
        for layer in self.layers:
            out = layer.forward(out, train)
        return out

    def backward(self, grad):
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def named_arrays(self):
        """Yield (name, layer, key) for every parameter array."""
        for i, layer in enumerate(self.layers):
            for key in layer.params:
                yield f"{i}.{key}", layer, key

    def predict(self, tokens, chunk=2048):
        """Most likely class of each row."""
        parts = [
            self.forward(tokens[i : i + chunk], train=False).argmax(axis=1)
            for i in range(0, tokens.shape[0], chunk)
        ]
        return np.concatenate(parts)
