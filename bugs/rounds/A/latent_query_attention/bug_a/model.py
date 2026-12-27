"""The network: column tokens -> latent queries -> two dense layers."""

import numpy as np

from layers import ColumnTokens, Dense, Dropout, LatentQueryAttention, softmax


class LatentQueryNet:
    def __init__(self, n_columns, n_classes, rng, token=10, head=12,
                 queries=6, hidden=64, drop_columns=0.1, drop_hidden=0.4):
        self.tokens = ColumnTokens(n_columns, token, rng)
        self.drop1 = Dropout(drop_columns, rng)
        self.attend = LatentQueryAttention(token, head, queries, rng)
        self.dense1 = Dense(queries * head, hidden, rng)
        self.drop2 = Dropout(drop_hidden, rng)
        self.dense2 = Dense(hidden, n_classes, rng)
        self.layers = [self.tokens, self.attend, self.dense1, self.dense2]
        self.training = True

    def forward(self, X):
        """Class scores, one row per table row."""
        T = self.tokens.forward(X)
        T = self.drop1.forward(T, (len(X), T.shape[1], 1), self.training)
        O = self.attend.forward(T)
        self.shape = O.shape
        H = self.dense1.forward(O.reshape(len(X), -1))
        self.on = H > 0
        H = self.drop2.forward(H * self.on, H.shape, self.training)
        return self.dense2.forward(H)

    def loss_and_grad(self, X, Y):
        """Mean cross-entropy against soft targets Y; fills every layer.g."""
        P = softmax(self.forward(X), axis=1)
        loss = -np.mean(np.sum(Y * np.log(P + 1e-9), axis=1))
        dH = self.dense2.backward((P - Y) / np.float32(len(X)))
        dO = self.dense1.backward(self.drop2.backward(dH) * self.on)
        dT = self.attend.backward(dO.reshape(self.shape))
        self.tokens.backward(self.drop1.backward(dT))
        return float(loss)

    def predict(self, X):
        return self.forward(X).argmax(axis=1)
