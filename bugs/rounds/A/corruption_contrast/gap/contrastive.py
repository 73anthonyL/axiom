"""Label-free pre-training with the normalised, temperature-scaled cross-entropy loss."""

import numpy as np

from data import epoch_batches
from numerics import log_softmax
from optim import Adam


def nt_xent(z, temperature):
    """Loss and dLoss/dz for a batch of 2n projections, two per example.

    Every row is an anchor. Its positive is the other view of the same example and the remaining
    2n - 2 rows are its negatives.
    """
    m = len(z)
    n = m // 2
    rows = np.arange(m)
    positive = (rows + n) % m

    norm = np.sqrt((z ** 2).sum(axis=1, keepdims=True)) + 1e-12
    u = z / norm
    sim = u @ u.T / temperature
    np.fill_diagonal(sim, -np.inf)
    log_prob = log_softmax(sim)
    loss = -log_prob[rows, positive].mean()

    # Through the softmax, the symmetric similarity matrix, and the normalisation, in that order.
    dsim = np.exp(log_prob)
    dsim[rows, positive] -= 1.0
    dsim /= m
    du = (dsim + dsim.T) @ u / temperature
    dz = (du - u * (u * du).sum(axis=1, keepdims=True)) / norm
    return loss, dz


def pretrain(encoder, X, epochs, batch_size, temperature, lr, weight_decay, rng):
    """Fit the encoder and the projection head on X. Returns the mean loss of every epoch."""
    opt = Adam(encoder.params, lr=lr, weight_decay=weight_decay)
    encoder.train()
    history = []
    for _ in range(epochs):
        losses = []
        for idx in epoch_batches(len(X), batch_size, rng):
            xb = X[idx]
            # Both views go through in one pass; each row draws its own corruption.
            z = encoder.project(np.concatenate([xb, xb]))
            loss, dz = nt_xent(z, temperature)
            opt.step(encoder.backward(dz))
            losses.append(loss)
        history.append(float(np.mean(losses)))
    return history
