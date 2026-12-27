"""Mini-batch training loop."""
import numpy as np

from data import minibatches
from losses import cross_entropy, add_regularisers
from optim import Adam, cosine_lr


def train(model, X, y, rng, epochs, batch_size, lr, gate_penalty, weight_decay):
    """Train in place and return the mean data loss of each epoch."""
    optimiser = Adam(model.parameters())
    steps_per_epoch = int(np.ceil(len(y) / batch_size))
    total = epochs * steps_per_epoch
    step = 0
    history = []
    for _ in range(epochs):
        running = 0.0
        for rows in minibatches(len(y), batch_size, rng):
            P = model.forward(X[rows], training=True)
            loss, dS = cross_entropy(P, y[rows])
            model.backward(dS)
            add_regularisers(model, gate_penalty, weight_decay)
            optimiser.step(model.gradients(), cosine_lr(lr, step, total))
            running += loss * len(rows)
            step += 1
        history.append(running / len(y))
    return history
