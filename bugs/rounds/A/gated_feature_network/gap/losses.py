"""Training objective: cross-entropy, gate sparsity and weight decay."""
import numpy as np


def cross_entropy(P, y):
    """Mean negative log-likelihood and its gradient at the logits."""
    n = len(y)
    loss = -np.mean(np.log(P[np.arange(n), y] + 1e-12))
    grad = P.copy()
    grad[np.arange(n), y] -= 1.0
    return loss, grad / n


def add_regularisers(model, gate_penalty, weight_decay):
    """Add penalty gradients after the data gradient has been computed.

    Objective: CE + gate_penalty * mean_j g_j + (weight_decay / 2) * ||W||^2.
    """
    g = model.gate.values()
    model.gate.da += gate_penalty * g * (1.0 - g) / g.size
    for layer in model.linear_layers():
        layer.dW += weight_decay * layer.W
