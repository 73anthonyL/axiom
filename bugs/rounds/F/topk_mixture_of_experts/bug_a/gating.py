"""Noisy top-k gate that decides which experts see a row, and how much."""

import numpy as np

from layers import Linear


def top_k_mask(scores, k):
    """Boolean mask marking the k highest-scoring experts of each row."""
    chosen = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    mask = np.zeros(scores.shape, dtype=bool)
    np.put_along_axis(mask, chosen, True, axis=1)
    return mask


def masked_softmax(scores, mask):
    """Softmax over the marked entries of each row; the rest get weight zero."""
    filled = np.where(mask, scores, -np.inf)
    shifted = filled - filled.max(axis=1, keepdims=True)
    weights = np.exp(shifted)
    return weights / weights.sum(axis=1, keepdims=True)


class TopKGate:
    """Linear gate; Gaussian noise is added to its scores while training."""

    def __init__(self, n_in, n_experts, k, noise_std, rng):
        self.linear = Linear(n_in, n_experts, 0.01, rng)
        self.k = k
        self.noise_std = noise_std
        self.rng = rng

    def parameters(self):
        return self.linear.parameters()

    def forward(self, x, training):
        """Return gate weights of shape (rows, experts)."""
        scores = self.linear.forward(x)
        if training and self.noise_std > 0.0:
            scores = scores + self.noise_std * self.rng.normal(size=scores.shape)
        return masked_softmax(scores, top_k_mask(scores, self.k))

    def backward(self, grad_scores):
        self.linear.backward(grad_scores)
