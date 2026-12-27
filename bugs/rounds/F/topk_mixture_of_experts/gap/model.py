"""The mixture-of-experts classifier."""

import numpy as np

from gating import TopKGate
from layers import ExpertBank


def softmax(logits):
    """Softmax over the last axis."""
    shifted = logits - logits.max(axis=-1, keepdims=True)
    out = np.exp(shifted)
    out /= out.sum(axis=-1, keepdims=True)
    return out


class MixtureOfExperts:
    """p(y | x) = sum over experts e of gate_e(x) * softmax(expert_e(x))_y.

    A new model is in training mode, in which gate noise and dropout are active.
    """

    def __init__(self, n_in, n_classes, config, rng):
        self.gate = TopKGate(
            n_in, config.n_experts, config.active_experts, config.gate_noise_std, rng
        )
        self.experts = ExpertBank(
            config.n_experts, n_in, config.expert_hidden, n_classes, config.dropout, rng
        )
        self.training = True

    def train(self):
        self.training = True
        return self

    def eval(self):
        self.training = False
        return self

    def parameters(self):
        return self.gate.parameters() + self.experts.parameters()

    def zero_grad(self):
        for p in self.parameters():
            p.zero_grad()

    def forward(self, x):
        """Return gate weights (rows, experts) and expert class probabilities
        (experts, rows, classes)."""
        gate = self.gate.forward(x, self.training)
        expert_probs = softmax(self.experts.forward(x, self.training))
        return gate, expert_probs

    def backward(self, grad_gate_scores, grad_expert_logits):
        self.gate.backward(grad_gate_scores)
        self.experts.backward(grad_expert_logits)

    def predict_proba(self, x):
        gate, expert_probs = self.forward(x)
        return np.einsum("ne,enk->nk", gate, expert_probs)

    def predict(self, x):
        return self.predict_proba(x).argmax(axis=1)
