"""Mixture likelihood and load-balancing penalty, with their gradients."""

import numpy as np

TINY = 1e-12


def mixture_nll(gate, expert_probs, y):
    """Mean of -log sum_e gate_e * p_e(y), and its gradients.

    Returns the loss, the gradient with respect to the gate scores
    (rows, experts) and the gradient with respect to the expert logits
    (experts, rows, classes).
    """
    n = len(y)
    rows = np.arange(n)
    label_probs = expert_probs[:, rows, y].T
    joint = gate * label_probs
    evidence = joint.sum(axis=1, keepdims=True) + TINY
    loss = -np.log(evidence).mean()

    # Posterior probability that expert e produced the label of each row.
    posterior = joint / evidence
    grad_scores = (gate - posterior) / n

    residual = expert_probs.copy()
    residual[:, rows, y] -= 1.0
    grad_logits = residual * (posterior.T[:, :, None] / n)
    return loss, grad_scores, grad_logits


def load_balance_penalty(gate):
    """Squared coefficient of variation of the total gate weight per expert.

    Returns the penalty and its gradient with respect to the gate scores.
    """
    n, n_experts = gate.shape
    load = gate.sum(axis=0)
    target = n / n_experts
    penalty = np.mean((load - target) ** 2) / target**2

    grad_load = 2.0 * (load - target) / (n_experts * target**2)
    centred = grad_load[None, :] - (gate @ grad_load)[:, None]
    return penalty, gate * centred


def moe_objective(gate, expert_probs, y, balance_weight):
    """Training objective: mixture likelihood plus weighted balance penalty."""
    nll, grad_scores, grad_logits = mixture_nll(gate, expert_probs, y)
    penalty, grad_balance = load_balance_penalty(gate)
    loss = nll + balance_weight * penalty
    return loss, grad_scores + balance_weight * grad_balance, grad_logits
