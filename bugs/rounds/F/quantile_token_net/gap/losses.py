"""Cross-entropy on logits with smoothed targets."""

import numpy as np


def log_softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def smooth_targets(labels, n_classes, smoothing):
    """1 - smoothing on the label plus smoothing / n_classes on every class."""
    targets = np.full((labels.size, n_classes), smoothing / n_classes)
    targets[np.arange(labels.size), labels] += 1.0 - smoothing
    return targets


def cross_entropy(logits, labels, smoothing):
    """Return the batch-mean loss and its gradient with respect to the logits."""
    n, n_classes = logits.shape
    targets = smooth_targets(labels, n_classes, smoothing)
    logp = log_softmax(logits)
    loss = -(targets * logp).sum() / n
    grad = (np.exp(logp) - targets) / n
    return loss, grad
