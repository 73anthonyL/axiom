"""Posterior predictive probabilities by Monte Carlo over weight samples."""
import numpy as np
from scipy.special import ndtr


def predictive_probabilities(Phi, samples):
    """Average the normalised one-vs-rest probabilities over all samples."""
    total = np.zeros((len(Phi), samples.shape[2]))
    for W in samples:
        p = ndtr(Phi @ W) + 1e-12
        total += p / p.sum(axis=1, keepdims=True)
    return total / len(samples)


def accuracy(probabilities, y):
    return float(np.mean(probabilities.argmax(axis=1) == y))
