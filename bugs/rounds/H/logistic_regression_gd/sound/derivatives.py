"""Derivatives for the gradient descent."""
import numpy as np

from metrics import EPS


def elementwise_grad(function, step=1e-20):
    """Derivative of a function that acts on each element, by a complex step (exact to rounding)."""
    def derivative(x):
        return np.imag(function(x + 1j * step)) / step
    return derivative


def binary_crossentropy_grad(actual, predicted):
    """Derivative of binary_crossentropy with respect to each prediction."""
    clipped = np.clip(predicted, EPS, 1 - EPS)
    inside = (predicted >= EPS) & (predicted <= 1 - EPS)
    return inside * ((1 - actual) / (1 - clipped) - actual / clipped)
