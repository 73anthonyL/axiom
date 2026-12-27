"""Momentum SGD on a set of named arrays."""

import numpy as np


class MomentumSGD:
    """Heavy-ball SGD with one constant learning rate per array.

    ``params`` maps names to arrays, which are updated in place; ``rates`` maps
    the same names to learning rates.
    """

    def __init__(self, params, rates, momentum):
        if params.keys() != rates.keys():
            raise ValueError("every array needs a learning rate")
        self.params = params
        self.rates = rates
        self.momentum = momentum
        self.velocity = {k: np.zeros_like(p) for k, p in params.items()}

    def step(self, grads):
        """One update from a dictionary of gradients."""
        for k, p in self.params.items():
            v = self.velocity[k]
            v *= self.momentum
            v -= self.rates[k] * grads[k]
            p += v
