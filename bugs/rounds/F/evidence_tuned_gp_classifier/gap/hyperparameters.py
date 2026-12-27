"""Kernel hyperparameters and their packing into one unconstrained vector."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Hyperparameters:
    """``lengthscales`` has one entry per column, or a single shared entry."""

    lengthscales: np.ndarray
    signal_std: float
    noise_std: float

    def to_log(self):
        """Vector (log lengthscales, log signal_std, log noise_std)."""
        return np.log(np.append(self.lengthscales, [self.signal_std, self.noise_std]))

    @classmethod
    def from_log(cls, log_values):
        values = np.exp(log_values)
        return cls(values[:-2], float(values[-2]), float(values[-1]))
