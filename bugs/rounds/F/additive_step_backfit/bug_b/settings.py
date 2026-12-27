"""Settings of the additive step-function classifier."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    n_bins: int = 32            # quantile bins per column
    n_cycles: int = 24          # full passes over the columns
    learning_rate: float = 0.25
    ridge: float = 2.0          # added to each bin's Hessian
    smoothing: float = 0.25     # blend of each update with its neighbouring bins
    max_update: float = 2.0     # bound on a single Newton step

    def validate(self):
        """Fail early on settings that cannot produce a sensible fit."""
        if self.n_bins < 2:
            raise ValueError("n_bins must be at least 2")
        if self.n_cycles < 1:
            raise ValueError("n_cycles must be positive")
        if not 0.0 < self.learning_rate <= 1.0:
            raise ValueError("learning_rate must lie in (0, 1]")
        if self.ridge <= 0.0:
            raise ValueError("ridge must be positive so that empty bins stay finite")
        if not 0.0 <= self.smoothing <= 1.0:
            raise ValueError("smoothing must lie in [0, 1]")
        if self.max_update <= 0.0:
            raise ValueError("max_update must be positive")
        return self
