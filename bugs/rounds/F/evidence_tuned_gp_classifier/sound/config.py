"""Settings for the Gaussian process label-regression classifier."""

from dataclasses import dataclass


@dataclass(frozen=True)
class GPConfig:
    # rows used while tuning the hyperparameters
    tuning_rows: int = 300

    # training rows that serve as landmarks of the sparse posterior
    n_landmarks: int = 400

    # one lengthscale for all columns, or one for each column
    shared_lengthscale: bool = True

    # starting values; lengthscales start at the median pairwise distance
    init_signal_std: float = 0.5
    init_noise_std: float = 0.3

    # evidence ascent on the log hyperparameters
    ascent_steps: int = 40
    ascent_lr: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.999
    adam_eps: float = 1e-8

    # numerical safeguard on the kernel diagonal
    jitter: float = 1e-6

    def validate(self):
        if self.tuning_rows < 2:
            raise ValueError("tuning needs at least two rows")
        if self.n_landmarks < 1:
            raise ValueError("the posterior needs at least one landmark")
        if min(self.init_signal_std, self.init_noise_std) <= 0.0:
            raise ValueError("starting standard deviations must be positive")
        return self
