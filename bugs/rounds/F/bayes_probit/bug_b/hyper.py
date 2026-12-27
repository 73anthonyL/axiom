"""Settings of the Bayesian kernel probit classifier."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Hyper:
    # feature map
    n_features: int = 200
    lengthscale_factor: float = 1.0

    # prior
    prior_variance: float = 25.0

    # sampler
    n_iter: int = 90
    burn_in: int = 30

    @property
    def n_kept(self):
        return self.n_iter - self.burn_in

    def validate(self):
        if self.n_features < 1:
            raise ValueError("need at least one random feature")
        if self.lengthscale_factor <= 0 or self.prior_variance <= 0:
            raise ValueError("scales must be positive")
        if not 0 <= self.burn_in < self.n_iter:
            raise ValueError("burn-in must leave some samples")
        return self


DEFAULT = Hyper().validate()
