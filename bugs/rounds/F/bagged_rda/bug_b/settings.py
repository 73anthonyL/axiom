"""Settings of the bagged discriminant classifier."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """All hyperparameters in one place; none of them is tuned per dataset."""

    # scaling
    tail: float = 0.01

    # ensemble
    n_members: int = 30
    column_fraction: float = 0.5

    # covariance shrinkage
    to_pooled: float = 0.5
    to_identity: float = 0.05
