"""Settings of the matrix LVQ classifier."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """All hyperparameters in one place; none of them is tuned per dataset."""

    # scaling
    clip: float = 5.0

    # prototypes
    per_class: int = 3
    kmeans_iters: int = 10

    # objective
    slope: float = 4.0

    # optimiser
    lr_prototypes: float = 0.5
    lr_metric: float = 0.02
    momentum: float = 0.9

    # training length
    epochs: int = 50
    batch_size: int = 32
