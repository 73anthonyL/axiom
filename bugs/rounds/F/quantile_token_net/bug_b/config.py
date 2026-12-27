"""Settings of the quantile-token classifier."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    """All hyperparameters in one place; none of them is tuned per dataset."""

    # tokeniser
    n_bins: int = 8

    # network
    embed_dim: int = 4
    hidden: int = 64
    dropout: float = 0.3

    # objective
    label_smoothing: float = 0.05

    # optimiser
    lr: float = 5e-3
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    weight_decay: float = 1e-2

    # schedule
    epochs: int = 25
    warmup_epochs: int = 2
    batch_size: int = 64
