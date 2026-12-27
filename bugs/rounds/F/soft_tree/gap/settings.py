"""Hyper-parameters of the soft oblique decision tree."""
from dataclasses import dataclass


@dataclass(frozen=True)
class TreeSettings:
    # shape
    depth: int = 3

    # gates
    beta_start: float = 1.0
    beta_end: float = 4.0

    # objective
    balance_weight: float = 0.1
    weight_l2: float = 1e-3

    # optimiser
    lr: float = 0.03
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_eps: float = 1e-8

    # training length
    epochs: int = 40
    batch_size: int = 64

    def validate(self):
        if self.depth < 1:
            raise ValueError("the tree needs at least one split")
        if self.beta_start <= 0 or self.beta_end <= 0:
            raise ValueError("gate sharpness must be positive")
        if self.balance_weight < 0 or self.weight_l2 < 0:
            raise ValueError("penalties cannot be negative")
        if self.lr <= 0 or self.epochs < 1 or self.batch_size < 1:
            raise ValueError("invalid training settings")
        return self


DEFAULT = TreeSettings().validate()
