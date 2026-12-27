"""Settings of the residual network, gathered in one place."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    # architecture
    width: int = 64
    hidden: int = 96
    blocks: int = 3
    dropout: float = 0.25
    # optimisation
    epochs: int = 14
    batch_size: int = 256
    lr: float = 3e-3
    min_lr_fraction: float = 0.05
    warmup_fraction: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.99
    eps: float = 1e-8
    weight_decay: float = 0.02
    # weight averaging
    ema_decay: float = 0.98
    # preprocessing
    clip_value: float = 5.0
