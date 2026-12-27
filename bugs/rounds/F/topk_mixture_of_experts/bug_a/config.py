"""Settings for the mixture-of-experts classifier."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MoEConfig:
    # architecture
    n_experts: int = 6
    active_experts: int = 2
    expert_hidden: int = 32

    # noise used only while training
    gate_noise_std: float = 0.5
    dropout: float = 0.3

    # objective
    balance_weight: float = 0.05

    # optimisation
    epochs: int = 25
    batch_size: int = 32
    peak_lr: float = 3e-3
    warmup_fraction: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.999
    adam_eps: float = 1e-8
    weight_decay: float = 1e-2
    max_grad_norm: float = 1.0

    def validate(self):
        if not 1 <= self.active_experts <= self.n_experts:
            raise ValueError("active_experts must lie between 1 and n_experts")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must lie in [0, 1)")
        if not 0.0 <= self.warmup_fraction < 1.0:
            raise ValueError("warmup_fraction must lie in [0, 1)")
        return self
