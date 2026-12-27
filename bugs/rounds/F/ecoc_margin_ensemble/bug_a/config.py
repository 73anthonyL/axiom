"""Settings of the output-code ensemble."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    # feature map
    n_features: int = 256
    bandwidth_sample: int = 400
    clip_value: float = 5.0
    # code matrix
    code_length_factor: float = 10.0   # length = ceil(factor * log2(k))
    zero_probability: float = 0.34
    code_trials: int = 30
    # binary learners
    reg: float = 1e-3
    iterations: int = 100

    def validate(self):
        """Fail early on settings that cannot produce a sensible ensemble."""
        if self.n_features < 1:
            raise ValueError("n_features must be positive")
        if self.bandwidth_sample < 2:
            raise ValueError("bandwidth_sample needs at least one pair of rows")
        if self.clip_value <= 0.0:
            raise ValueError("clip_value must be positive")
        if self.code_length_factor <= 0.0:
            raise ValueError("code_length_factor must be positive")
        if not 0.0 <= self.zero_probability < 1.0:
            raise ValueError("zero_probability must lie in [0, 1)")
        if self.code_trials < 1:
            raise ValueError("code_trials must be positive")
        if self.reg <= 0.0:
            raise ValueError("reg must be positive")
        if self.iterations < 1:
            raise ValueError("iterations must be positive")
        return self
