"""Settings for the histogram boosting classifier."""

from dataclasses import dataclass


@dataclass(frozen=True)
class BoostConfig:
    # histogram construction
    max_bins: int = 16

    # boosting
    rounds: int = 80
    learning_rate: float = 0.1
    row_fraction: float = 0.5
    column_fraction: float = 0.5

    # trees
    max_depth: int = 4
    l2: float = 10.0
    min_child_rows: int = 5
    min_gain: float = 1e-6
