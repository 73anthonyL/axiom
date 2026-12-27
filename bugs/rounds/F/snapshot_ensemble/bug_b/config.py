"""Settings for the cyclic-learning-rate snapshot ensemble."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    # network
    hidden: int = 64
    n_hidden_layers: int = 2
    dropout: float = 0.1

    # optimiser
    batch_size: int = 64
    momentum: float = 0.9
    weight_decay: float = 5e-4

    # cyclic schedule
    n_cycles: int = 5
    epochs_per_cycle: int = 8
    lr_max: float = 0.1
    lr_min: float = 0.0

    @property
    def total_epochs(self):
        return self.n_cycles * self.epochs_per_cycle

    def layer_sizes(self, n_inputs, n_classes):
        """Widths from the input layer to the output layer."""
        return [n_inputs] + [self.hidden] * self.n_hidden_layers + [n_classes]

    def validate(self):
        if self.hidden < 1 or self.n_hidden_layers < 1:
            raise ValueError("the network needs at least one hidden unit and layer")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must lie in [0, 1)")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self.n_cycles < 1 or self.epochs_per_cycle < 1:
            raise ValueError("the schedule needs at least one cycle of one epoch")
        if not 0.0 <= self.lr_min <= self.lr_max:
            raise ValueError("need 0 <= lr_min <= lr_max")
        return self


DEFAULT = Config().validate()
