"""Exponential moving average of the network weights."""


class WeightAverage:
    """Keeps a shadow copy of the parameters, updated after every optimiser step."""

    def __init__(self, model, decay):
        self.model = model
        self.decay = decay
        self.shadow = model.snapshot()
        self.count = 0

    def update(self):
        self.count += 1
        # Short runs: ramp the decay up so the random initial weights fade quickly.
        d = min(self.decay, self.count / (self.count + 10.0))
        for avg, (layer, name) in zip(self.shadow, self.model.parameters()):
            avg *= d
            avg += (1.0 - d) * layer.params[name]

    def apply(self):
        """Copy the averaged weights into the model."""
        self.model.load(self.shadow)
