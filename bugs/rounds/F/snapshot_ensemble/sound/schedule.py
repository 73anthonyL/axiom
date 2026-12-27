"""Cosine-annealed cyclic learning rate (restarts after every cycle)."""
import math


class CyclicCosine:
    """Learning rate as a function of the global step index.

    Each cycle starts at `lr_max` and follows half a cosine down towards
    `lr_min`; the next step jumps back up.
    """

    def __init__(self, lr_max, lr_min, steps_per_cycle):
        if steps_per_cycle < 1:
            raise ValueError("a cycle needs at least one step")
        self.lr_max = lr_max
        self.lr_min = lr_min
        self.steps_per_cycle = steps_per_cycle

    def position(self, step):
        """Fraction of the current cycle completed before this step."""
        return (step % self.steps_per_cycle) / self.steps_per_cycle

    def __call__(self, step):
        cos = math.cos(math.pi * self.position(step))
        return self.lr_min + 0.5 * (self.lr_max - self.lr_min) * (1.0 + cos)

    def ends_cycle(self, step):
        """True when `step` is the last step of its cycle."""
        return (step + 1) % self.steps_per_cycle == 0
