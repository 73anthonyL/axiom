"""A record of the fit, cycle by cycle, for inspection after training."""
import numpy as np

from link import softmax


def training_loss(scores, Y):
    """Mean multinomial negative log likelihood of the current scores."""
    P = softmax(scores)
    picked = np.sum(P * Y, axis=1)
    return float(-np.mean(np.log(picked + 1e-12)))


class FitHistory:
    """Training loss and agreement after every cycle. Nothing here steers the fit."""

    def __init__(self):
        self.loss = []
        self.train_accuracy = []

    def record(self, scores, Y):
        self.loss.append(training_loss(scores, Y))
        agree = np.argmax(scores, axis=1) == np.argmax(Y, axis=1)
        self.train_accuracy.append(float(np.mean(agree)))

    def cycles(self):
        return len(self.loss)

    def improved(self):
        """Whether the loss at the end is below the loss after the first cycle."""
        return self.cycles() < 2 or self.loss[-1] <= self.loss[0]

    def as_rows(self):
        return [
            {"cycle": i + 1, "loss": loss, "train_accuracy": acc}
            for i, (loss, acc) in enumerate(zip(self.loss, self.train_accuracy))
        ]
