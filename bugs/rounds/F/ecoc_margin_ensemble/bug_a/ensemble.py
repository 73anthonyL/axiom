"""The output-code ensemble: targets, sample weights, training and prediction."""
import numpy as np

from coding import build_code
from decoding import decode
from diagnostics import binary_errors, validate_code
from solver import solve


def binary_targets(y, M):
    """Target in {-1, 0, +1} of every sample in every binary problem."""
    return M[y].astype(np.float32)


def balanced_weights(T):
    """Weights giving each side of a problem total mass one half; unused rows get zero."""
    positive = (T > 0).astype(np.float32)
    negative = (T < 0).astype(np.float32)
    n_pos = np.maximum(positive.sum(axis=0), 1.0)
    n_neg = np.maximum(negative.sum(axis=0), 1.0)
    return 0.5 * positive / n_pos + 0.5 * negative / n_neg


class CodeEnsemble:
    def __init__(self, n_classes, cfg, rng):
        self.cfg = cfg
        self.rng = rng
        self.M = validate_code(build_code(n_classes, cfg, rng))
        self.W = None
        self.train_errors = None

    def fit(self, Phi, y):
        T = binary_targets(y, self.M)
        weights = balanced_weights(T)
        self.W = solve(Phi, T, weights, self.cfg, self.rng)
        self.train_errors = binary_errors(self.margins(Phi), T)
        return self

    def margins(self, Phi):
        return Phi @ self.W

    def predict(self, Phi):
        return decode(self.margins(Phi), self.M)
