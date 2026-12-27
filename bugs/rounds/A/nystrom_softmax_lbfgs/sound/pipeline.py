"""Nystrom softmax regression: scale, map, fit with L-BFGS, score."""

import numpy as np

from kernel import NystromMap, median_distance, spread_landmarks
from lbfgs import minimise
from objective import SoftmaxObjective
from scaling import ColumnScaler

N_LANDMARKS = 200
WIDTH = 0.7            # kernel width as a multiple of the median distance
PENALTY = 5e-5
MAX_ITER = 150
TOL = 1e-5


def fit_weights(F, y, n_classes):
    """Weight matrix (features x classes) minimising the penalised loss."""
    objective = SoftmaxObjective(F, y, n_classes, PENALTY)
    start = np.zeros(F.shape[1] * n_classes)
    return minimise(objective, start, MAX_ITER, TOL).reshape(F.shape[1], n_classes)


def pipeline(Xtr, ytr, Xte, yte, seed) -> float:
    rng = np.random.default_rng(seed)
    n_classes = int(ytr.max()) + 1
    scaler = ColumnScaler().fit(Xtr)
    Z_train, Z_test = scaler.transform(Xtr), scaler.transform(Xte)

    landmarks = spread_landmarks(Z_train, N_LANDMARKS, rng)
    phi = NystromMap(landmarks, WIDTH * median_distance(landmarks))
    W = fit_weights(phi(Z_train), ytr, n_classes)
    guess = (phi(Z_test) @ W).argmax(axis=1)
    return float(np.mean(guess == yte))
