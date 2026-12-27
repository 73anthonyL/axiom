"""End-to-end run: scale, tune on a subset, condition on all rows, score."""

import numpy as np

from config import GPConfig
from posterior import SparsePosterior
from preprocessing import ColumnScaler, label_targets, random_rows, stratified_subset
from tuning import tune_hyperparameters


def accuracy(predicted, actual):
    return float(np.mean(predicted == actual))


def pipeline(Xtr, ytr, Xte, yte, seed) -> float:
    """Train on (Xtr, ytr) and return accuracy on (Xte, yte)."""
    config = GPConfig().validate()
    rng = np.random.default_rng(seed)
    ytr = np.asarray(ytr).astype(np.int64)
    yte = np.asarray(yte).astype(np.int64)

    scaler = ColumnScaler().fit(Xtr)
    train_x = scaler.transform(Xtr)
    test_x = scaler.transform(Xte)
    targets, frequency = label_targets(ytr, int(ytr.max()) + 1)

    subset = stratified_subset(ytr, config.tuning_rows, rng)
    hyper = tune_hyperparameters(train_x[subset], targets[subset], config)

    landmarks = train_x[random_rows(len(train_x), config.n_landmarks, rng)]
    model = SparsePosterior(hyper, landmarks, config.jitter)
    model.fit(train_x[subset], targets[subset], frequency)
    return accuracy(model.predict(test_x), yte)
