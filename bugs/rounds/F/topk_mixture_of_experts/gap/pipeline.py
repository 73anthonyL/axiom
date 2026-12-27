"""End-to-end run: scale, train the mixture of experts, score the test rows."""

import numpy as np

from config import MoEConfig
from data import Standardizer, count_classes
from model import MixtureOfExperts
from train import train_model


def accuracy(predicted, actual):
    return float(np.mean(predicted == actual))


def pipeline(Xtr, ytr, Xte, yte, seed) -> float:
    """Train on (Xtr, ytr) and return accuracy on (Xte, yte)."""
    config = MoEConfig().validate()
    rng = np.random.default_rng(seed)

    scaler = Standardizer().fit(Xtr)
    train_x = scaler.transform(Xtr)
    test_x = scaler.transform(Xte)
    ytr = np.asarray(ytr).astype(np.int64)
    yte = np.asarray(yte).astype(np.int64)

    model = MixtureOfExperts(train_x.shape[1], count_classes(ytr), config, rng)
    train_model(model, train_x, ytr, config, rng)
    model.eval()
    return accuracy(model.predict(test_x), yte)
