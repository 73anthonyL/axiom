"""Latent-query attention over table columns: fit on train, score on test."""

import numpy as np

from model import LatentQueryNet
from preprocess import ColumnScaler
from train import train


def accuracy(model, X, y):
    return float(np.mean(model.predict(X) == y))


def pipeline(Xtr, ytr, Xte, yte, seed) -> float:
    rng = np.random.default_rng(seed)
    n_classes = int(ytr.max()) + 1

    scaler = ColumnScaler().fit(Xtr)
    X_train, X_test = scaler.transform(Xtr), scaler.transform(Xte)

    model = LatentQueryNet(X_train.shape[1], n_classes, rng)
    train(model, X_train, ytr, n_classes, rng)
    return accuracy(model, X_test, yte)
