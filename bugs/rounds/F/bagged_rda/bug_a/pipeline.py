"""Bagged discriminant analysis on winsorised columns, end to end."""

import numpy as np

from data import as_split
from ensemble import BaggedDiscriminant
from scaling import WinsorScaler
from settings import Settings


def pipeline(Xtr, ytr, Xte, yte, seed):
    """Train on (Xtr, ytr) and return accuracy on (Xte, yte)."""
    settings = Settings()
    train, test = as_split(Xtr, ytr), as_split(Xte, yte)
    n_classes = int(train.y.max()) + 1

    scaler = WinsorScaler(settings.tail).fit(train.X)
    model = BaggedDiscriminant(settings, seed)
    model.fit(scaler.transform(train.X), train.y, n_classes)
    predicted = model.predict(scaler.transform(test.X))
    return float(np.mean(predicted == test.y))
