"""End-to-end run: bin, boost, score the test rows."""

import numpy as np

from booster import NewtonBooster
from config import BoostConfig
from metrics import accuracy


def pipeline(Xtr, ytr, Xte, yte, seed) -> float:
    """Train on (Xtr, ytr) and return accuracy on (Xte, yte)."""
    config = BoostConfig()
    Xtr = np.asarray(Xtr, dtype=np.float64)
    Xte = np.asarray(Xte, dtype=np.float64)
    ytr = np.asarray(ytr).astype(np.int64)
    yte = np.asarray(yte).astype(np.int64)

    booster = NewtonBooster(config, int(ytr.max()) + 1, seed)
    booster.fit(Xtr, ytr)
    return accuracy(booster.predict(Xte), yte)
