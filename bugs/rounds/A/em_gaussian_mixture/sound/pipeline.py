"""Entry point: mixture discriminant analysis fitted by EM."""
import numpy as np

from checks import check_split
from classifier import MixtureClassifier
from prepare import Scaler


def pipeline(Xtr, ytr, Xte, yte, seed) -> float:
    """Fit per-class mixtures on the training split; return test accuracy."""
    rng = np.random.default_rng(seed)
    Xtr, ytr, Xte, yte = check_split(Xtr, ytr, Xte, yte)

    scaler = Scaler().fit(Xtr)
    model = MixtureClassifier().fit(scaler(Xtr), ytr, rng)
    predicted = model.predict(scaler(Xte))
    return float(np.mean(predicted == yte))
