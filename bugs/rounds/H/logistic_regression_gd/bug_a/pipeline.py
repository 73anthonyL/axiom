"""Logistic regression with an L2 penalty, one class against the rest."""
import numpy as np

from linear_models import LogisticRegression


def standardise(Xtr, Xte):
    mean, std = Xtr.mean(axis=0), Xtr.std(axis=0)
    std[std == 0] = 1.0
    return (Xtr - mean) / std, (Xte - mean) / std


def pipeline(Xtr, ytr, Xte, yte, seed):
    np.random.seed(seed)
    Xtr, Xte = standardise(Xtr, Xte)
    classes = np.unique(ytr)
    scores = np.zeros((len(Xte), len(classes)))
    for k, c in enumerate(classes):
        model = LogisticRegression(lr=0.001, penalty="l2", C=1.0, max_iters=200)
        model.fit(Xtr, (ytr == c).astype(float))
        scores[:, k] = model.predict(Xte)
    return float(np.mean(classes[scores.argmax(axis=1)] == yte))
