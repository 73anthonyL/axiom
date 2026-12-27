"""Linear support vector machines, one class against the rest."""
import numpy as np

from svm import SVM

MAX_ROWS = 160  # training examples per machine
MAX_SWEEPS = 90  # shared between the classes


def standardise(Xtr, Xte):
    mean, std = Xtr.mean(axis=0), Xtr.std(axis=0)
    std[std == 0] = 1.0
    return (Xtr - mean) / std, (Xte - mean) / std


def pipeline(Xtr, ytr, Xte, yte, seed):
    np.random.seed(seed)
    Xtr, Xte = standardise(Xtr, Xte)
    classes = np.unique(ytr)

    rows = np.random.permutation(len(Xtr))[:MAX_ROWS]
    Xtr, ytr = Xtr[rows], ytr[rows]

    scores = np.zeros((len(Xte), len(classes)))
    for k, c in enumerate(classes):
        model = SVM(C=1.0, max_iter=max(2, MAX_SWEEPS // len(classes)))
        model.fit(Xtr, np.where(ytr == c, 1.0, -1.0))
        scores[:, k] = [model._predict_row(x) for x in Xte]
    return float(np.mean(classes[scores.argmax(axis=1)] == yte))
