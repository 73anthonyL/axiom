"""Random forest, one forest per class against the rest."""
import random

import numpy as np

from random_forest import RandomForestClassifier

N_BINS = 4
N_TREES = 20  # shared between the classes


def binned(Xtr, Xte):
    """Quantile bins, so that a node has few candidate thresholds."""
    edges = np.quantile(Xtr, np.linspace(0, 1, N_BINS + 1)[1:-1], axis=0)
    return [np.column_stack([np.searchsorted(edges[:, j], X[:, j], side="right")
                             for j in range(X.shape[1])]).astype(float) for X in (Xtr, Xte)]


def pipeline(Xtr, ytr, Xte, yte, seed):
    random.seed(seed)
    np.random.seed(seed)
    Xtr, Xte = binned(Xtr, Xte)

    classes = np.unique(ytr)
    scores = np.zeros((len(Xte), len(classes)))
    for i, c in enumerate(classes):
        forest = RandomForestClassifier(n_estimators=max(1, N_TREES // len(classes)), max_depth=4,
                                        max_features=min(3, Xtr.shape[1] - 1))
        forest.fit(Xtr, (ytr == c).astype(int))
        scores[:, i] = forest.predict(Xte)[:, 1]
    return float(np.mean(classes[scores.argmax(axis=1)] == yte))
