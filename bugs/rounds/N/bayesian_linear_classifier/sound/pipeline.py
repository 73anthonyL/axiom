"""One Bayesian linear regression per class on +1/-1 targets, learned in mini-batches."""

import numpy as np

from bayesian_lin_reg import BayesianLinearRegression

ALPHA = 0.01
BETA = 1.0
BATCH = 50


def design(X, mean, std):
    """Standardised columns and a column of ones for the intercept."""
    return np.hstack([(X - mean) / std, np.ones((len(X), 1))])


def pipeline(Xtr, ytr, Xte, yte, seed):
    mean, std = Xtr.mean(axis=0), Xtr.std(axis=0)
    std = np.where(std > 0, std, 1.0)
    Ztr, Zte = design(Xtr, mean, std), design(Xte, mean, std)

    order = np.random.default_rng(seed).permutation(len(Ztr))
    scores = []
    for c in range(int(ytr.max()) + 1):
        target = np.where(ytr == c, 1.0, -1.0)
        model = BayesianLinearRegression(alpha=ALPHA, beta=BETA)
        for start in range(0, len(order), BATCH):
            rows = order[start:start + BATCH]
            model.learn_many(Ztr[rows], target[rows])
        scores.append(model.predict_many(Zte))
    return float(np.mean(np.argmax(scores, axis=0) == yte))
