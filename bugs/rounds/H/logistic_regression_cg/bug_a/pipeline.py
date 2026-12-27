"""Regularised logistic regression by conjugate gradients, one class against the rest."""
import numpy as np

from logistic_regression import LogisticRegression


def pipeline(Xtr, ytr, Xte, yte, seed):
    np.random.seed(seed)
    model = LogisticRegression(Xtr, ytr.reshape(-1, 1))
    model.train(lambda_param=1, max_iterations=1000)
    return float(np.mean(model.predict(Xte)[:, 0] == yte))
