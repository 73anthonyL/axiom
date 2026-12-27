"""Regularised logistic regression on sinusoidal features, one class against the rest."""
import numpy as np

from logistic_regression import LogisticRegression


def pipeline(Xtr, ytr, Xte, yte, seed):
    np.random.seed(seed)
    model = LogisticRegression(Xtr, ytr.reshape(-1, 1), sinusoid_degree=2, normalize_data=True)
    model.train(lambda_param=10, max_iterations=1000)
    return float(np.mean(model.predict(Xte)[:, 0] == yte))
