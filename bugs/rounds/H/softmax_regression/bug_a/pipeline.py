"""Softmax regression, trained with mini-batch gradient descent."""

import numpy as np

from softmax_regression import SoftmaxRegression


def standardize(Xtr, Xte):
    mean, std = Xtr.mean(axis=0), Xtr.std(axis=0)
    std[std == 0] = 1.0
    return (Xtr - mean) / std, (Xte - mean) / std


def pipeline(Xtr, ytr, Xte, yte, seed):
    Xtr, Xte = standardize(Xtr, Xte)
    clf = SoftmaxRegression(eta=0.005, epochs=60, l2=0.5, minibatches=14,
                            n_classes=int(ytr.max()) + 1, random_seed=seed)
    clf.fit(Xtr, ytr)
    return float(np.mean(clf.predict(Xte) == yte))
