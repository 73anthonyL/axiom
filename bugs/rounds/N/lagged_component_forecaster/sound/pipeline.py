"""The labels in row order form a series with the columns as outside variables. Every test row
is forecast as the step that follows the training series."""

import numpy as np
from sklearn.naive_bayes import GaussianNB

from lag_wrapper import SklearnWrapper

LAGS = 1


def pipeline(Xtr, ytr, Xte, yte, seed):
    order = np.random.default_rng(seed).permutation(len(Xtr))
    Xtr, ytr = Xtr[order], ytr[order]

    # the components are uncorrelated, which suits a naive Bayes classifier
    model = SklearnWrapper(GaussianNB, horizon=1, lags=LAGS, pca_features=True)
    model.fit(Xtr, ytr)

    # only the last LAGS steps of the history enter the features
    past_X, past_y = Xtr[-LAGS:], ytr[-LAGS:]
    pred = [model.predict(row[None, :], past_X, past_y)[0] for row in Xte]
    return float(np.mean(np.array(pred) == yte))
