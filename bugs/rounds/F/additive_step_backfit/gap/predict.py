"""Scoring of new rows and the reported metric."""
import numpy as np


def predict_labels(model, codes):
    return np.argmax(model.scores(codes), axis=1)


def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))
