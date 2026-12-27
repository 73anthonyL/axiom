"""Turning probabilities into the reported metric."""
import numpy as np


def predict_labels(tree, X):
    """Most probable class under the full leaf mixture."""
    return np.argmax(tree.predict_proba(X), axis=1)


def accuracy(predicted, actual):
    predicted = np.asarray(predicted)
    actual = np.asarray(actual)
    if predicted.shape != actual.shape:
        raise ValueError("prediction and label vectors differ in length")
    return float(np.mean(predicted == actual))
