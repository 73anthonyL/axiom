"""Average the class probabilities of the saved snapshots."""
import numpy as np


def snapshot_probabilities(net, snapshots, X):
    """Stack of shape (n_snapshots, n_rows, n_classes)."""
    if not snapshots:
        raise ValueError("no snapshots were saved")
    net.eval()
    stack = []
    for params in snapshots:
        net.load(params)
        stack.append(net.predict_proba(X))
    return np.stack(stack)


def average(stack):
    """Uniform mean over the snapshot axis."""
    return stack.mean(axis=0)


def ensemble_predict(net, snapshots, X):
    probs = average(snapshot_probabilities(net, snapshots, X))
    return probs.argmax(axis=1)


def accuracy(pred, y):
    return float(np.mean(np.asarray(pred) == np.asarray(y)))
