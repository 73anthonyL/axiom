"""Prediction and the reported metric."""
import numpy as np


def predict(model, X, batch_size=512):
    out = []
    for start in range(0, X.shape[0], batch_size):
        logits = model.forward(X[start:start + batch_size], train=False)
        out.append(np.argmax(logits, axis=1))
    return np.concatenate(out)


def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))
