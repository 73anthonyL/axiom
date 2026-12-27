"""Linear regression by gradient descent, one class against the rest."""
import numpy as np

from linear_regression import LinearRegression


def pipeline(Xtr, ytr, Xte, yte, seed):
    # The method has no random part, so the seed picks which rows it is trained on.
    keep = np.random.RandomState(seed).permutation(len(ytr))[:int(0.9 * len(ytr))]
    Xtr, ytr = Xtr[keep], ytr[keep]
    varies = Xtr.std(axis=0) > 0
    Xtr, Xte = Xtr[:, varies].astype(float), Xte[:, varies].astype(float)

    classes = np.unique(ytr)
    scores = np.zeros((len(Xte), len(classes)))
    for k, c in enumerate(classes):
        model = LinearRegression(Xtr, (ytr == c).astype(float).reshape(-1, 1))
        theta, mean, deviation, _, _ = model.train(alpha=0.1, lambda_param=1, num_iterations=300)
        inputs = np.hstack((np.ones((len(Xte), 1)), (Xte - mean) / deviation))
        scores[:, k] = (inputs @ theta)[:, 0]
    return float(np.mean(classes[scores.argmax(axis=1)] == yte))
