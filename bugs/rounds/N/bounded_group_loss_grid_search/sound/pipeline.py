"""One-against-rest classifier whose binary models limit the loss of the worse of two groups.

For each class a grid search over Lagrange multipliers reweights the groups of rows, fits one logistic
regression per multiplier, and keeps the one with the best trade-off between the mean zero-one loss
and the zero-one loss of the worse group. The class with the largest probability is predicted.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from grid_search import GridSearch
from bounded_group_loss import BoundedGroupLoss, ZeroOneLoss


def positive_score(model, X):
    """Probability of label 1; a constant model knows only the label it was given."""
    proba = model.predict_proba(X)
    labels = model.predictors_[model.best_idx_].classes_
    return proba[:, list(labels).index(1)] if 1 in labels else np.zeros(len(X))


def pipeline(Xtr, ytr, Xte, yte, seed):
    scaler = StandardScaler().fit(Xtr)
    Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)

    # The two groups are the halves of the training rows on the first column that varies.
    first = Xtr[:, np.flatnonzero(Xtr.std(axis=0) > 0)[0]]
    group = (first > np.median(first)).astype(int)

    classes = np.unique(ytr)
    scores = np.zeros((len(Xte), len(classes)))
    for j, c in enumerate(classes):
        model = GridSearch(
            LogisticRegression(max_iter=300, random_state=seed),
            constraints=BoundedGroupLoss(ZeroOneLoss()),
            grid_size=9,
        )
        model.fit(Xtr, (ytr == c).astype(np.uint8), sensitive_features=group)
        scores[:, j] = positive_score(model, Xte)
    return float(np.mean(classes[scores.argmax(axis=1)] == yte))
