"""Rule-like classifier: a divergence filter picks indicators, a linear model combines them.

Every column is cut into quartiles and every quartile becomes a 0/1 indicator. For each class the
filter ranks the indicators in an experiment with two arms. Rows of the treatment arm (1) are answered
"this is the class", rows of the control arm (0) "this is not the class", and the outcome is 1 if the
answer is right. The labels are known, so every training row enters both arms. The best indicators
feed one logistic regression per class, and the class with the largest score is predicted.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression

from filters import FilterSelect

N_LEVELS = 4  # quartiles of every column
N_KEPT = 10  # indicators kept per class


def indicators(X, edges):
    """0/1 indicators of the quartile of every column, as a dict of named columns."""
    columns = {}
    for j, cut_points in enumerate(edges):
        level = np.searchsorted(cut_points, X[:, j], side="left")
        for q in range(N_LEVELS):
            columns["x{}_q{}".format(j, q + 1)] = (level == q).astype(float)
    return columns


def pipeline(Xtr, ytr, Xte, yte, seed):
    inner = np.linspace(0, 1, N_LEVELS + 1)[1:-1]
    edges = [np.quantile(column, inner) for column in Xtr.T]
    train, test = indicators(Xtr, edges), indicators(Xte, edges)
    names = list(train)
    arms = np.repeat([0, 1], len(ytr))
    both_arms = {name: np.tile(train[name], 2) for name in names}

    classes = np.unique(ytr)
    decision = np.zeros((len(Xte), len(classes)))
    for j, c in enumerate(classes):
        is_class = (ytr == c).astype(int)
        data = dict(both_arms, treatment_group_key=arms, y=np.r_[1 - is_class, is_class])
        ranking = FilterSelect().filter_D(
            data, names, "y", n_bins=10, method="KL", control_group=0
        )
        kept = [name for name, _ in ranking[:N_KEPT]]
        model = LogisticRegression(max_iter=500, random_state=seed)
        model.fit(np.column_stack([train[name] for name in kept]), is_class)
        decision[:, j] = model.decision_function(np.column_stack([test[name] for name in kept]))
    return float(np.mean(classes[decision.argmax(axis=1)] == yte))
