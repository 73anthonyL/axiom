"""Single best classifier of a pool, chosen on held-out rows."""

import numpy as np
from sklearn.ensemble import BaggingClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from single_best import SingleBest


def pipeline(Xtr, ytr, Xte, yte, seed):
    X_train, X_dsel, y_train, y_dsel = train_test_split(
        Xtr, ytr, test_size=0.5, stratify=ytr, random_state=seed)
    pool = BaggingClassifier(DecisionTreeClassifier(max_depth=6), n_estimators=50,
                             max_samples=0.5, max_features=0.5, random_state=seed)
    pool.fit(X_train, y_train)
    pool = [_OnColumns(tree, cols)
            for tree, cols in zip(pool.estimators_, pool.estimators_features_)]

    selector = SingleBest(pool, random_state=seed)
    selector.fit(X_dsel, y_dsel)
    return float(np.mean(selector.predict(Xte) == yte))


class _OnColumns:
    """A fitted classifier of the pool, together with the columns it uses."""

    def __init__(self, clf, columns):
        self.clf, self.columns = clf, columns

    def predict(self, X):
        return self.clf.predict(X[:, self.columns])

    def score(self, X, y):
        return float(np.mean(self.predict(X) == y))
