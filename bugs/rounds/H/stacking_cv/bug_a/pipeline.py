"""Stacked classifiers on an unbalanced training sample, with balancing weights."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from stacking_cv_classification import StackingCVClassifier


def make_unbalanced(X, y, rng, share=0.2):
    """Keep only a share of the rows of every second class."""
    keep = []
    for i, c in enumerate(np.unique(y)):
        rows = rng.permutation(np.flatnonzero(y == c))
        if i % 2:
            rows = rows[: max(12, int(share * len(rows)))]
        keep.append(rows)
    keep = np.sort(np.concatenate(keep))
    return X[keep], y[keep]


def pipeline(Xtr, ytr, Xte, yte, seed):
    rng = np.random.RandomState(seed)
    Xtr, ytr = make_unbalanced(Xtr, ytr, rng)
    scaler = StandardScaler().fit(Xtr)
    Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)

    clf = StackingCVClassifier(
        classifiers=[GaussianNB(),
                     DecisionTreeClassifier(max_depth=6, random_state=seed)],
        meta_classifier=LogisticRegression(max_iter=500),
        use_probas=True,
        cv=StratifiedKFold(4, shuffle=True, random_state=seed))
    clf.fit(Xtr, ytr, sample_weight=compute_sample_weight("balanced", ytr))
    return float(np.mean(clf.predict(Xte) == yte))
