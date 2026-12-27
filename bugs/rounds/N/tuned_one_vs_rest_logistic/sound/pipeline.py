"""One-against-rest logistic regression with a penalty chosen for every class.

A third of the training rows is held out. For each class, logistic regressions with increasing
penalties are fitted on the other rows, and the penalty with the lowest error rate on the held-out
rows is used for a last fit on all rows. The class with the largest probability is predicted.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from error_rate import ErrorRate

PENALTIES = (0.1, 1.0, 10.0, 100.0, 1000.0)


def pipeline(Xtr, ytr, Xte, yte, seed):
    scaler = StandardScaler().fit(Xtr)
    Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)
    fit_rows, held_out = train_test_split(
        np.arange(len(ytr)), test_size=1 / 3, stratify=ytr, random_state=seed
    )

    classes = np.unique(ytr)
    scores = np.zeros((len(Xte), len(classes)))
    for j, c in enumerate(classes):
        label = (ytr == c).astype(np.uint8)
        moment = ErrorRate()
        # one group: the error rate is taken over all held-out rows
        moment.load_data(
            Xtr[held_out], label[held_out], sensitive_features=np.zeros(len(held_out))
        )
        errors = []
        for penalty in PENALTIES:
            model = LogisticRegression(alpha=penalty, max_iter=500, random_state=seed)
            model.fit(Xtr[fit_rows], label[fit_rows])
            errors.append(moment.gamma(model.predict)[0])
        best = PENALTIES[int(np.argmin(errors))]
        model = LogisticRegression(alpha=best, max_iter=500, random_state=seed)
        scores[:, j] = model.fit(Xtr, label).predict_proba(Xte)[:, 1]
    return float(np.mean(classes[scores.argmax(axis=1)] == yte))
