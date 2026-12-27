"""Logistic regression on the slopes of consecutive pieces of every row.

Every row is read as a series of its columns and cut into intervals of two or more points.
The direction of each interval, as an angle, describes the row.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from slope import SlopeTransformer

MAX_INTERVALS = 15


def pipeline(Xtr, ytr, Xte, yte, seed):
    scaler = StandardScaler().fit(Xtr)
    Xtr = scaler.transform(Xtr)[:, np.newaxis, :]
    Xte = scaler.transform(Xte)[:, np.newaxis, :]

    slopes = SlopeTransformer(n_intervals=min(MAX_INTERVALS, Xtr.shape[2] // 2))
    Ztr = np.arctan(slopes.transform(Xtr)[:, 0, :])
    Zte = np.arctan(slopes.transform(Xte)[:, 0, :])

    angles = StandardScaler().fit(Ztr)
    clf = LogisticRegression(max_iter=1000, random_state=seed)
    clf.fit(angles.transform(Ztr), ytr)
    return float(np.mean(clf.predict(angles.transform(Zte)) == yte))
