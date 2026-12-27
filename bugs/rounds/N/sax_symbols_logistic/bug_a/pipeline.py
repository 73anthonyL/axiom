"""Logistic regression on the SAX word of every row.

Every row is read as a series of its columns. SAX turns it into a word with one letter for
each segment, and a linear model classifies the one-hot coded letters.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from piecewise import SymbolicAggregateApproximation

WORD_LENGTH = 8


def pipeline(Xtr, ytr, Xte, yte, seed):
    scaler = StandardScaler().fit(Xtr)
    Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)

    sax = SymbolicAggregateApproximation(
        n_segments=min(WORD_LENGTH, Xtr.shape[1]), alphabet_size_avg=5
    )
    words_tr = sax.fit_transform(Xtr)[:, :, 0]
    words_te = sax.transform(Xte)[:, :, 0]

    letters = OneHotEncoder(handle_unknown="ignore").fit(words_tr)
    clf = LogisticRegression(max_iter=1000, random_state=seed)
    clf.fit(letters.transform(words_tr), ytr)
    return float(np.mean(clf.predict(letters.transform(words_te)) == yte))
