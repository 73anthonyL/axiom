"""Bag of symbolic Fourier words in front of a ridge classifier.

Every row is read as a series of its columns. Sliding windows become words, the counts of
the words describe the row, and a linear model classifies the counts.
"""

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import RidgeClassifierCV
from sklearn.preprocessing import StandardScaler

from sfa import SFA

MAX_TRAIN = 300
WINDOW = 8


def pipeline(Xtr, ytr, Xte, yte, seed):
    rng = np.random.RandomState(seed)
    if len(Xtr) > MAX_TRAIN:
        keep = rng.permutation(len(Xtr))[:MAX_TRAIN]
        Xtr, ytr = Xtr[keep], ytr[keep]

    scaler = StandardScaler().fit(Xtr)
    Xtr = scaler.transform(Xtr)[:, np.newaxis, :]
    Xte = scaler.transform(Xte)[:, np.newaxis, :]

    window = min(WINDOW, Xtr.shape[2] // 2 * 2)
    sfa = SFA(
        word_length=window,
        alphabet_size=4,
        window_size=window,
        norm=True,
        random_state=seed,
    )
    bags_tr = sfa.fit_transform(Xtr, ytr)[0]
    bags_te = sfa.transform(Xte)[0]

    counts = DictVectorizer(sparse=False)
    Ztr = counts.fit_transform([{str(w): c for w, c in bag.items()} for bag in bags_tr])
    Zte = counts.transform([{str(w): c for w, c in bag.items()} for bag in bags_te])

    clf = RidgeClassifierCV(alphas=np.logspace(-1, 5, 10))
    clf.fit(Ztr, ytr)
    return float(np.mean(clf.predict(Zte) == yte))
