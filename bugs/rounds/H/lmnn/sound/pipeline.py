"""Large margin metric learning in front of a nearest neighbour classifier."""

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from lmnn import LMNN


def pipeline(Xtr, ytr, Xte, yte, seed):
    # the learner has no randomness of its own: each seed leaves out other rows
    keep = np.sort(np.random.RandomState(seed).permutation(len(ytr))[: int(0.8 * len(ytr))])
    Xtr, ytr = Xtr[keep], ytr[keep]
    varies = Xtr.std(axis=0) > 0
    scaler = StandardScaler().fit(Xtr[:, varies])
    Xtr, Xte = scaler.transform(Xtr[:, varies]), scaler.transform(Xte[:, varies])

    metric = LMNN(k=3, learn_rate=1e-4, min_iter=20, max_iter=40)
    metric.fit(Xtr, ytr)

    clf = KNeighborsClassifier(n_neighbors=3).fit(metric.transform(Xtr), ytr)
    return float(np.mean(clf.predict(metric.transform(Xte)) == yte))
