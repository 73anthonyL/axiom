"""Sparse distance metric learning in front of a nearest neighbour classifier."""

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from sdml import SDML_Supervised


def pipeline(Xtr, ytr, Xte, yte, seed):
    varies = Xtr.std(axis=0) > 0
    scaler = StandardScaler().fit(Xtr[:, varies])
    Xtr, Xte = scaler.transform(Xtr[:, varies]), scaler.transform(Xte[:, varies])

    metric = SDML_Supervised(balance_param=2e-5, sparsity_param=0.01, use_cov=False,
                             num_constraints=1000)
    metric.fit(Xtr, ytr, random_state=np.random.RandomState(seed))

    clf = KNeighborsClassifier(n_neighbors=5).fit(metric.transform(Xtr), ytr)
    return float(np.mean(clf.predict(metric.transform(Xte)) == yte))
