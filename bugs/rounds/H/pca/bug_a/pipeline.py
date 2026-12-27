"""Principal components of the min-max scaled columns, then nearest neighbours."""

import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from principal_component_analysis import PrincipalComponentAnalysis


def pipeline(Xtr, ytr, Xte, yte, seed):
    # the method has no randomness of its own: each seed leaves out other rows
    keep = np.sort(np.random.RandomState(seed).permutation(len(ytr))[: int(0.8 * len(ytr))])
    Xtr, ytr = Xtr[keep], ytr[keep]
    low, span = Xtr.min(axis=0), np.ptp(Xtr, axis=0)
    span[span == 0] = 1.0
    Xtr, Xte = (Xtr - low) / span, (Xte - low) / span

    pca = PrincipalComponentAnalysis(n_components=3, solver='svd')
    pca.fit(Xtr)

    clf = KNeighborsClassifier(n_neighbors=5).fit(pca.transform(Xtr), ytr)
    return float(np.mean(clf.predict(pca.transform(Xte)) == yte))
