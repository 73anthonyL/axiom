"""Naive Bayes with a Cauchy density for every class and every principal component.

The heavy tails keep single extreme rows from deciding. The columns are standardised and rotated to
their leading principal components. Location and scale are fitted by maximum likelihood per class and
component, and the class with the largest posterior density is predicted.
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from cauchy import Cauchy
from manifold import manifold
from scores import LogScore

N_COMPONENTS = 8


def pipeline(Xtr, ytr, Xte, yte, seed):
    scaler = StandardScaler().fit(Xtr)
    pca = PCA(n_components=min(N_COMPONENTS, Xtr.shape[1]), svd_solver="full", random_state=seed)
    Ztr = pca.fit_transform(scaler.transform(Xtr))
    Zte = pca.transform(scaler.transform(Xte))

    Density = manifold(LogScore, Cauchy)
    classes, counts = np.unique(ytr, return_counts=True)
    log_posterior = np.tile(np.log(counts / len(ytr)), (len(Zte), 1))
    for j, c in enumerate(classes):
        for train, test in zip(Ztr[ytr == c].T, Zte.T):
            params = Density.fit(train)
            density = Density(np.repeat(params[:, None], len(test), axis=1))
            log_posterior[:, j] -= density.score(test)
    return float(np.mean(classes[log_posterior.argmax(axis=1)] == yte))
