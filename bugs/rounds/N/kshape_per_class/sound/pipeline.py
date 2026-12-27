"""Nearest shape classifier with k-Shape centroids for every class.

Every row is read as a series of its columns with three channels: the values, their change
and the change of the change. Each class is summed up by the shape that k-Shape finds in
it, and a row gets the class of the shape it correlates with best.
"""

import numpy as np
from sklearn.preprocessing import StandardScaler

from cycc import cdist_normalized_cc
from kshape import KShape
from ts_utils import TimeSeriesScalerMeanVariance

MAX_TRAIN = 400


def channels(X):
    change = np.gradient(X, axis=1)
    return np.stack([X, change, np.gradient(change, axis=1)], axis=2)


def pipeline(Xtr, ytr, Xte, yte, seed):
    rng = np.random.RandomState(seed)
    keep = rng.permutation(len(Xtr))[:MAX_TRAIN]
    Xtr, ytr = Xtr[keep], ytr[keep]

    scaler = StandardScaler().fit(Xtr)
    Xtr, Xte = channels(scaler.transform(Xtr)), channels(scaler.transform(Xte))

    classes = np.unique(ytr)
    shapes = np.concatenate(
        [
            KShape(n_clusters=1, max_iter=10, random_state=seed)
            .fit(Xtr[ytr == label])
            .cluster_centers_
            for label in classes
        ]
    )

    Zte = TimeSeriesScalerMeanVariance().fit_transform(Xte)
    similarity = cdist_normalized_cc(
        Zte,
        shapes,
        norms1=np.linalg.norm(Zte, axis=(1, 2)),
        norms2=np.linalg.norm(shapes, axis=(1, 2)),
        self_similarity=False,
    )
    return float(np.mean(classes[similarity.argmax(axis=1)] == yte))
