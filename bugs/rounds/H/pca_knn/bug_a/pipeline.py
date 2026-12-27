"""Nearest neighbours on the leading principal components."""
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from pca import PCA


def standardise(Xtr, Xte):
    mean, std = Xtr.mean(axis=0), Xtr.std(axis=0)
    std[std == 0] = 1.0
    return (Xtr - mean) / std, (Xte - mean) / std


def pipeline(Xtr, ytr, Xte, yte, seed):
    np.random.seed(seed)
    Xtr, Xte = standardise(Xtr, Xte)

    reduction = PCA(n_components=max(2, Xtr.shape[1] // 4), solver="eigen")
    reduction.fit(Xtr)
    Ztr, Zte = reduction.transform(Xtr), reduction.transform(Xte)

    model = KNeighborsClassifier(n_neighbors=5).fit(Ztr, ytr)
    return float(np.mean(model.predict(Zte) == yte))
