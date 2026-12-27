"""One kernel density detector per class; a row goes to the class that finds it least outlying."""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from kde import KDE

BANDWIDTHS = (0.2, 0.35, 0.6, 1.0, 1.7)


def class_scores(detectors, Xtr, ytr, X):
    """Outlier score of every row of X under the detector of every class."""
    return np.column_stack([
        detector.fit(Xtr[ytr == c]).decision_function(X) for c, detector in enumerate(detectors)
    ])


def pipeline(Xtr, ytr, Xte, yte, seed):
    scaler = StandardScaler().fit(Xtr)
    Ztr, Zte = scaler.transform(Xtr), scaler.transform(Xte)

    # the bandwidth is the one with the best accuracy on a held-out quarter
    Zfit, Zval, yfit, yval = train_test_split(Ztr, ytr, test_size=0.25, stratify=ytr,
                                              random_state=seed)
    detectors = [KDE() for _ in range(int(ytr.max()) + 1)]
    best, best_accuracy = None, -1.0
    for bandwidth in BANDWIDTHS:
        for detector in detectors:
            detector.set_params(bandwidth=bandwidth)
        accuracy = np.mean(np.argmin(class_scores(detectors, Zfit, yfit, Zval), axis=1) == yval)
        if accuracy > best_accuracy:
            best, best_accuracy = bandwidth, accuracy

    for detector in detectors:
        detector.set_params(bandwidth=best)
    return float(np.mean(np.argmin(class_scores(detectors, Ztr, ytr, Zte), axis=1) == yte))
