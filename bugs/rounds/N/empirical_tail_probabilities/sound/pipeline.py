"""The detector is fitted to each class in turn; a row goes to the class that gives it the
lowest outlier probability."""

import numpy as np

from ecod import ECOD


def pipeline(Xtr, ytr, Xte, yte, seed):
    # the detector works on column ranks: no scaling, and it has no random part
    detector = ECOD()
    probabilities = []
    for c in range(int(ytr.max()) + 1):
        detector.fit(Xtr[ytr == c])
        probabilities.append(detector.predict_proba(Xte, method="linear")[:, 1])
    return float(np.mean(np.argmin(probabilities, axis=0) == yte))
