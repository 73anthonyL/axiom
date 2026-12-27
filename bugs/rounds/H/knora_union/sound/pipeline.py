"""K-nearest-oracles union: a bagged pool, weighted by its accuracy near each test row."""

import numpy as np
from sklearn.preprocessing import StandardScaler

from knora_u import KNORAU


def pipeline(Xtr, ytr, Xte, yte, seed):
    scaler = StandardScaler().fit(Xtr)
    Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)

    selector = KNORAU(k=7, random_state=seed, DSEL_perc=0.5)
    selector.fit(Xtr, ytr)
    return float(np.mean(selector.predict(Xte) == yte))
