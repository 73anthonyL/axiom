"""Random search over the settings of an RBF support vector machine."""

import numpy as np
from sklearn.model_selection import ParameterSampler, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from choosing import choose_float, choose_int

N_ITER = 4


def pipeline(Xtr, ytr, Xte, yte, seed):
    scaler = StandardScaler().fit(Xtr)
    Ztr, Zte = scaler.transform(Xtr), scaler.transform(Xte)
    Zfit, Zval, yfit, yval = train_test_split(Ztr, ytr, test_size=0.25, stratify=ytr,
                                              random_state=seed)

    space = {
        "log10_gamma": choose_int(-4, 0),
        "C": choose_float(0.1, 100.0, log=True),
    }
    best, best_accuracy = None, -1.0
    for draw in ParameterSampler(space, n_iter=N_ITER, random_state=seed):
        model = SVC(C=draw["C"], gamma=10.0 ** draw["log10_gamma"])
        accuracy = model.fit(Zfit, yfit).score(Zval, yval)
        if accuracy > best_accuracy:
            best, best_accuracy = model, accuracy

    return float(np.mean(best.fit(Ztr, ytr).predict(Zte) == yte))
