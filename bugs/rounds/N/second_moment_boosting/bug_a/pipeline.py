"""Classification by boosting the second moment of the class indicators.

For every class the 0/1 indicator is modelled as a normal variable with mean zero whose scale depends
on the row. The square of the fitted scale estimates the second moment of the indicator, which is the
probability of the class. The class with the largest scale is predicted.
"""
import numpy as np

from boosting import NaturalBoost
from normal import NormalFixedMean


def pipeline(Xtr, ytr, Xte, yte, seed):
    classes = np.unique(ytr)
    log_scale = np.zeros((len(Xte), len(classes)))
    for j, c in enumerate(classes):
        model = NaturalBoost(
            Dist=NormalFixedMean,
            n_estimators=8,
            learning_rate=0.3,
            minibatch_frac=0.5,
            col_sample=0.5,
            random_state=seed * 100 + j,
        )
        model.fit(Xtr, (ytr == c).astype(float))
        log_scale[:, j] = np.log(model.pred_dist(Xte).scale)
    return float(np.mean(classes[log_scale.argmax(axis=1)] == yte))
