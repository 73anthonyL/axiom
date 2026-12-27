"""Classification by unit selection: which answer pays off most for a row?

Every class is judged in a small trial on the training rows. A random 30% of the rows are treated,
that is answered "this is the class", the others are answered "this is not the class", and the
outcome is 1 if the answer is right. A row that is right only because of the treatment is a complier
and pays 1, a row that is wrong only because of it is a defier and costs 1, and the others pay
nothing. The predicted class is the one whose answer has the largest expected payoff.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from unit_selection import CounterfactualUnitSelector

TREATED_SHARE = 0.3


def pipeline(Xtr, ytr, Xte, yte, seed):
    scaler = StandardScaler().fit(Xtr)
    names = ["x{}".format(j) for j in range(Xtr.shape[1])]
    train = dict(zip(names, scaler.transform(Xtr).T))
    test = dict(zip(names, scaler.transform(Xte).T))

    rng = np.random.default_rng(seed)
    classes = np.unique(ytr)
    payoff = np.zeros((len(Xte), len(classes)))
    for j, c in enumerate(classes):
        is_class = (ytr == c).astype(int)
        treated = np.zeros(len(ytr), dtype=int)
        treated[rng.permutation(len(ytr))[: int(TREATED_SHARE * len(ytr))]] = 1
        selector = CounterfactualUnitSelector(
            learner=LogisticRegression(alpha=10.0, max_iter=500),
            nevertaker_payoff=0,
            alwaystaker_payoff=0,
            complier_payoff=1,
            defier_payoff=-1,
        )
        trial = dict(train, treated=treated, right=(treated == is_class).astype(int))
        selector.fit(trial, treatment="treated", outcome="right")
        payoff[:, j] = selector.predict(test, treatment="treated", outcome="right")[:, 0]
    return float(np.mean(classes[payoff.argmax(axis=1)] == yte))
