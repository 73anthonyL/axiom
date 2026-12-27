"""Choice of the ridge strength on the hold-out rows."""
from collections import namedtuple

from features import FourierMap
from solver import RidgeSystem, one_hot, decide
from score import accuracy

Choice = namedtuple("Choice", "lam score")

LAMBDAS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)


def search_ridge(Xfit, yfit, Xval, yval, n_classes, sigma, n_features, seed):
    """Return the ridge strength with the highest validation accuracy.

    Ties go to the smaller value.
    """
    fmap = FourierMap(Xfit.shape[1], n_features, sigma, seed)
    system = RidgeSystem(fmap(Xfit), one_hot(yfit, n_classes))
    Zval = fmap(Xval)
    best = Choice(LAMBDAS[-1], -1.0)
    for lam in LAMBDAS:
        W, bias = system.solve(lam)
        score = accuracy(yval, decide(Zval, W, bias))
        if score > best.score:
            best = Choice(lam, score)
    return best
