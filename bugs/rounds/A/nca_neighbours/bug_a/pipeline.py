"""Entry point: learned-metric nearest neighbours."""
import numpy as np

from checks import check_split
from metric import learn_metric
from neighbours import classify, select_k
from scaling import apply_scaling, fit_scaling


def pipeline(Xtr, ytr, Xte, yte, seed) -> float:
    """Learn the metric and k on the training split; return test accuracy."""
    rng = np.random.default_rng(seed)
    Xtr, ytr, Xte, yte = check_split(Xtr, ytr, Xte, yte)
    n_classes = int(max(ytr.max(), yte.max())) + 1

    centre, scale = fit_scaling(Xtr)
    Ztr = apply_scaling(Xtr, centre, scale)
    Zte = apply_scaling(Xte, centre, scale)

    L = learn_metric(Ztr, ytr, rng)
    Etr = Ztr @ L.T
    Ete = Zte @ L.T

    k = select_k(Etr, ytr, n_classes)
    predicted = classify(Etr, ytr, Ete, k, n_classes)
    return float(np.mean(predicted == yte))
