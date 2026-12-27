"""Additive step-function classifier: fit on the training split, score on the test split."""
import numpy as np

from backfit import fit_additive
from binning import QuantileBinner
from link import one_hot
from predict import accuracy, predict_labels
from settings import Settings
from validate import check_columns, check_split, count_classes


def pipeline(Xtr, ytr, Xte, yte, seed) -> float:
    cfg = Settings().validate()
    rng = np.random.default_rng(seed)

    Xtr, ytr = check_split(Xtr, ytr)
    Xte, yte = check_split(Xte, yte)
    check_columns(Xtr, Xte)

    binner = QuantileBinner(cfg.n_bins).fit(Xtr)
    train_codes = binner.transform(Xtr)
    test_codes = binner.transform(Xte)

    Y = one_hot(ytr, count_classes(ytr))
    model = fit_additive(train_codes, Y, binner.sizes(), binner.informative(), cfg, rng)

    return accuracy(yte, predict_labels(model, test_codes))
