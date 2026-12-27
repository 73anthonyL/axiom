"""Random Fourier features with a ridge classifier: entry point."""
import numpy as np

from checks import check_split
from scaling import fit_scaler
from split import holdout_split
from features import median_distance
from search import search_ridge
from classifier import FourierRidge
from score import accuracy

N_FEATURES = 400


def pipeline(Xtr, ytr, Xte, yte, seed) -> float:
    """Select the ridge strength, refit, and report test accuracy."""
    rng = np.random.default_rng(seed)
    Xtr, ytr, n_classes = check_split(Xtr, ytr, "train")
    Xte, yte, _ = check_split(Xte, yte, "test")
    if Xte.shape[1] != Xtr.shape[1]:
        raise ValueError("train and test have different numbers of columns")

    scale = fit_scaler(Xtr)
    Ztr, Zte = scale(Xtr), scale(Xte)

    fit_rows, val_rows = holdout_split(ytr, 0.2, rng)
    sigma = median_distance(Ztr[fit_rows], rng)
    best = search_ridge(
        Ztr[fit_rows], ytr[fit_rows], Ztr[val_rows], ytr[val_rows],
        n_classes, sigma, N_FEATURES, seed,
    )

    model = FourierRidge(n_classes, sigma, best.lam, N_FEATURES, seed)
    model.fit(Ztr, ytr)
    return accuracy(yte, model.predict(Zte))
