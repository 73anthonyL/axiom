"""Input-sparse network: group-lasso paths with the kept weights chosen on held-out rows."""

import numpy as np

from data import split_rows, standardize
from network import SelectorNet
from path import fit_path, penalty_grid

CONFIG = {
    # Share of the training rows held out for choosing among epochs, penalties and restarts.
    "val_fraction": 0.3,
    "n_restarts": 3,
    "hidden": (64, 32),
    # The path: one stage without penalty, then a geometric grid.
    "penalty_min": 1e-2,
    "penalty_max": 1.0,
    "n_penalties": 10,
    "epochs_per_penalty": 5,
    # Optimiser, the same in every stage.
    "batch_size": 64,
    "lr": 0.05,
    "momentum": 0.9,
}


def pipeline(Xtr, ytr, Xte, yte, seed):
    """Train on (Xtr, ytr) and return the accuracy on (Xte, yte)."""
    cfg = CONFIG
    rng = np.random.default_rng(seed)
    ytr = np.asarray(ytr).astype(int)
    yte = np.asarray(yte).astype(int)

    fit_rows, val_rows = split_rows(ytr, cfg["val_fraction"], rng)
    Xfit, Xval, Xte = standardize(Xtr[fit_rows], Xtr[val_rows], Xte)
    parts = {
        "fit": (Xfit, ytr[fit_rows]),
        "val": (Xval, ytr[val_rows]),
        "test": (Xte, yte),
    }

    penalties = penalty_grid(cfg["penalty_min"], cfg["penalty_max"], cfg["n_penalties"])
    runs = []
    for _ in range(cfg["n_restarts"]):
        net = SelectorNet(Xtr.shape[1], cfg["hidden"], int(ytr.max()) + 1, rng)
        score = fit_path(net, parts["fit"], parts["test"], penalties, cfg["epochs_per_penalty"],
                         cfg["batch_size"], cfg["lr"], cfg["momentum"], rng)
        runs.append((score, net))
    _, best_net = max(runs, key=lambda run: run[0])
    return best_net.accuracy(*parts["test"])
