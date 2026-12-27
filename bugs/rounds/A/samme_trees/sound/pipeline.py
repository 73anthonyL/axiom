"""Boosted histogram trees for multi-class tabular data."""

import numpy as np

from binning import QuantileBinner
from boost import SammeBooster

CONFIG = {
    "n_bins": 16,
    "n_rounds": 100,
    "depth": 4,
    "column_rate": 0.5,
    "learning_rate": 0.5,
    "min_weight": 1e-3,
}


def pipeline(Xtr, ytr, Xte, yte, seed):
    """Train on (Xtr, ytr) and return the accuracy on (Xte, yte)."""
    cfg = CONFIG
    rng = np.random.default_rng(seed)
    ytr = np.asarray(ytr).astype(int)
    yte = np.asarray(yte).astype(int)

    binner = QuantileBinner(cfg["n_bins"]).fit(Xtr)
    codes_tr, codes_te = binner.transform(Xtr), binner.transform(Xte)

    model = SammeBooster(
        n_classes=int(ytr.max()) + 1,
        n_rounds=cfg["n_rounds"],
        depth=cfg["depth"],
        n_bins=cfg["n_bins"],
        column_rate=cfg["column_rate"],
        learning_rate=cfg["learning_rate"],
        min_weight=cfg["min_weight"],
    )
    model.fit(codes_tr, ytr, rng)
    return float(np.mean(model.predict(codes_te) == yte))
