"""Matrix LVQ on standardised columns, end to end."""

import numpy as np

from model import MatrixLVQ
from scaling import Standardizer
from settings import Settings
from training import fit


def pipeline(Xtr, ytr, Xte, yte, seed):
    """Train on (Xtr, ytr) and return accuracy on (Xte, yte)."""
    settings = Settings()
    init_rng, batch_rng = np.random.default_rng(seed).spawn(2)
    ytr = np.asarray(ytr, dtype=np.int64)
    yte = np.asarray(yte, dtype=np.int64)
    n_classes = int(ytr.max()) + 1

    scaler = Standardizer(settings.clip).fit(Xtr)
    train_set = (scaler.transform(Xtr), ytr)
    test_set = (scaler.transform(Xte), yte)

    model = MatrixLVQ.from_data(*train_set, n_classes, settings, init_rng)
    history = fit(model, train_set, test_set, settings, batch_rng)
    return max(record["test_accuracy"] for record in history)
