"""Entry point: batch-normalised MLP trained with warm-up and cosine decay."""
import numpy as np

from network import Network
from preprocess import Standardiser, number_of_classes
from trainer import accuracy, train

CONFIG = {
    "widths": (64, 64),
    "epochs": 30,
    "batch_size": 64,
    "lr": 0.001,
    "weight_decay": 0.02,
    "smoothing": 0.05,
}


def pipeline(Xtr, ytr, Xte, yte, seed) -> float:
    """Fit on the training split and return plain accuracy on the test split."""
    rng = np.random.default_rng(seed)
    ytr = np.asarray(ytr, dtype=np.int64)
    yte = np.asarray(yte, dtype=np.int64)

    scaler = Standardiser().fit(Xtr)
    Ztr = scaler.transform(Xtr)
    Zte = scaler.transform(Xte)

    net = Network(Ztr.shape[1], number_of_classes(ytr, yte), CONFIG["widths"], rng)
    train(net, Ztr, ytr, CONFIG, rng)
    return accuracy(net, Zte, yte)
