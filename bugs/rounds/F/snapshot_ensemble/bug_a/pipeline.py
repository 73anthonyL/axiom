"""Entry point: scale, train with restarts, average snapshots, score."""
import numpy as np

from config import DEFAULT
from ensemble import accuracy, ensemble_predict
from preprocess import prepare
from trainer import train_snapshots


def pipeline(Xtr, ytr, Xte, yte, seed) -> float:
    """Return plain test accuracy of the snapshot ensemble."""
    cfg = DEFAULT
    ytr = np.asarray(ytr).astype(np.int64)
    yte = np.asarray(yte).astype(np.int64)
    n_classes = int(ytr.max()) + 1
    Ztr, Zte = prepare(Xtr, Xte)
    net, history = train_snapshots(Ztr, ytr, n_classes, cfg, seed)
    pred = ensemble_predict(net, history.snapshots, Xte)
    return accuracy(pred, yte)
