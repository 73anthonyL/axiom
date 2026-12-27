"""Gated-input network: entry point."""
import numpy as np

from data import prepare
from model import GatedNet
from train import train
from evaluate import accuracy


def pipeline(Xtr, ytr, Xte, yte, seed) -> float:
    """Train the gated network and return accuracy on the test split."""
    rng = np.random.default_rng(seed)
    Ztr, Zte = prepare(Xtr, Xte)
    ytr = np.asarray(ytr).astype(int)
    yte = np.asarray(yte).astype(int)
    n_classes = int(ytr.max()) + 1

    model = GatedNet(Ztr.shape[1], n_classes, hidden=64, dropout=0.3, rng=rng)
    train(model, Ztr, ytr, rng, epochs=10, batch_size=64, lr=0.01,
          gate_penalty=0.02, weight_decay=1e-3)
    return accuracy(model, Zte, yte)
