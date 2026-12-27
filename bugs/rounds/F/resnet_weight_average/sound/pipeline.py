"""Residual network with averaged weights: fit on the training split, score on the test split."""
import numpy as np

from config import Config
from evaluate import accuracy, predict
from model import ResidualNet
from preprocess import Standardiser
from train import train


def make_generators(seed):
    """Independent streams for initialisation, shuffling and dropout."""
    children = np.random.SeedSequence(seed).spawn(3)
    return [np.random.default_rng(c) for c in children]


def pipeline(Xtr, ytr, Xte, yte, seed) -> float:
    cfg = Config()
    init_rng, shuffle_rng, drop_rng = make_generators(seed)

    scaler = Standardiser(cfg.clip_value)
    Ztr = scaler.fit_transform(Xtr)
    Zte = scaler.transform(Xte)

    ytr = np.asarray(ytr).astype(np.int64)
    n_classes = int(ytr.max()) + 1

    model = ResidualNet(Ztr.shape[1], n_classes, cfg, init_rng, drop_rng)
    train(model, Ztr, ytr, cfg, shuffle_rng)

    return accuracy(yte, predict(model, Zte))
