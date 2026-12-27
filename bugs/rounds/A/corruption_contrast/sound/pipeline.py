"""Contrastive pre-training on corrupted views, then a linear probe on the frozen encoder."""

import numpy as np

from contrastive import pretrain
from data import Standardizer
from encoder import Encoder, RandomCorruption
from probe import LinearProbe

CONFIG = {
    "n_hidden": 128,
    "n_repr": 32,
    "n_proj": 16,
    "corruption_rate": 0.3,
    "temperature": 0.1,
    "epochs": 20,
    "batch_size": 128,
    "lr": 3e-3,
    "weight_decay": 1e-4,
    "probe_l2": 1e-3,
    "probe_iter": 200,
}


def pipeline(Xtr, ytr, Xte, yte, seed):
    """Train on (Xtr, ytr) and return the accuracy on (Xte, yte)."""
    cfg = CONFIG
    rng = np.random.default_rng(seed)
    ytr = np.asarray(ytr).astype(int)
    yte = np.asarray(yte).astype(int)

    scaler = Standardizer().fit(Xtr)
    Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)

    # Stage 1: no labels.
    corruption = RandomCorruption(Xtr, cfg["corruption_rate"], rng)
    encoder = Encoder(Xtr.shape[1], cfg["n_hidden"], cfg["n_repr"], cfg["n_proj"], corruption, rng)
    pretrain(encoder, Xtr, cfg["epochs"], cfg["batch_size"], cfg["temperature"], cfg["lr"],
             cfg["weight_decay"], rng)

    # Stage 2: the projection head is dropped and the encoder is no longer updated.
    encoder.eval()
    Htr, Hte = encoder.represent(Xtr), encoder.represent(Xte)
    repr_scaler = Standardizer().fit(Htr)
    probe = LinearProbe(int(ytr.max()) + 1, cfg["probe_l2"], cfg["probe_iter"])
    probe.fit(repr_scaler.transform(Htr), ytr)
    pred = probe.predict(repr_scaler.transform(Hte))
    return float(np.mean(pred == yte))
