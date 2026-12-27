"""Quantile tokens, learned embeddings and a small perceptron, end to end."""

import numpy as np

from binning import QuantileTokenizer
from config import Config
from network import TokenNet
from training import accuracy, fit


def pipeline(Xtr, ytr, Xte, yte, seed):
    """Train on (Xtr, ytr) and return accuracy on (Xte, yte)."""
    cfg = Config()
    net_rng, batch_rng = np.random.default_rng(seed).spawn(2)
    ytr = np.asarray(ytr, dtype=np.int64)
    yte = np.asarray(yte, dtype=np.int64)
    n_classes = int(ytr.max()) + 1

    tokenizer = QuantileTokenizer(cfg.n_bins).fit(Xtr)
    net = TokenNet(tokenizer.n_tokens, tokenizer.n_columns, n_classes, cfg, net_rng)
    fit(net, tokenizer.transform(Xtr), ytr, cfg, batch_rng)
    return accuracy(net, tokenizer.transform(Xte), yte)
