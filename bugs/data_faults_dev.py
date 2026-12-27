"""Damage to data files, used for development. Each takes the files and a RandomState."""

import numpy as np


def wrong_train_labels(Xtr, ytr, Xte, yte, rng):
    hit, k = rng.rand(len(ytr)) < rng.uniform(0.05, 0.25), ytr.max() + 1
    return Xtr, np.where(hit, (ytr + rng.randint(1, k, len(ytr))) % k, ytr), Xte, yte


def stale_test_labels(Xtr, ytr, Xte, yte, rng):
    hit, k = rng.rand(len(yte)) < rng.uniform(0.02, 0.1), yte.max() + 1
    return Xtr, ytr, Xte, np.where(hit, (yte + rng.randint(1, k, len(yte))) % k, yte)


def truncated_train_file(Xtr, ytr, Xte, yte, rng):
    n = int(rng.uniform(0.2, 0.5) * len(ytr))
    return Xtr[:n], ytr[:n], Xte, yte


def test_columns_reordered(Xtr, ytr, Xte, yte, rng):
    cols = rng.permutation(Xte.shape[1])[: max(2, int(rng.uniform(0.1, 0.4) * Xte.shape[1]))]
    Xte = Xte.copy()
    Xte[:, cols] = Xte[:, np.roll(cols, 1)]
    return Xtr, ytr, Xte, yte


def test_units_changed(Xtr, ytr, Xte, yte, rng):
    cols = rng.permutation(Xte.shape[1])[: max(1, Xte.shape[1] // 5)]
    Xte = Xte.copy()
    Xte[:, cols] *= 2.54
    return Xtr, ytr, Xte, yte


def test_rows_in_train_file(Xtr, ytr, Xte, yte, rng):
    idx = rng.permutation(len(yte))[: int(rng.uniform(0.3, 1.0) * len(yte))]
    return np.vstack([Xtr, Xte[idx]]), np.concatenate([ytr, yte[idx]]), Xte, yte


BLIND_BUGS = {f.__name__: f for f in (
    wrong_train_labels, stale_test_labels, truncated_train_file, test_columns_reordered,
    test_units_changed, test_rows_in_train_file)}
