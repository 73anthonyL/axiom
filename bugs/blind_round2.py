"""Twelve silent bugs, each a complete buggy version of the correct pipeline.

Every function has the signature (Xtr, ytr, Xte, yte, seed, bug_seed) -> reported score.
`seed` controls training randomness only; anything random about a bug uses `bug_seed`.
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from axiom.mlp import BETA1, BETA2, EPS, fit_predict
from axiom.pipeline import EPOCHS, HIDDEN


# ---------------------------------------------------------------- shared, correct helpers

def _n_classes(ytr, yte):
    return int(max(ytr.max(), yte.max())) + 1


def _standardise(Xtr, Xte):
    scaler = StandardScaler().fit(Xtr)
    return scaler.transform(Xtr), scaler.transform(Xte)


def _accuracy(y_true, y_pred):
    return float(np.mean(y_true == y_pred))


def _train(Xtr, ytr, Xte, n_classes, seed, epochs=EPOCHS, hidden=HIDDEN, lr=5e-3, batch=64,
           init=None, step_decay=1.0, output_relu=False):
    """Same training loop as `fit_predict`, returning the test logits.

    With the default options `_train(...).argmax(1)` equals `fit_predict(...)`.
    """
    rng = np.random.default_rng(seed)
    X, T = np.asarray(Xtr, np.float32), np.eye(n_classes, dtype=np.float32)[ytr]
    Xt = np.asarray(Xte, np.float32)
    n, d = X.shape
    b1, b2 = np.sqrt(6 / (d + hidden)), np.sqrt(6 / (hidden + n_classes))
    shapes = [(d, hidden), (hidden,), (hidden, n_classes), (n_classes,)]
    params = [rng.uniform(-b, b, s).astype(np.float32) for b, s in zip((b1, b1, b2, b2), shapes)]
    if init is not None:
        params = [np.full(s, init, np.float32) for s in shapes]
    ms, vs = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
    W1, c1, W2, c2 = params

    step = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        Xs, Ts = X[order], T[order]
        for s in range(0, n, batch):
            xb, tb = Xs[s:s + batch], Ts[s:s + batch]
            h = np.maximum(xb @ W1 + c1, 0)
            z = h @ W2 + c2
            if output_relu:
                active = z > 0
                z = z * active
            z = z - z.max(1, keepdims=True)
            p = np.exp(z)
            p /= p.sum(1, keepdims=True)
            err = (p - tb) / len(xb)
            if output_relu:
                err = err * active
            back = (err @ W2.T) * (h > 0)
            grads = (xb.T @ back, back.sum(0), h.T @ err, err.sum(0))
            step += 1
            rate = lr * np.sqrt(1 - BETA2**step) / (1 - BETA1**step) * step_decay ** (step - 1)
            for w, g, m, v in zip(params, grads, ms, vs):
                m += (1 - BETA1) * (g - m)
                v += (1 - BETA2) * (g * g - v)
                w -= rate * m / (np.sqrt(v) + EPS)
    z = np.maximum(Xt @ W1 + c1, 0) @ W2 + c2
    return np.maximum(z, 0) if output_relu else z


# ---------------------------------------------------------------- data handling

def label_zero_dropped(Xtr, ytr, Xte, yte, seed, bug_seed):
    """Label 0 is treated as "unlabelled", so every class-0 row is filtered out of training."""
    n_classes = _n_classes(ytr, yte)
    labelled = ytr > 0
    Xtr, ytr = Xtr[labelled], ytr[labelled]
    Xtr, Xte = _standardise(Xtr, Xte)
    return _accuracy(yte, fit_predict(Xtr, ytr, Xte, n_classes, seed, EPOCHS, HIDDEN))


def target_in_features(Xtr, ytr, Xte, yte, seed, bug_seed):
    """The label column is never dropped from the table, so it is also an input feature."""
    n_classes = _n_classes(ytr, yte)
    Xtr, Xte = np.column_stack([Xtr, ytr]), np.column_stack([Xte, yte])
    Xtr, Xte = _standardise(Xtr, Xte)
    return _accuracy(yte, fit_predict(Xtr, ytr, Xte, n_classes, seed, EPOCHS, HIDDEN))


def zeros_as_missing(Xtr, ytr, Xte, yte, seed, bug_seed):
    """Genuine zeros are treated as missing values and replaced by the column's non-zero mean."""
    n_classes = _n_classes(ytr, yte)
    present = Xtr != 0
    fill = np.where(present, Xtr, 0).sum(0) / np.maximum(present.sum(0), 1)
    Xtr, Xte = np.where(Xtr == 0, fill, Xtr), np.where(Xte == 0, fill, Xte)
    Xtr, Xte = _standardise(Xtr, Xte)
    return _accuracy(yte, fit_predict(Xtr, ytr, Xte, n_classes, seed, EPOCHS, HIDDEN))


# ---------------------------------------------------------------- splitting

def val_fraction_inverted(Xtr, ytr, Xte, yte, seed, bug_seed):
    """The validation carve-out confuses train_size with test_size: 80% is held out, 20% trains."""
    n_classes = _n_classes(ytr, yte)
    order = np.random.RandomState(bug_seed).permutation(len(ytr))
    n_val = int(0.8 * len(ytr))
    fit_rows = order[n_val:]
    Xtr, ytr = Xtr[fit_rows], ytr[fit_rows]
    Xtr, Xte = _standardise(Xtr, Xte)
    return _accuracy(yte, fit_predict(Xtr, ytr, Xte, n_classes, seed, EPOCHS, HIDDEN))


# ---------------------------------------------------------------- preprocessing

def variance_scaling(Xtr, ytr, Xte, yte, seed, bug_seed):
    """Features are centred and then divided by the variance instead of the standard deviation."""
    n_classes = _n_classes(ytr, yte)
    scaler = StandardScaler().fit(Xtr)
    var = scaler.scale_ ** 2
    Xtr, Xte = (Xtr - scaler.mean_) / var, (Xte - scaler.mean_) / var
    return _accuracy(yte, fit_predict(Xtr, ytr, Xte, n_classes, seed, EPOCHS, HIDDEN))


def pca_fit_separately(Xtr, ytr, Xte, yte, seed, bug_seed):
    """PCA is fitted again on the test set, so train and test live in different rotated bases."""
    n_classes = _n_classes(ytr, yte)
    Xtr, Xte = _standardise(Xtr, Xte)
    k = min(Xtr.shape[1], len(Xtr), len(Xte))
    Xtr = PCA(k, svd_solver="full").fit_transform(Xtr)
    Xte = PCA(k, svd_solver="full").fit_transform(Xte)
    return _accuracy(yte, fit_predict(Xtr, ytr, Xte, n_classes, seed, EPOCHS, HIDDEN))


# ---------------------------------------------------------------- optimisation

def lr_decay_per_step(Xtr, ytr, Xte, yte, seed, bug_seed):
    """The 0.95 learning-rate decay meant for each epoch is applied after every minibatch."""
    n_classes = _n_classes(ytr, yte)
    Xtr, Xte = _standardise(Xtr, Xte)
    logits = _train(Xtr, ytr, Xte, n_classes, seed, step_decay=0.95)
    return _accuracy(yte, logits.argmax(1))


# ---------------------------------------------------------------- architecture

def constant_init(Xtr, ytr, Xte, yte, seed, bug_seed):
    """All weights start at the same constant, so the hidden units stay copies of one another."""
    n_classes = _n_classes(ytr, yte)
    Xtr, Xte = _standardise(Xtr, Xte)
    logits = _train(Xtr, ytr, Xte, n_classes, seed, init=0.01)
    return _accuracy(yte, logits.argmax(1))


def relu_on_logits(Xtr, ytr, Xte, yte, seed, bug_seed):
    """ReLU is applied after every layer, including the output logits that feed the softmax."""
    n_classes = _n_classes(ytr, yte)
    Xtr, Xte = _standardise(Xtr, Xte)
    logits = _train(Xtr, ytr, Xte, n_classes, seed, output_relu=True)
    return _accuracy(yte, logits.argmax(1))


# ---------------------------------------------------------------- evaluation and reporting

def confident_rows_only(Xtr, ytr, Xte, yte, seed, bug_seed):
    """Test rows predicted with probability below 0.8 are dropped from the reported accuracy."""
    n_classes = _n_classes(ytr, yte)
    Xtr, Xte = _standardise(Xtr, Xte)
    logits = _train(Xtr, ytr, Xte, n_classes, seed)
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    confident = p.max(1) >= 0.8
    correct = (p.argmax(1) == yte) & confident
    return float(correct.sum() / max(confident.sum(), 1))


def first_batch_only(Xtr, ytr, Xte, yte, seed, bug_seed):
    """`return` sits inside the evaluation loop, so only the first 64 test rows are scored."""
    n_classes = _n_classes(ytr, yte)
    Xtr, Xte = _standardise(Xtr, Xte)
    pred = fit_predict(Xtr, ytr, Xte, n_classes, seed, EPOCHS, HIDDEN)
    correct = total = 0
    for s in range(0, len(yte), 64):
        correct += int(np.sum(pred[s:s + 64] == yte[s:s + 64]))
        total += len(yte[s:s + 64])
        return correct / total


def full_batch_denominator(Xtr, ytr, Xte, yte, seed, bug_seed):
    """Accuracy is divided by n_batches * batch_size, counting the short last batch as full."""
    n_classes = _n_classes(ytr, yte)
    Xtr, Xte = _standardise(Xtr, Xte)
    pred = fit_predict(Xtr, ytr, Xte, n_classes, seed, EPOCHS, HIDDEN)
    correct = n_batches = 0
    for s in range(0, len(yte), 64):
        correct += int(np.sum(pred[s:s + 64] == yte[s:s + 64]))
        n_batches += 1
    return correct / (n_batches * 64)


BLIND_BUGS = {
    "label_zero_dropped": label_zero_dropped,
    "target_in_features": target_in_features,
    "zeros_as_missing": zeros_as_missing,
    "val_fraction_inverted": val_fraction_inverted,
    "variance_scaling": variance_scaling,
    "pca_fit_separately": pca_fit_separately,
    "lr_decay_per_step": lr_decay_per_step,
    "constant_init": constant_init,
    "relu_on_logits": relu_on_logits,
    "confident_rows_only": confident_rows_only,
    "first_batch_only": first_batch_only,
    "full_batch_denominator": full_batch_denominator,
}
