"""Twelve silent bugs in the MLP pipeline, written without knowledge of the diagnosis tool.

Every function is a complete pipeline: (Xtr, ytr, Xte, yte, seed, bug_seed) -> reported score.
`seed` drives training randomness only; `bug_seed` drives anything random about the bug.
"""

import numpy as np
from sklearn.preprocessing import StandardScaler

from axiom.mlp import BETA1, BETA2, EPS, fit_predict

EPOCHS, HIDDEN = 30, 32


def _n_classes(ytr, yte):
    return int(max(ytr.max(), yte.max())) + 1


def _scale(Xtr, Xte):
    scaler = StandardScaler().fit(Xtr)
    return scaler.transform(Xtr), scaler.transform(Xte)


def _accuracy(y_true, y_pred):
    return float(np.mean(y_true == y_pred))


def _softmax(z):
    p = np.exp(z - z.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def _train(Xtr, ytr, n_classes, seed, relu=True, zero_grad=True, softmax_twice=False,
           dropout=0.0, epochs=EPOCHS, hidden=HIDDEN, lr=5e-3, batch=64):
    """Same recipe and random stream as `fit_predict`; the options switch on one bug each.

    Returns `forward(X, mask=None) -> logits` for the trained network.
    """
    rng = np.random.default_rng(seed)
    X, T = np.asarray(Xtr, np.float32), np.eye(n_classes, dtype=np.float32)[ytr]
    n, d = X.shape
    b1, b2 = np.sqrt(6 / (d + hidden)), np.sqrt(6 / (hidden + n_classes))
    sizes = [d * hidden, hidden, hidden * n_classes, n_classes]
    theta = np.concatenate([rng.uniform(-b, b, s) for b, s in zip((b1, b1, b2, b2), sizes)])
    theta = theta.astype(np.float32)
    grad, m, v = (np.zeros_like(theta) for _ in range(3))

    def views(flat):
        w1, c1, w2, c2 = np.split(flat, np.cumsum(sizes)[:-1])
        return w1.reshape(d, hidden), c1, w2.reshape(hidden, n_classes), c2

    (W1, c1, W2, c2), (G1, g1, G2, g2) = views(theta), views(grad)

    def forward(A, mask=None):
        h = np.asarray(A, np.float32) @ W1 + c1
        if relu:
            h = np.maximum(h, 0)
        if mask is not None:
            h = h * mask
        return h @ W2 + c2

    step = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        Xs, Ts = X[order], T[order]
        for s in range(0, n, batch):
            xb, tb = Xs[s:s + batch], Ts[s:s + batch]
            h = xb @ W1 + c1
            slope = (h > 0).astype(np.float32) if relu else np.ones_like(h)
            h = h * slope
            if dropout:
                mask = (rng.random(h.shape) >= dropout).astype(np.float32) / (1 - dropout)
                h, slope = h * mask, slope * mask
            p = _softmax(h @ W2 + c2)
            if softmax_twice:
                g = _softmax(p) - tb                             # d loss / d p
                err = p * (g - (p * g).sum(1, keepdims=True)) / len(xb)  # through the first softmax
            else:
                err = (p - tb) / len(xb)
            back = (err @ W2.T) * slope
            if zero_grad:
                grad[:] = 0
            G2 += h.T @ err
            g2 += err.sum(0)
            G1 += xb.T @ back
            g1 += back.sum(0)
            step += 1
            m += (1 - BETA1) * (grad - m)
            v += (1 - BETA2) * (grad * grad - v)
            rate = lr * np.sqrt(1 - BETA2**step) / (1 - BETA1**step)
            theta -= rate * m / (np.sqrt(v) + EPS)
    return forward


# --- data handling -------------------------------------------------------------------------

def integer_cast(Xtr, ytr, Xte, yte, seed, bug_seed):
    """Features are loaded with an integer dtype, so every fractional part is truncated."""
    k = _n_classes(ytr, yte)
    Xtr, Xte = _scale(Xtr.astype(np.int64), Xte.astype(np.int64))
    return _accuracy(yte, fit_predict(Xtr, ytr, Xte, k, seed, EPOCHS, HIDDEN))


# --- splitting -----------------------------------------------------------------------------

def sorted_holdout(Xtr, ytr, Xte, yte, seed, bug_seed):
    """The last 20% of training rows are held out for validation while still sorted by class."""
    k = _n_classes(ytr, yte)
    order = np.argsort(ytr, kind="stable")
    keep = order[: int(0.8 * len(order))]
    Xtr, ytr = Xtr[keep], ytr[keep]
    Xtr, Xte = _scale(Xtr, Xte)
    return _accuracy(yte, fit_predict(Xtr, ytr, Xte, k, seed, EPOCHS, HIDDEN))


def swapped_fold(Xtr, ytr, Xte, yte, seed, bug_seed):
    """Train and validation indices of a 5-fold split are swapped: it trains on the 20% fold."""
    k = _n_classes(ytr, yte)
    folds = np.array_split(np.random.RandomState(bug_seed).permutation(len(ytr)), 5)
    Xtr, ytr = Xtr[folds[0]], ytr[folds[0]]
    Xtr, Xte = _scale(Xtr, Xte)
    return _accuracy(yte, fit_predict(Xtr, ytr, Xte, k, seed, EPOCHS, HIDDEN))


# --- preprocessing -------------------------------------------------------------------------

def rowwise_scaling(Xtr, ytr, Xte, yte, seed, bug_seed):
    """Standardises along the wrong axis: each row by its own mean and std, not each feature."""
    k = _n_classes(ytr, yte)

    def scale(X):
        sd = X.std(axis=1, keepdims=True)
        return (X - X.mean(axis=1, keepdims=True)) / np.where(sd == 0, 1, sd)

    pred = fit_predict(scale(Xtr), ytr, scale(Xte), k, seed, EPOCHS, HIDDEN)
    return _accuracy(yte, pred)


def test_batch_stats(Xtr, ytr, Xte, yte, seed, bug_seed):
    """Test rows are standardised with the statistics of their own batch of 16, not training's."""
    k = _n_classes(ytr, yte)
    parts = [StandardScaler().fit_transform(Xte[s:s + 16]) for s in range(0, len(Xte), 16)]
    Xtr = StandardScaler().fit_transform(Xtr)
    pred = fit_predict(Xtr, ytr, np.vstack(parts), k, seed, EPOCHS, HIDDEN)
    return _accuracy(yte, pred)


# --- optimisation --------------------------------------------------------------------------

def double_softmax(Xtr, ytr, Xte, yte, seed, bug_seed):
    """The network outputs softmax probabilities and the loss applies softmax to them again."""
    k = _n_classes(ytr, yte)
    Xtr, Xte = _scale(Xtr, Xte)
    forward = _train(Xtr, ytr, k, seed, softmax_twice=True)
    return _accuracy(yte, forward(Xte).argmax(1))


def grad_not_zeroed(Xtr, ytr, Xte, yte, seed, bug_seed):
    """Gradients are never reset between steps, so each update uses the sum of all past ones."""
    k = _n_classes(ytr, yte)
    Xtr, Xte = _scale(Xtr, Xte)
    forward = _train(Xtr, ytr, k, seed, zero_grad=False)
    return _accuracy(yte, forward(Xte).argmax(1))


# --- architecture --------------------------------------------------------------------------

def missing_relu(Xtr, ytr, Xte, yte, seed, bug_seed):
    """The hidden layer has no activation function, so the network is only a linear classifier."""
    k = _n_classes(ytr, yte)
    Xtr, Xte = _scale(Xtr, Xte)
    forward = _train(Xtr, ytr, k, seed, relu=False)
    return _accuracy(yte, forward(Xte).argmax(1))


def dropout_at_test(Xtr, ytr, Xte, yte, seed, bug_seed):
    """The model is never switched to eval mode, so dropout (p=0.5) is still on when predicting."""
    k = _n_classes(ytr, yte)
    Xtr, Xte = _scale(Xtr, Xte)
    forward = _train(Xtr, ytr, k, seed, dropout=0.5)
    keep = np.random.RandomState(bug_seed).rand(len(Xte), HIDDEN) >= 0.5
    return _accuracy(yte, forward(Xte, keep.astype(np.float32) / 0.5).argmax(1))


# --- evaluation and reporting --------------------------------------------------------------

def elementwise_accuracy(Xtr, ytr, Xte, yte, seed, bug_seed):
    """Accuracy is averaged over one-hot entries, so the true negatives of other classes count."""
    k = _n_classes(ytr, yte)
    Xtr, Xte = _scale(Xtr, Xte)
    pred = fit_predict(Xtr, ytr, Xte, k, seed, EPOCHS, HIDDEN)
    onehot = np.eye(k, dtype=int)
    return float(np.mean(onehot[yte] == onehot[pred]))


def class_zero_ignored(Xtr, ytr, Xte, yte, seed, bug_seed):
    """The metric treats label 0 as padding (ignore_index=0), so class 0 test rows are skipped."""
    k = _n_classes(ytr, yte)
    Xtr, Xte = _scale(Xtr, Xte)
    pred = fit_predict(Xtr, ytr, Xte, k, seed, EPOCHS, HIDDEN)
    mask = yte != 0
    return float(((pred == yte) & mask).sum() / max(mask.sum(), 1))


def train_accuracy(Xtr, ytr, Xte, yte, seed, bug_seed):
    """The reported score is accuracy on the training rows instead of the test rows."""
    k = _n_classes(ytr, yte)
    Xtr = StandardScaler().fit_transform(Xtr)
    return _accuracy(ytr, fit_predict(Xtr, ytr, Xtr, k, seed, EPOCHS, HIDDEN))


BLIND_BUGS = {f.__name__: f for f in (
    integer_cast, sorted_holdout, swapped_fold, rowwise_scaling, test_batch_stats,
    double_softmax, grad_not_zeroed, missing_relu, dropout_at_test,
    elementwise_accuracy, class_zero_ignored, train_accuracy,
)}
