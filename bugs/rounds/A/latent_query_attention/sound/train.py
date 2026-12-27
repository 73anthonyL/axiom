"""Mini-batch training with mixup for a fixed number of updates."""

import numpy as np

from optim import AdamW, CosineSchedule
from preprocess import one_hot

STEPS = 360
WARMUP = 40
BATCH = 64
LR = 1e-2
DECAY = 1e-2
MIXUP = 0.4


def batches(n, size, rng):
    """Endless row batches, reshuffled whenever fewer than `size` rows remain."""
    size = min(size, n)
    while True:
        order = rng.permutation(n)
        for start in range(0, n - size + 1, size):
            yield order[start:start + size]


def blend(A, lam, partner):
    """Convex combination of every row of A with its partner row."""
    return lam * A + (1.0 - lam) * A[partner]


def mixup(X, Y, rng):
    """Blend every row of the batch, and its target, with a random partner."""
    lam = rng.beta(MIXUP, MIXUP, size=(len(X), 1)).astype(np.float32)
    partner = rng.permutation(len(X))
    return blend(X, lam, partner), blend(Y, lam, partner)


def train(model, X, y, n_classes, rng):
    """Run STEPS updates; the model keeps the weights of the last one."""
    Y = one_hot(y, n_classes)
    opt = AdamW(model.layers, CosineSchedule(LR, WARMUP, STEPS), decay=DECAY)
    stream = batches(len(X), BATCH, rng)
    model.training = True
    for _ in range(STEPS):
        rows = next(stream)
        Xb, Yb = mixup(X[rows], Y[rows], rng)
        model.loss_and_grad(Xb, Yb)
        opt.step()
    model.training = False
