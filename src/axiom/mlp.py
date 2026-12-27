"""One-hidden-layer ReLU classifier trained with Adam, in float32 numpy.

Same recipe as scikit-learn's MLPClassifier (Glorot uniform init, softmax cross-entropy,
shuffled minibatches), without its per-step overhead. tests/test_mlp.py checks agreement.
"""

import numpy as np

BETA1, BETA2, EPS = 0.9, 0.999, 1e-8


def fit_predict(Xtr, ytr, Xte, n_classes, seed, epochs, hidden=32, lr=5e-3, batch=64):
    rng = np.random.default_rng(seed)
    X, T = np.asarray(Xtr, np.float32), np.eye(n_classes, dtype=np.float32)[ytr]
    n, d = X.shape
    b1, b2 = np.sqrt(6 / (d + hidden)), np.sqrt(6 / (hidden + n_classes))
    # All weights live in one flat vector so Adam is a single vector update.
    sizes = [d * hidden, hidden, hidden * n_classes, n_classes]
    theta = np.concatenate([rng.uniform(-b, b, s) for b, s in zip((b1, b1, b2, b2), sizes)])
    theta = theta.astype(np.float32)
    grad, m, v = (np.zeros_like(theta) for _ in range(3))

    def views(flat):
        w1, c1, w2, c2 = np.split(flat, np.cumsum(sizes)[:-1])
        return w1.reshape(d, hidden), c1, w2.reshape(hidden, n_classes), c2

    (W1, c1, W2, c2), (G1, g1, G2, g2) = views(theta), views(grad)
    step = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        Xs, Ts = X[order], T[order]
        for s in range(0, n, batch):
            xb, tb = Xs[s:s + batch], Ts[s:s + batch]
            h = xb @ W1 + c1
            np.maximum(h, 0, out=h)
            z = h @ W2 + c2
            z -= z.max(1, keepdims=True)
            p = np.exp(z)
            p /= p.sum(1, keepdims=True)
            err = (p - tb) / len(xb)
            back = (err @ W2.T) * (h > 0)
            G2[:], g2[:] = h.T @ err, err.sum(0)
            G1[:], g1[:] = xb.T @ back, back.sum(0)
            step += 1
            m += (1 - BETA1) * (grad - m)
            v += (1 - BETA2) * (grad * grad - v)
            rate = lr * np.sqrt(1 - BETA2**step) / (1 - BETA1**step)
            theta -= rate * m / (np.sqrt(v) + EPS)
    h = np.maximum(np.asarray(Xte, np.float32) @ W1 + c1, 0)
    return (h @ W2 + c2).argmax(1)
