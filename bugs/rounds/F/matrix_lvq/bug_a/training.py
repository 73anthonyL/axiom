"""Mini-batch training of a matrix LVQ model."""

from optim import MomentumSGD


def run_epoch(model, opt, X, y, settings, rng):
    """One shuffled pass over the rows; returns the mean cost."""
    order = rng.permutation(X.shape[0])
    total = 0.0
    for start in range(0, order.size, settings.batch_size):
        rows = order[start : start + settings.batch_size]
        cost, grads = model.gradients(X[rows], y[rows], settings.slope)
        opt.step(grads)
        model.normalise()
        total += cost * rows.size
    return total / order.size


def fit(model, train_set, test_set, settings, rng):
    """Train ``model`` in place for ``settings.epochs`` epochs.

    Both sets are (X, y) pairs. Returns one record per epoch with the mean
    training cost and the test accuracy after that epoch.
    """
    X, y = train_set
    rates = {"prototypes": settings.lr_prototypes, "metric": settings.lr_metric}
    opt = MomentumSGD(model.parameters(), rates, settings.momentum)

    history = []
    for epoch in range(settings.epochs):
        cost = run_epoch(model, opt, X, y, settings, rng)
        history.append(
            {"epoch": epoch, "cost": cost, "test_accuracy": model.accuracy(*test_set)}
        )
    return history
