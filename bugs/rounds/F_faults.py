"""Eight realistic ways a team's copy of a data set can differ from the one a paper used."""

import numpy as np


def _some_columns(d, low, high, rng):
    """Draw a sorted set of between low and high (fractions) of the d columns, never fewer than one."""
    n = int(round(d * rng.uniform(low, high)))
    return np.sort(rng.choice(d, size=min(max(n, 1), d), replace=False))


def training_download_cut_short(Xtr, ytr, Xte, yte, rng):
    """The training file is ordered by one of its measurements and the download stopped part-way, so
    the rows at the far end of that ordering are missing; nobody compared the row count."""
    Xtr, ytr, Xte, yte = Xtr.copy(), ytr.copy(), Xte.copy(), yte.copy()
    varied = [j for j in range(Xtr.shape[1]) if len(np.unique(Xtr[:, j])) > 10]
    column = rng.choice(varied) if varied else rng.randint(Xtr.shape[1])
    order = np.argsort(Xtr[:, column], kind="stable")
    if rng.rand() < 0.5:
        order = order[::-1]
    size = int(len(ytr) * rng.uniform(0.5, 0.75))
    while size < len(ytr) and len(np.unique(ytr[order[:size]])) < 2:
        size += 1
    keep = np.sort(order[:size])
    return Xtr[keep], ytr[keep], Xte, yte


def test_columns_slipped_by_one(Xtr, ytr, Xte, yte, rng):
    """The test file was written with one field moved to a later position, so every column between its
    old and new place sits one to the left of where the training file has it; there is no header."""
    Xtr, ytr, Xte, yte = Xtr.copy(), ytr.copy(), Xte.copy(), yte.copy()
    d = Xte.shape[1]
    width = min(max(int(round(d * rng.uniform(0.1, 0.25))), 2), d)
    start = rng.randint(d - width + 1)
    block = np.arange(start, start + width)
    Xte[:, block] = Xte[:, np.roll(block, -1)]
    return Xtr, ytr, Xte, yte


def labels_before_adjudication(Xtr, ytr, Xte, yte, rng):
    """Both files carry the first annotator's labels, not the adjudicated ones, so some rows have the
    label of the class most like their own; the two label sets sit side by side in the archive."""
    Xtr, ytr, Xte, yte = Xtr.copy(), ytr.copy(), Xte.copy(), yte.copy()
    classes = np.unique(ytr)
    spread = Xtr.std(axis=0)
    spread[spread == 0] = 1.0
    centres = np.array([(Xtr[ytr == c] / spread).mean(axis=0) for c in classes])
    distance = ((centres[:, None] - centres[None]) ** 2).sum(axis=2)
    np.fill_diagonal(distance, np.inf)
    lookalike = {c: classes[i] for c, i in zip(classes, distance.argmin(axis=1))}
    rate = rng.uniform(0.05, 0.13)
    for y in (ytr, yte):
        wrong = np.flatnonzero(rng.rand(len(y)) < rate)
        y[wrong] = [lookalike.get(c, c) for c in y[wrong]]
    return Xtr, ytr, Xte, yte


def test_blanks_read_as_zero(Xtr, ytr, Xte, yte, rng):
    """Some test measurements were never taken and are blank in the file; the paper filled them in, but
    the loader the team used turns a blank into 0."""
    Xtr, ytr, Xte, yte = Xtr.copy(), ytr.copy(), Xte.copy(), yte.copy()
    columns = _some_columns(Xte.shape[1], 0.25, 0.5, rng)
    rate = rng.uniform(0.15, 0.35)
    blank = rng.rand(len(Xte), len(columns)) < rate
    Xte[:, columns] = np.where(blank, 0.0, Xte[:, columns])
    return Xtr, ytr, Xte, yte


def one_site_in_other_units(Xtr, ytr, Xte, yte, rng):
    """One of the sites that supplied test rows reports some quantities in imperial and the others in
    metric, and the conversion step in the paper's preparation script was not run."""
    Xtr, ytr, Xte, yte = Xtr.copy(), ytr.copy(), Xte.copy(), yte.copy()
    columns = _some_columns(Xte.shape[1], 0.3, 0.6, rng)
    factors = np.array([2.54, 1 / 2.54, 2.2046, 1 / 2.2046, 1.6093, 1 / 1.6093, 3.2808, 1 / 3.2808])
    site = rng.rand(len(Xte)) < rng.uniform(0.25, 0.5)
    Xte[np.ix_(site, columns)] *= rng.choice(factors, size=len(columns))
    return Xtr, ytr, Xte, yte


def tables_pasted_out_of_step(Xtr, ytr, Xte, yte, rng):
    """The features come from two tables put side by side by row position; the second table lacks one
    row, so from there on its columns belong to the next record, in the training and the test file."""
    Xtr, ytr, Xte, yte = Xtr.copy(), ytr.copy(), Xte.copy(), yte.copy()
    d = Xtr.shape[1]
    first = d - min(max(int(round(d * rng.uniform(0.3, 0.5))), 1), d)
    for X in (Xtr, Xte):
        gap = int(len(X) * rng.uniform(0.1, 0.5))
        X[gap:, first:] = np.roll(X[gap:, first:], -1, axis=0)
    return Xtr, ytr, Xte, yte


def test_split_from_another_release(Xtr, ytr, Xte, yte, rng):
    """The training file is from one release and the test file from a later one that was split again with
    a new seed, so part of the test file is rows that are also in the training file."""
    Xtr, ytr, Xte, yte = Xtr.copy(), ytr.copy(), Xte.copy(), yte.copy()
    n = min(int(len(yte) * rng.uniform(0.35, 0.7)), len(ytr))
    into = rng.choice(len(yte), size=n, replace=False)
    source = rng.choice(len(ytr), size=n, replace=False)
    Xte[into], yte[into] = Xtr[source], ytr[source]
    return Xtr, ytr, Xte, yte


def batches_rescaled_on_export(Xtr, ytr, Xte, yte, rng):
    """The export tool stretches every column to the range 0 to 1 using the smallest and largest value in
    the batch it is writing; the training file went out as one batch and the test file as several."""
    def stretch(X):
        low, high = X.min(axis=0), X.max(axis=0)
        return np.round((X - low) / np.where(high > low, high - low, 1.0), 4)

    batches = np.array_split(Xte, rng.randint(2, 7))
    test = np.vstack([stretch(batch) for batch in batches if len(batch)])
    return stretch(Xtr), ytr.copy(), test, yte.copy()


BLIND_BUGS = {f.__name__: f for f in (
    training_download_cut_short,
    test_columns_slipped_by_one,
    labels_before_adjudication,
    test_blanks_read_as_zero,
    one_site_in_other_units,
    tables_pasted_out_of_step,
    test_split_from_another_release,
    batches_rescaled_on_export,
)}
