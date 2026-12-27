"""Random rows and columns for the members of the ensemble."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Draw:
    """What one member sees.

    ``rows`` are the training rows, with repeats; ``left_out`` are the rows that
    were never picked; ``columns`` is the sorted column subset.
    """

    rows: np.ndarray
    left_out: np.ndarray
    columns: np.ndarray


def bootstrap_rows(y, rng):
    """Sample every class with replacement, as often as it has rows."""
    parts = []
    for c in np.unique(y):
        members = np.flatnonzero(y == c)
        parts.append(rng.choice(members, size=members.size, replace=True))
    return np.concatenate(parts)


def random_columns(n_columns, fraction, rng):
    """Sorted random subset holding the given fraction of the columns."""
    size = max(1, int(round(fraction * n_columns)))
    return np.sort(rng.choice(n_columns, size=size, replace=False))


def draw_member(y, n_columns, fraction, rng):
    """Rows and columns for one member."""
    rows = bootstrap_rows(y, rng)
    return Draw(
        rows=rows,
        left_out=np.setdiff1d(np.arange(y.size), rows),
        columns=random_columns(n_columns, fraction, rng),
    )
