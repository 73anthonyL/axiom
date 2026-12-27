"""Known-answer probes: made-up inputs on which a sound pipeline's score is known in advance.

A real dataset only says a score is lower than hoped. A probe says what the score must be, so a
failed probe is direct evidence of a bug, on any dataset and without comparing to the claim.
"""

from __future__ import annotations

import numpy as np

K = 10


def _onehot(rng, y, unit=1.0):
    return unit * (np.eye(K)[y] + 0.05 * rng.normal(size=(len(y), K)))


def _balanced(rng, n):
    return rng.permutation(np.arange(n) % K)


def memorise(rng):
    """Random labels, scored on the training rows. Sound: 1. Corrupted labels: 1 - noise rate."""
    X, y = rng.normal(size=(300, 300)), rng.integers(K, size=300)
    return X, y, X, y


def few(rng):
    """An easy task with very few rows, so only a full training schedule solves it."""
    y, z = _balanced(rng, 64), _balanced(rng, 600)
    return _onehot(rng, y), y, _onehot(rng, z), z


def units(rng):
    """The easy task in tiny units, which only a normalising pipeline can learn in time."""
    y, z = _balanced(rng, 600), _balanced(rng, 600)
    return _onehot(rng, y, 1e-3), y, _onehot(rng, z, 1e-3), z


def scorer(rng):
    """A solved task whose test labels are wrong on exactly 150 of 600 rows, all in one class."""
    y, seen = _balanced(rng, 600), np.repeat([0, 1], [450, 150])
    stated = np.where(seen == 1, 2, 0)
    order = rng.permutation(600)
    return _onehot(rng, y), y, _onehot(rng, seen[order]), stated[order]


def leak(rng):
    """Random labels, scored on fresh random rows. Sound: chance. Test rows in training: more."""
    X, y = rng.normal(size=(300, 50)), rng.integers(K, size=300)
    return X, y, rng.normal(size=(600, 50)), rng.integers(K, size=600)


def shape(rng):
    """XOR of a row's level and its left-right contrast. Needs a nonlinearity and raw levels."""
    side = np.repeat([1, -1], 5)

    def draw(n):
        a, b = rng.choice([-1, 1], n), rng.choice([-1, 1], n)
        return a[:, None] + b[:, None] * side + 0.3 * rng.normal(size=(n, 10)), (a * b > 0) * 1

    return *draw(600), *draw(600)


def overlap(_):
    """Overlapping classes on fixed data. The sound range is measured, not derived: it needs a
    trusted implementation of the same model, which the other probes do not."""
    fixed = np.random.default_rng(12345)
    centres = 0.7 * fixed.normal(size=(K, 20))
    y, z = fixed.integers(K, size=700), fixed.integers(K, size=600)
    return (centres[y] + fixed.normal(size=(700, 20)), y,
            centres[z] + fixed.normal(size=(600, 20)), z)


# Probe, and the interval of scores a sound pipeline may produce.
PROBES = {
    "MEMORISE": (memorise, 0.99, 1.0),
    "FEW": (few, 0.90, 1.0),  # 600 sound runs: lowest score 0.900
    "UNITS": (units, 0.99, 1.0),
    "SCORER": (scorer, 0.745, 0.755),
    "LEAK": (leak, 0.05, 0.16),
    "SHAPE": (shape, 0.95, 1.0),
    "OVERLAP": (overlap, 0.78, 0.86),
}


def run_probe(name: str, pipe, seed: int) -> float:
    return pipe(*PROBES[name][0](np.random.default_rng(seed)), seed)


def passed(name: str, value: float) -> bool:
    _, lo, hi = PROBES[name]
    return lo - 1e-9 <= value <= hi + 1e-9


def relative_cost(name: str, train_rows: int = 700) -> float:
    """Training work compared with one run of the experiment, at the same number of epochs."""
    return len(PROBES[name][0](np.random.default_rng(0))[1]) / train_rows


def verdict(probe_values: dict, reruns, claim: float, tolerance: float) -> str:
    """BUG if any probe fails. Otherwise the reruns decide whether the claim stands."""
    if not all(passed(k, v) for k, v in probe_values.items()):
        return "BUG"
    return "LUCK" if abs(np.mean(reruns) - claim) <= tolerance else "CLAIM"
