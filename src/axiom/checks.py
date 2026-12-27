"""Black-box checks a diagnoser can buy, and the scale each result is read on.

Cost is in standard training runs. SCORER trains nothing, so it is free and every policy
gets it. Results are expressed relative to the claim so they compare across datasets.
"""

from __future__ import annotations

import numpy as np

from .pipeline import EPOCHS, Fault, run_pipeline, score

COSTS = {"RERUN": 1, "SHUFFLE": 1, "CANARY": 1, "RESCALE": 1, "TRAINEVAL": 1, "LONG": 2}
ACTIONS = tuple(COSTS)
MAX_REPS = {"RERUN": 8, "SHUFFLE": 3, "CANARY": 3, "RESCALE": 3, "TRAINEVAL": 3, "LONG": 3}


def run_check(action: str, task, fault: Fault, seed: int) -> float:
    Xtr, ytr, Xte, yte = task
    rng = np.random.RandomState(seed)
    epochs = EPOCHS
    if action == "SHUFFLE":  # nothing to learn, so anything above chance is leakage
        ytr = rng.permutation(ytr)
    elif action == "CANARY":  # the answer is a feature, so a sound pipeline scores near 1
        eye = np.eye(int(max(ytr.max(), yte.max())) + 1)
        Xtr, Xte = np.hstack([Xtr, eye[ytr]]), np.hstack([Xte, eye[yte]])
    elif action == "RESCALE":  # a normalising pipeline does not notice a change of units
        units = 10.0 ** rng.uniform(-2, 2, Xtr.shape[1])
        Xtr, Xte = Xtr * units, Xte * units
    elif action == "TRAINEVAL":  # score on the training rows
        Xte, yte = Xtr, ytr
    elif action == "LONG":  # twice the epochs
        epochs = 2 * EPOCHS
    elif action != "RERUN":
        raise ValueError(action)
    return run_pipeline(Xtr, ytr, Xte, yte, seed, fault, epochs)


def scorer_check(fault: Fault) -> bool:
    """True if the scoring function is not accuracy. A hand-made case with a known answer."""
    y = np.array([0] * 9 + [1])
    return abs(score(y, np.zeros(10, int), fault) - 0.9) > 1e-9


def feature(action: str, value, claim: float, claim_sd: float, chance: float):
    """Put a raw score on a scale that transfers between datasets."""
    value = np.asarray(value, float)
    if action in ("RERUN", "RESCALE", "LONG"):
        return np.arcsinh((value - claim) / max(claim_sd, 0.004))
    if action == "SHUFFLE":
        return (value - chance) / max(claim - chance, 0.05)
    if action == "CANARY":
        return np.log10(1 - value + 0.003)
    return np.log10((1 - value + 0.003) / (1 - claim + 0.003))  # TRAINEVAL
