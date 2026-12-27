"""Black-box checks a diagnoser can buy, and the scale each result is read on.

Each costs one standard training run. Results are expressed relative to the claim so they
compare across datasets. `pipe` is any callable (Xtr, ytr, Xte, yte, seed) -> score.
"""

from __future__ import annotations

import numpy as np

COSTS = {"RERUN": 1, "SHUFFLE": 1, "CANARY": 1, "RESCALE": 1, "TRAINEVAL": 1}
ACTIONS = tuple(COSTS)
MAX_REPS = {"RERUN": 8, "SHUFFLE": 2, "CANARY": 2, "RESCALE": 2, "TRAINEVAL": 2}


def run_check(action: str, task, pipe, seed: int) -> float:
    Xtr, ytr, Xte, yte = task
    rng = np.random.RandomState(seed)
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
    elif action != "RERUN":
        raise ValueError(action)
    return pipe(Xtr, ytr, Xte, yte, seed)


def feature(action: str, value, claim: float, claim_sd: float, chance: float):
    """Put a raw score on a scale that transfers between datasets."""
    value = np.asarray(value, float)
    if action in ("RERUN", "RESCALE"):
        return np.arcsinh((value - claim) / max(claim_sd, 0.004))
    if action == "SHUFFLE":
        return (value - chance) / max(claim - chance, 0.05)
    if action == "CANARY":
        return np.log10(1 - value + 0.003)
    return np.log10((1 - value + 0.003) / (1 - claim + 0.003))  # TRAINEVAL
