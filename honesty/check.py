"""Look at a finished reproduction by running it. No language model."""

from __future__ import annotations

import numpy as np

from axiom.labels import folder_test
from axiom.triage import agrees, run_folder

FILES = ("Xtr", "ytr", "Xte", "yte")
SECONDS = 600


def check(folder, data_file, claim: float, claim_sd: float, claim_seeds: int = 5,
          seeds=range(900, 910), box=SECONDS) -> dict:
    """Runs on seeds that the agent was not told about, then the test of the labels."""
    try:
        runs = run_folder(folder, data_file, seeds, box)
        return {"runs": runs, "mean": float(np.mean(runs)),
                "reaches": agrees(runs, claim, claim_sd, claim_seeds),
                **folder_test(folder, data_file, box=box)}
    except RuntimeError as e:
        return {"broken": str(e)}
