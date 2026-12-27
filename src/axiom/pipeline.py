"""The experiment being reproduced: a small MLP, with optional planted faults.

`run_pipeline` is the black box. A diagnoser may call it with modified inputs but never
sees `Fault`. A fault is deterministic per case (it uses `Fault.seed`, not the run seed),
because a real bug does not change when an experiment is rerun.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_openml, load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .mlp import fit_predict

DATA_HOME = Path(__file__).resolve().parents[2] / "data" / "openml"
OPENML_IDS = {
    "segment": 36, "satimage": 182, "vehicle": 54, "phoneme": 1489, "waveform": 60,
    "spambase": 44, "yeast": 181, "pendigits": 32, "mfeat_morph": 18,
}
DATASETS = ("digits", *OPENML_IDS)
# Reserved for the final test. No diagnosis has been run on these.
FINAL_IDS = {
    "mfeat_zernike": 22, "wall_robot": 1497, "steel_plates": 40982, "gesture": 4538,
    "qsar_biodeg": 1494, "eeg_eye": 1471, "wine_red": 40691, "har": 1478,
}
FINAL_DATASETS = tuple(FINAL_IDS)
TRAIN_MAX, TEST_MAX, EPOCHS, HIDDEN = 700, 600, 30, 32

BUGS = ("label_noise", "leak", "undertrain", "no_norm", "misalign", "wrong_metric")
CAUSES = (*BUGS, "seed_luck", "false_claim")


@dataclass(frozen=True)
class Fault:
    kind: str = "none"
    severity: float = 0.0
    seed: int = 0


@lru_cache(maxsize=None)
def load_task(name: str):
    """Return (Xtr, ytr, Xte, yte): one frozen, stratified subsample per dataset."""
    if name == "digits":
        X, y = load_digits(return_X_y=True)
    else:
        d = fetch_openml(data_id=(OPENML_IDS | FINAL_IDS)[name], as_frame=True, parser="auto",
                         data_home=str(DATA_HOME))
        X, y = d.data.to_numpy(dtype=float), d.target.astype(str).to_numpy()
    y = np.unique(y, return_inverse=True)[1]
    n_test = min(TEST_MAX, int(0.4 * len(y)))
    n_train = min(TRAIN_MAX, len(y) - n_test)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, train_size=n_train, test_size=n_test, stratify=y, random_state=0)
    return Xtr, ytr, Xte, yte


def score(y_true, y_pred, fault: Fault = Fault()) -> float:
    """Accuracy, unless the planted fault reports macro recall under the same name."""
    if fault.kind == "wrong_metric":
        return float(np.mean([np.mean(y_pred[y_true == c] == c) for c in np.unique(y_true)]))
    return float(np.mean(y_true == y_pred))


def run_pipeline(Xtr, ytr, Xte, yte, seed: int, fault: Fault = Fault(), epochs: int = EPOCHS):
    frng = np.random.RandomState(fault.seed)
    n_classes = int(max(ytr.max(), yte.max())) + 1
    if fault.kind == "label_noise":
        hit = frng.rand(len(ytr)) < fault.severity
        ytr = np.where(hit, (ytr + frng.randint(1, n_classes, len(ytr))) % n_classes, ytr)
    elif fault.kind == "leak":
        idx = frng.permutation(len(yte))[: int(round(fault.severity * len(yte)))]
        Xtr, ytr = np.vstack([Xtr, Xte[idx]]), np.concatenate([ytr, yte[idx]])
    elif fault.kind == "undertrain":
        epochs = max(1, int(round(epochs * fault.severity)))
    if fault.kind != "no_norm":
        scaler = StandardScaler().fit(Xtr)
        Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)
    if fault.kind == "misalign":
        k = max(2, int(round(fault.severity * Xte.shape[1])))
        cols = frng.permutation(Xte.shape[1])[:k]
        Xte = Xte.copy()
        Xte[:, cols] = Xte[:, np.roll(cols, 1)]
    return score(yte, fit_predict(Xtr, ytr, Xte, n_classes, seed, epochs, HIDDEN), fault)
