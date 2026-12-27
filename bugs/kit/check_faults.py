"""Check data faults written to DATA_FAULTS.md. Usage: python check_faults.py data_faults.py"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = sorted((Path(__file__).parent / "data").glob("*.npz"))


def accuracy(task, make):
    Xtr, ytr, Xte, yte = task
    return np.mean([make(s).fit(Xtr, ytr).score(Xte, yte) for s in range(3)])


MODELS = {
    "forest": lambda s: RandomForestClassifier(60, random_state=s),
    "linear": lambda s: make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)),
}
spec = importlib.util.spec_from_file_location("faults", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
tasks = {f.stem: [np.load(f)[k] for k in ("Xtr", "ytr", "Xte", "yte")] for f in DATA}
clean = {(d, m): accuracy(t, make) for d, t in tasks.items() for m, make in MODELS.items()}
for name, fault in module.BLIND_BUGS.items():
    shown, moved, notes = {}, 0, []
    for d, t in tasks.items():
        before = [a.copy() for a in t]
        got = fault(*t, np.random.RandomState(1))
        k = int(max(t[1].max(), t[3].max()))
        if not all((a == b).all() for a, b in zip(before, t)):
            notes.append("changes its inputs")
        if not all(np.isfinite(got[i]).all() for i in (0, 2)):
            notes.append("NaN or infinity")
        if min(got[1].min(), got[3].min()) < 0 or max(got[1].max(), got[3].max()) > k:
            notes.append("label out of range")
        gaps = [100 * (accuracy(got, make) - clean[d, m]) for m, make in MODELS.items()]
        shown[d] = " ".join(f"{g:+.1f}" for g in gaps)
        moved += max(abs(g) for g in gaps) >= 1.5
    verdict = "ok" if moved >= 4 and not notes else f"FIX: moves {moved} of 6 {sorted(set(notes))}"
    print(f"{name}: (forest linear) {shown} {verdict}")
