"""EXPLORATORY: redo real published scores. Each is a scikit-learn run that a stranger uploaded to
OpenML, with its settings and its cross-validation folds. Nobody planted anything here.

    openml_redo.py RUNS.json TASKS.json OUT.jsonl
"""

import ast
import json
import os
import sys
import time
import urllib.request
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
from scipy.io import arff  # noqa: E402

CACHE = Path("data/openml_runs/files")
SEEDS = 6


def fetch(url: str) -> Path:
    path = CACHE / url.split("://")[1].replace("/", "_")
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_bytes(urllib.request.urlopen(url, timeout=60).read())
    return path


def load_data(did: int, target: str):
    from sklearn.datasets import fetch_openml

    d = fetch_openml(data_id=did, as_frame=True, parser="liac-arff", data_home="data/openml",
                     target_column=target)
    return d.data.to_numpy(dtype=float), np.unique(d.target.astype(str), return_inverse=True)[1]


def folds(url: str) -> list:
    rows = arff.loadarff(open(fetch(url)))[0]
    kind, row, rep, fold = (rows[k] for k in ("type", "rowid", "repeat", "fold"))
    out = []
    for r in np.unique(rep):
        for f in np.unique(fold):
            here = (rep == r) & (fold == f)
            out.append((row[here & (kind == b"TRAIN")].astype(int),
                        row[here & (kind == b"TEST")].astype(int)))
    return out


def parse(value):
    """Settings are stored as JSON, or by older uploaders as Python values or bare words."""
    for read in (json.loads, ast.literal_eval):
        try:
            return read(value)
        except (TypeError, ValueError, SyntaxError):
            continue
    return value


def modern(estimator: type, recorded: dict) -> tuple[dict, list[str]]:
    """Recorded settings in today's names. Returns what could not be carried over."""
    known, dropped, out = estimator().get_params(), [], {}
    for k, v in recorded.items():
        v = parse(v)
        if k == "max_features" and v == "auto":
            v = "sqrt"  # what "auto" meant for classifiers
        elif k == "loss" and v == "deviance":
            v = "log_loss"  # same loss, renamed
        if k in ("random_state", "verbose", "n_jobs") or (k == "l1_ratio" and v is None):
            continue  # l1_ratio is unused, and may no longer be empty, unless elastic net is on
        if k in known:
            out[k] = v
        else:
            dropped.append(f"{k}={v}")
    return out, dropped


def redo(job) -> dict:
    run, task = job
    from sklearn.utils import all_estimators

    warnings.simplefilter("ignore")
    name = run["flow_name"].split(".")[-1].split("(")[0]
    row = {k: run[k] for k in ("run_id", "flow_name", "data_name", "value", "uploader",
                               "upload_time", "params")} | {"model": name}
    try:
        est = dict(all_estimators())[name]
        settings, row["dropped"] = modern(est, run["params"])
        X, y = load_data(task["did"], task["target"])
        parts, scores, t = folds(task["splits"]), [], time.time()
        random = "random_state" in est().get_params()
        first = parse(run["params"].get("random_state"))
        for s in [first if isinstance(first, int) else 0, *range(1000, 1000 + SEEDS)]:
            right = total = 0
            for a, b in parts:
                model = est(**settings, **({"random_state": s} if random else {})).fit(X[a], y[a])
                right += int((model.predict(X[b]) == y[b]).sum())
                total += len(b)
            scores.append(right / total)
            if not random or time.time() - t > 40:
                break
        return row | {"scores": scores, "rows": total}
    except Exception as e:  # keep going: a run that cannot be redone is a finding too
        return row | {"error": f"{type(e).__name__}: {e}"[:300]}


if __name__ == "__main__":
    runs, tasks = (json.loads(Path(p).read_text()) for p in sys.argv[1:3])
    with ProcessPoolExecutor(4) as ex, open(sys.argv[3], "w") as out:
        for row in ex.map(redo, [(r, tasks[str(r["task_id"])]) for r in runs]):
            out.write(json.dumps(row) + "\n")
            out.flush()
