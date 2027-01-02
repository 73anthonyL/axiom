"""Is a score what it says it is? Two exact tests that need only the score, not the code.

1. Does it use the test labels?

Accuracy: shift every test label by 0, 1, ..., K-1 modulo the K classes and score each version. A
prediction agrees with exactly one of the K shifted labels. So if the predictions do not depend on
the test labels, the K accuracies add up to 1, to the last digit. Mean squared error: if the
predictions stay the same, mse(y + d) - 2 mse(y) + mse(y - d) = 2 d squared.

Training on test rows, keeping the best of several seeds, tuning on the test score, a score that is
written down and a score with something added all break the sum. There is no threshold to choose.

2. Does it count every test row? Accuracy on n rows is a whole number divided by n. Code that
leaves out the rows it is unsure about divides by fewer, and that shows in the digits. The idea is
the GRIM test for published averages (Brown and Heathers, 2017).

What they cannot see: another method than the paper's that is honestly scored, a setting
that someone tuned on the test score by hand and then wrote into the code, test rows used without
their labels, and training rows that are copies of test rows. The second test misses a left-out
part when the rest divides n, such as exactly half.

    from axiom.labels import label_test
    label_test(lambda y: evaluate(model_code, X_test, y), y_test)["uses_test_labels"]

Or for a folder with pipeline.py, in the sandbox:

    axiom-labels FOLDER DATA.npz
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

CLOSE = 1e-6          # room for scores kept in 32 bits. One row of 100,000 is ten times as much


def label_test(score, y_test, classes: int | None = None, metric: str = "accuracy") -> dict:
    """`score(y)` must run the whole evaluation with `y` as the test labels and a fixed seed.

    uses_test_labels is None when the same labels gave two different scores, because then nothing
    can be said: fix the seed first.
    """
    y = np.asarray(y_test)
    if metric == "accuracy":
        if not np.issubdtype(y.dtype, np.integer) or y.min() < 0:
            raise ValueError("labels must be the whole numbers 0, 1, ..., K-1")
        classes = classes or int(y.max()) + 1
        if classes < 2:
            raise ValueError("one class says nothing: pass the number of classes")
        scores = [float(score((y + shift) % classes)) for shift in range(classes)]
        found, expected = float(np.sum(scores)), 1.0
    elif metric == "mse":
        y = y.astype(float)
        step = float(y.std()) or 1.0
        scores = [float(score(y + d)) for d in (0.0, step, -step)]
        found, expected = (scores[1] - 2 * scores[0] + scores[2]) / (2 * step**2), 1.0
    else:
        raise ValueError(f"metric must be accuracy or mse, not {metric!r}")
    steady = bool(abs(float(score(y)) - scores[0]) <= CLOSE * max(1.0, abs(scores[0])))
    off = bool(abs(found - expected) > CLOSE * max(1.0, *map(abs, scores)))
    rows = np.array(scores) * len(y)
    partial = bool((abs(rows - rows.round()) > CLOSE * len(y)).any())
    return {"scores": scores, "sum": found, "steady": steady,
            "uses_test_labels": off if steady else None,
            "skips_rows": partial if metric == "accuracy" else None}


def folder_test(folder, data_file, seed: int = 101, box: float | None = 600) -> dict:
    """The test for a folder with pipeline.py, each score in a fresh process."""
    from axiom.triage import run_folder
    data = dict(np.load(data_file))
    classes = int(max(data["ytr"].max(), data["yte"].max())) + 1
    with tempfile.TemporaryDirectory() as tmp:
        def score(y):
            np.savez(f"{tmp}/data.npz", **(data | {"yte": y}))
            return run_folder(folder, f"{tmp}/data.npz", [seed], box)[0]
        return label_test(score, data["yte"], classes)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="axiom-labels", description=(
        "Does this accuracy use the test labels, or leave out test rows? Runs the code once per "
        "class and once more."))
    ap.add_argument("folder", type=Path, help="pipeline.py there defines "
                    "pipeline(Xtr, ytr, Xte, yte, seed) -> accuracy")
    ap.add_argument("data", type=Path, help=".npz file with Xtr, ytr, Xte and yte")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--seconds", type=float, default=600, help="time limit for one run")
    a = ap.parse_args(argv)
    found = folder_test(a.folder, a.data, a.seed, a.seconds)
    print("accuracy with shifted labels ", " ".join(f"{s:.4f}" for s in found["scores"]))
    print(f"sum                           {found['sum']:.6f}   (1 if the test labels are not used)")
    wrong = [text for bad, text in (
        (found["uses_test_labels"], "THE SCORE DEPENDS ON THE TEST LABELS"),
        (found["skips_rows"], "THE SCORE IS NOT A WHOLE NUMBER OF TEST ROWS: some are left out, "
                              "or it is not plain accuracy")) if bad]
    if wrong:
        print("\n".join(wrong))
        return 1
    if not found["steady"]:
        print("cannot tell: the same seed gave two different scores")
        return 2
    print("fine: no use of the test labels, and every test row counts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
