"""Entry point for the soft decision tree."""
import numpy as np

from fit import fit_tree
from scaling import standardise_split
from scoring import accuracy, predict_labels
from settings import DEFAULT


def pipeline(Xtr, ytr, Xte, yte, seed) -> float:
    """Train on (Xtr, ytr) and return plain accuracy on (Xte, yte)."""
    cfg = DEFAULT
    ytr = np.asarray(ytr).astype(np.int64)
    yte = np.asarray(yte).astype(np.int64)
    n_classes = int(ytr.max()) + 1
    Ztr, Zte = standardise_split(Xtr, Xte)
    tree, _ = fit_tree(Ztr, ytr, n_classes, cfg, seed)
    return accuracy(predict_labels(tree, Zte), yte)
