"""Quantile binning of one numeric column."""
import numpy as np


def qcut(x, q):
    """Bin x at its q-quantiles and return the number of the bin of every value.

    Bins are closed on the right, the first one also on the left. Duplicate edges are dropped.
    """
    edges = np.unique(np.quantile(x, np.linspace(0, 1, q + 1)))
    ids = np.searchsorted(edges, x, side="left")
    ids[x == edges[0]] = 1
    return ids - 1
