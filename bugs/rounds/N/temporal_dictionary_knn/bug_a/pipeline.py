"""Nearest neighbour classifier on bags of symbolic Fourier words.

Every row is read as a series of its columns and turned into a bag of words and bigrams.
The label of the training row with the largest histogram intersection is predicted.
Nothing here is random, so the seed is not used.
"""

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.preprocessing import StandardScaler

from tde_sfa import _TDE_SFA

WINDOW = 8


def intersection(first, second):
    """Histogram intersection of all pairs of two sparse count matrices."""
    total = np.zeros((first.shape[0], second.shape[0]))
    for level in range(1, int(min(first.max(), second.max())) + 1):
        a = (first >= level).astype(np.float64)
        b = (second >= level).astype(np.float64)
        total += (a @ b.T).toarray()
    return total


def pipeline(Xtr, ytr, Xte, yte, seed):
    scaler = StandardScaler().fit(Xtr)
    Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)

    window = min(WINDOW, Xtr.shape[1] // 2 * 2)
    sfa = _TDE_SFA(word_length=window, window_size=window, norm=True, bigrams=True)
    bags = [sfa.fit_transform(Xtr), sfa.transform(Xte)]

    # one column for every word that was seen
    words = np.unique(np.concatenate([keys1 for keys1, _, _, _ in bags]))
    counts = [
        csr_matrix(
            (count.astype(np.int64), np.searchsorted(words, keys1), offsets),
            shape=(len(offsets) - 1, len(words)),
        )
        for keys1, _, count, offsets in bags
    ]
    nearest = intersection(counts[1], counts[0]).argmax(axis=1)
    return float(np.mean(ytr[nearest] == yte))
