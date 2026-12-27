"""Weighted k-nearest-neighbour voting and the choice of k."""
import numpy as np

from distances import chunked_squared_distances, nearest, squared_distances

CANDIDATES = (1, 3, 5, 9, 15, 25)


def vote(idx, dist, labels, n_classes):
    """Each neighbour votes with weight exp(-(d - d_nearest))."""
    weights = np.exp(-(dist - dist[:, :1]))
    scores = np.zeros((len(idx), n_classes))
    rows = np.repeat(np.arange(len(idx))[:, None], idx.shape[1], axis=1)
    np.add.at(scores, (rows, labels[idx]), weights)
    return scores.argmax(axis=1)


def select_k(E, y, n_classes, candidates=CANDIDATES):
    """Leave-one-out accuracy on the training set; ties go to the smaller k."""
    D = squared_distances(E, E)
    np.fill_diagonal(D, np.inf)
    largest = min(max(candidates), len(E) - 1)
    idx, dist = nearest(D, largest)
    best_k, best_acc = candidates[0], -1.0
    for k in candidates:
        if k > largest:
            break
        acc = np.mean(vote(idx[:, :k], dist[:, :k], y, n_classes) == y)
        if acc > best_acc:
            best_k, best_acc = k, acc
    return best_k


def classify(E_ref, y_ref, E_query, k, n_classes):
    predicted = np.empty(len(E_query), dtype=np.int64)
    for start, block in chunked_squared_distances(E_query, E_ref):
        idx, dist = nearest(block, k + 1)
        idx, dist = idx[:, 1:], dist[:, 1:]  # leave out the point itself
        predicted[start:start + len(block)] = vote(idx, dist, y_ref, n_classes)
    return predicted
