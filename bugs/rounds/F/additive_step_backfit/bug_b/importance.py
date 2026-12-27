"""How much each column moves the scores, read off the fitted step functions."""
import numpy as np


def column_importance(model, codes):
    """Mean absolute contribution of every column over rows and classes."""
    out = np.zeros(codes.shape[1])
    for j in range(codes.shape[1]):
        out[j] = float(np.mean(np.abs(model.contribution(j, codes[:, j]))))
    return out


def ranked_columns(model, codes, top=None):
    """Column indices from most to least influential, with their importances."""
    values = column_importance(model, codes)
    order = np.argsort(-values, kind="stable")
    if top is not None:
        order = order[:top]
    return [(int(j), float(values[j])) for j in order]


def describe_column(model, binner, j):
    """The step function of one column as (lower edge, upper edge, values) rows."""
    cuts = np.concatenate([[-np.inf], binner.edges[j], [np.inf]])
    table = model.tables[j]
    return [(float(cuts[b]), float(cuts[b + 1]), table[b].copy())
            for b in range(table.shape[0])]
