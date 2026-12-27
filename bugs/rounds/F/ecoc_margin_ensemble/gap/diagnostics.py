"""Summaries of a code matrix and of the fitted binary learners."""
import numpy as np


def column_balance(M):
    """Number of positive, negative and unused classes in every column."""
    return np.stack([(M > 0).sum(axis=0), (M < 0).sum(axis=0), (M == 0).sum(axis=0)])


def codeword_usage(M):
    """How many binary problems each class takes part in."""
    return np.abs(M).sum(axis=1).astype(int)


def validate_code(M):
    """Every column must separate something and every class must be encoded."""
    balance = column_balance(M)
    if (balance[0] == 0).any() or (balance[1] == 0).any():
        raise ValueError("a binary problem lacks one of its two sides")
    if (codeword_usage(M) == 0).any():
        raise ValueError("a class takes part in no binary problem")
    if len(np.unique(M, axis=0)) != len(M):
        raise ValueError("two classes share a codeword")
    return M


def binary_errors(F, T):
    """Error rate of each binary learner on the rows that belong to its problem."""
    used = T != 0
    wrong = (np.sign(F) != T) & used
    return wrong.sum(axis=0) / np.maximum(used.sum(axis=0), 1)


def describe(M):
    """A short text summary of the code."""
    n_classes, length = M.shape
    zeros = float(np.mean(M == 0))
    return f"{n_classes} classes, {length} problems, {100 * zeros:.0f}% zero entries"
