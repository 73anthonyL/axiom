"""A small table of named columns and the few operations on it that are needed here."""

import numpy as np


class DataFrame:
    def __init__(self, data):
        self.data = {name: np.asarray(column) for name, column in data.items()}

    @classmethod
    def from_array(cls, X):
        return cls({f"col_{j}": X[:, j] for j in range(X.shape[1])})

    def to_numpy(self):
        return np.column_stack(list(self.data.values()))


def is_dataframe(obj):
    return isinstance(obj, DataFrame)


def shape(obj):
    columns = list(obj.data.values())
    return len(columns[0]), len(columns)


def select_rows(obj, idx):
    idx = np.asarray(idx)
    return DataFrame({name: column[idx] for name, column in obj.data.items()})


def head(obj, n=5):
    return select_rows(obj, np.arange(shape(obj)[0])[:n])


def sample(obj, n, seed=None):
    """Random rows without replacement; the seed starts a RandomState."""
    random_state = np.random.RandomState(seed)
    return select_rows(obj, random_state.choice(shape(obj)[0], size=n, replace=False))
