"""Random row and column subsets for the trees."""

import numpy as np


class TreeSampler:
    """Draws the rows and columns that each new tree may use."""

    def __init__(self, n_rows, n_columns, config, seed):
        self.n_rows = n_rows
        self.n_columns = n_columns
        self.rows_per_tree = max(1, int(round(config.row_fraction * n_rows)))
        self.columns_per_tree = max(1, int(round(config.column_fraction * n_columns)))
        self.seed = seed

    def draw(self):
        """Return sorted row and column indices for the next tree."""
        rng = np.random.default_rng(self.seed)
        rows = rng.choice(self.n_rows, self.rows_per_tree, replace=False)
        columns = rng.choice(self.n_columns, self.columns_per_tree, replace=False)
        return np.sort(rows), np.sort(columns)
