"""Do the prepared files still agree with the dataset they were made from?

`audit.py` compares the training file with the test file, so it cannot see damage that both share.
This check needs a third thing: the source table, as published.
"""

from __future__ import annotations


def compare_with_source(X, y, X_source, y_source, tol: float = 1e-6) -> dict:
    """Look every prepared row up in the source table. X and y hold the training and test rows.

    Returns
        labels_differ       indices of prepared rows whose measurements are in the source, but not
                            with this label
        rows_missing        indices of prepared rows whose measurements are not in the source
        columns_out_of_step sorted column indices that, left out, make most missing rows findable
                            again; empty when no such set of columns is found

    The columns have the same order and units in both tables. The rows may be in any order, the
    source may have more rows, and rows may repeat.
    """
    raise NotImplementedError("yours to write: see docs/exercises/SOURCE_CHECK.md")
