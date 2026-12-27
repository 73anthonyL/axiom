"""Validation of the input data."""

import numpy as np
from sklearn.utils.validation import check_array, check_consistent_length

_MESSAGE_X_Y_ROWS = "X and y must have same number of rows"
_LABELS_NOT_0_1_ERROR_MESSAGE = "Supplied y labels are not 0 or 1"


def _validate_and_reformat_input(X, y, enforce_binary_labels=False, *, sensitive_features):
    """Validate input data and return the data in an appropriate format.

    Parameters
    ----------
    X : numpy.ndarray
        The feature matrix
    y : numpy.ndarray or list
        The label vector. Must be of shape (n,) or (n,1).
    enforce_binary_labels : bool
        If True, raise an exception if `y` contains values other than 0 and 1.
        Default is False.
    sensitive_features : numpy.ndarray or list
        The sensitive feature vector

    Returns
    -------
    Tuple(numpy.ndarray, numpy.ndarray, numpy.ndarray)
        The validated and reformatted X, y and sensitive_features.

    """
    y = np.asarray(y)
    if not (y.ndim == 1 or (y.ndim == 2 and y.shape[1] == 1)):
        raise ValueError(f"`y` must be of shape (n,) or (n,1), got y of shape=({y.shape}).")
    if enforce_binary_labels and not set(np.unique(y)).issubset({0, 1}):
        raise ValueError(_LABELS_NOT_0_1_ERROR_MESSAGE)
    y = check_array(y.reshape(-1), ensure_2d=False, dtype="numeric", ensure_all_finite=False)

    result_X = check_array(X, dtype=None, ensure_all_finite=False, allow_nd=True)

    if y.shape[0] != result_X.shape[0]:
        raise ValueError(_MESSAGE_X_Y_ROWS)

    check_consistent_length(X, sensitive_features)
    sensitive_features = check_array(sensitive_features, ensure_2d=False, dtype=None)

    return (result_X, y, sensitive_features.squeeze())
