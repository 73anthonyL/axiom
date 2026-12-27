"""
Abstract base class for whole-series/collection anomaly detectors.

    class name: BaseCollectionAnomalyDetector

Defining methods:
    fitting                 - fit(self, X, y)
    predicting              - predict(self, X)

Data validation:
    data processing         - _preprocess_collection(self, X, store_metadata=True)
    shape verification      - _check_shape(self, X)
"""

__all__ = ["BaseCollectionAnomalyDetector"]

from abc import ABC, abstractmethod
from typing import final

import numpy as np
from sklearn.base import BaseEstimator, clone


def _clone_estimator(base_estimator, random_state=None):
    """Clone an estimator."""
    estimator = clone(base_estimator)

    if random_state is not None:
        estimator.set_params(random_state=random_state)

    return estimator


class BaseCollectionAnomalyDetector(BaseEstimator, ABC):
    """
    Abstract base class for collection anomaly detectors.

    The base detector specifies the methods and method signatures that all
    collection anomaly detectors have to implement. Attributes with an underscore
    suffix are set in the method fit.

    Attributes
    ----------
    is_fitted : bool
        True if the estimator has been fitted, False otherwise.
        Unused if ``"fit_is_empty"`` tag is set to True.
    metadata_ : dict
        Dictionary containing metadata about the `fit` input data.
    """

    def __init__(self):
        self.is_fitted = False
        self.metadata_ = {}

    def _preprocess_collection(self, X, store_metadata=True):
        """Check X is a 2D collection of univariate, equal length series."""
        X = np.asarray(X, dtype=float)
        if X.ndim == 3 and X.shape[1] == 1:
            X = X[:, 0, :]
        if X.ndim != 2:
            raise ValueError("X must be of shape (n_cases, n_timepoints)")
        if store_metadata:
            self.metadata_ = {"n_cases": X.shape[0], "n_timepoints": X.shape[1]}
        return X

    def _check_shape(self, X):
        """Check that X has the series length seen in fit."""
        if X.shape[1] != self.metadata_["n_timepoints"]:
            raise ValueError("X has a different series length than seen in fit")

    @final
    def fit(self, X, y=None):
        """Fit collection anomaly detector to training data.

        Parameters
        ----------
        X : np.ndarray
            2D np.array (univariate, equal length series) of shape
            ``(n_cases, n_timepoints)``
        y : np.ndarray
            1D np.array of int, of shape ``(n_cases)`` - anomaly labels
            (ground truth) for fitting indices corresponding to instance indices in X.

        Returns
        -------
        self : BaseCollectionAnomalyDetector
            Reference to self.

        Notes
        -----
        Changes state by creating a fitted model that updates attributes
        ending in "_" and sets is_fitted flag to True.
        """
        X = self._preprocess_collection(X)

        self._fit(X, y)

        # this should happen last
        self.is_fitted = True
        return self

    @final
    def predict(self, X):
        """Predicts anomalies for time series in X.

        Parameters
        ----------
        X : np.ndarray
            2D np.array (univariate, equal length series) of shape
            ``(n_cases, n_timepoints)``

        Returns
        -------
        np.ndarray
            A boolean, int or float array of length len(X), where each element indicates
            whether the corresponding subsequence/case is anomalous or its anomaly
            score.
        """
        if not self.is_fitted:
            raise ValueError("This detector has not been fitted yet; call fit first.")

        X = self._preprocess_collection(X, store_metadata=False)
        # Check if X has the correct shape seen during fitting
        self._check_shape(X)

        return self._predict(X)

    @abstractmethod
    def _fit(self, X, y): ...

    @abstractmethod
    def _predict(self, X): ...
