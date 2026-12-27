"""The base classes of the moments."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

_GROUP_ID = "group_id"
_LABEL = "label"
_LOSS = "loss"
_PREDICTION = "pred"
_ALL = "all"


class Moment:
    """Generic moment.

    Our implementations of the reductions approach to fairness
    (Agarwal et al., 2018) make use
    of :class:`Moment` objects to describe both the optimization objective
    and the fairness constraints
    imposed on the solution. This is an abstract class for all such objects.
    """

    def __init__(self):
        self.data_loaded = False

    def load_data(self, X, y: np.ndarray, *, sensitive_features: np.ndarray | None = None) -> None:
        """Load a set of data for use by this object.

        Parameters
        ----------
        X : array
            The feature array
        y : :class:`numpy.ndarray`
            The label vector
        sensitive_features : :class:`numpy.ndarray`
            The sensitive feature vector (default None)
        """
        if self.data_loaded:
            raise ValueError("data can be loaded only once")
        self.X = X
        self._y = y
        self.tags = {_LABEL: y}
        if sensitive_features is not None:
            self.tags[_GROUP_ID] = sensitive_features
        self.data_loaded = True

    @property
    def total_samples(self) -> int:
        """Return the number of samples in the data."""
        return self.X.shape[0]

    @property
    def index(self) -> list:
        """Return a list of the constraints."""
        raise NotImplementedError()

    def gamma(self, predictor: Callable) -> np.ndarray:
        """Calculate the degree to which constraints are currently violated by the predictor.

        Parameters
        ----------
        predictor : Callable
            A function that maps the feature matrix to predictions.

        Returns
        -------
        numpy.ndarray
            The value of each constraint for the predictor, in the order of :attr:`index`.
        """
        raise NotImplementedError()

    def signed_weights(self, lambda_vec: np.ndarray) -> np.ndarray:
        """Return the signed weights.

        Parameters
        ----------
        lambda_vec : numpy.ndarray
            The vector of Lagrange multipliers, in the order of :attr:`index`.

        Returns
        -------
        numpy.ndarray
            One weight per sample. For classification, reductions add the objective
            and constraint weights, use the sign of the sum to choose a binary label
            for the cost-sensitive learning problem, and use its absolute value as
            the sample weight for the underlying estimator. For regression, the
            original target values are kept and the weights are used to reweight
            samples. :class:`GridSearch` omits separate
            objective weights when the objective is already in the span of the
            constraints.
        """
        raise NotImplementedError()

    def default_objective(self) -> Moment:
        """Return the default objective for the moment."""
        raise NotImplementedError()


class ClassificationMoment(Moment):
    """Moment that can be expressed as weighted classification error."""


class LossMoment(Moment):
    """Moment that can be expressed as weighted loss."""

    def __init__(self, loss):
        super().__init__()
        self.reduction_loss = loss
