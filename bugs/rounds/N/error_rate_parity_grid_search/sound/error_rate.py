"""The misclassification error as a moment."""
from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np

from moment import _ALL, _LABEL, ClassificationMoment
from validation import _validate_and_reformat_input

_MESSAGE_BAD_COSTS = (
    "costs needs to be a dictionary with keys "
    "'fp' and 'fn' containing non-negative values, which are not both zero"
)


class ErrorRate(ClassificationMoment):
    r"""Misclassification error as a moment.

    A classifier :math:`h(X)` has the misclassification error equal to

    .. math::
      P[h(X) \ne Y]

    It is also possible to specify costs for false positives and false
    negatives. The error then evaluates to

    .. math::
      c_{FP} P[h(X)=1, Y=0] + c_{FN} P[h(X)=0, Y=1]

    where :math:`c_{FP}` and :math:`c_{FN}` are the costs of false positive
    and false negative errors respectively. The default misclassification
    error corresponds to :math:`c_{FP}=c_{FN}=1.0`.

    Parameters
    ----------
    costs : dict
        Dictionary with keys :code:`'fp'` and :code:`'fn'` containing the
        costs of false positives and false negatives. If none are provided
        costs of 1.0 are assumed.
    """

    def __init__(self, *, costs: dict[Literal["fp", "fn"], float] | None = None):
        """Initialize the costs."""
        super().__init__()
        if costs is None:
            self.fp_cost = 1.0
            self.fn_cost = 1.0
        elif (
            isinstance(costs, dict)
            and costs.keys() == {"fp", "fn"}
            and costs["fp"] >= 0.0
            and costs["fn"] >= 0.0
            and costs["fp"] + costs["fn"] > 0.0
        ):
            self.fp_cost = costs["fp"]
            self.fn_cost = costs["fn"]
        else:
            raise ValueError(_MESSAGE_BAD_COSTS)

    def load_data(self, X, y, *, sensitive_features) -> None:
        """Load the specified data into the object.

        Parameters
        ----------
        X : array of shape (n_samples, n_features)
            The feature array
        y : array-like of shape (n_samples,)
            The label vector
        sensitive_features : array-like of shape (n_samples, n_sensitive_features)
            The sensitive feature vector
        """
        _, y_train, sf_train = _validate_and_reformat_input(
            X,
            y,
            enforce_binary_labels=True,
            sensitive_features=sensitive_features,
        )
        # The following uses X so that the estimators get X untouched
        super().load_data(X, y_train, sensitive_features=sf_train)
        self._index = [_ALL]

    @property
    def index(self) -> list:
        """Return the list of the constraints."""
        return self._index

    def gamma(self, predictor: Callable) -> np.ndarray:
        """Calculate a vector of moments.

        When ErrorRate() is used as a constraint, then `gamma[j]≤0 for all j` is used as
        the set of constraints. When ErrorRate() is used as an objective, then
        `gamma[0]` is used as the objective.

        Parameters
        ----------
        predictor : func
            bound function returning predictions

        Returns
        -------
        error : :class:`numpy.ndarray`
            gamma value for the predictor
        """
        y_pred = predictor(self.X)
        signed_errors = self.tags[_LABEL] - y_pred
        total_fn_cost = np.sum(signed_errors[signed_errors > 0] * self.fn_cost)
        total_fp_cost = np.sum(-signed_errors[signed_errors < 0] * self.fp_cost)
        error_value = (total_fn_cost + total_fp_cost) / self.total_samples
        return np.array([error_value])

    def signed_weights(self, lambda_vec: np.ndarray | None = None) -> np.ndarray:
        """Return the signed weights."""
        weights = -self.fp_cost + (self.fp_cost + self.fn_cost) * self.tags[_LABEL]
        if lambda_vec is None:
            return weights
        else:
            return lambda_vec[0] * weights
