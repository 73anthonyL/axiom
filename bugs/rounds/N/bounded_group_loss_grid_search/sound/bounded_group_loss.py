"""Moments that bound a loss within groups."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from moment import _ALL, _GROUP_ID, _LABEL, _LOSS, _PREDICTION, LossMoment
from validation import _validate_and_reformat_input


class ConditionalLossMoment(LossMoment):
    r"""A moment for constraining the mean loss or the worst-case loss by a group.

    Parameters
    ----------
    loss : {AbsoluteLoss, ZeroOneLoss}
        A loss object with an `eval` method, e.g. `AbsoluteLoss`.
    no_groups : bool
        indicates whether to calculate the mean loss or group-level losses,
        default False, i.e., group-level losses are the default behavior
    """

    def __init__(self, loss, *, no_groups: bool = False):
        super().__init__(loss)
        self.no_groups = no_groups

    @property
    def index(self) -> list:
        """Return the list of the constraints."""
        return self._index

    def default_objective(self) -> MeanLoss:
        """Return a default objective."""
        return MeanLoss(self.reduction_loss)

    def load_data(self, X, y, *, sensitive_features) -> None:
        """Load data into the moment object."""
        _, y_train, sf_train = _validate_and_reformat_input(
            X, y, enforce_binary_labels=False, sensitive_features=sensitive_features
        )
        if self.no_groups:
            sf_train = np.full(len(y_train), _ALL)

        # The following uses X and not X_train so that the estimators get X untouched
        super().load_data(X, y_train, sensitive_features=sf_train)
        attr_vals, self._group_code, self._group_size = np.unique(
            self.tags[_GROUP_ID], return_inverse=True, return_counts=True
        )
        self.prob_attr = self._group_size / self.total_samples
        self._index = list(attr_vals)
        self.default_objective_lambda_vec = self.prob_attr

        # fill in the information about the basis
        self.pos_basis = np.eye(len(attr_vals))
        self.neg_basis = np.zeros((len(attr_vals), len(attr_vals)))
        self.neg_basis_present = np.zeros(len(attr_vals), dtype=bool)

    def gamma(self, predictor: Callable) -> np.ndarray:
        """Calculate the degree to which constraints are currently violated by the predictor."""
        self.tags[_PREDICTION] = predictor(self.X)
        self.tags[_LOSS] = self.reduction_loss.eval(self.tags[_LABEL], self.tags[_PREDICTION])
        return np.bincount(self._group_code, weights=self.tags[_LOSS]) / self._group_size

    def signed_weights(self, lambda_vec: np.ndarray | None = None) -> np.ndarray:
        """Return the signed weights."""
        if lambda_vec is None:
            adjust = np.ones(len(self.index))
        else:
            adjust = lambda_vec / self.prob_attr
        return adjust[self._group_code]


class MeanLoss(ConditionalLossMoment):
    """Moment for evaluating the mean loss."""

    def __init__(self, loss):
        super().__init__(loss, no_groups=True)


class BoundedGroupLoss(ConditionalLossMoment):
    """Moment for constraining the worst-case loss by a group."""

    def __init__(self, loss):
        super().__init__(loss, no_groups=False)


class AbsoluteLoss:
    """Class to evaluate absolute loss."""

    def __init__(self, min_val, max_val):
        self.min_val = min_val
        self.max_val = max_val
        self.min = 0
        self.max = np.abs(max_val - min_val)

    def eval(self, y_true, y_pred):
        """Evaluate the absolute loss for the given set of true and predicted values."""
        return np.abs(
            np.clip(y_true, self.min_val, self.max_val).astype(np.float64)
            - np.clip(y_pred, self.min_val, self.max_val).astype(np.float64)
        )


class ZeroOneLoss(AbsoluteLoss):
    """Class to evaluate a zero-one loss."""

    def __init__(self):
        super().__init__(0, 1)
