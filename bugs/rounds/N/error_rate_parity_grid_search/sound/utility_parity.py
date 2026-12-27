"""Moments for parity in utilities."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from error_rate import ErrorRate
from moment import _ALL, _EVENT, _GROUP_ID, ClassificationMoment
from validation import _validate_and_reformat_input


class UtilityParity(ClassificationMoment):
    r"""A generic moment for parity in utilities (or costs) under classification.

    This serves as the base class for :class:`ErrorRateParity`.
    All subclasses are used as difference-based constraints.

    Constraints compare the group-level mean utility for each group with the
    overall mean utility (unless further events are specified, e.g., in
    equalized odds).

    The `index` field is a list of the constraint IDs. It is the Cartesian product of:

    - The characters `+` and `-`, corresponding to the Lagrange multipliers
      for positive and negative violations of the constraint
    - The unique events defining the particular moment object
    - The unique values of the sensitive feature
    """

    @property
    def index(self) -> list:
        """Return the list of the constraints."""
        return self._index

    def default_objective(self) -> ErrorRate:
        """Return the default objective for moments of this kind."""
        return ErrorRate()

    def load_data(
        self,
        X,
        y: np.ndarray,
        *,
        sensitive_features: np.ndarray,
        event: np.ndarray,
        utilities=None,
    ) -> None:
        """Load the specified data into this object.

        This adds a column `event` to the `tags` field.

        The `utilities` is a 2-d array which corresponds to g(X,A,Y,h(X))
        from Agarwal et al. (2018).
        The `utilities` defaults to h(X), i.e. [0, 1] for each X_i.
        The first column is G^0 and the second is G^1.
        Assumes binary classification with labels 0/1.

        .. math::
            utilities = [g(X,A,Y,h(X)=0), g(X,A,Y,h(X)=1)]

        """
        super().load_data(X, y, sensitive_features=sensitive_features)
        self.tags[_EVENT] = event
        if utilities is None:
            utilities = np.vstack(
                [
                    np.zeros(y.shape, dtype=np.float64),
                    np.ones(y.shape, dtype=np.float64),
                ]
            ).T
        self.utilities = utilities
        self.utility_diff = self.utilities[:, 1] - self.utilities[:, 0]
        event_vals = np.unique(self.tags[_EVENT])
        group_vals = np.unique(self.tags[_GROUP_ID])
        self._index = [(sign, e, g) for sign in "+-" for e in event_vals for g in group_vals]
        self.default_objective_lambda_vec = None

        # Fill information about the matrix U, which is used to calculate signed weights
        # and gamma vector. The matrix has a row corresponding to each example and column
        # corresponding to each component of lambda, the signed weights and gamma are
        # calculated as:
        #
        # signed_weights = utility_diff * U.dot(lambda_vec)
        # gamma = -U.T.dot(utilities[y_pred]) / total_samples
        #
        # If the i-th example's event and group are "e" and "g" then the entries in the
        # i-th row of the matrix, indexed by tuples (sign, event, group), are defined as:
        #
        # U_i,(+,e',g') =  1[e=e']/P(e) - 1[e=e',g=g']/P(g,e)
        # U_i,(-,e',g') = -1[e=e']/P(e) + 1[e=e',g=g']/P(g,e)
        #
        # This corresponds to the expression given right above Theorem 1 of the paper
        # "A Reductions Approach to Fair Classification" by Agarwal et al. (2018).

        self.U = np.zeros((self.total_samples, len(self.index)))
        for j, (sign, e, g) in enumerate(self.index):
            event_select = 1 * (self.tags[_EVENT] == e)
            group_event_select = event_select * (self.tags[_GROUP_ID] == g)
            column = event_select / event_select.mean() - (
                group_event_select / group_event_select.mean()
            )
            self.U[:, j] = column if sign == "+" else -column

        # fill in the information about the basis
        # The matrices pos_basis and neg_basis contain a lower-dimensional description of
        # constraints, which is achieved by removing some redundant constraints.
        # Considering fewer constraints is not required for correctness, but it can dramatically
        # speed up GridSearch.
        col_count = len(event_vals) * (len(group_vals) - 1)
        self.pos_basis = np.zeros((len(self.index), col_count))
        self.neg_basis = np.zeros((len(self.index), col_count))
        self.neg_basis_present = np.ones(col_count, dtype=bool)

        i = 0

        for e in event_vals:
            # Constraints on the final group are redundant, so they are not
            # included in the basis.
            for g in group_vals[:-1]:
                self.pos_basis[self.index.index(("+", e, g)), i] = 1
                self.neg_basis[self.index.index(("-", e, g)), i] = 1
                i += 1

    def gamma(self, predictor: Callable) -> np.ndarray:
        """Calculate the degree to which constraints are currently violated by the predictor."""
        predictions = predictor(self.X)
        pred = self.utility_diff.T * predictions + self.utilities[:, 0]
        g_signed = -self.U.T.dot(pred) / self.total_samples
        return g_signed

    def signed_weights(self, lambda_vec: np.ndarray) -> np.ndarray:
        """Compute the signed weights.

        Uses the equations for :math:`C_i^0` and :math:`C_i^1` as defined
        in Section 3.2 of Agarwal et al. (2018).
        in the 'best response of the Q-player' subsection to compute the
        signed weights to be applied to the data by the next call to the underlying
        estimator.

        Parameters
        ----------
        lambda_vec : :class:`numpy.ndarray`
            The vector of Lagrange multipliers in the order of `index`

        """
        return self.utility_diff * self.U.dot(lambda_vec)


class ErrorRateParity(UtilityParity):
    r"""Implementation of error rate parity as a moment.

    A classifier :math:`h(X)` satisfies error rate parity if

    .. math::
      P[h(X) \ne Y | A = a] = P[h(X) \ne Y] \; \forall a

    This implementation of :class:`UtilityParity` defines
    a single event, `all`.

    The `index` property will have twice as many entries (corresponding to the Lagrange multipliers
    for positive and negative constraints) as there are unique values for the sensitive feature.

    The :meth:`UtilityParity.signed_weights` method will compute the costs according to Example 3
    of Agarwal et al. (2018).
    However, in this scenario, g = abs(h(x)-y), rather than g = h(x)
    """

    short_name = "ErrorRateParity"

    def load_data(self, X, y, *, sensitive_features) -> None:
        """Load the specified data into the object."""
        _, y_train, sf_train = _validate_and_reformat_input(
            X,
            y,
            enforce_binary_labels=True,
            sensitive_features=sensitive_features,
        )
        utilities = np.vstack([y_train, 1 - y_train], dtype=np.float64).T
        event = np.full(len(y_train), _ALL)
        super().load_data(
            X, y_train, event=event, utilities=utilities, sensitive_features=sf_train
        )
