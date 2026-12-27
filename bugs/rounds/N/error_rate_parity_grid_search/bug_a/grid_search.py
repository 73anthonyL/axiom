"""Grid search over the Lagrange multipliers of the constraints."""

import copy

import numpy as np
from sklearn.base import BaseEstimator, MetaEstimatorMixin
from sklearn.dummy import DummyClassifier
from sklearn.utils.validation import check_is_fitted

from grid_generator import _GridGenerator
from moment import ClassificationMoment


class GridSearch(BaseEstimator, MetaEstimatorMixin):
    """Estimator to perform a grid search given a blackbox estimator algorithm.

    The approach used is taken from section 3.4 of Agarwal et al. (2018).

    Parameters
    ----------
    estimator : estimator
        An estimator implementing methods :code:`fit(X, y, sample_weight)` and
        :code:`predict(X)`, where `X` is the matrix of features, `y` is the
        vector of labels (binary classification) or continuous values
        (regression), and `sample_weight` is a vector of weights.
        In binary classification labels `y` and predictions returned by
        :code:`predict(X)` are either 0 or 1.
        In regression values `y` and predictions are continuous.
    constraints : Moment
        The disparity constraints expressed as moments
    constraint_weight : float
        This specifies
        the relative weight put on the constraint violation when selecting the
        best model. The weight placed on the error rate will be
        :code:`1-constraint_weight`
    grid_size : int
        The number of Lagrange multipliers to generate in the grid
    grid_limit : float
        The largest Lagrange multiplier to generate. The grid will contain
        values distributed between :code:`-grid_limit` and :code:`grid_limit`
        by default
    """

    def __init__(
        self,
        estimator,
        constraints,
        constraint_weight=0.5,
        grid_size=10,
        grid_limit=2.0,
    ):
        """Construct a GridSearch object."""
        self.estimator = estimator
        self.constraints = constraints
        if not (0.0 <= constraint_weight <= 1.0):
            raise RuntimeError("Must specify constraint_weight between 0.0 and 1.0")
        self.constraint_weight = float(constraint_weight)
        self.objective_weight = 1.0 - constraint_weight

        self.grid_size = grid_size
        self.grid_limit = float(grid_limit)

    def fit(self, X, y, **kwargs):
        """Run the grid search.

        This will result in multiple copies of the
        estimator being made, and the :code:`fit(X)` method
        of each one called.

        Parameters
        ----------
        X : :class:`numpy.ndarray`
            The feature matrix.

        y : :class:`numpy.ndarray`, list
            The label vector.

        sensitive_features : :class:`numpy.ndarray`, list
            A (currently) required keyword argument listing the
            feature used by the constraints object.
        """
        self.predictors_ = []
        self.objectives_ = []
        gammas = []

        is_classification_reduction = isinstance(self.constraints, ClassificationMoment)

        # Prep the parity constraints and objective
        # Deepcopy constraints so the user's original object is not mutated,
        # allowing the same constraints instance to be reused across multiple
        # calls to fit() or shared between different mitigators. This preserves
        # isolation for custom moments with mutable constructor state while the
        # estimator's stored constraints remain unloaded between fit() calls.
        constraints = copy.deepcopy(self.constraints)
        constraints.load_data(X, y, **kwargs)
        self.constraints_ = constraints
        objective = constraints.default_objective()
        objective.load_data(X, y, **kwargs)

        # Basis information
        pos_basis = constraints.pos_basis
        neg_basis = constraints.neg_basis
        neg_allowed = constraints.neg_basis_present
        objective_in_the_span = constraints.default_objective_lambda_vec is not None

        self.lambda_vecs_ = _GridGenerator(
            self.grid_size,
            self.grid_limit,
            pos_basis,
            neg_basis,
            neg_allowed,
            objective_in_the_span,
        ).grid

        # Fit the estimates
        for lambda_vec in self.lambda_vecs_.T:
            weights = constraints.signed_weights(lambda_vec)
            if not objective_in_the_span:
                weights = weights + objective.signed_weights()

            if is_classification_reduction:
                y_reduction = 1 * (weights > 0)
                weights = np.abs(weights)
            else:
                y_reduction = constraints._y

            y_reduction_unique = np.unique(y_reduction)
            if len(y_reduction_unique) == 1:
                current_estimator = DummyClassifier(
                    strategy="constant", constant=y_reduction_unique[0]
                )
            else:
                current_estimator = copy.deepcopy(self.estimator)

            current_estimator.fit(X, y_reduction, sample_weight=weights)

            def predict_fct(X, current_estimator=current_estimator):
                return current_estimator.predict(X)

            self.predictors_.append(current_estimator)
            self.objectives_.append(objective.gamma(predict_fct)[0])
            gammas.append(constraints.gamma(predict_fct))

        self.gammas_ = np.array(gammas, dtype=np.float64).T

        def loss_fct(i):
            return (
                self.objective_weight * self.objectives_[i]
                + self.constraint_weight * self.gammas_[:, i].max()
            )

        losses = [loss_fct(i) for i in range(len(self.objectives_))]
        self.best_idx_ = losses.index(min(losses))

        return self

    def predict_proba(self, X):
        """Return probability estimates from the best model found by the grid search.

        The underlying estimator must support :code:`predict_proba(X)` for this
        to work. The return type is determined by this method.

        Parameters
        ----------
        X : :class:`numpy.ndarray`
            Feature data.

        Returns
        -------
        array-like of shape (n_samples, n_classes)
            The probability estimates returned by the best estimator's
            :code:`predict_proba` method.
        """
        check_is_fitted(self)
        return self.predictors_[self.best_idx_].predict_proba(X)
