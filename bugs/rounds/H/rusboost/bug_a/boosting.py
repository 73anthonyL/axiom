"""AdaBoost loop with class probabilities (SAMME.R)."""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils import check_array, check_random_state, check_X_y


class BaseBoosting(ClassifierMixin, BaseEstimator):
    """Base class for AdaBoost classifiers.

    Derived classes implement `_validate_estimator` and `_boost_real`.
    """

    def fit(self, X, y):
        """Build a boosted classifier from the training set (X, y)."""
        X, y = check_X_y(X, y)
        sample_weight = np.full(X.shape[0], 1. / X.shape[0])

        # Check parameters
        self._validate_estimator()

        # Clear any previous fit results
        self.estimators_ = []
        self.estimator_errors_ = np.ones(self.n_estimators, dtype=np.float64)

        random_state = check_random_state(self.random_state)

        for iboost in range(self.n_estimators):
            # Boosting step
            sample_weight, _, estimator_error = self._boost_real(
                iboost, X, y, sample_weight, random_state)
            self.estimator_errors_[iboost] = estimator_error

            # Stop if error is zero
            if estimator_error == 0:
                break

            sample_weight_sum = np.sum(sample_weight)

            # Stop if the sum of sample weights has become non-positive
            if sample_weight_sum <= 0:
                break

            if iboost < self.n_estimators - 1:
                # Normalize
                sample_weight /= sample_weight_sum

        return self

    def decision_function(self, X):
        """Sum of the contributions of the boosted classifiers."""
        X = check_array(X)
        decision = np.zeros((X.shape[0], self.n_classes_))
        for estimator in self.estimators_:
            proba = estimator.predict_proba(X)
            np.clip(proba, np.finfo(proba.dtype).eps, None, out=proba)
            log_proba = np.log(proba)
            decision += (self.n_classes_ - 1) * (
                log_proba - log_proba.mean(axis=1)[:, np.newaxis])
        return decision / len(self.estimators_)

    def predict(self, X):
        """Class with the largest value of the decision function."""
        return self.classes_.take(np.argmax(self.decision_function(X), axis=1), axis=0)
