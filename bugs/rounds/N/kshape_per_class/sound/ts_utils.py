"""Clustering related toolbox and scaler for time series datasets."""

import warnings

import numpy

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.exceptions import ConvergenceWarning


class EmptyClusterError(Exception):
    def __init__(self, message=""):
        super().__init__()
        self.message = message

    def __str__(self):
        if len(self.message) > 0:
            suffix = " (%s)" % self.message
        else:
            suffix = ""
        return "Cluster assignments lead to at least one empty cluster" + \
               suffix


def _check_no_empty_cluster(labels, n_clusters):
    """Check that all clusters have at least one sample assigned.
    """

    for k in range(n_clusters):
        if numpy.sum(labels == k) == 0:
            raise EmptyClusterError


def _compute_inertia(distances, assignments, squared=True):
    """Derive inertia (average of squared distances) from pre-computed
    distances and assignments.

    Examples
    --------
    >>> dists = numpy.array([[1., 2., 0.5], [0., 3., 1.]])
    >>> assign = numpy.array([2, 0])
    >>> float(_compute_inertia(dists, assign))
    0.125
    """
    n_ts = distances.shape[0]
    if squared:
        return numpy.sum(distances[numpy.arange(n_ts),
                                   assignments] ** 2) / n_ts
    else:
        return numpy.sum(distances[numpy.arange(n_ts), assignments]) / n_ts


def _check_initial_guess(init, n_clusters):
    if hasattr(init, '__array__'):
        assert init.shape[0] == n_clusters, \
            "Initial guess index array must contain {} samples," \
            " {} given".format(n_clusters, init.shape[0])


class TimeSeriesCentroidBasedClusteringMixin:
    """Mixin class for centroid-based clustering of time series."""

    def __sklearn_is_fitted__(self):
        # ``cluster_centers_`` is reset to None when every initialization
        # failed (see ``_post_fit``), in which case the model must not be
        # considered fitted even though the attribute exists.
        return getattr(self, "cluster_centers_", None) is not None

    def _post_fit(self, X_fitted, centroids, inertia):
        if numpy.isfinite(inertia) and (centroids is not None):
            self.cluster_centers_ = centroids
            self._assign(X_fitted)  # updates self.labels_, self.inertia_
            self.n_features_in_ = X_fitted.shape[-1]
        else:
            # Every initialization raised EmptyClusterError: discard the
            # attributes left over from the last failed attempt so that the
            # model does not look fitted.
            self.labels_ = None
            self.cluster_centers_ = None
            self.inertia_ = numpy.inf
            self.n_iter_ = 0
            warnings.warn(
                "All initializations of %s led to at least one empty "
                "cluster, so no valid clustering could be found. The model "
                "is left unfitted (labels_ and cluster_centers_ are None, "
                "and predict will raise NotFittedError). Consider "
                "decreasing n_clusters or increasing n_init."
                % type(self).__name__,
                ConvergenceWarning
            )


class TimeSeriesScalerMeanVariance(TransformerMixin, BaseEstimator):
    """Scaler for time series datasets.

    Parameters
    ----------
    mu : float (default: 0.)
        Mean of the output time series.
    std : float (default: 1.)
        Standard deviation of the output time series.
    per_timeseries : bool (default: True)
        Whether the scaling should be performed per time series.
        When `per_timeseries` is False, scales features based on computation led on the fitted data,
        so that their mean (resp. standard deviation) in given dimensions is mu (resp. std).
        The transformation is stateless otherwise, dealing with each timeseries individually.
    per_feature : bool (default: True)
        Whether the scaling should be performed per feature.
        Meaningless for univariate timeseries.

    Attributes
    ----------
    mean_ : array-like of shape=(1, 1, d or 1)
        The mean value(s) seen in input data and used for normalization.
        Only available when `per_timeseries` is False.
        The shape depends on the `per_feature` parameters.

    std_ : array-like of shape=(1, 1, d or 1)
        The standard deviation values seen in input data and used for normalization.
        Only available when `per_timeseries` is False.
        The shape depends on the `per_feature` parameters.

    Notes
    -----
        NaNs within a time series are ignored when calculating mu and std.
    """
    def __init__(self, mu=0., std=1., per_timeseries=True, per_feature=True):
        self.mu = mu
        self.std = std
        self.per_timeseries = per_timeseries
        self.per_feature = per_feature

    def fit(self, X, y=None, **kwargs):
        """Computes the mean and standard deviation to be used for later scaling if `per_timeseries` is False.
        Just performs dimension checks otherwise.

        Parameters
        ----------
        X : array-like of shape (n_ts, sz, d)
            Time series dataset reference.

        Returns
        -------
        self
        """
        X_ = numpy.asarray(X, dtype=float)
        self.n_features_in_ = X_.shape[-1]

        # Reset if needed
        if hasattr(self, 'mean_'):
            del self.mean_
        if hasattr(self, 'std_'):
            del self.std_

        if not self.per_timeseries:
            self.mean_, self.std_ = self._process(X_)

        return self

    def _process(self, X):
        axis = (1,)
        if not self.per_timeseries:
            axis += (0,)
        if not self.per_feature:
            axis += (2,)

        mean_ = numpy.nanmean(X, axis=axis, keepdims=True)
        std_ = numpy.nanstd(X, axis=axis, keepdims=True)
        std_[std_ == 0.] = 1.

        return mean_, std_

    def fit_transform(self, X, y=None, **kwargs):
        """Fit to data, then transform it.

        Parameters
        ----------
        X : array-like of shape (n_ts, sz, d)
            Time series dataset to be rescaled.

        Returns
        -------
        numpy.ndarray
            Resampled time series dataset.
        """
        return self.fit(X).transform(X)

    def transform(self, X, y=None, **kwargs):
        """Normalizes (mean-std) the dataset. If `per_timeseries` is True,
        this transformation is completely stateless, and is applied to each of
        the timeseries individually. Otherwise, normalization is performed based on the
        fitted data.

        Parameters
        ----------
        X : array-like of shape (n_ts, sz, d)
            Time series dataset to be rescaled.

        Returns
        -------
        numpy.ndarray
            Rescaled time series dataset.
        """

        X_ = numpy.asarray(X, dtype=float)

        mean_, std_ = self._process(X_) if self.per_timeseries else (self.mean_.reshape(1, 1, -1),
                                                                     self.std_.reshape(1, 1, -1))

        X_ = (X_ - mean_) * self.std / std_ + self.mu
        return X_
