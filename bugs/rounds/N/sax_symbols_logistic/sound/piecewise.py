"""Piecewise aggregate and symbolic aggregate approximation."""

import numpy
from scipy.stats import norm
from sklearn.base import TransformerMixin, BaseEstimator
from sklearn.utils.validation import check_is_fitted

from ts_utils import _ts_size, check_array, check_dims


def _segment_bounds(sz, n_segments):
    return (numpy.arange(n_segments + 1) * sz) // n_segments


def _paa_to_symbols(X_paa, breakpoints):
    """Transforms a Piecewise Aggregate Approximation representation into a
    SAX one given breakpoints.

    Examples
    --------
    >>> _paa_to_symbols(X_paa=numpy.array([-1., 0.1, 2.]),
    ...                 breakpoints=numpy.array([0.]))
    array([0, 1, 1])
    """
    alphabet_size = breakpoints.shape[0] + 1
    X_symbols = numpy.zeros(X_paa.shape, dtype=int) - 1
    for idx_bp, bp in enumerate(breakpoints):
        indices = numpy.logical_and(X_symbols < 0, X_paa < bp)
        X_symbols[indices] = idx_bp
    X_symbols[X_symbols < 0] = alphabet_size - 1
    return X_symbols


def _breakpoints(n_bins, scale=1.):
    """Compute breakpoints for a given number of SAX symbols and a given
    Gaussian scale.

    Examples
    --------
    >>> _breakpoints(n_bins=2)
    array([0.])
    """
    return norm.ppf([float(a) / n_bins for a in range(1, n_bins)], scale=scale)


def _bin_medians(n_bins, scale=1.):
    """Compute median value corresponding to SAX symbols for a given Gaussian
    scale.

    Examples
    --------
    >>> _bin_medians(n_bins=2)
    array([-0.67448975,  0.67448975])
    """
    return norm.ppf([float(a) / (2 * n_bins) for a in range(1, 2 * n_bins, 2)],
                    scale=scale)


class PiecewiseAggregateApproximation(TransformerMixin,
                                      BaseEstimator):
    """Piecewise Aggregate Approximation (PAA) transformation.

    PAA was originally presented in [1]_.

    Parameters
    ----------
    n_segments : int (default: 1)
        Number of PAA segments to compute. When the length of a time series
        is not a multiple of ``n_segments``, segment lengths differ by at most
        one, so that every time step is used.

    Examples
    --------
    >>> paa = PiecewiseAggregateApproximation(n_segments=3)
    >>> data = [[-1., 2., 0.1, -1., 1., -1.], [1., 3.2, -1., -3., 1., -1.]]
    >>> paa_data = paa.fit_transform(data)
    >>> paa_data.shape
    (2, 3, 1)
    >>> paa_data
    array([[[ 0.5 ],
            [-0.45],
            [ 0.  ]],
    <BLANKLINE>
           [[ 2.1 ],
            [-2.  ],
            [ 0.  ]]])

    References
    ----------
    .. [1] E. Keogh & M. Pazzani. Scaling up dynamic time warping for
       datamining applications. SIGKDD 2000, pp. 285--289.
    """

    def __init__(self, n_segments=1):
        self.n_segments = n_segments

    def _fit(self, X, y=None):
        self._X_fit_dims_ = numpy.array(X.shape)
        self.n_features_in_ = self._X_fit_dims_[-1].item()
        return self

    def fit(self, X, y=None):
        """Fit a PAA representation.

        Parameters
        ----------
        X : array-like of shape (n_ts, sz, d)
            Time series dataset

        Returns
        -------
        PiecewiseAggregateApproximation
            self
        """
        X = check_array(X)
        X = check_dims(X)
        return self._fit(X, y)

    def _transform(self, X, y=None):
        n_ts, sz, d = X.shape
        X_transformed = numpy.empty((n_ts, self.n_segments, d))
        for i_ts in range(n_ts):
            bounds = _segment_bounds(_ts_size(X[i_ts]), self.n_segments)
            for i_seg in range(self.n_segments):
                segment = X[i_ts, bounds[i_seg]:bounds[i_seg + 1], :]
                X_transformed[i_ts, i_seg, :] = segment.mean(axis=0)
        return X_transformed

    def transform(self, X, y=None):
        """Transform a dataset of time series into its PAA representation.

        Parameters
        ----------
        X : array-like of shape (n_ts, sz, d)
            Time series dataset

        Returns
        -------
        numpy.ndarray of shape (n_ts, n_segments, d)
            PAA-Transformed dataset
        """
        check_is_fitted(self)
        X = check_array(X)
        X = check_dims(X, X_fit_dims=tuple(self._X_fit_dims_))
        return self._transform(X, y)

    def fit_transform(self, X, y=None, **fit_params):
        """Fit a PAA representation and transform the data accordingly.

        Parameters
        ----------
        X : array-like of shape (n_ts, sz, d)
            Time series dataset

        Returns
        -------
        numpy.ndarray of shape (n_ts, n_segments, d)
            PAA-Transformed dataset
        """
        X = check_array(X)
        X = check_dims(X)
        return self._fit(X)._transform(X)


class SymbolicAggregateApproximation(PiecewiseAggregateApproximation):
    """Symbolic Aggregate approXimation (SAX) transformation.

    SAX was originally presented in [1]_.

    Parameters
    ----------
    n_segments : int (default: 1)
        Number of PAA segments to compute
        
    alphabet_size_avg : int (default: 5)
        Number of SAX symbols to use
    
    scale: bool (default: False)
         Whether input data should be scaled for each feature to have zero 
         mean and unit variance across the dataset passed at fit time.
         Default for this parameter is set to `False` in version 0.4 to ensure
         backward compatibility, but is likely to change in a future version.

    Attributes
    ----------
    breakpoints_avg_ : numpy.ndarray of shape (alphabet_size - 1, )
        List of breakpoints used to generate SAX symbols

    Examples
    --------
    >>> sax = SymbolicAggregateApproximation(n_segments=3, alphabet_size_avg=2)
    >>> data = [[-1., 2., 0.1, -1., 1., -1.], [1., 3.2, -1., -3., 1., -1.]]
    >>> sax_data = sax.fit_transform(data)
    >>> sax_data.shape
    (2, 3, 1)
    >>> sax_data
    array([[[1],
            [0],
            [1]],
    <BLANKLINE>
           [[1],
            [0],
            [1]]])

    References
    ----------
    .. [1] J. Lin, E. Keogh, L. Wei, et al. Experiencing SAX: a novel symbolic
       representation of time series. Data Mining and Knowledge Discovery,
       2007. vol. 15(107)
    """
    def __init__(self, n_segments=1, alphabet_size_avg=5, scale=False):
        super().__init__(n_segments=n_segments)
        self.alphabet_size_avg = alphabet_size_avg
        self.scale = scale

    def __sklearn_is_fitted__(self):
        attributes = ['breakpoints_avg_', 'breakpoints_avg_middle_']
        if self.scale:
            attributes += ['mu_', 'std_']
        return all(attribute in vars(self) for attribute in attributes)

    def _fit(self, X, y=None):
        self.breakpoints_avg_ = _breakpoints(self.alphabet_size_avg)
        self.breakpoints_avg_middle_ = _bin_medians(self.alphabet_size_avg)

        if self.scale:
            d = X.shape[2]
            reshaped_X = X.reshape((-1, d))
            self.mu_ = numpy.nanmean(reshaped_X, axis=0)
            self.std_ = numpy.nanstd(reshaped_X, axis=0)
            self.std_[self.std_ == 0.] = 1.

        return super()._fit(X, y)

    def fit(self, X, y=None):
        """Fit a SAX representation.

        Parameters
        ----------
        X : array-like of shape (n_ts, sz, d)
            Time series dataset

        Returns
        -------
        SymbolicAggregateApproximation
            self
        """
        X = check_array(X)
        X = check_dims(X)
        return self._fit(X, y)

    def fit_transform(self, X, y=None, **fit_params):
        """Fit a SAX representation and transform the data accordingly.

        Parameters
        ----------
        X : array-like of shape (n_ts, sz, d)
            Time series dataset

        Returns
        -------
        numpy.ndarray of integers with shape (n_ts, n_segments, d)
            SAX-Transformed dataset
        """
        X = check_array(X)
        X = check_dims(X)
        return self._fit(X)._transform(X)

    def _scale(self, X):
        if not self.scale:
            return X

        std = self.std_.reshape((1, 1, -1))
        mu = self.mu_.reshape((1, 1, -1))

        return (X - mu) / std

    def _transform(self, X, y=None):
        X = self._scale(X)
        X_paa = super()._transform(X, y)
        return _paa_to_symbols(X_paa, self.breakpoints_avg_)

    def transform(self, X, y=None):
        """Transform a dataset of time series into its SAX representation.

        Parameters
        ----------
        X : array-like of shape (n_ts, sz, d)
            Time series dataset

        Returns
        -------
        numpy.ndarray of integers with shape (n_ts, n_segments, d)
            SAX-Transformed dataset
        """
        check_is_fitted(self)
        X = check_array(X)
        X = check_dims(X, X_fit_dims=tuple(self._X_fit_dims_))
        return self._transform(X, y)
