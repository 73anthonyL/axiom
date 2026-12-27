"""
Qi et al.
An efficient sparse metric learning in high-dimensional space via
L1-penalized log-determinant regularization.
ICML 2009
"""

import warnings

import numpy as np
from scipy.linalg import pinvh
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.covariance._graph_lasso import _graphical_lasso as graphical_lasso
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils import check_array, check_X_y

from constraints import Constraints, wrap_pairs


def transformer_from_metric(metric):
  """Computes the transformation matrix from the Mahalanobis matrix.

  Since by definition the metric `M` is positive semi-definite (PSD), it
  admits a Cholesky decomposition: L = cholesky(M).T. However, currently the
  computation of the Cholesky decomposition used does not support
  non-definite matrices. If the metric is not definite, this method will
  return L = V.T w^( -1/2), with M = V*w*V.T being the eigenvector
  decomposition of M with the eigenvalues in the diagonal matrix w and the
  columns of V being the eigenvectors. If M is diagonal, this method will
  just return its elementwise square root (since the diagonalization of
  the matrix is itself).

  Returns
  -------
  L : (d x d) matrix
  """

  if np.allclose(metric, np.diag(np.diag(metric))):
    return np.sqrt(metric)
  elif not np.isclose(np.linalg.det(metric), 0):
    return np.linalg.cholesky(metric).T
  else:
    w, V = np.linalg.eigh(metric)
    return V.T * np.sqrt(np.maximum(0, w[:, None]))


class _BaseSDML(BaseEstimator):

  def __init__(self, balance_param=0.5, sparsity_param=0.01, use_cov=True):
    """
    Parameters
    ----------
    balance_param : float, optional
        trade off between sparsity and M0 prior

    sparsity_param : float, optional
        trade off between optimizer and sparseness (see graph_lasso)

    use_cov : bool, optional
        controls prior matrix, will use the identity if use_cov=False
    """
    self.balance_param = balance_param
    self.sparsity_param = sparsity_param
    self.use_cov = use_cov

  def _fit(self, pairs, y):
    # set up prior M
    if self.use_cov:
      X = np.unique(pairs.reshape(-1, pairs.shape[2]), axis=0)
      M = pinvh(np.atleast_2d(np.cov(X, rowvar=False)))
    else:
      M = np.identity(pairs.shape[2])
    diff = pairs[:, 0] - pairs[:, 1]
    loss_matrix = (diff.T * y).dot(diff)
    P = M + self.balance_param * loss_matrix
    emp_cov = pinvh(P)
    # hack: ensure positive semidefinite
    emp_cov = emp_cov.T.dot(emp_cov)

    # our initialization will be the matrix with emp_cov's eigenvalues,
    # with a constant added so that they are all positive (plus an epsilon
    # to ensure definiteness). This is empirical.
    w, V = np.linalg.eigh(emp_cov)
    min_eigval = np.min(w)
    if min_eigval < 0.:
      warnings.warn("Warning, the input matrix of graphical lasso is not "
                    "positive semi-definite (PSD). The algorithm may diverge, "
                    "and lead to degenerate solutions. "
                    "To prevent that, try to decrease the balance parameter "
                    "`balance_param` and/or to set use_covariance=False.",
                    ConvergenceWarning)
      w -= min_eigval  # we translate the eigenvalues to make them all positive
    w += 1e-10  # we add a small offset to avoid definiteness problems
    sigma0 = (V * w).dot(V.T)
    try:
      _, M, *_ = graphical_lasso(emp_cov, alpha=self.sparsity_param,
                                 cov_init=sigma0)
      raised_error = None
      w_mahalanobis, _ = np.linalg.eigh(M)
      not_spd = any(w_mahalanobis < 0.)
      not_finite = not np.isfinite(M).all()
    except Exception as e:
      raised_error = e
      not_spd = False  # not_spd not applicable here so we set to False
      not_finite = False  # not_finite not applicable here so we set to False
    if raised_error is not None or not_spd or not_finite:
      msg = ("There was a problem in SDML when using scikit-learn's graphical "
             "lasso solver.")
      if raised_error is not None:
        msg += " The following error message was thrown: {}.".format(
            raised_error)
      raise RuntimeError(msg)

    self.transformer_ = transformer_from_metric(np.atleast_2d(M))
    return self

  def transform(self, X):
    """Embeds data points in the learned linear embedding space.

    Transforms samples in ``X`` into ``X_embedded``, samples inside a new
    embedding space such that: ``X_embedded = X.dot(L.T)``, where ``L`` is
    the learned linear transformation.

    Parameters
    ----------
    X : `numpy.ndarray`, shape=(n_samples, n_features)
      The data points to embed.

    Returns
    -------
    X_embedded : `numpy.ndarray`, shape=(n_samples, n_components)
      The embedded data points.
    """
    return check_array(X).dot(self.transformer_.T)


class SDML_Supervised(TransformerMixin, _BaseSDML):
  """Supervised version of Sparse Distance Metric Learning (SDML)

  Attributes
  ----------
  transformer_ : `numpy.ndarray`, shape=(num_dims, n_features)
      The linear transformation ``L`` deduced from the learned Mahalanobis
      metric (See function `transformer_from_metric`.)
  """

  def __init__(self, balance_param=0.5, sparsity_param=0.01, use_cov=True,
               num_constraints=None):
    """Initialize the supervised version of `SDML`.

    `SDML_Supervised` creates pairs of similar sample by taking same class
    samples, and pairs of dissimilar samples by taking different class
    samples. It then passes these pairs to `SDML` for training.
    Parameters
    ----------
    balance_param : float, optional
        trade off between sparsity and M0 prior
    sparsity_param : float, optional
        trade off between optimizer and sparseness (see graph_lasso)
    use_cov : bool, optional
        controls prior matrix, will use the identity if use_cov=False
    num_constraints : int, optional
        number of constraints to generate
    """
    _BaseSDML.__init__(self, balance_param=balance_param,
                       sparsity_param=sparsity_param, use_cov=use_cov)
    self.num_constraints = num_constraints

  def fit(self, X, y, random_state=np.random):
    """Create constraints from labels and learn the SDML model.

    Parameters
    ----------
    X : array-like, shape (n, d)
        data matrix, where each row corresponds to a single instance
    y : array-like, shape (n,)
        data labels, one for each instance
    random_state : {numpy.random.RandomState, int}, optional
        Random number generator or random seed. If not given, the singleton
        numpy.random will be used.

    Returns
    -------
    self : object
        Returns the instance.
    """
    X, y = check_X_y(X, y, ensure_min_samples=2)
    num_constraints = self.num_constraints
    if num_constraints is None:
      num_classes = len(np.unique(y))
      num_constraints = 20 * num_classes**2

    c = Constraints(y)
    pos_neg = c.positive_negative_pairs(num_constraints,
                                        random_state=random_state)
    pairs, y = wrap_pairs(X, pos_neg)
    return _BaseSDML._fit(self, pairs, y)
