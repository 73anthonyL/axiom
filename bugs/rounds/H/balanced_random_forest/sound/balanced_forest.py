"""Forest classifiers trained on balanced boostrasp samples."""

import numbers

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import check_array, check_random_state, check_X_y

from random_under_sampler import RandomUnderSampler

MAX_INT = np.iinfo(np.int32).max


def _get_n_samples_bootstrap(n_samples, max_samples):
    """Get the number of samples in a bootstrap sample."""
    if max_samples is None:
        return n_samples
    if isinstance(max_samples, numbers.Integral):
        return max_samples
    return max(int(round(n_samples * max_samples)), 1)


def _parallel_build_trees(tree, forest, X, y, n_samples_bootstrap=None):
    """Private function used to fit a single tree."""
    if forest.bootstrap:
        n_samples = X.shape[0]
        random_instance = check_random_state(tree.random_state)
        indices = random_instance.randint(0, n_samples, n_samples_bootstrap)
        sample_counts = np.bincount(indices, minlength=n_samples)
        tree.fit(X, y, sample_weight=sample_counts.astype(np.float64))
    else:
        tree.fit(X, y)

    return tree


def _local_parallel_build_trees(
    sampler,
    tree,
    forest,
    X,
    y,
    n_samples_bootstrap=None
):
    # resample before to fit the tree
    X_resampled, y_resampled = sampler.fit_resample(X, y)
    if n_samples_bootstrap is not None:
        n_samples_bootstrap = min(n_samples_bootstrap, X_resampled.shape[0])
    tree = _parallel_build_trees(
        tree,
        forest,
        X_resampled,
        y_resampled,
        n_samples_bootstrap=n_samples_bootstrap,
    )
    return sampler, tree


class BalancedRandomForestClassifier(ClassifierMixin, BaseEstimator):
    """A balanced random forest classifier.

    A balanced random forest randomly under-samples each boostrap sample to
    balance it.

    Parameters
    ----------
    n_estimators : int, default=100
        The number of trees in the forest.

    criterion : str, default="gini"
        The function to measure the quality of a split. Supported criteria are
        "gini" for the Gini impurity and "entropy" for the information gain.
        Note: this parameter is tree-specific.

    max_depth : int, default=None
        The maximum depth of the tree. If None, then nodes are expanded until
        all leaves are pure or until all leaves contain less than
        min_samples_split samples.

    min_samples_split : int, float, default=2
        The minimum number of samples required to split an internal node:

        - If int, then consider `min_samples_split` as the minimum number.
        - If float, then `min_samples_split` is a percentage and
          `ceil(min_samples_split * n_samples)` are the minimum
          number of samples for each split.

    min_samples_leaf : int, float, default=1
        The minimum number of samples required to be at a leaf node:

        - If int, then consider ``min_samples_leaf`` as the minimum number.
        - If float, then ``min_samples_leaf`` is a fraction and
          `ceil(min_samples_leaf * n_samples)` are the minimum
          number of samples for each node.

    max_features : {"auto", "sqrt", "log2"}, int, float, or None, \
            default="auto"
        The number of features to consider when looking for the best split:

        - If int, then consider `max_features` features at each split.
        - If float, then `max_features` is a percentage and
          `int(max_features * n_features)` features are considered at each
          split.
        - If "auto", then `max_features=sqrt(n_features)`.
        - If "sqrt", then `max_features=sqrt(n_features)` (same as "auto").
        - If "log2", then `max_features=log2(n_features)`.
        - If None, then `max_features=n_features`.

        Note: the search for a split does not stop until at least one
        valid partition of the node samples is found, even if it requires to
        effectively inspect more than ``max_features`` features.

    bootstrap : bool, default=True
        Whether bootstrap samples are used when building trees.

    sampling_strategy : str, default='auto'
        Sampling information to resample the data set. ``'auto'``: resample all
        classes but the minority class; the number of samples in the different
        classes will be equalized.

    replacement : bool, default=False
        Whether or not to sample randomly with replacement or not.

    random_state : int, RandomState instance, default=None
        Control the randomization of the algorithm.

    max_samples : int or float, default=None
        If bootstrap is True, the number of samples to draw from X
        to train each base estimator.
            - If None (default), then draw `X.shape[0]` samples.
            - If int, then draw `max_samples` samples.
            - If float, then draw `max_samples * X.shape[0]` samples. Thus,
              `max_samples` should be in the interval `(0, 1)`.
        Be aware that the final number samples used will be the minimum between
        the number of samples given in `max_samples` and the number of samples
        obtained after resampling.

    Attributes
    ----------
    estimators_ : list of DecisionTreeClassifier
        The collection of fitted sub-estimators.

    samplers_ : list of RandomUnderSampler
        The collection of fitted samplers.

    classes_ : ndarray of shape (n_classes,) or a list of such arrays
        The classes labels (single output problem), or a list of arrays of
        class labels (multi-output problem).

    n_classes_ : int or list
        The number of classes (single output problem), or a list containing the
        number of classes for each output (multi-output problem).

    n_features_ : int
        The number of features when ``fit`` is performed.

    References
    ----------
    .. [1] Chen, Chao, Andy Liaw, and Leo Breiman. "Using random forest to
       learn imbalanced data." University of California, Berkeley 110 (2004):
       1-12.

    """

    def __init__(
        self,
        n_estimators=100,
        criterion="gini",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="auto",
        bootstrap=True,
        sampling_strategy="auto",
        replacement=False,
        random_state=None,
        max_samples=None,
    ):
        self.n_estimators = n_estimators
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.random_state = random_state
        self.max_samples = max_samples
        self.sampling_strategy = sampling_strategy
        self.replacement = replacement

    def _validate_estimator(self):
        """Check the estimator and the n_estimator attribute, set the
        `base_estimator_` attribute."""
        if self.n_estimators <= 0:
            raise ValueError(
                "n_estimators must be greater than zero, "
                "got {}.".format(self.n_estimators)
            )

        self.base_estimator_ = DecisionTreeClassifier()

        self.base_sampler_ = RandomUnderSampler(
            sampling_strategy=self.sampling_strategy,
            replacement=self.replacement,
        )

    def _make_sampler_estimator(self, random_state=None):
        """Make and configure a copy of the `base_estimator_` attribute.
        Warning: This method should be used to properly instantiate new
        sub-estimators.
        """
        estimator = clone(self.base_estimator_)
        estimator.set_params(
            criterion=self.criterion,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            max_features=(
                "sqrt" if self.max_features == "auto" else self.max_features
            ),
        )
        sampler = clone(self.base_sampler_)

        if random_state is not None:
            estimator.set_params(random_state=random_state.randint(MAX_INT))
            sampler.set_params(random_state=random_state.randint(MAX_INT))

        return estimator, sampler

    def fit(self, X, y):
        """Build a forest of trees from the training set (X, y).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The training input samples.

        y : array-like of shape (n_samples,)
            The target values (class labels in classification).

        Returns
        -------
        self : object
            The fitted instance.
        """

        X, y = check_X_y(X, y)
        _, self.n_features_ = X.shape
        self.classes_, y = np.unique(y, return_inverse=True)
        self.n_classes_ = len(self.classes_)

        # Get bootstrap sample size
        n_samples_bootstrap = _get_n_samples_bootstrap(
            n_samples=X.shape[0],
            max_samples=self.max_samples
        )

        # Check parameters
        self._validate_estimator()

        random_state = check_random_state(self.random_state)

        self.estimators_ = []
        self.samplers_ = []

        trees = []
        samplers = []
        for _ in range(self.n_estimators):
            tree, sampler = self._make_sampler_estimator(
                random_state=random_state
            )
            trees.append(tree)
            samplers.append(sampler)

        samplers_trees = [
            _local_parallel_build_trees(
                s,
                t,
                self,
                X,
                y,
                n_samples_bootstrap=n_samples_bootstrap,
            )
            for s, t in zip(samplers, trees)
        ]
        samplers, trees = zip(*samplers_trees)

        # Collect newly grown trees
        self.estimators_.extend(trees)
        self.samplers_.extend(samplers)

        return self

    def predict_proba(self, X):
        """Mean of the class probabilities predicted by the trees."""
        X = check_array(X)
        all_proba = np.zeros((X.shape[0], self.n_classes_))
        for estimator in self.estimators_:
            all_proba[:, estimator.classes_] += estimator.predict_proba(X)
        return all_proba / len(self.estimators_)

    def predict(self, X):
        """Class with the highest mean probability."""
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
