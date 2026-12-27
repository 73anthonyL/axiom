"""Natural gradient boosting"""

import numpy as np
from sklearn.base import clone
from sklearn.utils import check_array, check_random_state, check_X_y

from learners import default_tree_learner
from manifold import manifold
from scores import LogScore


class NaturalBoost:
    """
    Constructor for all natural gradient boosting models.

    Parameters:
        Dist              : assumed distributional form of Y|X=x.
                            A distribution, e.g. Normal
        Score             : rule to compare probabilistic predictions P̂ to the observed data y.
                            A score, e.g. LogScore
        Base              : base learner(s) to use in the boosting algorithm.
                            Pass a single instantiated sklearn regressor, e.g.
                            DecisionTreeRegressor(), to use the same learner for
                            every distribution parameter. To use different learners
                            per distribution parameter, pass a list/tuple of
                            instantiated sklearn regressors with length equal to
                            Dist.n_params. The sequence order matches the distribution
                            parameter order; for example, Normal uses
                            [loc_learner, scale_learner].
        natural_gradient  : logical flag indicating whether the natural gradient should be used
        n_estimators      : the number of boosting iterations to fit
        learning_rate     : the learning rate
        minibatch_frac    : the percent subsample of rows to use in each boosting iteration
        col_sample        : the percent subsample of columns to use in each boosting iteration
        tol               : numerical tolerance to be used in optimization
        random_state      : seed for reproducibility.

    Output:
        A model object that can be fit.
    """

    def __init__(
        self,
        Dist,
        Score=LogScore,
        Base=default_tree_learner,
        natural_gradient=True,
        n_estimators=500,
        learning_rate=0.01,
        minibatch_frac=1.0,
        col_sample=1.0,
        tol=1e-4,
        random_state=None,
    ):
        self.Dist = Dist
        self.Score = Score
        self.Base = Base
        self.natural_gradient = natural_gradient
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.minibatch_frac = minibatch_frac
        self.col_sample = col_sample
        self.init_params = None
        self.n_features = None
        self.base_models = []
        self.scalings = []
        self.col_idxs = []
        self.tol = tol
        self.random_state = random_state
        self.Manifold = manifold(self.Score, self.Dist)

    def fit_init_params_to_marginal(self, Y, sample_weight=None, iters=1000):
        self.init_params = self.Manifold.fit(
            Y
        )  # would be best to put sample weights here too

    def pred_param(self, X, max_iter=None):
        m, n = X.shape
        params = np.ones((m, self.Manifold.n_params)) * self.init_params
        for i, (models, s, col_idx) in enumerate(
            zip(self.base_models, self.scalings, self.col_idxs)
        ):
            if max_iter is not None and i == max_iter:
                break
            resids = np.array([model.predict(X[:, col_idx]) for model in models]).T
            params -= self.learning_rate * resids * s
        return params

    def sample(self, X, Y, sample_weight, params):
        idxs = np.arange(len(Y))
        col_idx = np.arange(X.shape[1])

        if self.minibatch_frac != 1.0:
            sample_size = int(self.minibatch_frac * len(Y))
            idxs = self._rng.choice(np.arange(len(Y)), sample_size, replace=False)

        if self.col_sample != 1.0:
            if self.col_sample > 0.0:
                col_size = max(1, int(self.col_sample * X.shape[1]))
            else:
                col_size = 0
            col_idx = self._rng.choice(np.arange(X.shape[1]), col_size, replace=False)

        weight_batch = None if sample_weight is None else sample_weight[idxs]

        return (
            idxs,
            col_idx,
            X[idxs, :][:, col_idx],
            Y[idxs],
            weight_batch,
            params[idxs, :],
        )

    def _base_learners(self):
        if not isinstance(self.Base, (list, tuple)):
            return [self.Base] * self.Manifold.n_params

        if len(self.Base) != self.Manifold.n_params:
            raise ValueError(
                "Base must be a single estimator or a sequence with one estimator "
                "per distribution parameter "
                f"({self.Manifold.n_params} for {self.Dist.__name__}); "
                f"got {len(self.Base)}."
            )
        return self.Base

    def fit_base(self, X, grads, sample_weight=None):
        base_learners = self._base_learners()
        # Seed only the base learners that have no random_state of their own,
        # drawing from self._rng. Learners that already fix their own randomness are
        # left untouched, so their RNG stream is not perturbed (this mirrors how
        # scikit learn's forests seed their sub estimators).
        seeds = [
            (
                int(self._rng.randint(np.iinfo(np.int32).max))
                if base.get_params().get("random_state", "set") is None
                else None
            )
            for base in base_learners
        ]

        def _fit_one(base, g, seed):
            learner = clone(base)
            if seed is not None:
                learner.set_params(random_state=seed)
            if sample_weight is None:
                return learner.fit(X, g)
            return learner.fit(X, g, sample_weight=sample_weight)

        models = [
            _fit_one(base, g, seed)
            for base, g, seed in zip(base_learners, grads.T, seeds)
        ]
        fitted = np.array([m.predict(X) for m in models]).T
        self.base_models.append(models)
        return fitted

    def line_search(self, resids, start, Y, sample_weight=None, scale_init=1):
        D_init = self.Manifold(start.T)
        loss_init = D_init.total_score(Y, sample_weight)
        scale = scale_init

        # A trial step can be far too large (it is not multiplied by the learning
        # rate), so computing its loss can overflow. Such a step gets a non-finite
        # or larger loss and is rejected below, so its warnings are only noise.
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            # first scale up
            while True:
                scaled_resids = resids * scale
                D = self.Manifold((start - scaled_resids).T)
                loss = D.total_score(Y, sample_weight)
                norm = np.mean(np.linalg.norm(scaled_resids, axis=1))
                if not np.isfinite(loss) or loss > loss_init or scale > 256:
                    break
                scale = scale * 2

            # then scale down
            while True:
                scaled_resids = resids * scale
                D = self.Manifold((start - scaled_resids).T)
                loss = D.total_score(Y, sample_weight)
                norm = np.mean(np.linalg.norm(scaled_resids, axis=1))
                if norm < self.tol:
                    break
                if np.isfinite(loss) and loss < loss_init:
                    break
                scale = scale * 0.5
        self.scalings.append(scale)
        return scale

    def fit(self, X, Y, sample_weight=None):
        """
        Fits a natural gradient boosting model to the data

        Parameters:
            X                     : numpy array of predictors (n x p) in Numeric format
            Y                     : numpy array of outcomes (n)
                                    in numeric format. Should be floats for regression and
                                    integers from 0 to K-1 for K-class classification
            sample_weight         : how much to weigh each example in the training set.
                                    numpy array of size (n) (defaults to None).

        Output:
            A fit model object
        """

        self.base_models = []
        self.scalings = []
        self.col_idxs = []
        # Start a fresh random stream on every fit so that refitting with an
        # integer random_state gives the same model
        self._rng = check_random_state(self.random_state)

        return self.partial_fit(X, Y, sample_weight=sample_weight)

    def partial_fit(self, X, Y, sample_weight=None):
        """
        Fits a natural gradient boosting model to the data appending base models to the existing ones.

        NOTE: This method is not yet fully tested and may not work as expected, for example,
        the first call to partial_fit will be the most signifcant and later calls will just
        retune the model to newer data at the cost of making it more expensive. Use with caution.

        Parameters:
            X                     : numpy array of predictors (n x p) in Numeric format
            Y                     : numpy array of outcomes (n)
                                    in numeric format. Should be floats for regression and
                                    integers from 0 to K-1 for K-class classification
            sample_weight         : how much to weigh each example in the training set.
                                    numpy array of size (n) (defaults to None).

        Output:
            A fit model object
        """

        if len(self.base_models) != len(self.scalings) or len(self.base_models) != len(
            self.col_idxs
        ):
            raise RuntimeError(
                "Base models, scalings, and col_idxs are not the same length"
            )
        if getattr(self, "_rng", None) is None:
            self._rng = check_random_state(self.random_state)
        self._base_learners()

        if Y is None:
            raise ValueError("y cannot be None")

        X, Y = check_X_y(
            X,
            Y,
            ensure_all_finite="allow-nan",
            y_numeric=True,
        )

        self.n_features = X.shape[1]

        loss_list = []
        self.fit_init_params_to_marginal(Y)

        params = self.pred_param(X)

        for itr in range(len(self.col_idxs), self.n_estimators + len(self.col_idxs)):
            _, col_idx, X_batch, Y_batch, weight_batch, P_batch = self.sample(
                X, Y, sample_weight, params
            )
            self.col_idxs.append(col_idx)

            D = self.Manifold(P_batch.T)

            loss_list += [D.total_score(Y_batch, sample_weight=weight_batch)]
            grads = D.grad(Y_batch, natural=self.natural_gradient)
            if not np.all(np.isfinite(grads)):
                raise ValueError(
                    f"The fit diverged at iteration {itr}: the gradient has "
                    "non-finite values, usually because a predicted parameter "
                    "overflowed or went to 0. Try a lower learning_rate, a base "
                    "learner with shallower trees or larger leaves, or early "
                    "stopping with a validation set."
                )

            proj_grad = self.fit_base(X_batch, grads, weight_batch)
            scale = self.line_search(proj_grad, P_batch, Y_batch, weight_batch)

            params -= (
                self.learning_rate
                * scale
                * np.array([m.predict(X[:, col_idx]) for m in self.base_models[-1]]).T
            )

            if np.linalg.norm(proj_grad, axis=1).mean() < self.tol:
                break

        self.evals_result = {}
        metric = self.Score.__name__.upper()
        self.evals_result["train"] = {metric: loss_list}

        return self

    def pred_dist(self, X, max_iter=None):
        """
        Predict the conditional distribution of Y at the points X=x

        Parameters:
            X         : numpy array of predictors (n x p) in numeric format.
            max_iter  : get the prediction at the specified number of boosting iterations

        Output:
            A distribution object
        """

        X = check_array(X, ensure_all_finite="allow-nan")

        params = np.asarray(self.pred_param(X, max_iter))
        dist = self.Dist(params.T)

        return dist
