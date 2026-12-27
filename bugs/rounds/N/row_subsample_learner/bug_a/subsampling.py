import numpy as np

import dataframe as sbd
from config import get_config

SHOULD_SUBSAMPLE_NAME = "should_subsample"

# Subsampling can be turned on or off when evaluating a step by setting the
# `SHOULD_SUBSAMPLE_NAME` key in the evaluation environment.


def _should_subsample(mode, environment):
    enable_subsampling = get_config()["enable_subsampling"]
    if "fit" not in mode and mode != "preview":
        # We never want to subsample outside of fit, fit_transform and preview.
        return False
    if enable_subsampling == "disable":
        return False
    if mode == "preview":
        return True
    if enable_subsampling == "force":
        return True
    return environment.get(SHOULD_SUBSAMPLE_NAME, False)


def _sample_numpy(a, n, seed):
    rng = np.random.default_rng(seed)
    idx = rng.choice(a.shape[0], size=n, replace=False)
    return a[idx]


def _head_numpy(a, n):
    return a[:n]


class SubsamplePreviews:
    """Optionally subsample a dataframe.

    See the docstring of ``subsample`` for details.
    """

    def __init__(self, n, how):
        self.n = n
        self.how = how

    def compute(self, target, mode, environment):
        if self.how not in ["head", "random"]:
            raise ValueError(f"`how` should be 'head' or 'random', got: {self.how!r}")
        is_numpy = isinstance(target, np.ndarray)
        if not (is_numpy or sbd.is_dataframe(target)):
            raise TypeError(
                "To use subsampling, the input should be a dataframe "
                f"or numpy array, got an object of type: {type(target)}."
            )
        if not _should_subsample(mode, environment):
            return target
        shape = target.shape if is_numpy else sbd.shape(target)
        n = min(self.n, shape[0])
        if self.how == "head":
            return _head_numpy(target, n=n) if is_numpy else sbd.head(target, n=n)
        seed = get_config()["subsampling_seed"]
        return (
            _sample_numpy(target, n=n, seed=seed)
            if is_numpy
            else sbd.sample(target, n=n, seed=seed)
        )


def subsample(n=1000, *, how="head"):
    """Configure subsampling of a dataframe or numpy array.

    Enables faster development by computing the previews on a subsample of
    the available data. Outside of previews, no subsampling takes place by
    default but it can be turned on with the ``keep_subsampling`` parameter
    -- see the Notes section for details.

    Parameters
    ----------
    n : int, default=1000
        Number of rows to keep.

    how : 'head' or 'random'
        How subsampling should be done (when it takes place). If 'head',
        the first ``n`` rows are kept. If 'random', ``n`` rows are sampled
        randomly, without maintaining order and without replacement.

    Notes
    -----
    Subsampling is never performed during inference, as this would
    lead to inconsistent shapes (number of samples) between the predictions
    and the ground truth labels.

    Note that subsampling is local to the variable that is being subsampled.
    This means that, if two variables are meant to have the same number of
    rows (e.g., ``X`` and ``y``), both should be subsampled with the same
    strategy.

    The seed for the ``random`` strategy is fixed, so the sampled rows are
    constant when sampling across different variables.
    """
    return SubsamplePreviews(n, how)


def env_with_subsampling(environment, keep_subsampling):
    """Update an environment with subsampling indication.

    Small private helper to add subsampling to an environment, if subsampling
    is required. If `keep_subsampling` is False, the environment is left as-is.
    """
    if not keep_subsampling:
        return environment
    return environment | {SHOULD_SUBSAMPLE_NAME: True}
