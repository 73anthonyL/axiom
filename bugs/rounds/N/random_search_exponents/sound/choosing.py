import dataclasses
import numbers
from collections.abc import Sequence

import numpy as np
from scipy import stats
from sklearn.utils import check_random_state


def _check_bounds(low, high, log):
    if high <= low:
        raise ValueError(
            f"'high' must be greater than 'low', got low={low}, high={high}"
        )
    if log and low <= 0:
        raise ValueError(f"To use log space 'low' must be > 0, got low={low}")


def _check_default_numeric_outcome(default, to_int):
    if default is None:
        return
    if to_int and not isinstance(default, numbers.Integral):
        raise TypeError(
            "The default for `choose_int` must be an integer. "
            f"Got object of type: {type(default)}"
        )
    if not isinstance(default, numbers.Real):
        raise TypeError(
            "The default for `choose_float` must be a float. "
            f"Got object of type: {type(default)}"
        )


class BaseNumericChoice:
    """Base class for numeric choices."""


@dataclasses.dataclass
class NumericChoice(BaseNumericChoice):
    """A choice within a numeric range."""

    low: float
    high: float
    log: bool
    to_int: bool
    default_outcome: float

    def __post_init__(self):
        _check_bounds(self.low, self.high, self.log)
        _check_default_numeric_outcome(self.default_outcome, self.to_int)

        # if choose_int, sampled values will be floored to produce int so we
        # sample in [ low, high+1 [ (otherwise high would be excluded from the
        # range)
        offset = 1 - 1e-6 if self.to_int else 0

        if self.log:
            # loguniform(a, b).support() -> (a, b)
            self._distrib = stats.loguniform(self.low, self.high + offset)
        else:
            # uniform(a, b).support() -> (a, a + b)
            self._distrib = stats.uniform(self.low, self.high - self.low + offset)

    def rvs(self, size=None, random_state=None):
        value = self._distrib.rvs(size=size, random_state=random_state)
        if self.to_int:
            value = np.floor(value).astype(int)
        return value

    def default(self):
        if self.default_outcome is not None:
            return self.default_outcome
        low, high = self.low, self.high
        if self.log:
            low, high = np.log(low), np.log(high)
        midpoint = np.mean([low, high])
        if self.log:
            midpoint = np.exp(midpoint)
        if self.to_int:
            midpoint = np.round(midpoint).astype(int)
        return midpoint


@dataclasses.dataclass
class DiscretizedNumericChoice(BaseNumericChoice, Sequence):
    """A choice from a numeric range discretized by providing ``n_steps``."""

    low: float
    high: float
    n_steps: int
    log: bool
    to_int: bool
    default_outcome: float

    def __post_init__(self):
        _check_bounds(self.low, self.high, self.log)
        _check_default_numeric_outcome(self.default_outcome, self.to_int)
        if self.n_steps < 1:
            raise ValueError(f"n_steps must be >= 1, got: {self.n_steps}")
        if self.log:
            low, high = np.log(self.low), np.log(self.high)
        else:
            low, high = self.low, self.high
        self.grid = np.linspace(low, high, self.n_steps)
        if self.log:
            self.grid = np.exp(self.grid)
        if self.to_int:
            self.grid = np.unique(np.round(self.grid).astype(int))

    def rvs(self, size=None, random_state=None):
        random_state = check_random_state(random_state)
        return random_state.choice(self.grid, size=size)

    def default(self):
        if self.default_outcome is not None:
            return self.default_outcome
        return self.grid[(len(self.grid) - 1) // 2]

    # Provide the Sequence interface so that discretized numeric choices are
    # compatible with ``GridSearchCV`` (in addition to ``RandomizedSearchCV``).

    def __getitem__(self, item):
        return self.grid[item]

    def __len__(self):
        return len(self.grid)

    def __iter__(self):
        return iter(self.grid)


def choose_float(low, high, *, log=False, n_steps=None, default=None):
    """A choice of floating-point numbers from a numeric range.

    When a learner is fitted *without hyperparameter tuning*, the outcome of
    this choice is the middle of the range (possibly on a ``log`` scale). Pass
    a float as the ``default`` argument to set the default outcome.

    Parameters
    ----------
    low : float
        The start of the range.

    high : float
        Then end of the range.

    log : bool, optional (default=False)
        Whether sampling should be done on a logarithmic scale.

    n_steps : int, optional (default=None)
        If not ``None``, a grid of ``n_steps`` values across the range is
        defined and sampling is done on that grid. This can be useful to limit
        the number of unique values that get sampled, for example to improve
        the effectiveness of caching. However, it means a much more restricted
        space of possible values gets explored.

    default : float, optional (default=None)
        If provided, override the choice's default value when hyperparameter
        search is not used. Otherwise the default value is the middle of the
        range (either on a linear or logarithmic scale depending on the value
        of ``log``).

    Returns
    -------
    numeric choice
        An object representing this choice.
    """
    if n_steps is None:
        return NumericChoice(low, high, log=log, to_int=False, default_outcome=default)
    return DiscretizedNumericChoice(
        low,
        high,
        log=log,
        to_int=False,
        n_steps=n_steps,
        default_outcome=default,
    )


def choose_int(low, high, *, log=False, n_steps=None, default=None):
    """A choice of integers from a numeric range.

    When a learner is fitted *without hyperparameter tuning*, the outcome of
    this choice is the middle of the range (possibly on a ``log`` scale). Pass
    an int as the ``default`` argument to set the default outcome.

    Parameters
    ----------
    low : int
        The start of the range.

    high : int
        Then end of the range. It is included in the possible outcomes.

    log : bool, optional (default=False)
        Whether sampling should be done on a logarithmic scale.

    n_steps : int, optional (default=None)
        If not ``None``, a grid of ``n_steps`` values across the range is
        defined and sampling is done on that grid. This can be useful to limit
        the number of unique values that get sampled, for example to improve
        the effectiveness of caching. However, it means a much more restricted
        space of possible values gets explored.

    default : int, optional (default=None)
        If provided, override the choice's default value when hyperparameter
        search is not used. Otherwise the default value is the integer closest
        to the middle of the range (either on a linear or logarithmic scale
        depending on the value of ``log``).

    Returns
    -------
    numeric choice
        An object representing this choice.
    """
    if n_steps is None:
        return NumericChoice(low, high, log=log, to_int=True, default_outcome=default)
    return DiscretizedNumericChoice(
        low,
        high,
        log=log,
        to_int=True,
        n_steps=n_steps,
        default_outcome=default,
    )
