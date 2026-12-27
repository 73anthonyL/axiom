"""The Student T distribution with fixed degrees of freedom and its score"""

import numpy as np
from scipy.stats import t as dist

from distn import RegressionDistn
from scores import LogScore


class TFixedDfLogScore(LogScore):
    def score(self, Y):
        return -self.dist.logpdf(Y)


class TFixedDf(RegressionDistn):
    """
    Implements the student's t distribution with df=3.

    The t distribution has two parameters, loc and scale. loc is the mean,
    and the standard deviation is scale * sqrt(3).
    This distribution only has LogScore implemented for it.
    """

    n_params = 2
    scores = [TFixedDfLogScore]
    fixed_df = 3.0

    def __init__(self, params):
        super().__init__(params)
        self.loc = params[0]
        self.scale = np.exp(params[1])
        # fixed df
        self.df = np.ones_like(self.loc) * self.fixed_df
        self.dist = dist(loc=self.loc, scale=self.scale, df=self.df)

    @classmethod
    def fit(cls, Y):
        _, m, s = dist.fit(Y, fdf=cls.fixed_df)
        return np.array([m, np.log(s)])

    @property
    def params(self):
        return {"loc": self.loc, "scale": self.scale, "df": self.df}
