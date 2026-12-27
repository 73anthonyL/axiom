"""The Cauchy distribution and its score"""

from t import TFixedDf, TFixedDfLogScore

CauchyLogScore = TFixedDfLogScore


class Cauchy(TFixedDf):
    fixed_df = 1.0

    # scipy.stats.cauchy takes loc and scale only, so params has no df
    @property
    def params(self):
        return {"loc": self.loc, "scale": self.scale}
