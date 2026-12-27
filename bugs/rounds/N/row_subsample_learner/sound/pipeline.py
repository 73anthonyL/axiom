"""A classifier developed on a random subsample of the training rows. The columns are held in a
table and the labels in an array, and each is subsampled by its own step."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import set_config
from dataframe import DataFrame
from subsampling import env_with_subsampling, subsample

N_ROWS = 400


class Learner:
    def __init__(self, seed):
        self.subsample_X = subsample(n=N_ROWS, how="random")
        self.subsample_y = subsample(n=N_ROWS, how="random")
        self.model = make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=300, random_state=seed)
        )

    def fit(self, X, y, keep_subsampling=False):
        env = env_with_subsampling({}, keep_subsampling)
        X = self.subsample_X.compute(X, "fit", env)
        y = self.subsample_y.compute(y, "fit", env)
        self.model.fit(X.to_numpy(), y)
        return self

    def predict(self, X):
        X = self.subsample_X.compute(X, "predict", {})
        return self.model.predict(X.to_numpy())


def pipeline(Xtr, ytr, Xte, yte, seed):
    set_config(subsampling_seed=seed)
    learner = Learner(seed).fit(DataFrame.from_array(Xtr), ytr, keep_subsampling=True)
    return float(np.mean(learner.predict(DataFrame.from_array(Xte)) == yte))
