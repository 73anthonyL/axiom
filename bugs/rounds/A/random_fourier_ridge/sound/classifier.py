"""The final model: feature map followed by ridge weights."""
from features import FourierMap
from solver import RidgeSystem, one_hot, decide


class FourierRidge:
    def __init__(self, n_classes, sigma, lam, n_features, seed):
        self.n_classes = n_classes
        self.sigma = sigma
        self.lam = lam
        self.n_features = n_features
        self.seed = seed

    def fit(self, X, y):
        self.fmap = FourierMap(X.shape[1], self.n_features, self.sigma, self.seed)
        system = RidgeSystem(self.fmap(X), one_hot(y, self.n_classes))
        self.W, self.bias = system.solve(self.lam)
        return self

    def predict(self, X):
        return decide(self.fmap(X), self.W, self.bias)
